#include "generative-models/qwen-image/metal-qwen-image21-transformer.h"
#include "common/memory-owner.h"

#include "common/flex-data.h"
#include "common/perf-scope.h"
#include "common/vpipe-format.h"
#include "generative-models/llama3/metal-llama-weights.h"
#include "generative-models/shared/i8-gemm.h"
#include "generative-models/shared/signed-affine.h"
#include "generative-models/shared/metal-sage-attention.h"
#include "generative-models/shared/metal-sol-attention.h"
#include "generative-models/shared/mma-tile.h"
#include "generative-models/shared/tp-cut.h"
#include "generative-models/shared/tp-overlap.h"

#include <chrono>
#include "generative-models/generative-model-manager.h"
#include "generative-models/weight-set.h"
#include "interfaces/session-context-intf.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace vpipe {
namespace genai {

using metal_compute::ComputeEncoder;
using metal_compute::CommandStream;
using metal_compute::MetalCompute;
using metal_compute::SharedBuffer;

namespace {

namespace fs = std::filesystem;

// The steel flash-attention parameter block, as attn_steel.metal reads
// it. Mirrored per family because each one builds its own strides.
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

inline std::uint16_t
f32_to_bf16_(float f)
{
  std::uint32_t u;
  std::memcpy(&u, &f, 4);
  // Round-to-nearest-even, which is what every other loader here does;
  // truncating instead costs half an ulp on every weight in the model.
  const std::uint32_t r = (u >> 16) & 1u;
  u += 0x7fffu + r;
  return (std::uint16_t)(u >> 16);
}

// Load a checkpoint tensor as bf16 (BF16 copied; F16/F32 converted).
SharedBuffer
to_bf16_(const MetalLlamaWeights& wts, MetalCompute* mc,
         const std::string& nm)
{
  const auto* info = wts.info(nm);
  if (info == nullptr || info->shape.empty()) { return {}; }
  std::size_t n = 1;
  for (auto d : info->shape) { n *= (std::size_t)d; }
  // FP8, plain or scaled (or U8 codes a comfy_quant record calls FP8):
  // decoded whole, scale applied -- what a dense conversion holds.
  if (fp8::format_of(info->dtype) != fp8::Format::kNone ||
      info->dtype == "U8") {
    // NVFP4's values are twice its bytes.
    n = fp8::logical_numel(wts, nm);
    SharedBuffer out = mc->make_shared_buffer(n * 2);
    if (out.empty() ||
        !fp8::decode_tensor_bf16(
            wts, nm, static_cast<std::uint16_t*>(out.contents()), n,
            nullptr)) {
      return {};
    }
    return out;
  }
  SharedBuffer raw = wts.load(nm, mc);
  if (raw.empty()) { return {}; }
  SharedBuffer out = mc->make_shared_buffer(n * 2);
  if (out.empty()) { return {}; }
  auto* d = static_cast<std::uint16_t*>(out.contents());
  if (info->dtype == "BF16") {
    std::memcpy(d, raw.contents(), n * 2);
  } else if (info->dtype == "F32") {
    const auto* s = static_cast<const float*>(raw.contents());
    for (std::size_t i = 0; i < n; ++i) { d[i] = f32_to_bf16_(s[i]); }
  } else if (info->dtype == "F16") {
    const auto* s = static_cast<const _Float16*>(raw.contents());
    for (std::size_t i = 0; i < n; ++i) { d[i] = f32_to_bf16_((float)s[i]); }
  } else {
    return {};
  }
  return out;
}

// A Draw Things i8x weight's row scales (`<stem>.i8x_scales`, the
// store's element type) widened to the f32 the token GEMM reads.
SharedBuffer
i8x_scales_f32_(const MetalLlamaWeights& wts, MetalCompute* mc,
                const std::string& nm)
{
  const auto* info = wts.info(nm);
  if (info == nullptr || info->shape.size() != 1) { return {}; }
  const std::size_t n = (std::size_t)info->shape[0];
  SharedBuffer raw = wts.load(nm, mc);
  SharedBuffer out = mc->make_shared_buffer(n * 4);
  if (raw.empty() || out.empty()) { return {}; }
  auto* d = static_cast<float*>(out.contents());
  if (info->dtype == "F32") {
    std::memcpy(d, raw.contents(), n * 4);
  } else if (info->dtype == "F16") {
    const auto* s = static_cast<const _Float16*>(raw.contents());
    for (std::size_t i = 0; i < n; ++i) { d[i] = (float)s[i]; }
  } else {
    return {};
  }
  return out;
}

// The same, with 1 ADDED to every element.
//
// txt_in.text_norm is a ZERO-CENTERED RMS norm: the checkpoint stores
// `scale - 1` and the effective scale is `weight + 1`. Reading it as an
// ordinary norm gain leaves the text stream scaled by roughly nothing,
// which the model survives -- it just conditions on noise. Same trap as
// Krea-2's (1 + w) norms and the MTP norms.
SharedBuffer
to_bf16_plus1_(const MetalLlamaWeights& wts, MetalCompute* mc,
               const std::string& nm)
{
  const auto* info = wts.info(nm);
  if (info == nullptr || info->shape.empty()) { return {}; }
  std::size_t n = 1;
  for (auto d : info->shape) { n *= (std::size_t)d; }
  SharedBuffer raw = wts.load(nm, mc);
  if (raw.empty()) { return {}; }
  SharedBuffer out = mc->make_shared_buffer(n * 2);
  if (out.empty()) { return {}; }
  auto* d = static_cast<std::uint16_t*>(out.contents());
  for (std::size_t i = 0; i < n; ++i) {
    float v = 0.0f;
    if (info->dtype == "BF16") {
      const auto* s = static_cast<const std::uint16_t*>(raw.contents());
      std::uint32_t u = (std::uint32_t)s[i] << 16;
      std::memcpy(&v, &u, 4);
    } else if (info->dtype == "F32") {
      v = static_cast<const float*>(raw.contents())[i];
    } else if (info->dtype == "F16") {
      v = (float)static_cast<const _Float16*>(raw.contents())[i];
    } else {
      return {};
    }
    d[i] = f32_to_bf16_(v + 1.0f);
  }
  return out;
}

// Derived-cache namespace. A WeightSet is shared by everything reading
// one checkpoint, so a key has to name the TRANSFORM, not just the
// tensor -- the +1 norm above is exactly why.
constexpr const char* kKey = "qwen-image21-dit/";

std::string
block_pre_(int L)
{
  return "transformer_blocks." + std::to_string(L) + ".";
}

}  // namespace

MetalQwenImage21Transformer::~MetalQwenImage21Transformer()
{
  // A rank's picture, if one is still open: the worker joined and its
  // buffers forgotten before the members they live in go.
  end_tp_generation();
  // GIVE THE POOL BACK. Freeing a wired buffer unwires it in the kernel,
  // so the machine recovers either way -- but the pool's own counter
  // would not, and a DiT destroyed and reloaded per prompt would leak
  // its whole share of the budget per prompt until nothing could wire.
  if (_wire.on()) {
    wire_fixed_(false);
    for (Block& b : _blocks) { wire_block_(b, false); }
  }
}

// ---- residency + the wired pool -------------------------------------

std::size_t
MetalQwenImage21Transformer::wire_block_(Block& b, bool on)
{
  std::size_t changed = 0;
  bool stop = false;
  auto one = [&](SharedBuffer& p) {
    if (stop) { return; }
    const std::size_t n = _wire.wire_one(_mc, p, on);
    // STOP AT THE FIRST REFUSAL rather than asking for the rest: the
    // pool is full, and the remaining asks would each cost a syscall to
    // be told so. The half-wired remainder is what resident_pages_ then
    // measures, which is the right thing for it to measure.
    if (on && n == 0 && p.byte_size() > 0 && !p.is_wired() &&
        _wire.refused(_mc, p)) {
      stop = true;
      return;
    }
    changed += n;
  };
  auto qw = [&](QWeight& w) {
    one(w.w); one(w.codes); one(w.scales); one(w.qbias); one(w.f8_scale);
    one(w.f8_srel); one(w.f8_pq);
  };
  QWeight* q[] = {&b.qw, &b.kw, &b.vw, &b.ow,
                  &b.gate_w, &b.proj_w, &b.out_w};
  for (QWeight* w : q) { qw(*w); }
  one(b.nq); one(b.nk);
  return changed;
}

std::size_t
MetalQwenImage21Transformer::wire_fixed_(bool on)
{
  if (!_ws) { return 0; }
  std::size_t changed = 0;
  _ws->for_each_weight([&](SharedBuffer& b) {
    changed += _wire.wire_one(_mc, b, on);
  });
  return changed;
}

std::size_t
MetalQwenImage21Transformer::wire_retry_slack_() const
{
  // How much the box must have freed since a refusal before it is worth
  // asking again -- one block's worth, so a genuinely full box is never
  // asked. Re-opening the pool's ceiling makes its own check pass while
  // the mlock behind it still fails, which would leave a block resident
  // but UNWIRED, one per forward.
  if (_wire_block_hint > 0) { return _wire_block_hint; }
  if (_resid.count() > 0) {
    return _resid.bytes() / (std::size_t)_resid.count();
  }
  return 0;
}

std::size_t
MetalQwenImage21Transformer::evict_tail_block_()
{
  // From the END. The next forward starts at block 0, so the deepest
  // resident block is the one whose re-read is furthest away.
  for (int i = (int)_blocks.size() - 1; i >= 0; --i) {
    Block& b = _blocks[(std::size_t)i];
    const std::size_t n = block_bytes_(b);
    if (n == 0) { continue; }
    // Before the buffers go: give the wiring back. Dropping a wired
    // buffer unwires it in the kernel anyway, but only the pool's own
    // accounting keeps the budget honest -- without this a block's worth
    // leaks per eviction.
    _wire.note_unwired(wire_block_(b, false));
    b = Block{};
    return n;
  }
  return 0;
}

void
MetalQwenImage21Transformer::resident_pages_(std::size_t* examined,
                                             std::size_t* incore,
                                             std::size_t* paged_out) const
{
  *examined = 0;
  *incore = 0;
  if (paged_out != nullptr) { *paged_out = 0; }
  auto add = [&](const SharedBuffer& p) {
    if (p.byte_size() == 0) { return; }
    // A WIRED BUFFER CANNOT HAVE LEFT RAM, so asking spends the walk to
    // be told what mlock already guarantees. Skipped per BUFFER, not per
    // block: wire_block_ stops at the first refusal, so the unwired
    // remainder of a half-wired block is exactly what still needs
    // measuring. With everything wired `examined` stays 0, which the
    // caller reads as "no evidence" rather than as a shortfall.
    if (p.is_wired()) { return; }
    if (!GenerativeModelManager::pool_wirable(p)) { return; }
    const auto r = p.page_residency(64);
    if (!r.valid) { return; }
    *examined += r.examined;
    *incore += r.incore;
    if (paged_out != nullptr) { *paged_out += r.paged_out; }
  };
  auto qw = [&](const QWeight& w) {
    add(w.w); add(w.codes); add(w.scales); add(w.qbias);
  };
  for (const Block& b : _blocks) {
    if (block_bytes_(b) == 0) { continue; }
    qw(b.qw); qw(b.kw); qw(b.vw); qw(b.ow);
    qw(b.gate_w); qw(b.proj_w); qw(b.out_w);
    add(b.nq); add(b.nk);
  }
}

// ---- config ---------------------------------------------------------

bool
MetalQwenImage21Transformer::Config::read_dims(const std::string& dir,
                                               Config* out)
{
  if (out == nullptr) { return false; }
  // A single-file DiT: no config beside it, so the dimensions come off
  // the tensors, and what the tensors cannot say (eps, rope axes, the
  // causal condition) keeps the architecture's own defaults -- the
  // published config's values.
  if (is_single_file_dit(dir)) {
    auto w = MetalLlamaWeights::open_model(dir);
    if (!w.has_value()) { return false; }
    auto dim = [&](const std::string& n, int axis) -> int {
      const auto* ti = w->info(n);
      if (ti == nullptr || (int)ti->shape.size() <= axis) { return -1; }
      // An NVFP4 weight's codes are nibbles: its width is twice theirs.
      if (axis == 1 && ti->shape.size() == 2 && ti->shape[0] > 0 &&
          ti->dtype == "U8") {
        return (int)(fp8::logical_numel(*w, n) / (std::size_t)ti->shape[0]);
      }
      return (int)ti->shape[(std::size_t)axis];
    };
    int layers = 0;
    while (w->has("transformer_blocks." + std::to_string(layers) +
                  ".attn.to_q.weight")) {
      ++layers;
    }
    const int hidden = dim("img_in.weight", 0);
    const int hd = dim("transformer_blocks.0.attn.norm_q.weight", 0);
    const int inner = dim("transformer_blocks.0.img_mlp.gate_layer.weight",
                          0);
    if (hidden <= 0 || hd <= 0 || hidden % hd != 0 || inner <= 0 ||
        inner % hidden != 0 || layers <= 0) {
      return false;
    }
    out->head_dim     = hd;
    out->n_heads      = hidden / hd;
    out->hidden       = hidden;
    out->n_layers     = layers;
    out->in_channels  = dim("img_in.weight", 1);
    out->out_channels = dim("proj_out.weight", 0);
    out->txt_dim      = dim("txt_in.in_layer.weight", 1);
    out->mlp_ratio    = inner / hidden;
    return out->in_channels > 0 && out->out_channels > 0 &&
           out->txt_dim > 0;
  }
  std::ifstream in(fs::path(dir) / "config.json");
  if (!in) { return false; }
  FlexData fd;
  try {
    fd = FlexData::from_json(in);
  } catch (...) {
    return false;
  }
  if (!fd.is_object()) { return false; }
  auto o = fd.as_object();
  if (o.contains("_class_name")) {
    const std::string cls(o.at("_class_name").as_string(""));
    // Named explicitly. "QwenImageTransformer2DModel" is the 20B
    // dual-stream model whose config would load here without complaint
    // and describe a different network entirely.
    if (cls != "QwenImage21Transformer2DModel") { return false; }
  }
  auto geti = [&](const char* k, int d) {
    return o.contains(k) ? (int)o.at(k).as_int(d) : d;
  };
  out->n_heads = geti("num_attention_heads", out->n_heads);
  out->head_dim = geti("attention_head_dim", out->head_dim);
  out->hidden = out->n_heads * out->head_dim;
  out->n_layers = geti("num_layers", out->n_layers);
  out->in_channels = geti("in_channels", out->in_channels);
  out->out_channels = geti("out_channels", out->in_channels);
  out->txt_dim = geti("context_in_dim", out->txt_dim);
  out->mlp_ratio = geti("mlp_ratio", out->mlp_ratio);
  if (o.contains("eps")) {
    out->norm_eps = (float)o.at("eps").as_real(out->norm_eps);
  }
  if (o.contains("causal_condition")) {
    out->causal_condition =
        o.at("causal_condition").as_bool(out->causal_condition);
  }
  if (o.contains("axes_dims_rope")) {
    const FlexData a = o.at("axes_dims_rope");
    if (a.is_array()) {
      auto arr = a.as_array();
      for (std::size_t i = 0; i < 3 && i < arr.size(); ++i) {
        out->axes[i] = (int)arr.at(i).as_int(out->axes[i]);
      }
    }
  }
  // patch_size is 1 for 2.1 -- latents are consumed UNPATCHED -- and
  // in_channels already counts whatever a patch would have folded in, so
  // there is nothing to multiply here. Refuse a checkpoint that says
  // otherwise rather than quietly running the wrong stride.
  if (geti("patch_size", 1) != 1) { return false; }
  return out->hidden > 0 && out->n_layers > 0;
}

bool
MetalQwenImage21Transformer::is_single_file_dit(const std::string& path)
{
  std::error_code ec;
  const fs::path p(path);
  // .ckpt: a Draw Things checkpoint, presented under these names by
  // MetalLlamaWeights (shared/drawthings-store.h).
  if (!fs::is_regular_file(p, ec) || ec ||
      (p.extension() != ".safetensors" && p.extension() != ".ckpt")) {
    return false;
  }
  auto w = MetalLlamaWeights::open_model(path);
  // Three names no other family in this tree spells together: the ONE
  // shared modulation, the zero-centred text norm, and the SwiGLU's
  // `gate_layer`.
  return w.has_value() && w->has("modulation.1.weight") &&
         w->has("txt_in.text_norm.weight") &&
         w->has("transformer_blocks.0.img_mlp.gate_layer.weight");
}

// ---- weights --------------------------------------------------------

SharedBuffer
MetalQwenImage21Transformer::to_elt_(WeightSet& ws, const std::string& name,
                                     Retain r)
{
  auto build = [&]() { return to_bf16_(ws.src(), _mc, name); };
  if (r == Retain::Streamed) { return ws.stream_derived(build); }
  return ws.derived(std::string(kKey) + "elt|" + name, build);
}

MetalQwenImage21Transformer::QWeight
MetalQwenImage21Transformer::load_qw_(WeightSet& ws, const std::string& name,
                                      Retain r, bool sign)
{
  QWeight qw;
  const MetalLlamaWeights& wts = ws.src();
  const auto* si = wts.info(name + ".scales");
  const auto* ci = wts.info(name + ".weight");
  if (_quant_bits > 0 && si != nullptr && ci != nullptr &&
      si->shape.size() == 2 && ci->shape.size() == 2) {
    const long gcols = ci->shape[1];              // K*bits/32
    const long scols = si->shape[1];              // K/group
    const long K = scols * (long)_quant_group;
    const int bits = K > 0 ? (int)(gcols * 32 / K) : 0;
    qw.bits = (bits == 8) ? 8 : 4;
    // THE FAST TIER: the codes dequantized, group-rotated and requantized
    // at the coarse group (or per row on the token tier). A w8 pack's
    // once -- in the builder of the entry a retained block keeps (one
    // buffer, codes then scales), in place in a streamed read with the
    // scales in a buffer the model owns. A w4 pack's per GEMM, into the
    // context's scratch (its layout would be twice its size), so it is
    // held as stored.
    const int fgc0 =
        (sign && _fast && _quant_group == 64) ? _i8->fast_group((int)K) : 0;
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
        // A W4 PACK IS HELD AS STORED: its layout is twice its size,
        // so each GEMM converts it into the context's scratch right
        // before reading it (fast_operand_).
        f.codes = r == Retain::Streamed
                      ? ws.stream_tensor(cn, _mc, WeightSet::Residency::Copied)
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
              SharedBuffer s = to_bf16_(ws.src(), _mc, sn);
              SharedBuffer b = to_bf16_(ws.src(), _mc, bn);
              SharedBuffer out = _mc->make_shared_buffer(cb + sb);
              if (c.empty() || s.empty() || b.empty() || out.empty()) {
                return {};
              }
              CommandStream st = _mc->make_command_stream();
              bool ok = false;
              {
                ComputeEncoder e = st.begin_compute();
                ok = _i8->encode_to_fast(e, c, s, b, out.subview(0, cb),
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
      // Not convertible: the accurate tier below, as if never asked.
    }
    // THE SIGNED LAYOUT, converted where the bytes are first the model's
    // own: in the builder of the entries the set keeps for a retained
    // block (so nothing unsigned stays cached beside them), in place in
    // a streamed read. As FLUX.2's and Krea-2's.
    if (sign && _sgn && _i8 && _i8->signed_available(qw.bits)) {
      const std::string cn = name + ".weight", bn = name + ".biases";
      const auto cp = WeightSet::Residency::Copied;
      qw.scales = to_elt_(ws, name + ".scales", r);
      if (r == Retain::Streamed) {
        qw.codes = ws.stream_tensor(cn, _mc, cp);
        qw.qbias = ws.stream_derived(
            [&]() { return to_bf16_(ws.src(), _mc, bn); });
        qw.sgn = !qw.codes.empty() && !qw.scales.empty() &&
                 genai::to_signed_affine(qw.codes, qw.scales, qw.qbias,
                                         qw.bits, /*bf16=*/true);
      } else {
        const int qb = qw.bits;
        qw.codes = ws.derived(std::string(kKey) + "sgn|" + cn, [&]() {
          SharedBuffer c = ws.read(cn, _mc, cp);
          return !c.empty() && genai::to_signed_codes(c, qb)
                     ? std::move(c) : SharedBuffer{};
        });
        if (!qw.scales.empty()) {
          qw.qbias = ws.derived(std::string(kKey) + "sgn|" + bn, [&]() {
            SharedBuffer b = to_bf16_(ws.src(), _mc, bn);
            return !b.empty() && genai::to_signed_zero_points(
                                     qw.scales, b, qb, /*bf16=*/true)
                       ? std::move(b) : SharedBuffer{};
          });
        }
        qw.sgn = !qw.codes.empty() && !qw.qbias.empty();
      }
      if (qw.sgn) {
        qw.quantized = true;
        return qw;
      }
      // Not convertible: the unsigned layout below, as if never asked.
      qw.codes = {}; qw.scales = {}; qw.qbias = {};
      qw.sgn = false;
    }
    qw.codes = r == Retain::Streamed
                   ? ws.stream_tensor(name + ".weight", _mc,
                                      WeightSet::Residency::Copied)
                   : ws.tensor(name + ".weight", _mc,
                               WeightSet::Residency::Copied);
    qw.scales = to_elt_(ws, name + ".scales", r);
    qw.qbias = to_elt_(ws, name + ".biases", r);
    if (!qw.codes.empty() && !qw.scales.empty() && !qw.qbias.empty()) {
      qw.quantized = true;
      return qw;
    }
    qw.codes = {}; qw.scales = {}; qw.qbias = {};
  }
  // FP8: the file's codes, kept at their own size and widened per GEMM
  // (fp8_dense_). One that cannot be read comes back EMPTY -- never as a
  // dense read of the codes.
  if (const fp8::Weight* fw = _f8.find(name + ".weight"); fw != nullptr) {
    if (ci == nullptr || ci->shape.size() != 2) { return QWeight{}; }
    qw.codes = r == Retain::Streamed
                   ? ws.stream_tensor(name + ".weight", _mc,
                                      WeightSet::Residency::Copied)
                   : ws.tensor(name + ".weight", _mc,
                               WeightSet::Residency::Copied);
    qw.f8_scale = fp8_scale_buf_(name + ".weight");
    if (qw.codes.empty() || (!fw->scale.empty() && qw.f8_scale.empty())) {
      return QWeight{};
    }
    qw.f8         = fw->format;
    qw.f8_per_row = fw->per_row;
    // NVFP4: its block scales beside the codes, as stored; its AWQ scale
    // as f32.
    if (fw->format == fp8::Format::kNVFP4) {
      qw.f8_srel = r == Retain::Streamed
                       ? ws.stream_tensor(fw->s_rel, _mc,
                                          WeightSet::Residency::Copied)
                       : ws.tensor(fw->s_rel, _mc,
                                   WeightSet::Residency::Copied);
      qw.f8_nhi = fw->nibble_hi;
      qw.f8_swz = fw->swizzled;
      bool pok = true;
      qw.f8_pq = fp8::pre_quant_buffer(ws.src(), *fw, _mc, &pok);
      if (qw.f8_srel.empty() || !pok) { return QWeight{}; }
    }
    return qw;
  }
  // A DRAW THINGS i8x weight on the UNROTATED token tier: its codes and
  // row scales are that tier's layout already, so they are read as the
  // file holds them -- no dequant, no requant, nothing per refill -- and
  // only the scales are widened to f32. (Rotated, it is quantized again
  // from its dequantized `.weight` below, like a dense checkpoint.)
  const auto* xi = wts.info(name + ".i8x");
  if (sign && _fast && xi != nullptr && xi->shape.size() == 2 &&
      wts.info(name + ".i8x_scales") != nullptr &&
      _i8->fast_group((int)xi->shape[1]) == I8GemmContext::kTokenGroup &&
      !_i8->token_rotated()) {
    const int N = (int)xi->shape[0], KK = (int)xi->shape[1];
    const std::string cn = name + ".i8x", sn = name + ".i8x_scales";
    QWeight f;
    f.bits = 8; f.gc = I8GemmContext::kTokenGroup; f.n = N; f.k = KK;
    f.i8x = true;
    if (r == Retain::Streamed) {
      f.codes = ws.stream_tensor(cn, _mc, WeightSet::Residency::Copied);
      f.cscales = ws.stream_derived(
          [&]() { return i8x_scales_f32_(ws.src(), _mc, sn); });
    } else {
      const std::size_t cb = (std::size_t)N * KK, sb = (std::size_t)N * 4;
      SharedBuffer both = ws.derived(
          std::string(kKey) + "i8x|" + cn, [&]() -> SharedBuffer {
            SharedBuffer s = i8x_scales_f32_(ws.src(), _mc, sn);
            SharedBuffer out = _mc->make_shared_buffer(cb + sb);
            if (s.empty() || out.empty() ||
                !ws.src().read_into(cn, out.contents(), cb)) {
              return {};
            }
            std::memcpy(static_cast<std::uint8_t*>(out.contents()) + cb,
                        s.contents(), sb);
            return out;
          });
      if (!both.empty()) {
        f.codes = both.subview(0, cb);
        f.cscales = both.subview(cb, sb);
      }
    }
    f.quantized = !f.codes.empty() && !f.cscales.empty();
    if (f.quantized) { return f; }
  }
  // THE FAST TIER, a dense checkpoint: quantized once into the entry a
  // retained block keeps, which then holds no bf16 copy at all. A
  // STREAMED one keeps the checkpoint's bf16 as its refill target and
  // quantizes it after every refill (QWeight::ds), so the slot runs the
  // tier a preloaded block runs and a promotion keeps what the entry
  // keeps. A quantized pack's dense tensor stays dense: the pack left
  // it out on purpose.
  if (sign && _fast && _quant_bits == 0 && ci != nullptr &&
      ci->shape.size() == 2) {
    const int N = (int)ci->shape[0], KK = (int)ci->shape[1];
    const int fgc = _i8->fast_group(KK);
    if (fgc > 0 && r == Retain::Streamed) {
      const std::size_t cb = (std::size_t)N * KK;
      const std::size_t sb = I8GemmContext::fast_scale_bytes(N, KK, fgc);
      QWeight f;
      f.bits = 8; f.gc = fgc; f.n = N; f.k = KK; f.ds = true;
      f.w = to_elt_(ws, name + ".weight", r);
      f.codes = _mc->make_shared_buffer(cb);
      f.cscales = _mc->make_shared_buffer(sb);
      f.quantized = !f.w.empty() && !f.codes.empty() && !f.cscales.empty();
      if (f.quantized && fast_(f)) { return f; }
    } else if (fgc > 0) {
      const std::size_t cb = (std::size_t)N * KK;
      const std::size_t sb = I8GemmContext::fast_scale_bytes(N, KK, fgc);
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

SharedBuffer
MetalQwenImage21Transformer::fp8_scale_buf_(const std::string& weight) const
{
  const fp8::Weight* fw = _f8.find(weight);
  if (fw == nullptr || !_ws) { return {}; }
  const auto* ti = _ws->src().info(weight);
  if (ti == nullptr || ti->shape.empty()) { return {}; }
  bool ok = true;
  return fp8::scale_buffer(_ws->src(), *fw, (std::size_t)ti->shape[0], _mc,
                           &ok);
}

// A slot built for a block laid out otherwise is rebuilt rather than
// refilled (BlockSlots::Ops::same_layout). A mixed pack holds whole blocks
// at w8 and the rest at w4: refilled across widths, the codes land and
// the slot's width, fast-tier scales and signed flag stay. And an FP8
// file whose blocks differ in kind, which fp8_kinds_match_ answered only
// by failing the refill -- turning the slots off for the run.
bool
MetalQwenImage21Transformer::same_layout_(int L, const Block& b) const
{
  if (_ws == nullptr) { return true; }
  if (_quant_bits > 0) {
    const std::string p = block_pre_(L);
    const std::pair<const QWeight*, const char*> all[] = {
        {&b.qw, "attn.to_q"},       {&b.kw, "attn.to_k"},
        {&b.vw, "attn.to_v"},       {&b.ow, "attn.to_out.0"},
        {&b.gate_w, "img_mlp.gate_layer"}, {&b.proj_w, "img_mlp.proj"},
        {&b.out_w, "img_mlp.out"}};
    for (const auto& [w, nm] : all) {
      if (w->is_fp8() || w->i8x) { continue; }
      if (stored_affine_bits(*_ws, p + nm, _quant_group) !=
          (w->quantized ? w->bits : 0)) {
        return false;
      }
    }
  }
  return fp8_kinds_match_(L, b);
}

int
MetalQwenImage21Transformer::fast_weights(int bits) const
{
  int n = 0;
  for (const Block& b : _blocks) {
    for (const QWeight* w : {&b.qw, &b.kw, &b.vw, &b.ow, &b.gate_w,
                             &b.proj_w, &b.out_w}) {
      n += w->quantized && !w->i8x && w->gc > 0 && w->bits == bits;
    }
  }
  return n;
}

bool
MetalQwenImage21Transformer::fp8_kinds_match_(int L, const Block& b) const
{
  if (!_f8.any()) { return true; }
  const std::string p = block_pre_(L);
  const std::pair<const char*, const QWeight*> all[] = {
      {"attn.to_q", &b.qw},       {"attn.to_k", &b.kw},
      {"attn.to_v", &b.vw},       {"attn.to_out.0", &b.ow},
      {"img_mlp.gate_layer", &b.gate_w}, {"img_mlp.proj", &b.proj_w},
      {"img_mlp.out", &b.out_w}};
  for (const auto& [proj, q] : all) {
    const fp8::Weight* fw = _f8.find(p + proj + ".weight");
    if (q->is_fp8() != (fw != nullptr)) { return false; }
    if (fw == nullptr) { continue; }
    if (q->f8 != fw->format || q->f8_scale.empty() != fw->scale.empty() ||
        q->f8_per_row != fw->per_row || q->f8_nhi != fw->nibble_hi ||
        q->f8_swz != fw->swizzled ||
        q->f8_pq.empty() != fw->pre_quant.empty()) {
      return false;
    }
  }
  return true;
}

const MetalQwenImage21Transformer::QWeight*
MetalQwenImage21Transformer::fp8_dense_(ComputeEncoder& enc, const QWeight& w,
                                        QWeight& view, int N, int K) const
{
  if (!w.is_fp8()) { return &w; }
  const std::size_t need = (std::size_t)N * (std::size_t)K * 2;
  // The dequant scratch the quantized path widens into, shared the same
  // way (see _w_deq).
  if (_w_deq.empty() || _w_deq.byte_size() < need) {
    _w_deq = _mc->make_shared_buffer(need);
    if (_w_deq.empty()) { _fp8_failed = true; return nullptr; }
  }
  fp8::Codes c;
  c.codes   = &w.codes;
  c.format  = w.f8;
  c.scale   = &w.f8_scale;
  c.per_row = w.f8_per_row;
  c.s_rel     = &w.f8_srel;
  c.qgroup    = 16;
  c.nibble_hi = w.f8_nhi;
  c.swizzled  = w.f8_swz;
  c.pre_quant = &w.f8_pq;
  if (!_fp8x.encode(enc, c, _w_deq, (std::size_t)N, (std::size_t)K)) {
    _fp8_failed = true;
    return nullptr;
  }
  // An alias of the scratch (same Metal buffer, retained), not a copy.
  view = QWeight{};
  view.w = _w_deq.subview(0, need);
  if (view.w.empty()) { _fp8_failed = true; return nullptr; }
  return &view;
}

bool
MetalQwenImage21Transformer::load_block_(WeightSet& ws, int L, Block& b,
                                         Retain r)
{
  // Its blocks, kept or streamed (common/memory-owner.h).
  MemoryUseScope blocks_use(MemoryUse::kBlocks);
  const std::string p = block_pre_(L);
  b.qw = load_qw_(ws, p + "attn.to_q", r, true);
  b.kw = load_qw_(ws, p + "attn.to_k", r, true);
  b.vw = load_qw_(ws, p + "attn.to_v", r, true);
  // to_out is a ModuleList, so the projection is ".0" -- not a typo.
  b.ow = load_qw_(ws, p + "attn.to_out.0", r, true);
  b.nq = to_elt_(ws, p + "attn.norm_q.weight", r);
  b.nk = to_elt_(ws, p + "attn.norm_k.weight", r);
  // SwiGLU: out(silu(gate_layer(x)) * proj(x)). `proj` is the UP
  // projection and `out` the down one, which is not the naming any other
  // family here uses.
  b.gate_w = load_qw_(ws, p + "img_mlp.gate_layer", r, true);
  b.proj_w = load_qw_(ws, p + "img_mlp.proj", r, true);
  b.out_w = load_qw_(ws, p + "img_mlp.out", r, true);
  return !b.qw.empty() && !b.kw.empty() && !b.vw.empty() && !b.ow.empty() &&
         !b.nq.empty() && !b.nk.empty() && !b.gate_w.empty() &&
         !b.proj_w.empty() && !b.out_w.empty();
}

// A rank's share of one projection. CUT BY ITS ROWS -- to_q / to_k /
// to_v, gate_layer and proj, most of a block -- a dense bf16 weight or an
// MLX affine pack has only the share's rows READ, straight into the
// share (tp_read_rows); the rest of the tensor never leaves the disk.
// CUT BY ITS COLUMNS -- to_out, the down projection -- every row is
// needed: the whole weight is read UNCACHED (Retain::Streamed, plain: no
// signed or tier layout) and the share copied out of it, as is any
// weight the row read does not serve (VPIPE_TP_WHOLE_READ, the A/B). An
// affine pack's columns are cut in whole groups. Then the share is laid
// out as a whole model lays out its own weights: on the int8 fast /
// token tier, a w8 share converted, a w4 share held as stored and
// converted per GEMM, and a DENSE share quantized -- from a dense
// checkpoint only, as load_qw_ quantizes (a pack's dense tensors stay
// dense) -- each at the group the share's own columns take, a width none
// divides staying on the accurate tier; off those tiers an affine share
// takes the SIGNED layout where the model's projections do (_sgn: per
// byte and per group, so a share converts as its whole weight would).
MetalQwenImage21Transformer::QWeight
MetalQwenImage21Transformer::tp_qw_(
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
    // A pack's scales and biases as the model holds them, bf16: read in
    // the dtype stored, an F16 pack's widened in place (one width).
    auto rows_bf16 = [&](const std::string& nm) -> SharedBuffer {
      const auto* ti = src.info(nm);
      if (ti == nullptr || (ti->dtype != "BF16" && ti->dtype != "F16")) {
        return {};
      }
      SharedBuffer b =
          tp_read_rows(_mc, src, nm, ti->dtype.c_str(), N, rows);
      if (b.empty() || ti->dtype == "BF16") { return b; }
      auto* p = static_cast<std::uint16_t*>(b.contents());
      for (std::size_t i = 0; i < b.byte_size() / 2; ++i) {
        _Float16 h;
        std::memcpy(&h, &p[i], 2);
        p[i] = f32_to_bf16_((float)h);
      }
      return b;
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
      l.w = tp_read_rows(_mc, src, name + ".weight", "BF16", N, rows);
      if (!l.w.empty()) {
        l.k = (int)ci->shape[1];
        read = true;
      }
    }
  }
  if (!read) {
    QWeight w = load_qw_(ws, name, Retain::Streamed, /*sign=*/false);
    if (w.empty()) { return fail("not in the checkpoint"); }
    if (w.is_fp8() || w.gc > 0 || w.i8x) {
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
  // Off the int8 fast / token tier: the signed layout, where the model's
  // projections take it.
  auto plain = [&]() -> QWeight {
    if (!sign_(l)) {
      return fail("its share did not take the signed layout");
    }
    return std::move(l);
  };
  if (!_fast || !_i8) { return plain(); }
  // A pack's dense tensor stays dense, as the whole model keeps it.
  if (!l.quantized && _quant_bits != 0) { return plain(); }
  // The tier's layout, within the share's own columns.
  const int fgc = _i8->fast_group(l.k);
  if (fgc <= 0) { return plain(); }
  const std::size_t cb = (std::size_t)l.n * l.k;
  const std::size_t sb = I8GemmContext::fast_scale_bytes(l.n, l.k, fgc);
  if (l.quantized) {
    if (_quant_group != 64 || !_i8->fast_converts(l.bits, fgc)) {
      return plain();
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
    if (f.codes.empty() || f.cscales.empty()) { return plain(); }
    CommandStream st = _mc->make_command_stream();
    bool ok = false;
    {
      ComputeEncoder e = st.begin_compute();
      ok = _i8->encode_to_fast(e, l.codes, l.scales, l.qbias, f.codes,
                               f.cscales, fgc, l.n, l.k, l.bits);
    }
    if (!ok || !st.commit().wait_ok(nullptr)) { return plain(); }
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
MetalQwenImage21Transformer::load_tp_block_(WeightSet& ws, int L, Block& b,
                                            std::string* err)
{
  MemoryUseScope blocks_use(MemoryUse::kBlocks);
  const TpShare& t = _cfg.tp;
  const int H = _cfg.hidden, Hd = _cfg.head_dim;
  const int i0 = t.head0 * Hd, i1 = t.head1 * Hd;
  const std::vector<std::pair<int, int>> heads = {{i0, i1}};
  const std::vector<std::pair<int, int>> all = {{0, H}};
  const std::vector<std::pair<int, int>> ff = {{t.ffn0, t.ffn1}};
  const int F = H * _cfg.mlp_ratio;
  const std::string p = block_pre_(L);
  struct One {
    QWeight* w;
    const char* leaf;
    int N;
    const std::vector<std::pair<int, int>>* rows;
    int k0, k1;
  };
  const One all_of[] = {
      {&b.qw, "attn.to_q", H, &heads, 0, 0},
      {&b.kw, "attn.to_k", H, &heads, 0, 0},
      {&b.vw, "attn.to_v", H, &heads, 0, 0},
      {&b.ow, "attn.to_out.0", H, &all, i0, i1},
      {&b.gate_w, "img_mlp.gate_layer", F, &ff, 0, 0},
      {&b.proj_w, "img_mlp.proj", F, &ff, 0, 0},
      {&b.out_w, "img_mlp.out", H, &all, t.ffn0, t.ffn1}};
  for (const One& o : all_of) {
    *o.w = tp_qw_(ws, p + o.leaf, o.N, *o.rows, o.k0, o.k1, err);
    if (o.w->empty()) { return false; }
  }
  // The q / k RMSNorms are a head's own, [head_dim]: whole on every rank.
  b.nq = to_elt_(ws, p + "attn.norm_q.weight", Retain::Cached);
  b.nk = to_elt_(ws, p + "attn.norm_k.weight", Retain::Cached);
  if (b.nq.empty() || b.nk.empty()) {
    if (err != nullptr) { *err = p + "attn: no q / k norms"; }
    return false;
  }
  return true;
}

bool
MetalQwenImage21Transformer::tp_buffer_(SharedBuffer& b, std::size_t bytes,
                                        bool band)
{
  if (b.byte_size() >= bytes) { return true; }
  // Grown, to the floor where one is set (set_tp_exchange_floor); a
  // banded lane's to its band's.
  bytes = std::max(bytes, band ? _tp_band_floor_bytes : _tp_floor_bytes);
  if (!b.empty() && _tp_pipe != nullptr) { _tp_pipe->forget(b); }
  b = SharedBuffer{};
  b = _mc->make_shared_buffer(bytes);
  return !b.empty();
}

bool
MetalQwenImage21Transformer::begin_tp_generation(
    std::shared_ptr<TpChannel> ch, std::string* err, std::uint64_t first_seq)
{
  auto fail = [&](const std::string& why) {
    if (err != nullptr) { *err = "tensor parallel: " + why; }
    return false;
  };
  end_tp_generation();
  if (!_cfg.tp.active()) { return fail("this model is not a rank"); }
  if (!ch) { return fail("no channel to the other ranks"); }
  // Five lanes: a block's bands alternate between two for the attention's
  // partials and two for the feed-forward's (forward()'s rank tail); the
  // fifth a training step's (the trainer's _tp_send).
  auto pipe = std::make_unique<TpOverlap>(_mc, ch, 5, TpDType::kBF16);
  if (!pipe->valid()) {
    return fail("no events or thread for the exchanges");
  }
  _tp_ch = std::move(ch);
  _tp_pipe = std::move(pipe);
  _tp_seq = first_seq;
  // The stop the stage set before the picture, which the channel polls
  // while it waits on the others.
  try {
    _tp_ch->set_stop(_stream_stop);
  } catch (...) {
  }
  return true;
}

void
MetalQwenImage21Transformer::end_tp_generation()
{
  if (_tp_pipe == nullptr && !_tp_ch) { return; }
  // An exchange still waiting on a peer would hold the worker the reset
  // below joins: the channel told to stop waiting first.
  if (_tp_pipe != nullptr && _tp_ch &&
      (_tp_pipe->pending() || _tp_pipe->failed())) {
    try {
      _tp_ch->set_stop([]() { return true; });
    } catch (...) {
    }
  }
  _tp_pipe.reset();
  // Every buffer the channel was handed forgotten before it goes (a
  // transport may keep a device's registration of each).
  if (_tp_ch) {
    if (_tp_bulk != nullptr) { _tp_bulk->forget(*_tp_ch); }
    for (const SharedBuffer* b :
         {&_tp_send, &_tp_others, &_tp_part[0], &_tp_part[1], &_tp_part[2],
          &_tp_part[3], &_tp_recv[0], &_tp_recv[1], &_tp_recv[2],
          &_tp_recv[3]}) {
      if (b->empty()) { continue; }
      try {
        _tp_ch->forget(b->contents(), b->byte_size());
      } catch (...) {
      }
    }
    try {
      _tp_ch->set_stop({});
    } catch (...) {
    }
  }
  _tp_ch.reset();
  _tp_seq = 0;
  _tp_meet = false;
  // THE BUFFERS GO WITH THE PICTURE. The plan books them with the
  // forward's activations alone (forward_scratch_bytes), and the
  // transport's registration of them went with the forget above; kept,
  // they sat unbooked beside the decode and in a DiT kept warm.
  for (SharedBuffer& b : _tp_part) { b = SharedBuffer{}; }
  for (SharedBuffer& b : _tp_recv) { b = SharedBuffer{}; }
  _tp_send = SharedBuffer{};
  _tp_others = SharedBuffer{};
}

bool
MetalQwenImage21Transformer::tp_bulk(const void* mine, void* others,
                                     std::size_t bytes, TpDType dtype,
                                     std::string* err)
{
  if (_tp_pipe == nullptr) {
    if (err != nullptr) { *err = "tensor parallel: no generation is open"; }
    return false;
  }
  if (_tp_bulk == nullptr) { _tp_bulk = std::make_unique<TpBulk>(_mc); }
  std::string e;
  if (!_tp_bulk->exchange(*_tp_pipe, mine, others, bytes, dtype, &_tp_seq,
                          &e)) {
    if (err != nullptr) { *err = "tensor parallel: " + e; }
    return false;
  }
  return true;
}

bool
MetalQwenImage21Transformer::load_fixed_(WeightSet& ws)
{
  const Retain r = Retain::Cached;
  _img_in = load_qw_(ws, "img_in", r);
  _txt_in_a = load_qw_(ws, "txt_in.in_layer", r);
  _txt_in_b = load_qw_(ws, "txt_in.out_layer", r);
  // THE +1. See to_bf16_plus1_.
  _txt_norm = ws.derived(std::string(kKey) + "plus1|txt_in.text_norm.weight",
                         [&]() {
                           return to_bf16_plus1_(ws.src(), _mc,
                                                 "txt_in.text_norm.weight");
                         });
  _time_1 = load_qw_(ws, "time_text_embed.timestep_embedder.linear_1", r);
  _time_2 = load_qw_(ws, "time_text_embed.timestep_embedder.linear_2", r);
  // modulation is nn.Sequential(SiLU, Linear), so the Linear is ".1".
  _mod = load_qw_(ws, "modulation.1", r);
  _norm_out = load_qw_(ws, "norm_out.linear", r);
  _proj_out = load_qw_(ws, "proj_out", r);
  return !_img_in.empty() && !_txt_in_a.empty() && !_txt_in_b.empty() &&
         !_txt_norm.empty() && !_time_1.empty() && !_time_2.empty() &&
         !_mod.empty() && !_norm_out.empty() && !_proj_out.empty();
}

std::size_t
MetalQwenImage21Transformer::qw_bytes_(const QWeight& w)
{
  if (w.quantized) {
    return w.codes.byte_size() + w.scales.byte_size() + w.qbias.byte_size() +
           w.cscales.byte_size() + (w.ds ? w.w.byte_size() : 0);
  }
  if (w.is_fp8()) {
    return w.codes.byte_size() + w.f8_scale.byte_size() +
           w.f8_srel.byte_size() + w.f8_pq.byte_size();
  }
  return w.w.byte_size();
}

std::size_t
MetalQwenImage21Transformer::block_bytes_(const Block& b)
{
  return qw_bytes_(b.qw) + qw_bytes_(b.kw) + qw_bytes_(b.vw) +
         qw_bytes_(b.ow) + b.nq.byte_size() + b.nk.byte_size() +
         qw_bytes_(b.gate_w) + qw_bytes_(b.proj_w) + qw_bytes_(b.out_w);
}

void
MetalQwenImage21Transformer::each_block_tensor_(
    int L, Block& b, const BlockSlots<Block>::TensorFn& fn) const
{
  const std::string p = block_pre_(L);
  auto qw = [&](QWeight& w, const char* nm) {
    if (w.ds) {
      // The dense source only: the layout is its product (post_refill).
      fn(p + nm + ".weight", w.w, Placement::kBf16);
    } else if (w.i8x) {
      // Draw Things' codes as stored, and the f32 row scales rebuilt
      // per refill (small; a slot that kept them would keep the FIRST
      // block's).
      fn(p + nm + ".i8x", w.codes, Placement::kRaw);
      fn(p + nm + ".i8x_scales", w.cscales, Placement::kDerived);
    } else if (w.quantized) {
      // Codes are the checkpoint's own u32 words; scales and biases are
      // f16 in the pack and bf16 here, which kBf16 converts in place.
      fn(p + nm + ".weight", w.codes, Placement::kRaw);
      fn(p + nm + ".scales", w.scales, Placement::kBf16);
      fn(p + nm + ".biases", w.qbias, Placement::kBf16);
    } else if (w.is_fp8()) {
      // FP8 codes, placed as the file holds them; the scale is rebuilt
      // per refill (it is converted to f32, and it is small).
      fn(p + nm + ".weight", w.codes, Placement::kRaw);
      if (const fp8::Weight* fw = _f8.find(p + nm + ".weight");
          fw != nullptr && !fw->scale.empty()) {
        fn(fw->scale, w.f8_scale, Placement::kDerived);
        // NVFP4: its block scales raw, its AWQ scale rebuilt (the
        // layer's: a slot keeping it would keep the FIRST block's).
        if (fw->format == fp8::Format::kNVFP4) {
          fn(fw->s_rel, w.f8_srel, Placement::kRaw);
          if (!fw->pre_quant.empty()) {
            fn(fw->pre_quant, w.f8_pq, Placement::kDerived);
          }
        }
      }
    } else {
      fn(p + nm + ".weight", w.w, Placement::kBf16);
    }
  };
  qw(b.qw, "attn.to_q");
  qw(b.kw, "attn.to_k");
  qw(b.vw, "attn.to_v");
  qw(b.ow, "attn.to_out.0");
  fn(p + "attn.norm_q.weight", b.nq, Placement::kBf16);
  fn(p + "attn.norm_k.weight", b.nk, Placement::kBf16);
  qw(b.gate_w, "img_mlp.gate_layer");
  qw(b.proj_w, "img_mlp.proj");
  qw(b.out_w, "img_mlp.out");
}

namespace {

// An FP8 weight as the ANE tier stages it: the codes, one per element,
// and the f32 scale in `scales` (shared/ane-ffn.h).
template <class QW>
void
fp8_source_(const QW& q, AneFfnSource& s)
{
  if (!q.is_fp8()) { return; }
  s.w         = &q.codes;
  s.quantized = false;
  s.bits      = q.f8 == fp8::Format::kE5M2 ? AneFfnSource::kFp8E5M2
                                           : AneFfnSource::kFp8E4M3;
  s.scales    = q.f8_scale.empty() ? nullptr : &q.f8_scale;
}

// A projection's adapters as the ANE tier merges them into its staged
// rows (shared/ane-ffn.h), each at its live strength.
void
lora_deltas_(const lora::Stack& st, AneFfnSource& s)
{
  for (int i = 0; i < st.n && s.deltas < AneFfnSource::kMaxDeltas; ++i) {
    AneFfnSource::Delta& d = s.delta[s.deltas++];
    d.a     = &st.s[i].f->a;
    d.b     = &st.s[i].f->b;
    d.rank  = st.s[i].f->b_rank();
    d.group = st.s[i].f->group;
    d.parts = st.s[i].f->parts;
    d.scale = st.s[i].scale;
  }
}

bool
clone_buf_(MetalCompute* mc, const SharedBuffer& s, SharedBuffer& d, bool copy)
{
  if (s.empty()) { d = {}; return true; }
  d = mc->make_shared_buffer(s.byte_size());
  if (d.empty()) { return false; }
  if (copy) { std::memcpy(d.contents(), s.contents(), s.byte_size()); }
  return true;
}

}  // namespace

bool
MetalQwenImage21Transformer::clone_block_(const Block& src, Block& dst,
                                          bool copy) const
{
  // Its blocks, kept or streamed (common/memory-owner.h).
  MemoryUseScope blocks_use(MemoryUse::kBlocks);
  bool ok = true;
  // A PROMOTION keeps what a preloaded block keeps (see
  // kept_block_bytes_): a w4 pack whose layout is held (Config::
  // i8_hold_w4) is converted into it here, all of a block's in one
  // command buffer.
  CommandStream cs;
  ComputeEncoder ce;
  auto cq = [&](const QWeight& s, QWeight& d) {
    const bool hold = copy && s.pc && _cfg.i8_hold_w4 && _i8 != nullptr;
    d.quantized  = s.quantized;
    d.bits       = s.bits;
    d.f8         = s.f8;
    d.f8_per_row = s.f8_per_row;
    d.f8_nhi     = s.f8_nhi;
    d.f8_swz     = s.f8_swz;
    d.sgn        = s.sgn;
    d.gc         = s.gc;
    d.pc         = s.pc && !hold;
    d.n          = s.n;
    d.k          = s.k;
    d.i8x        = s.i8x;
    // A dense source is the slot's refill target, and only a second
    // slot (copy false) keeps one.
    d.ds         = s.ds && !copy;
    static const SharedBuffer kNone;
    if (hold) {
      d.codes = _mc->make_shared_buffer((std::size_t)s.n * s.k);
      d.cscales = _mc->make_shared_buffer(
          I8GemmContext::fast_scale_bytes(s.n, s.k, s.gc));
      if (!cs.valid()) {
        cs = _mc->make_command_stream();
        ce = cs.begin_compute();
      }
      ok = !d.codes.empty() && !d.cscales.empty() && ce.valid() &&
           _i8->encode_to_fast(ce, s.codes, s.scales, s.qbias, d.codes,
                               d.cscales, s.gc, s.n, s.k, s.bits) &&
           ok;
      return;
    }
    ok = clone_buf_(_mc, s.cscales, d.cscales, copy) && ok;
    ok = clone_buf_(_mc, s.f8_scale, d.f8_scale, copy) && ok;
    ok = clone_buf_(_mc, s.f8_srel, d.f8_srel, copy) && ok;
    ok = clone_buf_(_mc, s.f8_pq, d.f8_pq, copy) && ok;
    ok = clone_buf_(_mc, s.ds && copy ? kNone : s.w, d.w, copy) && ok;
    ok = clone_buf_(_mc, s.codes, d.codes, copy) && ok;
    // A weight already in its int8 layout (gc > 0, not converted per
    // call) never reads the pack's scales and biases again, so a
    // PROMOTED copy leaves them behind -- ~6% of a w8 block, wired. A
    // second slot (copy false) keeps them: its next refill converts.
    const bool dead = copy && s.gc > 0 && !s.pc;
    ok = clone_buf_(_mc, dead ? kNone : s.scales, d.scales, copy) && ok;
    ok = clone_buf_(_mc, dead ? kNone : s.qbias, d.qbias, copy) && ok;
  };
  cq(src.qw, dst.qw); cq(src.kw, dst.kw); cq(src.vw, dst.vw);
  cq(src.ow, dst.ow);
  ok = clone_buf_(_mc, src.nq, dst.nq, copy) && ok;
  ok = clone_buf_(_mc, src.nk, dst.nk, copy) && ok;
  cq(src.gate_w, dst.gate_w); cq(src.proj_w, dst.proj_w);
  cq(src.out_w, dst.out_w);
  if (cs.valid()) {
    ce.end();
    ok = cs.commit().wait_ok(nullptr) && ok;
  }
  return ok;
}

bool
MetalQwenImage21Transformer::keep_block_(Block& b) const
{
  // Its blocks, kept or streamed (common/memory-owner.h).
  MemoryUseScope blocks_use(MemoryUse::kBlocks);
  // Conversions land in fresh buffers and are swapped in after the wait:
  // the encoder reads the pack's codes until then.
  struct Swap {
    QWeight* w;
    SharedBuffer codes, cscales;
  };
  std::vector<Swap> swaps;
  CommandStream cs;
  ComputeEncoder ce;
  bool ok = true;
  auto kq = [&](QWeight& w) {
    if (w.ds) {
      w.w = SharedBuffer{};
      w.ds = false;
    }
    if (w.pc && _cfg.i8_hold_w4 && _i8 != nullptr) {
      Swap sw{&w, _mc->make_shared_buffer((std::size_t)w.n * w.k),
              _mc->make_shared_buffer(
                  I8GemmContext::fast_scale_bytes(w.n, w.k, w.gc))};
      if (!cs.valid()) {
        cs = _mc->make_command_stream();
        ce = cs.begin_compute();
      }
      if (!sw.codes.empty() && !sw.cscales.empty() && ce.valid() &&
          _i8->encode_to_fast(ce, w.codes, w.scales, w.qbias, sw.codes,
                              sw.cscales, w.gc, w.n, w.k, w.bits)) {
        swaps.push_back(std::move(sw));
      } else {
        ok = false;
      }
      return;
    }
    if (w.quantized && w.gc > 0 && !w.pc) {
      w.scales = SharedBuffer{};
      w.qbias = SharedBuffer{};
    }
  };
  for (QWeight* w : {&b.qw, &b.kw, &b.vw, &b.ow, &b.gate_w, &b.proj_w,
                     &b.out_w}) {
    kq(*w);
  }
  if (cs.valid()) {
    ce.end();
    ok = cs.commit().wait_ok(nullptr) && ok;
    for (Swap& sw : swaps) {
      if (!ok) { break; }
      sw.w->codes = std::move(sw.codes);
      sw.w->cscales = std::move(sw.cscales);
      sw.w->pc = false;
      sw.w->scales = SharedBuffer{};
      sw.w->qbias = SharedBuffer{};
    }
  }
  return ok;
}

std::size_t
MetalQwenImage21Transformer::kept_block_bytes_(const Block& b) const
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
         b.nk.byte_size() + kq(b.gate_w) + kq(b.proj_w) + kq(b.out_w);
}

SharedBuffer
MetalQwenImage21Transformer::rebuild_one_(const std::string& nm, Placement how)
{
  // Its blocks, kept or streamed (common/memory-owner.h).
  MemoryUseScope blocks_use(MemoryUse::kBlocks);
  if (_ws == nullptr) { return {}; }
  // A Draw Things i8x weight's row scales, widened to f32.
  {
    static const std::string kSuf = ".i8x_scales";
    if (nm.size() > kSuf.size() &&
        nm.compare(nm.size() - kSuf.size(), kSuf.size(), kSuf) == 0) {
      return _ws->stream_derived(
          [&]() { return i8x_scales_f32_(_ws->src(), _mc, nm); });
    }
  }
  // A raw placement first: NVFP4's block scales are bookkeeping by name
  // but placed as stored.
  if (how == Placement::kRaw) {
    return _ws->stream_tensor(nm, _mc, WeightSet::Residency::Copied);
  }
  // NVFP4's AWQ scale, f32 a column.
  static constexpr std::string_view kPq = ".pre_quant_scale";
  if (nm.size() > kPq.size() &&
      nm.compare(nm.size() - kPq.size(), kPq.size(), kPq) == 0) {
    const fp8::Weight* fw =
        _f8.find(nm.substr(0, nm.size() - kPq.size()) + ".weight");
    bool ok = false;
    SharedBuffer b = fw != nullptr
                         ? fp8::pre_quant_buffer(_ws->src(), *fw, _mc, &ok)
                         : SharedBuffer{};
    if (!ok) { return SharedBuffer{}; }
    return b;
  }
  // An FP8 SCALE: the f32 multiplier of the weight it sits beside --
  // NVFP4's tensor scale too.
  if (fp8::is_aux_name(nm)) {
    for (const char* suf : {".weight_scale_2", ".weight_scale",
                            ".scale_weight"}) {
      const std::size_t k = std::char_traits<char>::length(suf);
      if (nm.size() > k && nm.compare(nm.size() - k, k, suf) == 0) {
        return fp8_scale_buf_(nm.substr(0, nm.size() - k) + ".weight");
      }
    }
    return {};
  }
  if (how == Placement::kRaw) {
    return _ws->stream_tensor(nm, _mc, WeightSet::Residency::Copied);
  }
  return _ws->stream_derived([&]() { return to_bf16_(_ws->src(), _mc, nm); });
}

bool
MetalQwenImage21Transformer::sign_(QWeight& w) const
{
  // A weight this model keeps unsigned (dense, FP8, the layout off) has
  // nothing to do. A signed one in a slot was just REFILLED raw, whatever
  // its flag says from the build, so it converts unconditionally.
  if (!w.quantized || w.gc > 0 || !_sgn || !_i8 ||
      !_i8->signed_available(w.bits)) {
    return true;
  }
  if (!genai::to_signed_affine(w.codes, w.scales, w.qbias, w.bits,
                               /*bf16=*/true)) {
    return false;
  }
  w.sgn = true;
  return true;
}

bool
MetalQwenImage21Transformer::encode_fast_(ComputeEncoder& e,
                                          QWeight& w) const
{
  // A w4 pack kept as stored converts per GEMM (fast_operand_), not here.
  if (w.gc <= 0 || w.i8x || w.pc) { return true; }
  if (!_i8 || w.codes.empty() || w.cscales.empty()) { return false; }
  // A dense source: quantized out of the bf16 the refill landed.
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
MetalQwenImage21Transformer::fast_(QWeight& w) const
{
  if (w.gc <= 0 || w.i8x || w.pc) { return true; }
  CommandStream st = _mc->make_command_stream();
  bool ok = false;
  {
    ComputeEncoder e = st.begin_compute();
    ok = encode_fast_(e, w);
  }
  return ok && st.commit().wait_ok(nullptr);
}

bool
MetalQwenImage21Transformer::fast_operand_(ComputeEncoder& enc,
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
MetalQwenImage21Transformer::fast_dense_(ComputeEncoder& enc, const QWeight& w,
                                         const SharedBuffer& out, int N,
                                         int K) const
{
  const SharedBuffer* c = nullptr;
  const SharedBuffer* cs = nullptr;
  return fast_operand_(enc, w, &c, &cs) &&
         _i8->encode_dequant_fast(enc, *c, *cs, w.gc, out, N, K);
}

const MetalQwenImage21Transformer::QWeight*
MetalQwenImage21Transformer::signed_dense_(ComputeEncoder& enc,
                                           const QWeight& w, QWeight& view,
                                           int N, int K) const
{
  if (!w.quantized || (!w.sgn && w.gc <= 0)) { return &w; }
  const std::size_t need = (std::size_t)N * (std::size_t)K * 2;
  if (_w_deq.empty() || _w_deq.byte_size() < need) {
    _w_deq = _mc->make_shared_buffer(need);
    if (_w_deq.empty()) { return nullptr; }
  }
  const bool ok =
      _i8 != nullptr &&
      (w.gc > 0 ? fast_dense_(enc, w, _w_deq, N, K)
                : _i8->encode_dequant_signed(enc, w.codes, w.scales,
                                             w.qbias, w.bits, _w_deq, N, K));
  if (!ok) { return nullptr; }
  view = QWeight{};
  view.w = _w_deq.subview(0, need);
  if (view.w.empty()) { return nullptr; }
  return &view;
}

void
MetalQwenImage21Transformer::configure_slots_()
{
  BlockSlots<Block>::Ops ops;
  ops.each = [this](int L, Block& b, const BlockSlots<Block>::TensorFn& fn) {
    each_block_tensor_(L, b, fn);
  };
  ops.rebuild_one = [this](const std::string& nm, Placement how) {
    return rebuild_one_(nm, how);
  };
  ops.build = [this](int L, Block& b) {
    if (_ws == nullptr) { return false; }
    if (!_cfg.tp.active()) {
      return load_block_(*_ws, L, b, Retain::Streamed);
    }
    // A RANK's block is its share, cut at every read (load() turns the
    // slots off for it).
    std::string terr;
    if (load_tp_block_(*_ws, L, b, &terr)) { return true; }
    if (_mc->session() != nullptr) {
      _mc->session()->warn(fmt("MetalQwenImage21Transformer: "
                               "tensor_parallel: block {}: {}", L, terr));
    }
    return false;
  };
  ops.clone = [this](const Block& s, Block& d, bool copy) {
    return clone_block_(s, d, copy);
  };
  ops.bytes = [](const Block& b) { return block_bytes_(b); };
  ops.empty = [](const Block& b) { return b.qw.empty(); };
  // Every quantized projection just landed RAW, and converts to the
  // signed layout here, on the reader thread, under the GPU's work. A
  // block laid out otherwise than its slot -- a mixed pack's other
  // width, an FP8 file with a dense block -- never gets here: same_layout
  // has it BUILT instead. The kind check stays as the backstop.
  ops.post_refill = [this](int L, Block& b) {
    QWeight* all[] = {&b.qw, &b.kw, &b.vw, &b.ow, &b.gate_w, &b.proj_w,
                      &b.out_w};
    // The fast layouts in ONE command buffer for the block, on the
    // reader's own stream; the signed layout is the CPU's.
    bool any = false;
    for (QWeight* w : all) {
      if (w->gc > 0 && !w->i8x && !w->pc) { any = true; }
    }
    if (any) {
      if (!_cvt_stream.valid()) { _cvt_stream = _mc->make_command_stream(); }
      bool ok = true;
      {
        ComputeEncoder e = _cvt_stream.begin_compute();
        for (QWeight* w : all) { ok = encode_fast_(e, *w) && ok; }
      }
      if (!_cvt_stream.commit().wait_ok(nullptr) || !ok) { return false; }
    }
    for (QWeight* w : all) {
      if (!sign_(*w)) { return false; }
    }
    return fp8_kinds_match_(L, b);
  };
  ops.same_layout = [this](int L, const Block& b) {
    return same_layout_(L, b);
  };
  _slots.set_weight_set(_ws.get());
  _slots.configure(_mc, std::move(ops), "MetalQwenImage21Transformer",
                   "VPIPE_QWEN_IMAGE21_NO_SLOTS");
}

// ---- load -----------------------------------------------------------

std::unique_ptr<MetalQwenImage21Transformer>
MetalQwenImage21Transformer::load(const std::string& model_dir,
                                  MetalCompute* mc, const Config& cfg,
                                  bool stream_blocks,
                                  const std::vector<LoraSpec>& loras)
{
  return load(WeightSet::open(model_dir, nullptr), mc, cfg, stream_blocks,
              loras);
}

std::unique_ptr<MetalQwenImage21Transformer>
MetalQwenImage21Transformer::load(std::shared_ptr<WeightSet> ws,
                                  MetalCompute* mc, const Config& cfg,
                                  bool stream_blocks,
                                  const std::vector<LoraSpec>& loras)
{
  if (ws == nullptr || mc == nullptr) { return nullptr; }
  std::unique_ptr<MetalQwenImage21Transformer> m(
      new MetalQwenImage21Transformer());
  m->_mc = mc;
  m->_cfg = cfg;
  m->_ws = std::move(ws);
  m->_stream_blocks = stream_blocks;

  // Quantization is read off the checkpoint, not configured: a pack
  // carries `.scales` beside its codes and a dense one does not.
  {
    const MetalLlamaWeights& w = m->_ws->src();
    const auto* si = w.info(block_pre_(0) + "attn.to_q.scales");
    const auto* ci = w.info(block_pre_(0) + "attn.to_q.weight");
    if (si != nullptr && ci != nullptr && si->shape.size() == 2 &&
        ci->shape.size() == 2 && si->shape[1] > 0) {
      m->_quant_group = (int)(ci->shape[1] * 32 / si->shape[1]) > 0
                            ? (int)(m->_cfg.hidden / si->shape[1])
                            : 64;
      if (m->_quant_group <= 0) { m->_quant_group = 64; }
      const long K = si->shape[1] * (long)m->_quant_group;
      m->_quant_bits = K > 0 ? (int)(ci->shape[1] * 32 / K) : 0;
      if (m->_quant_bits != 4 && m->_quant_bits != 8) { m->_quant_bits = 0; }
    }
  }
  // FP8 weights (shared/fp8-layout.h), plain or scaled: surveyed before
  // anything loads, since load_qw_ asks the survey what it is reading.
  // An encoding this build cannot decode is refused here, by name,
  // rather than as a missing tensor later.
  {
    const SessionContextIntf* sess = mc->session();
    const MetalLlamaWeights& src = m->_ws->src();
    std::string ferr;
    if (!fp8::scan(src, &m->_f8, &ferr, /*int8=*/false, /*nvfp4=*/true)) {
      if (sess != nullptr) {
        sess->warn(fmt("qwen-image-2.1: '{}': {}", m->_ws->dir(), ferr));
      }
      return nullptr;
    }
    if (m->_f8.any()) {
      if (!m->_fp8x.load(mc)) {
        if (sess != nullptr) {
          sess->warn(fmt("qwen-image-2.1: '{}' stores FP8 weights and the "
                         "FP8 expansion kernels did not load",
                         m->_ws->dir()));
        }
        return nullptr;
      }
      std::size_t fp8_bytes = 0, n_scaled = 0, n_nv = 0;
      for (const auto& [n, fw] : m->_f8.weights) {
        if (const auto* ti = src.info(n); ti != nullptr) {
          fp8_bytes += (std::size_t)ti->nbytes;
        }
        if (!fw.scale.empty()) { ++n_scaled; }
        if (fw.format == fp8::Format::kNVFP4) {
          ++n_nv;
          if (const auto* ai = src.info(fw.s_rel); ai != nullptr) {
            fp8_bytes += (std::size_t)ai->nbytes;
          }
        }
      }
      if (n_nv > 0 && !m->_fp8x.nvfp4_valid()) {
        if (sess != nullptr) {
          sess->warn(fmt("qwen-image-2.1: '{}' stores NVFP4 weights and "
                         "this host has no NVFP4 widening kernel",
                         m->_ws->dir()));
        }
        return nullptr;
      }
      if (sess != nullptr) {
        sess->info(fmt(
            "qwen-image-2.1: {} checkpoint -- {} tensors ({} MB){} kept as "
            "their codes and widened per GEMM",
            n_nv == m->_f8.weights.size() ? "NVFP4"
            : n_nv > 0                    ? "FP8 / NVFP4"
                                          : "FP8",
            m->_f8.weights.size(), fp8_bytes >> 20,
            n_scaled > 0 ? fmt(", {} of them scaled", n_scaled)()
                         : std::string()));
      }
    }
  }

  m->_lib_gemm = mc->load_library("dense_gemm_bf16");
  m->_lib_elt = mc->load_library("llm_elementwise_bf16");
  m->_lib_rms = mc->load_library("rms_norm_bf16");
  m->_lib_rope = mc->load_library("rope_bf16");
  m->_lib_attn = mc->load_library("attn_steel");
  m->_lib_mma = mc->load_library("dense_gemm_mma_bf16");
  m->_lib_dequant = mc->load_library("affine_dequant_bf16");
  m->_lib_qmm = mc->load_library("affine_qmm_steel_bf16");
  if (mc->supports_matrix_cores()) {
    m->_lib_attn_nax = mc->load_library("attn_steel_nax");
  }

  m->_fn_gemm_t = m->_lib_gemm.function("dense_gemm_t_f16");
  // THE WIDER TILES, which are what a box WITHOUT matrix cores runs for
  // every GEMM in the model. Same arithmetic; a bigger BM computes more
  // output rows per threadgroup from the same 128 threads, so each
  // [BN,BK] weight tile is re-read M/BM times instead of M/32 --
  // and these GEMMs are weight-bandwidth-bound, which is why the wider
  // tile is not worse at small M either. Both siblings on this shape
  // (Qwen-Image-Edit, Krea-2) prefer it; this model did not load it.
  m->_fn_gemm_bm64 = m->_lib_gemm.function("dense_gemm_t_bm64_f16");
  m->_fn_gemm_bm64bn64 =
      m->_lib_gemm.function("dense_gemm_t_bm64bn64_f16");
  m->_fn_ln_mod = m->_lib_elt.function("layernorm_modulate_f16");
  m->_fn_ln_plain = m->_lib_elt.function("layer_norm_plain_f16");
  m->_fn_gated_tanh = m->_lib_elt.function("gated_residual_tanh_f16");
  // The four-wide twins. Both are the SAME arithmetic over a quarter
  // of the threads; the scalar forms stay as the fallback for a
  // width that is not a multiple of 4 (nothing in this model), and
  // because an older metallib may not carry them.
  m->_fn_gated_tanh4 = m->_lib_elt.function("gated_residual_tanh_v4_f16");
  m->_fn_swiglu4 = m->_lib_elt.function("swiglu_v4_f16");
  m->_fn_swiglu = m->_lib_elt.function("swiglu_f16");
  m->_fn_gelu_tanh = m->_lib_elt.function("gelu_tanh_ff_f16");
  m->_fn_residual = m->_lib_elt.function("residual_add_f16");
  m->_fn_copy_rows = m->_lib_elt.function("copy_rect_f16");
  m->_fn_scale_rows = m->_lib_elt.function("adaln_modulate_f16");
  m->_fn_rms = m->_lib_rms.function("rms_norm_fast_f16");
  m->_fn_silu = m->_lib_elt.function("mul_sigmoid_f16");
  m->_fn_transpose = m->_lib_elt.function("transpose_abd_f16");
  m->_fn_tr_rope = m->_lib_rope.function("transpose_rope_pair_ftab_f16");
  m->_fn_rms_rope_tm = m->_lib_rope.function("rms_rope_pair_ftab_tm_f16");
  // NOT fetched by name here. The steel entries are declared with
  // function constants, so an unspecialized handle cannot build a
  // pipeline state at all -- it fails inside Metal's validator rather
  // than coming back invalid. They are built per forward, with the
  // alignment constants the geometry decides.

  // THE QUANTIZED ENTRY POINTS ARE NAMED BY THEIR GROUP, and the group
  // is read off the checkpoint above -- `affine_qmm_steel_w4g64`, not a
  // `_f16` suffix (that suffix belongs to the kernels whose MSL name
  // carries it, e.g. dense_gemm_t_f16; these do not). Both bit widths,
  // because a mixed pack holds both. Only loaded for a quantized
  // checkpoint, so a dense one cannot be refused for their absence.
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

  // VALIDATE. An unvalidated ComputeFunction encodes NOTHING and poisons
  // its dispatch, which in a 32-block stack is a picture, not a failure --
  // and before ComputeEncoder was taught to refuse it, it was worse than
  // that: the previous op's kernel ran again in its place.
  if (!m->_fn_gemm_t.valid() || !m->_fn_ln_mod.valid() ||
      !m->_fn_gated_tanh.valid() || !m->_fn_swiglu.valid() ||
      !m->_fn_rms.valid() || !m->_fn_tr_rope.valid() ||
      !m->_fn_residual.valid() || !m->_fn_silu.valid() ||
      !m->_fn_transpose.valid() || !m->_fn_gelu_tanh.valid() ||
      !m->_fn_copy_rows.valid()) {
    if (mc->session() != nullptr) {
      mc->session()->error(fmt("MetalQwenImage21Transformer: a required "
                               "kernel did not build"));
    }
    return nullptr;
  }
  // A QUANTIZED CHECKPOINT WHOSE GEMM DID NOT LOAD IS A REFUSAL, not a
  // degraded run. `set_function` on an invalid handle leaves the
  // PREVIOUS kernel bound and the dispatch that follows runs THAT one
  // over 4-bit codes, so a mis-spelt entry point does not read as a
  // missing kernel at all -- on this family it read as a picture with
  // no alpha, three times faster than bf16.
  if (m->_quant_bits > 0 &&
      (!m->_fn_qmm4.valid() || !m->_fn_qmm8.valid())) {
    if (mc->session() != nullptr) {
      mc->session()->error(fmt(
          "MetalQwenImage21Transformer: no quantized GEMM for group {} -- "
          "this checkpoint cannot be run (re-quantize at group 64)",
          m->_quant_group));
    }
    return nullptr;
  }
  m->_attn_params = mc->make_shared_buffer(sizeof(SteelAttnParams));
  m->_steel_attn_ok = m->_lib_attn.valid() && !m->_attn_params.empty();
  m->_use_attn_nax = m->_steel_attn_ok && m->_lib_attn_nax.valid() &&
                     mc->supports_matrix_cores() &&
                     std::getenv("VPIPE_QWEN_IMAGE21_NO_NAX_ATTN") == nullptr;
  m->_use_mma2 = mc->supports_matrix_cores() && m->_fn_gemm_mma.valid() &&
                 std::getenv("VPIPE_QWEN_IMAGE21_NO_MMA2") == nullptr;
  // INT8 ACCELERATED GEMM. Not a weight quantization: the bf16
  // activation is quantized per (row, group of 64) on the fly and the
  // dense weight per (out-channel, group) into a reusable scratch, and
  // the product runs on the matrix units' int8 pipe at roughly 1.5x the
  // matmul2d rate. The checkpoint on disk is untouched, which is what
  // separates this from w4 -- there is no stored precision to lose, only
  // the per-group rounding of one matmul.
  //
  // Kept ONLY if it turned itself on: the context answers `enabled()`
  // false where the kernels or the hardware are not there, and holding
  // a disabled one would report an accelerated run that never happened.
  // A Draw Things i8x checkpoint IS the unrotated token layout: on
  // token_plain its codes are read as stored. On the rotated tier they
  // are quantized again from the dequantized `.weight` -- MEASURED worth
  // it: median picture PSNR against bf16 dense 32.4 dB rotated against
  // 28.3 native (dense from the file 33.4), 8.2 s against 8.0 a 20-step
  // 1024^2 latent on the M5 Ultra.
  const bool dt_i8x =
      m->_ws->src().info("transformer_blocks.0.attn.to_q.i8x") != nullptr;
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
  // SAGE: int8 Q/K for the QK^T half of attention, which is the half
  // that grows with the square of the sequence. Only on the matrix-core
  // flash entry -- the int8 twin is a function constant on that kernel,
  // and building it where there is no driver to fill buffers 15..18 is
  // a dispatch that reads unbound memory.
  // SOL-ATTN: skip the key blocks that contribute almost nothing. The
  // only tier whose value RISES with the picture -- attention is 10.4%
  // of a 1024^2 step here and 36.3% of a 2048^2 one -- and, unlike
  // sage, it does not try to make the same arithmetic cheaper. It does
  // less of it.
  if (const char* e = std::getenv("VPIPE_QWEN_IMAGE21_SOL")) {
    m->_cfg.sol.enabled = std::atoi(e) != 0;
  }
  // The routing threshold, for the speed/accuracy A/B. HIGHER tau keeps
  // FEWER blocks: it is a threshold, not a budget.
  if (const char* e = std::getenv("VPIPE_QWEN_IMAGE21_SOL_TAU")) {
    m->_cfg.sol.tau = (float)std::atof(e);
  }
  // The ANE tier's A/B knob. It is otherwise reachable only through a
  // graph's accel bag, and it has to be switchable from a test.
  if (const char* e = std::getenv("VPIPE_QWEN_IMAGE21_ANE")) {
    m->_cfg.ane_ffn = std::atoi(e) != 0;
  }
  if (const char* e = std::getenv("VPIPE_QWEN_IMAGE21_ANE_ROWS")) {
    m->_cfg.ane_rows = (float)std::atof(e);
  }
  if (const char* e = std::getenv("VPIPE_QWEN_IMAGE21_ANE_QKV")) {
    m->_cfg.ane_qkv = std::atoi(e) != 0;
  }
  if (m->_cfg.sol.enabled) {
    std::string serr;
    m->_sol = MetalSolAttention::load(mc, /*bf16=*/true, &serr);
    if (m->_sol == nullptr && mc->session() != nullptr) {
      mc->session()->log_normal(fmt(
          "MetalQwenImage21Transformer: sol_attn unavailable -- {}",
          serr.empty() ? "kernels did not load" : serr));
    }
  }
  {
    // A/B knob, matching VPIPE_NO_SAGE_ATTN in the other direction: the
    // tier is otherwise only reachable through a graph's accel bag, and
    // a per-block trace of it needs to be switchable from a test.
    if (const char* e = std::getenv("VPIPE_QWEN_IMAGE21_SAGE")) {
      m->_cfg.sage.enabled = std::atoi(e) != 0;
    }
    bool sage_fatal = false;
    m->_sage = MetalSageAttention::load_for_model(
        mc, /*bf16=*/true, m->_cfg.sage, "MetalQwenImage21Transformer",
        &sage_fatal);
    if (sage_fatal) { return nullptr; }
    if (m->_sage && !m->_use_attn_nax) {
      if (mc->session() != nullptr) {
        mc->session()->log_normal(fmt(
            "MetalQwenImage21Transformer: sage_attn is off -- the "
            "matrix-core flash entry is unavailable here"));
      }
      m->_sage.reset();
    }
  }
  // BM=64 by default wherever it loaded. VPIPE_QWEN_IMAGE21_GEMM_TILE
  // pins it for an A/B; a tile whose kernel is missing falls back to
  // the next one down rather than to an invalid function.
  if (const char* t = std::getenv("VPIPE_QWEN_IMAGE21_GEMM_TILE")) {
    m->_gemm_tile = std::atoi(t);
  }
  if (m->_gemm_tile == 2 && !m->_fn_gemm_bm64bn64.valid()) {
    m->_gemm_tile = 1;
  }
  if (m->_gemm_tile == 1 && !m->_fn_gemm_bm64.valid()) {
    m->_gemm_tile = 0;
  }

  // A RANK (Config::tp): its share, streamed then kept as any QI21's
  // blocks are, nothing that reads the checkpoint's widths -- the ANE's
  // modules, a runtime LoRA -- and weights it can cut: dense or an affine
  // pack.
  const bool rank = m->_cfg.tp.active();
  if (rank) {
    const TpShare& t = m->_cfg.tp;
    std::string why;
    if (t.n_heads != m->_cfg.n_heads ||
        t.n_ffn != m->_cfg.hidden * m->_cfg.mlp_ratio || t.heads() <= 0 ||
        t.ffn() <= 0) {
      why = fmt("a share of {} heads and {} feed-forward rows does not "
                "fit this model's {} and {}", t.n_heads, t.n_ffn,
                m->_cfg.n_heads, m->_cfg.hidden * m->_cfg.mlp_ratio)();
    } else if (!loras.empty()) {
      why = "not with a runtime LoRA yet";
    } else if (m->_cfg.ane_ffn || m->_cfg.ane_qkv) {
      why = "not with the Neural Engine's share";
    } else if (m->_f8.any() ||
               m->_ws->src().info(block_pre_(0) + "attn.to_q.i8x") !=
                   nullptr) {
      why = "a split DiT reads dense or affine weights only";
    }
    if (!why.empty()) {
      if (mc->session() != nullptr) {
        mc->session()->error(fmt("MetalQwenImage21Transformer: "
                                 "tensor_parallel: {}", why));
      }
      return nullptr;
    }
  }
  if (!m->load_fixed_(*m->_ws)) {
    if (mc->session() != nullptr) {
      mc->session()->error(fmt("MetalQwenImage21Transformer: the "
                               "model-level weights are incomplete"));
    }
    return nullptr;
  }

  // THE SIGNED LAYOUT for the block projections (see _sgn): decided
  // before any block loads. Its GEMM runs only on the matrix-core route,
  // and the ANE tiers' stagers read the codes unsigned.
  // A rank's shares convert as their whole weights would (tp_qw_).
  m->_sgn = m->_i8 && m->_use_mma2 && m->_quant_bits > 0 &&
            m->_quant_group == 64 &&
            !m->_cfg.ane_ffn && !m->_cfg.ane_qkv &&
            (m->_i8->signed_available(8) || m->_i8->signed_available(4));
  // THE FAST TIER (see _fast): g64 packs (w8, w4, or both in a mixed
  // one) and dense checkpoints, on the matrix-core route, away from the
  // ANE tiers.
  m->_fast = m->_i8 && m->_use_mma2 &&
             m->_i8->tier() != I8GemmContext::Tier::kAccurate &&
             (m->_quant_bits == 0 || m->_quant_group == 64) &&
             !m->_cfg.ane_ffn && !m->_cfg.ane_qkv &&
             m->_i8->fast_group(m->_cfg.hidden) > 0;
  if (m->_fast && mc->session() != nullptr) {
    const int fg = m->_i8->fast_group(m->_cfg.hidden);
    mc->session()->info(fmt(
        "MetalQwenImage21Transformer: the block projections take the {}{}",
        fg == I8GemmContext::kTokenGroup
            ? std::string(
                  m->_i8->token_rotated() && dt_i8x
                      ? "TOKEN int8 tier (per channel x per token, "
                        "Hadamard-256 rotated: the Draw Things codes "
                        "requantized"
                  : m->_i8->token_rotated()
                      ? "TOKEN int8 tier (per channel x per token, "
                        "Hadamard-256 rotated"
                  : dt_i8x
                      ? "TOKEN int8 tier (per channel x per token: the "
                        "Draw Things checkpoint's own i8x codes"
                      : "TOKEN int8 tier (per channel x per token") +
                  "; " + m->_i8->token_kernel() + " GEMM)"
            : fmt("FAST int8 tier (rotated, group {})", fg)(),
        stream_blocks && m->_quant_bits == 0 && !dt_i8x
            ? "; a streamed bf16 block is quantized after each refill"
            : ""));
  } else if (m->_sgn && mc->session() != nullptr) {
    mc->session()->info(fmt(
        "MetalQwenImage21Transformer: the quantized block projections take "
        "the signed int8 layout"));
  }
  m->_wire.open(mc);
  if (rank && mc->session() != nullptr) {
    const TpShare& t = m->_cfg.tp;
    mc->session()->info(fmt(
        "MetalQwenImage21Transformer: rank {} of {}: heads [{}, {}) of "
        "{}, feed-forward rows [{}, {}) of {}{}", t.rank, t.ranks, t.head0,
        t.head1, t.n_heads, t.ffn0, t.ffn1, t.n_ffn,
        stream_blocks ? ", streamed then kept" : ""));
  }
  if (stream_blocks) {
    m->configure_slots_();
    // A RANK STREAMS ON THE PER-BLOCK PATH, never a slot: a slot refills
    // a block by its tensors whole, and a rank's block is its share, cut
    // afresh at each read (load_tp_block_) in the layout its tier holds.
    // Serial reads, then, until residency keeps the stack -- which a box
    // with room does on the first forward.
    if (rank) { m->_slots.disable(); }
    // Sized to n_layers so a PROMOTED block has somewhere to land; an
    // unfilled entry reads as empty, which is how the forward tells a
    // resident block from one that is still streamed.
    m->_blocks.resize((std::size_t)m->_cfg.n_layers);
  } else if (rank) {
    m->_blocks.resize((std::size_t)m->_cfg.n_layers);
    for (int L = 0; L < m->_cfg.n_layers; ++L) {
      std::string terr;
      if (!m->load_tp_block_(*m->_ws, L, m->_blocks[(std::size_t)L],
                             &terr)) {
        if (mc->session() != nullptr) {
          mc->session()->error(fmt("MetalQwenImage21Transformer: "
                                   "tensor_parallel: block {}: {}", L,
                                   terr));
        }
        return nullptr;
      }
    }
  } else {
    m->_blocks.resize((std::size_t)m->_cfg.n_layers);
    for (int L = 0; L < m->_cfg.n_layers; ++L) {
      if (!m->load_block_(*m->_ws, L, m->_blocks[(std::size_t)L],
                          Retain::Cached)) {
        if (mc->session() != nullptr) {
          mc->session()->error(fmt("MetalQwenImage21Transformer: block {} "
                                   "is incomplete", L));
        }
        return nullptr;
      }
    }
  }
  // After the blocks: the factors are keyed by name, so a preloaded and
  // a streamed stack bind the same way.
  if (!m->bind_loras_(loras) && mc->session() != nullptr) {
    mc->session()->warn(fmt(
        "MetalQwenImage21Transformer: the runtime-LoRA kernels did not load; "
        "the adapters are NOT applied"));
  }
  if (mc->session() != nullptr) {
    mc->session()->log_normal(fmt(
        "MetalQwenImage21Transformer: {} blocks, hidden {}, {} heads x {}, "
        "ffn {}, {}{}{}", m->_cfg.n_layers, m->_cfg.hidden, m->_cfg.n_heads,
        m->_cfg.head_dim, m->_cfg.hidden * m->_cfg.mlp_ratio,
        m->_quant_bits > 0
            ? "w" + std::to_string(m->_quant_bits) + " g" +
                  std::to_string(m->_quant_group)
            : std::string("bf16"),
        stream_blocks ? ", streaming" : "",
        // WHETHER THE TIER TOOK, and the asked-for-but-declined case
        // spelled apart from never-asked: i8_gemm is opt-in and gates
        // itself on matrix cores and on its kernels being there, so
        // silence used to mean either, and the only evidence of the
        // difference was a clock that did not move.
        m->_i8            ? ", i8"
        : m->_cfg.i8_gemm ? ", i8 REQUESTED BUT UNAVAILABLE"
                          : ""));
  }
  return m;
}

// The timestep sinusoid, on the host.
//
// diffusers' QwenImage21TemporalTimesteps, and TWO details of it are
// load-bearing. COS occupies the first half and sin the second, which is
// the opposite of the sin-first convention most of this tree's families
// use. And `time_factor` is 1000, so a sigma in [0,1] reaches an angle
// of ~1000 rad, where a small relative error in the frequency is whole
// radians of phase -- which is why the table is built in double and only
// the result is narrowed.
std::vector<float>
MetalQwenImage21Transformer::time_proj_(float sigma) const
{
  const int D = _cfg.time_proj;
  const int half = D / 2;
  std::vector<float> out((std::size_t)D, 0.0f);
  const double t = 1000.0 * (double)sigma;
  for (int i = 0; i < half; ++i) {
    const double f = std::exp(-std::log(10000.0) * (double)i / (double)half);
    const double a = t * f;
    out[(std::size_t)i] = (float)std::cos(a);
    out[(std::size_t)(half + i)] = (float)std::sin(a);
  }
  return out;
}

// cos/sin tables over the joint sequence, f32 [JT, head_dim], in the
// duplicated-pair layout transpose_rope_pair_ftab_f16 reads (each pair's
// value written twice). The positions come from the layout, including
// the NEGATIVE ones a centred image grid produces -- the angle is formed
// from the signed position directly, so no table of negative indices is
// needed.
void
MetalQwenImage21Transformer::build_rope_(const qi21::Layout& lay,
                                         SharedBuffer* cos_out,
                                         SharedBuffer* sin_out) const
{
  const int D = _cfg.head_dim;
  const int P = D / 2;
  const int a0 = _cfg.axes[0], a1 = _cfg.axes[1], a2 = _cfg.axes[2];
  const int p0 = a0 / 2, p1 = a1 / 2;
  const int T = lay.joint_len;
  *cos_out = _mc->make_shared_buffer((std::size_t)T * D * 4);
  *sin_out = _mc->make_shared_buffer((std::size_t)T * D * 4);
  if (cos_out->empty() || sin_out->empty()) { return; }
  auto* cb = static_cast<float*>(cos_out->contents());
  auto* sb = static_cast<float*>(sin_out->contents());
  auto invfreq = [&](int j) -> double {
    int axis_dim, local;
    if (j < p0) { axis_dim = a0; local = j; }
    else if (j < p0 + p1) { axis_dim = a1; local = j - p0; }
    else { axis_dim = a2; local = j - p0 - p1; }
    return std::pow((double)_cfg.rope_theta,
                    -2.0 * (double)local / (double)axis_dim);
  };
  for (int t = 0; t < T; ++t) {
    const double pf = (double)lay.pos_t[(std::size_t)t];
    const double ph = (double)lay.pos_h[(std::size_t)t];
    const double pw = (double)lay.pos_w[(std::size_t)t];
    for (int j = 0; j < P; ++j) {
      const double pos = (j < p0) ? pf : (j < p0 + p1 ? ph : pw);
      const double ang = pos * invfreq(j);
      const float c = (float)std::cos(ang), sn = (float)std::sin(ang);
      const std::size_t o = (std::size_t)t * D + 2 * j;
      cb[o] = c; cb[o + 1] = c; sb[o] = sn; sb[o + 1] = sn;
    }
  }
}

SharedBuffer
MetalQwenImage21Transformer::forward(const Request& req, std::string* err)
{
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = m; }
    return SharedBuffer{};
  };
  if (req.layout == nullptr || req.latents == nullptr || req.txt == nullptr) {
    return fail("qwen-image-2.1 forward: missing input");
  }
  const qi21::Layout& lay = *req.layout;
  // A RANK (Config::tp) runs its share's heads and feed-forward rows:
  // NH and FF are its own, HI its heads' width; H stays the model's.
  const bool rank = _cfg.tp.active();
  const int H = _cfg.hidden, Hd = _cfg.head_dim;
  const int NH = rank ? _cfg.tp.heads() : _cfg.n_heads;
  const int HI = NH * Hd;
  const int FF = rank ? _cfg.tp.ffn() : H * _cfg.mlp_ratio;
  const int JT = lay.joint_len;
  const int IMG = lay.image_len;
  if (rank && _tp_pipe == nullptr) {
    return fail("qwen-image-2.1 forward: a rank with no channel "
                "(begin_tp_generation)");
  }
  // A rank's training forward keeps each block's input and the final
  // layer's, all whole on every rank; its intermediates (TrainKeep) are
  // a whole model's alone -- a rank's backward recomputes each block.
  if (rank && req.train != nullptr && req.train->keep != nullptr) {
    return fail("qwen-image-2.1 forward: a rank keeps no block's "
                "intermediates (its backward recomputes them)");
  }
  std::string tp_err;
  if (JT <= 0 || IMG <= 0 || _cfg.n_heads * Hd != H) {
    return fail("qwen-image-2.1 forward: degenerate geometry");
  }
  const bool kv_fill = req.kv_mode == KvMode::kFill;
  const bool kv_use = req.kv_mode == KvMode::kCached;
  if ((kv_fill || kv_use) && req.kv == nullptr) {
    return fail("qwen-image-2.1 forward: a kv_mode was asked for with no "
                "cache to put it in");
  }
  if ((kv_fill || kv_use) && !_cfg.causal_condition) {
    // The cache is only sound because causal_condition modulates the
    // prefix from t=0, which is what makes its K and V independent of
    // the step. Without it the cached rows would be stale, and stale
    // here means a plausible picture.
    return fail("qwen-image-2.1 forward: the prefix KV cache requires "
                "causal_condition");
  }
  if (kv_use) {
    const KvCache& c = *req.kv;
    if (!c.populated() || (int)c.k.size() != _cfg.n_layers ||
        c.prefix != lay.prefix_len || c.joint != lay.joint_len ||
        c.target != lay.target_len) {
      return fail("qwen-image-2.1 forward: the cache was filled at a "
                  "different geometry -- refill it rather than reusing it");
    }
  }
  const TrainTap* tap = req.train;
  if (tap != nullptr && (kv_fill || kv_use)) {
    return fail("qwen-image-2.1 forward: a training forward runs the "
                "whole sequence; the prefix cache does not apply");
  }
  if (lay.prefix_len <= 0 && (kv_fill || kv_use)) {
    return fail("qwen-image-2.1 forward: nothing to cache (empty prefix)");
  }

  // TOKEN-MAJOR ATTENTION. q/k/v stay [rows, heads, head_dim] as the
  // projections wrote them: RMSNorm + rope run IN PLACE, and the flash
  // kernel reads them -- and writes its output -- through a head stride
  // and a row stride, so no transpose runs before or after it. Sage's
  // quantizer takes the same two strides. Sol reads the head-major
  // layout, and a training forward keeps it, so those take the
  // transposes. VPIPE_QWEN_IMAGE21_NO_TM=1 for the A/B.
  const bool tm = _fn_rms_rope_tm.valid() && tap == nullptr &&
                  !(_sol && _cfg.sol.enabled) &&
                  std::getenv("VPIPE_QWEN_IMAGE21_NO_TM") == nullptr;
  if (kv_use && req.kv->token_major != tm) {
    return fail("qwen-image-2.1 forward: the cache was filled in the other "
                "attention layout -- refill it rather than reusing it");
  }
  // ROWS is what this step actually runs as QUERIES. A cached step runs
  // the target rows only -- the prefix's K and V come from the cache and
  // its outputs are discarded -- so the whole stream below is that
  // slice, exactly as the reference slices hidden_states, rotary_emb and
  // the modulation mask together.
  const int ROWS = kv_use ? lay.target_len : lay.joint_len;
  const int ROW0 = kv_use ? lay.prefix_len : 0;
  // Left padding would have to be excluded as an attention KEY, and the
  // steel path here carries no mask. Batch-1 never pads, which is every
  // caller today; refuse rather than attend to padding.
  for (std::uint8_t v : lay.key_valid) {
    if (v == 0) {
      return fail("qwen-image-2.1 forward: a padded prompt needs a key "
                  "mask this path does not carry");
    }
  }
  if (!_steel_attn_ok) {
    return fail("qwen-image-2.1 forward: the steel attention kernel is "
                "unavailable, and the block-causal decomposition IS the "
                "masking -- there is no scalar fallback that is right");
  }

  // LLM-lane perf event (perf-visualizer): one DiT forward per sampler
  // step, two per step under true-CFG. Value = the joint sequence
  // length, which on this model is what the cost actually scales with.
  // Mirrors the Krea-2 / FLUX.2 / Qwen-Image-Edit DiT events so this
  // family shows on the same lane as the rest.
  //
  // The joint length is read from the LAYOUT rather than the request: a
  // cached step runs only the target rows, and reporting the full joint
  // for it would draw every step the same width when they are not.
  PerfAuxScope _perf(_mc->session(), kPerfLaneLLM, kGvidLlmDit,
                     kPerfLlmDitBegin,
                     (std::uint64_t)(kv_use ? lay.target_len
                                            : lay.joint_len));

  MetalCompute* mc = _mc;
  const float eps = _cfg.norm_eps;
  const int MOD_ROWS = _cfg.causal_condition ? 2 : 1;

  // ---- scratch ------------------------------------------------------
  auto buf = [&](std::size_t elems) {
    return mc->make_shared_buffer(elems * 2);
  };
  // The head planes are a RANK's heads' width (HI; H unsplit).
  SharedBuffer jh = buf((std::size_t)ROWS * H);      // the running stream
  SharedBuffer tmp = buf((std::size_t)ROWS * H);
  SharedBuffer qb = buf((std::size_t)ROWS * HI);
  SharedBuffer kb = buf((std::size_t)ROWS * HI);
  SharedBuffer vb = buf((std::size_t)ROWS * HI);
  SharedBuffer qh = buf((std::size_t)ROWS * HI);
  SharedBuffer kh = buf((std::size_t)ROWS * HI);
  SharedBuffer vh = buf((std::size_t)ROWS * HI);
  SharedBuffer ao = buf((std::size_t)ROWS * HI);
  SharedBuffer af = buf((std::size_t)ROWS * HI);
  SharedBuffer g1 = buf((std::size_t)ROWS * FF);
  SharedBuffer u1 = buf((std::size_t)ROWS * FF);
  SharedBuffer s1 = buf((std::size_t)ROWS * FF);
  // A cached step attends over the WHOLE sequence, so its keys and
  // values are the cache spliced in front of what it just computed.
  SharedBuffer kf, vf;
  if (kv_use) {
    kf = buf((std::size_t)JT * HI);
    vf = buf((std::size_t)JT * HI);
    if (kf.empty() || vf.empty()) {
      return fail("qwen-image-2.1 forward: splice alloc failed");
    }
  }
  // A token-major cached step writes its K and V projections straight
  // into the spliced buffers, behind the prefix rows -- the splice is then
  // the prefix alone. Not under the ANE q/k/v tier, whose output rows are
  // bound to qb / kb / vb.
  const bool kv_direct = tm && kv_use && !_cfg.ane_qkv;
  const SharedBuffer& kdst = kv_direct ? kf : kb;
  const SharedBuffer& vdst = kv_direct ? vf : vb;
  const std::size_t kvd_off =
      kv_direct ? (std::size_t)lay.prefix_len * HI : 0;
  SharedBuffer temb = buf((std::size_t)MOD_ROWS * H);
  SharedBuffer tsil = buf((std::size_t)MOD_ROWS * H);
  SharedBuffer modb = buf((std::size_t)MOD_ROWS * 4 * H);
  SharedBuffer nsc = buf((std::size_t)MOD_ROWS * H);
  SharedBuffer tin = buf((std::size_t)MOD_ROWS * _cfg.time_proj);
  // Biasless throughout, so every GEMM below binds this: one zero row is
  // cheaper than a second kernel that differs only in not adding it.
  SharedBuffer zero = buf((std::size_t)std::max(4 * H, FF));
  SharedBuffer rcos, rsin;
  build_rope_(lay, &rcos, &rsin);
  if (jh.empty() || tmp.empty() || g1.empty() || zero.empty() ||
      rcos.empty() || rsin.empty()) {
    return fail("qwen-image-2.1 forward: scratch allocation failed");
  }
  std::memset(zero.contents(), 0, zero.byte_size());
  {
    auto* d = static_cast<std::uint16_t*>(tin.contents());
    std::memset(d, 0, tin.byte_size());
    for (int r = 0; r < MOD_ROWS; ++r) {
      // Row 0 is the sampled timestep; row 1, when causal_condition is
      // on, is t = 0 -- the row text and condition-image tokens read.
      const std::vector<float> tp = time_proj_(r == 0 ? req.timestep : 0.0f);
      for (int i = 0; i < _cfg.time_proj; ++i) {
        d[(std::size_t)r * _cfg.time_proj + i] =
            f32_to_bf16_(tp[(std::size_t)i]);
      }
    }
  }
  // One attention params block PER SEGMENT. They are encoded into one
  // stream, so a shared mutable buffer would hand the last segment's
  // shape to every earlier dispatch.
  std::vector<SharedBuffer> aparams;
  aparams.reserve(lay.segments.size());
  for (std::size_t i = 0; i < lay.segments.size(); ++i) {
    aparams.push_back(mc->make_shared_buffer(sizeof(SteelAttnParams)));
    if (aparams.back().empty()) {
      return fail("qwen-image-2.1 forward: attention params alloc failed");
    }
  }

  // The int8 split's width, for the shapes an earlier forward recorded.
  // HERE because it runs its own command streams: forward 1 records, 2
  // measures, every one after reads the cache. No-op when nothing is
  // pending, and on a run with i8 off.
  if (_i8) { _i8->tune_pending(mc); }

  // A RANK'S EXCHANGE BUFFERS, grown HERE to this forward's widest band
  // (every block runs ROWS rows): a buffer replaced is forgotten first,
  // and forget() waits out the exchanges posted on it -- mid-forward
  // those wait on GPU work not yet committed. Nothing is pending between
  // forwards.
  std::vector<std::pair<int, int>> tp_bands;
  int tp_lag = 1;
  if (rank) {
    int forced = 0;
    if (const char* e = std::getenv("VPIPE_QWEN_IMAGE21_TP_BANDS")) {
      forced = std::max(0, std::atoi(e));
    }
    if (const char* e = std::getenv("VPIPE_QWEN_IMAGE21_TP_LAG")) {
      tp_lag = std::atoi(e) == 0 ? 0 : 1;
    }
    tp_bands = tp_row_bands(ROWS, tp_band_floor(_cfg.tp), forced);
    int widest = 0;
    for (const auto& bd : tp_bands) { widest = std::max(widest, bd.second); }
    const std::size_t pb = (std::size_t)widest * (std::size_t)H * 2;
    const int lanes = tp_bands.size() > 1 ? 4 : 1;
    // Every lane at the band floor (set_tp_exchange_floor: the widest run
    // any sample cuts, a whole block's included) -- lane 0 too when this
    // block goes whole, or a short sample would grow it to the whole
    // floor and register it again.
    for (int k = 0; k < lanes; ++k) {
      if (!tp_buffer_(_tp_part[k], pb, true) ||
          !tp_buffer_(_tp_recv[k], pb, true)) {
        return fail("qwen-image-2.1 forward: tensor parallel: no room for "
                    "the partial sums");
      }
    }
  }

  // A TRAINING RANK MEETS ITS PEER HERE, ON THE CPU (set_tp_meet), its
  // int8 tuning and buffers done and nothing yet encoded: a rank that
  // measured a shape longer, or paged its blocks in, is waited out by the
  // other's CPU, not by its GPU parked on a band's sum, which the
  // watchdog counts. Every rank runs the same forwards, so the meetings
  // pair; the rows are compared.
  if (_tp_meet && _tp_pipe != nullptr) {
    const std::int64_t mine = ROWS;
    std::int64_t other = -1;
    std::string e;
    if (!tp_bulk(&mine, &other, sizeof mine, TpDType::kF32, &e)) {
      return fail("qwen-image-2.1 forward: before the blocks: " + e);
    }
    if (other != mine) {
      return fail(fmt("qwen-image-2.1 forward: tensor parallel: this "
                      "rank's forward is {} rows, the other's {}", mine,
                      other)());
    }
  }

  CommandStream stream = mc->make_command_stream();
  ComputeEncoder enc = stream.begin_compute();
  if (!enc.valid()) {
    return fail("qwen-image-2.1 forward: no compute encoder");
  }
  // A RANK'S EXCHANGES LEFT POSTED when the forward ends early -- a stop
  // between blocks, a failure -- their partials in work never committed,
  // would hold the GPU's waits and the worker: abandoned here, before the
  // encoder and stream go (declared after them). A forward that ran to
  // its end has none pending.
  struct TpEnd {
    TpOverlap* pipe;
    ~TpEnd()
    {
      if (pipe != nullptr && pipe->pending()) {
        pipe->abandon("the forward ended early");
      }
    }
  } tp_end{rank ? _tp_pipe.get() : nullptr};
  // perf-flops. Whatever an aborted forward left uncredited is dropped,
  // and Sol's GPU counter starts this forward at zero so finish() reads
  // this forward's keep alone.
  _flops.begin();
  if (_sol) {
    _sol->reset_counts();
    _sol_flops.begin();
  }

  // Per-stage TRACE, for locating a numeric gap against the reference.
  // VPIPE_QWEN_IMAGE21_TRACE names a directory; each call commits what
  // is encoded so far and writes the buffer as raw f32. Off by default
  // and free when unset -- but it COMMITS, so a traced run is not a
  // timing run.
  const char* trace_dir = std::getenv("VPIPE_QWEN_IMAGE21_TRACE");
  bool trace_ok = true;
  auto trace = [&](const char* tag, const SharedBuffer& b, std::size_t n) {
    if (trace_dir == nullptr || *trace_dir == '\0' || !trace_ok) { return; }
    enc.end();
    _flops.flush(stream);
    std::string ge;
    if (!stream.commit().wait_ok(&ge)) { trace_ok = false; return; }
    std::error_code ec;
    fs::create_directories(trace_dir, ec);
    if (b.byte_size() >= n * 2) {
      const auto* sp = static_cast<const std::uint16_t*>(b.contents());
      std::vector<float> v(n);
      for (std::size_t i = 0; i < n; ++i) {
        std::uint32_t u = (std::uint32_t)sp[i] << 16;
        std::memcpy(&v[i], &u, 4);
      }
      std::ofstream o(fs::path(trace_dir) / (std::string(tag) + ".f32"),
                      std::ios::binary);
      if (o) {
        o.write(reinterpret_cast<const char*>(v.data()),
                (std::streamsize)(v.size() * sizeof(float)));
      }
    }
    // The same stream: a fresh one is a new queue, and its first
    // commit costs ~1-1.9 ms against ~0.25 reused (gemm_i8.a_fresh_
    // stream_per_commit_costs).
    enc = stream.begin_compute();
  };

  // Per-CATEGORY profile. VPIPE_QWEN_IMAGE21_DIT_PROFILE=1 commits at each
  // boundary and charges the elapsed time to a bucket, so the split
  // between GEMM, attention and the elementwise tail is measured rather
  // than reasoned about. It COMMITS ~10 times per block, so a profiled
  // run is not a timing run -- read the shares, not the total.
  const bool prof = [] {
    const char* e = std::getenv("VPIPE_QWEN_IMAGE21_DIT_PROFILE");
    return e != nullptr && *e != '\0' && std::atoi(e) != 0;
  }();
  std::vector<std::pair<const char*, double>> pbuckets;
  auto pclock = std::chrono::steady_clock::now();
  auto mark = [&](const char* bucket) {
    if (!prof) { return; }
    enc.end();
    _flops.flush(stream);
    std::string ge;
    (void)stream.commit().wait_ok(&ge);
    const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - pclock).count();
    bool found = false;
    for (auto& b : pbuckets) {
      if (std::strcmp(b.first, bucket) == 0) { b.second += ms; found = true; }
    }
    if (!found) { pbuckets.emplace_back(bucket, ms); }
    // The same stream: a fresh one is a new queue, and its first
    // commit costs ~1-1.9 ms against ~0.25 reused (gemm_i8.a_fresh_
    // stream_per_commit_costs).
    enc = stream.begin_compute();
    pclock = std::chrono::steady_clock::now();
  };

  // ---- dispatch helpers ---------------------------------------------
  auto lin = [&](const SharedBuffer& x, std::size_t xe, const QWeight& w_in,
                 const SharedBuffer& y, std::size_t ye, int M, int N, int K,
                 const lora::Stack& lf = lora::Stack{}) {
    lin_(enc, zero, x, xe, w_in, y, ye, M, N, K, lf);
  };
  auto rms = [&](const SharedBuffer& x, std::size_t xe, const SharedBuffer& w,
                 const SharedBuffer& y, std::size_t ye, int R, int D) {
    enc.set_function(_fn_rms);
    enc.set_buffer(0, x, xe * 2); enc.set_buffer(1, w);
    enc.set_buffer(2, y, ye * 2);
    enc.set_constant(3, D); enc.set_constant(4, eps);
    enc.dispatch({256, (unsigned)R, 1}, {256, 1, 1});
  };
  auto mul_sig = [&](const SharedBuffer& x, const SharedBuffer& y, int n) {
    enc.set_function(_fn_silu);
    enc.set_buffer(0, x); enc.set_buffer(1, x); enc.set_buffer(2, y);
    enc.set_constant(3, n);
    enc.dispatch({(unsigned)n, 1, 1}, {256, 1, 1});
  };
  // LN(x) * (1 + scale), with NO shift: this model's modulation emits
  // none, so the fused kernel's shift slot takes the zero row.
  auto ln_mod = [&](const SharedBuffer& x, std::size_t xe,
                    const SharedBuffer& scale, std::size_t se,
                    const SharedBuffer& y, std::size_t ye, int R) {
    enc.set_function(_fn_ln_mod);
    enc.set_buffer(0, x, xe * 2); enc.set_buffer(1, scale, se * 2);
    enc.set_buffer(2, zero); enc.set_buffer(3, y, ye * 2);
    enc.set_constant(4, H); enc.set_constant(5, eps);
    enc.dispatch({256, (unsigned)R, 1}, {256, 1, 1});
  };
  auto gated = [&](const SharedBuffer& h, std::size_t he,
                   const SharedBuffer& gate, std::size_t ge,
                   const SharedBuffer& sub, std::size_t se, int R) {
    // Four elements a thread where the width allows, which for this
    // model is always: the gate is ONE H-vector broadcast down the
    // rows, so the wide kernel's 2-D grid indexes it by x alone.
    if ((H % 4) == 0 && _fn_gated_tanh4.valid()) {
      enc.set_function(_fn_gated_tanh4);
      enc.set_buffer(0, h, he * 2); enc.set_buffer(1, gate, ge * 2);
      enc.set_buffer(2, sub, se * 2);
      enc.set_constant(3, H / 4); enc.set_constant(4, R);
      enc.dispatch({(unsigned)(H / 4), (unsigned)R, 1}, {256, 1, 1});
      return;
    }
    enc.set_function(_fn_gated_tanh);
    enc.set_buffer(0, h, he * 2); enc.set_buffer(1, gate, ge * 2);
    enc.set_buffer(2, sub, se * 2);
    enc.set_constant(3, H);
    enc.set_constant(4, (int)((std::size_t)R * H));
    enc.dispatch({(unsigned)((std::size_t)R * H), 1, 1}, {256, 1, 1});
  };
  auto copy_rows = [&](const SharedBuffer& src, std::size_t so,
                       const SharedBuffer& dst, std::size_t do_, int rows,
                       int row_elems, int sstride, int dstride) {
    enc.set_function(_fn_copy_rows);
    enc.set_buffer(0, src); enc.set_buffer(1, dst);
    enc.set_constant(2, (int)so); enc.set_constant(3, (int)do_);
    enc.set_constant(4, rows); enc.set_constant(5, row_elems);
    enc.set_constant(6, sstride); enc.set_constant(7, dstride);
    // ONE-DIMENSIONAL. The kernel takes a flat
    // thread_position_in_grid over rows*row_elems; a 2-D grid leaves it
    // reading only the x extent, which copies the first row and leaves
    // every other destination row as it found it.
    enc.dispatch({(unsigned)((std::size_t)rows * row_elems), 1, 1},
                 {256, 1, 1});
  };

  // ---- runtime LoRA scratch -----------------------------------------
  // [rows, rank] per slot, rows the WIDEST adapted GEMM this forward
  // runs: the joint stream, the image rows, the modulation rows, and
  // the text encoder's rows, which txt_in reads before they are placed.
  // Set before the first adapted GEMM; an Applier with no scratch
  // encodes nothing, which would be an adapter that silently is not.
  if (_lora_rank_total > 0) {
    const int enc_all =
        req.txt != nullptr
            ? (int)(req.txt->byte_size() / ((std::size_t)_cfg.txt_dim * 2))
            : 0;
    _lora_scratch_rows = (std::size_t)std::max(
        {JT, IMG, ROWS, MOD_ROWS, enc_all});
    if (!_lora.ensure_scratch(_lora_scratch_rows *
                              (std::size_t)_lora_rank_total)) {
      return fail("qwen-image-2.1 forward: LoRA scratch alloc failed");
    }
  }
  auto LF = [&](lora::Factors FixedLora::* w) { return lora_fix_(w); };

  // ---- timestep, and the shared modulation --------------------------
  lin(tin, 0, _time_1, temb, 0, MOD_ROWS, H, _cfg.time_proj,
      LF(&FixedLora::time_1));
  mul_sig(temb, tsil, MOD_ROWS * H);
  lin(tsil, 0, _time_2, temb, 0, MOD_ROWS, H, H, LF(&FixedLora::time_2));
  // modulation is Sequential(SiLU, Linear): the SiLU is on temb, and the
  // SAME silu'd temb feeds norm_out's scale at the end.
  mul_sig(temb, tsil, MOD_ROWS * H);
  lin(tsil, 0, _mod, modb, 0, MOD_ROWS, 4 * H, H, LF(&FixedLora::mod));
  lin(tsil, 0, _norm_out, nsc, 0, MOD_ROWS, H, H,
      LF(&FixedLora::norm_out));

  // Row ranges. Under causal_condition the prefix reads the t=0 row and
  // the target its own; otherwise everything reads row 0. Contiguous by
  // construction, so this is two dispatches rather than a per-token
  // index -- see the layout header.
  struct Band { int start, rows, mod_row; };
  std::vector<Band> bands;
  if (kv_use) {
    // Every row this step runs is a TARGET row, so they all read the
    // sampled timestep -- the t=0 rows are the ones it is not running.
    bands.push_back(Band{0, ROWS, 0});
  } else if (_cfg.causal_condition && lay.prefix_len > 0 &&
             lay.prefix_len < JT) {
    bands.push_back(Band{0, lay.prefix_len, 1});
    bands.push_back(Band{lay.prefix_len, JT - lay.prefix_len, 0});
  } else {
    bands.push_back(Band{0, JT, _cfg.causal_condition ? 1 : 0});
    if (_cfg.causal_condition && lay.prefix_len == 0) {
      bands[0].mod_row = 0;
    }
  }

  // ---- the joint stream ---------------------------------------------
  //
  // Image rows take a latent through img_in; text rows take the
  // encoder's hidden state through txt_in. Both land by CONTIGUOUS RUNS
  // -- the layout's segments are exactly those runs -- so this is a
  // handful of row copies rather than a gather.
  if (kv_use) {
    // The target block's latents are the TAIL of the packed input, and
    // nothing else in the sequence is run.
    lin(*req.latents,
        (std::size_t)(IMG - lay.target_len) * _cfg.in_channels, _img_in,
        jh, 0, ROWS, H, _cfg.in_channels, LF(&FixedLora::img_in));
  } else {
    SharedBuffer ih = buf((std::size_t)IMG * H);
    if (ih.empty()) { return fail("qwen-image-2.1 forward: alloc failed"); }
    lin(*req.latents, 0, _img_in, ih, 0, IMG, H, _cfg.in_channels,
        LF(&FixedLora::img_in));
    // txt_in: zero-centered RMS norm (the +1 is folded into the weight
    // at load), in_layer, GELU(tanh), out_layer.
    const int ENC = (int)lay.text_src.size() + 0;
    (void)ENC;
    const int enc_rows = (int)(req.txt->byte_size() /
                               ((std::size_t)_cfg.txt_dim * 2));
    SharedBuffer tn = buf((std::size_t)enc_rows * _cfg.txt_dim);
    SharedBuffer th = buf((std::size_t)enc_rows * H);
    SharedBuffer tg = buf((std::size_t)enc_rows * H);
    if (tn.empty() || th.empty() || tg.empty()) {
      return fail("qwen-image-2.1 forward: alloc failed");
    }
    rms(*req.txt, 0, _txt_norm, tn, 0, enc_rows, _cfg.txt_dim);
    lin(tn, 0, _txt_in_a, th, 0, enc_rows, H, _cfg.txt_dim,
        LF(&FixedLora::txt_a));
    enc.set_function(_fn_gelu_tanh);
    enc.set_buffer(0, th); enc.set_buffer(1, tg);
    enc.set_constant(2, (int)((std::size_t)enc_rows * H));
    enc.dispatch({(unsigned)((std::size_t)enc_rows * H), 1, 1}, {256, 1, 1});
    lin(tg, 0, _txt_in_b, th, 0, enc_rows, H, H, LF(&FixedLora::txt_b));

    int img_at = 0, txt_at = 0;
    for (const qi21::Segment& sg : lay.segments) {
      const int rows = sg.end - sg.start;
      if (sg.is_text) {
        copy_rows(th, (std::size_t)lay.text_src[(std::size_t)txt_at] * H,
                  jh, (std::size_t)sg.start * H, rows, H, H, H);
        txt_at += rows;
      } else {
        copy_rows(ih, (std::size_t)img_at * H, jh, (std::size_t)sg.start * H,
                  rows, H, H, H);
        img_at += rows;
      }
    }
  }

  trace("jh_in", jh, (std::size_t)ROWS * H);
  trace("mod", modb, (std::size_t)MOD_ROWS * 4 * H);
  trace("temb", temb, (std::size_t)MOD_ROWS * H);

  // ---- blocks --------------------------------------------------------
  //
  // Freeing or reading a slot while its reader thread is still writing
  // into it is a use-after-free, and a scope guard is the only version
  // of this that survives a return added later.
  struct SlotJoin {
    BlockSlots<Block>* s;
    bool on;
    ~SlotJoin() { if (on) { s->join(); } }
  } slot_join{&_slots, _stream_blocks};
  if (_stream_blocks) { _slots.begin_forward(); }

  // ---- how much of the stack this box can KEEP ------------------------
  //
  // Re-arm growth for this forward (a ratchet from an earlier eviction
  // deliberately survives), then take the measurement that actually
  // finds the limit: are the blocks already kept still in RAM? Free-
  // memory arithmetic cannot answer that on a streaming model -- the
  // file cache it would read is mostly this checkpoint, so the signal is
  // self-generated. Gated on our OWN compressed footprint moving,
  // because the page walk is not free and a healthy run would pay it
  // every step to be told nothing.
  if (_stream_blocks) {
    if (_wire.on()) {
      // Retry a pool that refused earlier: the refusal may have been
      // another process spiking, and a run that never asks again holds a
      // small resident set for the whole schedule on one syscall.
      if (_wire.retry(_mc, wire_retry_slack_())) {
        _resid.note_landscape_changed();
      }
      // The trunk takes its place BEFORE this forward's admissions start
      // asking: the blocks are the shed-able half, so a pool that runs
      // out should run out on them.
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
              "MetalQwenImage21Transformer: resident weights are only {}% "
              "in RAM ({} of {} sampled pages paged out, {} MB wired) -- "
              "released {} MB, now {} blocks resident",
              (int)(100.0 * (double)incore / (double)examined), paged_out,
              examined, _wire.wired_bytes() >> 20, freed >> 20,
              _resid.count()));
        }
      }
    }
    // Nothing of ours had left RAM this step. Enough in a row lifts the
    // ratchet by a block, so a shed taken during a momentary squeeze is
    // not the last word on the run.
    if (!shortfall) { _resid.note_healthy_forward(); }
  }

  const bool nax = _use_attn_nax;
  const int A_BQ = nax ? 64 : 32;
  const int A_BK = nax ? 32 : 16;
  const float ascale = 1.0f / std::sqrt((float)Hd);

  for (int L = 0; L < _cfg.n_layers; ++L) {
    // This block's adapters, per projection -- the same index a
    // streamed, promoted or held block is looked up by.
    auto LB = [&](lora::Factors BlockLora::* w) { return lora_blk_(L, w); };
    // COOPERATIVE STOP, checked every block rather than only on the
    // streamed tail, so a slow high-resolution step answers within
    // roughly one block on both paths. It returns EMPTY WITHOUT AN
    // ERROR, because a stop is not a failure: the caller distinguishes
    // the two by whether a reason came back, and reporting one here
    // made an ordinary user stop log as "DiT forward failed".
    //
    // Everything that needs unwinding does so on its own: SlotJoin
    // waits out any read still landing in a slot, and the KV cache is
    // only STAMPED valid after a forward that completed, so a cache
    // half-filled by an abandoned step reads as unpopulated rather than
    // as a prefix the next step would trust.
    if (_stream_stop && _stream_stop()) { return SharedBuffer{}; }
    // RESIDENT once residency has promoted it, and read into a slot
    // until then. `_blocks` is sized to n_layers in streaming mode and
    // an unfilled entry reads as empty, so this one test covers both.
    const bool held = L < (int)_blocks.size() &&
                      !_blocks[(std::size_t)L].qw.empty();
    const bool streaming = _stream_blocks && !held;
    const Block* b = nullptr;
    if (!streaming) {
      b = &_blocks[(std::size_t)L];
    } else {
      b = _slots.acquire(L);
      if (b == nullptr) {
        return fail("qwen-image-2.1 forward: a streamed block did not load");
      }
      // The next block's read is NOT issued here. It goes between this
      // block's commit and its wait, at the bottom of the loop -- see
      // there for why that is a correctness rule and not a tuning
      // choice.
    }
    // THE ANE'S PLAN FOR THIS BLOCK, decided before anything is encoded
    // because the staging has to ride under the attention. kProbe runs
    // the GPU over every row and times both sides, which is how the
    // tier learns whether the split pays on this box and geometry.
    AneFeedForward::Plan ane_plan = AneFeedForward::Plan::kGpu;
    const TrainKeep* keep = tap != nullptr ? tap->keep : nullptr;
    if (keep == nullptr && _cfg.ane_ffn && ane_setup_(ROWS) &&
        ane_eligible_(L, *b)) {
      ane_plan = _ane->plan_block();
    }
    const bool ane_split = ane_plan == AneFeedForward::Plan::kSplit;
    const bool ane_probe = ane_plan == AneFeedForward::Plan::kProbe;
    // The q/k/v tier's plan, decided the same way and independently: a
    // box and geometry where one pays and the other does not keeps the
    // one that does.
    AneFeedForward::Plan qkv_plan = AneFeedForward::Plan::kGpu;
    if (_cfg.ane_qkv && ane_qkv_setup_(ROWS) && ane_qkv_eligible_(L, *b)) {
      qkv_plan = _ane_qkv->plan_block();
    }
    const bool qkv_split = qkv_plan == AneFeedForward::Plan::kSplit;
    const bool qkv_probe = qkv_plan == AneFeedForward::Plan::kProbe;
    if (((ane_split || ane_probe) && (L == 0 || _ane->needs_barrier())) ||
        ((qkv_split || qkv_probe) &&
         (L == 0 || _ane_qkv->needs_barrier()))) {
      // An unsplit block commits nothing mid-block, so on a stack that
      // defers its commits the split point's drain would wait for every
      // such block queued before it. Drain what is queued FIRST.
      enc.end();
      _flops.flush(stream);
      std::string ge2;
      if (!stream.commit().wait_ok(&ge2)) {
        return fail("qwen-image-2.1 forward: " + ge2);
      }
      // The same stream: a fresh one is a new queue, and its first
      // commit costs ~1-1.9 ms against ~0.25 reused (gemm_i8.a_fresh_
      // stream_per_commit_costs).
      enc = stream.begin_compute();
    }
    // ONE ANE worker serves both tiers, and it takes one job at a time: a
    // second stage() would block this thread until the first finished.
    // So q/k/v stage first -- they are needed first -- and the feed-
    // forward's weights follow their join, still ahead of the attention
    // they hide under.
    if (qkv_split) {
      ane_qkv_stage_(L, *b);
    } else if (ane_split) {
      ane_stage_(L, *b);
    }

    // The blocks before this one, credited when the buffer now open
    // retires -- the same checkpoint the progress report below rides.
    _flops.flush(stream);
    if (_block_progress) {
      // `done` of `total`, so L -- the blocks finished BEFORE this one.
      // Every other DiT here reports L, and the helper's contract wants
      // a report that lags the truth and never leads it. L+1 read as
      // exact only because this stack commits per block while
      // streaming; on the preloaded path, where one buffer spans
      // several blocks, it was a claim made before the work was
      // encoded.
      report_block(stream, _block_progress, L, _cfg.n_layers);
    }

    // TRAINING: this block's input, which its backward recomputes it from.
    if (tap != nullptr && tap->ckpt != nullptr) {
      copy_rows(jh, 0, *tap->ckpt, (std::size_t)L * ROWS * H, ROWS, H, H, H);
    }

    // TRAINING, KEEP: this block's slice of an intermediate's arena.
    auto kept = [&](const SharedBuffer* arena, const SharedBuffer& src,
                    std::size_t width) {
      if (keep == nullptr || arena == nullptr) { return; }
      copy_rows(src, 0, *arena, (std::size_t)L * ROWS * width, ROWS,
                (int)width, (int)width, (int)width);
    };

    // --- attention half ---
    for (const Band& bd : bands) {
      ln_mod(jh, (std::size_t)bd.start * H,
             modb, (std::size_t)bd.mod_row * 4 * H + 0,
             tmp, (std::size_t)bd.start * H, bd.rows);
    }
    if (keep != nullptr) { kept(keep->h1, tmp, (std::size_t)H); }
    mark("elt");
    // ---- the q/k/v split point --------------------------------------
    //
    // The feed-forward's choreography, one sublayer earlier: `tmp` holds
    // the modulated attention input for every row, so drain, START THE
    // ANE on the tail rows -- its output columns land in qb / kb / vb at
    // the rows they came from -- and only then encode the GPU's head
    // rows. The attention reads all of q/k/v, so the join is before it.
    int q_rows = 0;
    double q_drain_ms = 0.0;
    if (qkv_split || qkv_probe) {
      enc.end();
      _flops.flush(stream);
      const auto t_d0 = std::chrono::steady_clock::now();
      std::string ge2;
      if (!stream.commit().wait_ok(&ge2)) {
        return fail("qwen-image-2.1 forward: " + ge2);
      }
      q_drain_ms = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t_d0).count();
      if (qkv_split && _ane_qkv->join_stage(L)) {
        q_rows = _ane_qkv->begin(
            tmp,
            std::vector<AneFeedForward::OutSeg>{
                {&qb, H, 0}, {&kb, H, 0}, {&vb, H, 0}},
            ROWS);
      } else if (qkv_split && _mc->session() != nullptr) {
        _mc->session()->warn(fmt(
            "qwen-image-2.1: staging block {}'s q/k/v for the ANE failed; "
            "it keeps the GPU projections", L));
      }
      // The same stream: a fresh one is a new queue, and its first
      // commit costs ~1-1.9 ms against ~0.25 reused (gemm_i8.a_fresh_
      // stream_per_commit_costs).
      enc = stream.begin_compute();
    }
    const int qg_rows = ROWS - q_rows;
    const auto t_q0 = std::chrono::steady_clock::now();
    if (qg_rows > 0 &&
        !fast_shared_(enc, tmp, 0, qg_rows, H,
                      {{&b->qw, &qb, 0, HI, !LB(&BlockLora::q).empty()},
                       {&b->kw, &kdst, kvd_off, HI,
                        !LB(&BlockLora::k).empty()},
                       {&b->vw, &vdst, kvd_off, HI,
                        !LB(&BlockLora::v).empty()}})) {
      lin(tmp, 0, b->qw, qb, 0, qg_rows, HI, H, LB(&BlockLora::q));
      lin(tmp, 0, b->kw, kdst, kvd_off, qg_rows, HI, H, LB(&BlockLora::k));
      lin(tmp, 0, b->vw, vdst, kvd_off, qg_rows, HI, H, LB(&BlockLora::v));
    }
    mark("gemm.qkv");
    if (qkv_split || qkv_probe) {
      enc.end();
      _flops.flush(stream);
      std::string ge2;
      if (!stream.commit().wait_ok(&ge2)) {
        if (q_rows > 0) {
          (void)_ane_qkv->finish(L, ROWS, 0.0, q_drain_ms);
        }
        return fail("qwen-image-2.1 forward: " + ge2);
      }
      const double t_gpu = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t_q0).count();
      if (qkv_probe) { _ane_qkv->note_probe(q_drain_ms, t_gpu); }
      // THE GPU FALLBACK: rows the ANE lost are projected here, on the
      // stream the attention is about to use. `tmp` is only the tier's
      // input, so every row of it is still there.
      int q_lost = -1;
      if (!_ane_qkv->finish(L, ROWS, t_gpu, q_drain_ms) && q_rows > 0) {
        q_lost = _ane_qkv->lost_row0();
        if (q_lost < 0 || q_lost >= ROWS) {
          return fail("qwen-image-2.1 forward: the ANE lost q/k/v rows "
                      "it cannot name");
        }
      }
      // The same stream: a fresh one is a new queue, and its first
      // commit costs ~1-1.9 ms against ~0.25 reused (gemm_i8.a_fresh_
      // stream_per_commit_costs).
      enc = stream.begin_compute();
      if (q_lost >= 0) {
        const std::size_t e0 = (std::size_t)q_lost * H;
        const int n = ROWS - q_lost;
        lin(tmp, e0, b->qw, qb, e0, n, H, H, LB(&BlockLora::q));
        lin(tmp, e0, b->kw, kb, e0, n, H, H, LB(&BlockLora::k));
        lin(tmp, e0, b->vw, vb, e0, n, H, H, LB(&BlockLora::v));
      }
    }
    // The worker is free again: the feed-forward's weights now, so they
    // stage under the attention exactly as they would alone.
    if (qkv_split && ane_split) { ane_stage_(L, *b); }
    // Per-head RMSNorm, then the fused transpose+rope. Token-major
    // [JT, NH, Hd] normalizes over the last Hd with JT*NH rows.
    if (keep != nullptr) {
      kept(keep->qpre, qb, (std::size_t)H);
      kept(keep->kpre, kb, (std::size_t)H);
      kept(keep->vb, vb, (std::size_t)H);
    }
    // The rotary table is bound at this step's FIRST GLOBAL ROW, so a
    // cached step rotates its target rows with the angles they would
    // have had in the whole sequence. f32 table, hence *4.
    const std::size_t rope_off = (std::size_t)ROW0 * Hd * 4;
    auto rms_rope_tm = [&](const SharedBuffer& x, std::size_t xe,
                           const SharedBuffer& gamma) {
      enc.set_function(_fn_rms_rope_tm);
      enc.set_buffer(0, x, xe * 2); enc.set_buffer(1, x, xe * 2);
      enc.set_buffer(2, rcos, rope_off); enc.set_buffer(3, rsin, rope_off);
      enc.set_buffer(4, gamma);
      enc.set_constant(5, NH); enc.set_constant(6, ROWS);
      enc.set_constant(7, Hd); enc.set_constant(8, eps);
      enc.dispatch({32, (unsigned)ROWS, (unsigned)NH}, {32, 1, 1});
    };
    if (tm) {
      rms_rope_tm(qb, 0, b->nq);
      rms_rope_tm(kdst, kvd_off, b->nk);
    } else {
      rms(qb, 0, b->nq, qb, 0, ROWS * NH, Hd);
      rms(kb, 0, b->nk, kb, 0, ROWS * NH, Hd);
    }
    auto tr_rope = [&](const SharedBuffer& in, const SharedBuffer& out) {
      enc.set_function(_fn_tr_rope);
      enc.set_buffer(0, in); enc.set_buffer(1, out);
      enc.set_buffer(2, rcos, rope_off); enc.set_buffer(3, rsin, rope_off);
      enc.set_constant(4, NH); enc.set_constant(5, ROWS);
      enc.set_constant(6, Hd);
      enc.dispatch({(unsigned)(Hd / 2), (unsigned)ROWS, (unsigned)NH},
                   {(unsigned)(Hd / 2), 1, 1});
    };
    if (!tm) {
      tr_rope(qb, qh);
      tr_rope(kb, kh);
      // V is transposed but NOT rotated.
      enc.set_function(_fn_transpose);
      enc.set_buffer(0, vb); enc.set_buffer(1, vh);
      enc.set_constant(2, ROWS); enc.set_constant(3, NH);
      enc.set_constant(4, Hd);
      enc.dispatch({(unsigned)Hd, (unsigned)NH, (unsigned)ROWS},
                   {(unsigned)Hd, 1, 1});
    }
    if (keep != nullptr) {
      kept(keep->qh, qh, (std::size_t)H);
      kept(keep->kh, kh, (std::size_t)H);
      kept(keep->vh, vh, (std::size_t)H);
    }

    // ---- the cache -------------------------------------------------
    //
    // STORED POST-ROPE, which is what the reference does: its store
    // happens after apply_rotary_emb_qwen, and a cached step then
    // concatenates the already-rotated band in front of rows it rotated
    // with the SLICED table. (flux2's klein_kv caches PRE-rope instead
    // and re-rotates the whole concatenation; both are self-consistent,
    // and mixing them is not.)
    const std::size_t pf_elems = (std::size_t)lay.prefix_len * Hd;
    if (kv_fill) {
      KvCache& c = *req.kv;
      if ((int)c.k.size() != _cfg.n_layers) {
        // resize, not assign: SharedBuffer is move-only.
        c.k.clear(); c.v.clear();
        c.k.resize((std::size_t)_cfg.n_layers);
        c.v.resize((std::size_t)_cfg.n_layers);
      }
      auto& ck = c.k[(std::size_t)L];
      auto& cv = c.v[(std::size_t)L];
      if (ck.byte_size() < (std::size_t)NH * pf_elems * 2) {
        ck = buf((std::size_t)NH * pf_elems);
        cv = buf((std::size_t)NH * pf_elems);
      }
      if (ck.empty() || cv.empty()) {
        c.clear();
        return fail("qwen-image-2.1 forward: the KV cache did not fit");
      }
      if (tm) {
        // Token-major: the prefix band is the first prefix_len rows.
        copy_rows(kb, 0, ck, 0, lay.prefix_len, HI, HI, HI);
        copy_rows(vb, 0, cv, 0, lay.prefix_len, HI, HI, HI);
      } else {
        // Head-major, so the prefix band is one contiguous run PER HEAD.
        copy_rows(kh, 0, ck, 0, NH, (int)pf_elems, ROWS * Hd,
                  (int)pf_elems);
        copy_rows(vh, 0, cv, 0, NH, (int)pf_elems, ROWS * Hd,
                  (int)pf_elems);
      }
    }
    if (kv_use && tm) {
      const KvCache& c = *req.kv;
      copy_rows(c.k[(std::size_t)L], 0, kf, 0, lay.prefix_len, HI, HI, HI);
      copy_rows(c.v[(std::size_t)L], 0, vf, 0, lay.prefix_len, HI, HI, HI);
      if (!kv_direct) {
        copy_rows(kb, 0, kf, (std::size_t)lay.prefix_len * HI, ROWS, HI, HI,
                  HI);
        copy_rows(vb, 0, vf, (std::size_t)lay.prefix_len * HI, ROWS, HI, HI,
                  HI);
      }
    } else if (kv_use) {
      const KvCache& c = *req.kv;
      copy_rows(c.k[(std::size_t)L], 0, kf, 0, NH, (int)pf_elems,
                (int)pf_elems, JT * Hd);
      copy_rows(c.v[(std::size_t)L], 0, vf, 0, NH, (int)pf_elems,
                (int)pf_elems, JT * Hd);
      copy_rows(kh, 0, kf, pf_elems, NH, (int)((std::size_t)ROWS * Hd),
                ROWS * Hd, JT * Hd);
      copy_rows(vh, 0, vf, pf_elems, NH, (int)((std::size_t)ROWS * Hd),
                ROWS * Hd, JT * Hd);
    }

    mark("rope+kv");
    // BLOCK-CAUSAL, as one dispatch per segment. An image block's rows
    // see [0, end) with no mask at all (everything before it by
    // causality, all of itself by bidirectionality); a text run is
    // causal against [0, end) with qL_off carrying its global row base.
    // A cached step has ONE group: every target row sees the entire
    // prefix plus its own block, so the block-causal structure
    // degenerates to dense attention and the segments are not needed.
    struct Group { int qrow, qL, kL, koff; bool causal; };
    std::vector<Group> groups;
    if (kv_use) {
      groups.push_back(Group{0, ROWS, JT, 0, false});
    } else {
      for (const qi21::Segment& sg : lay.segments) {
        groups.push_back(Group{sg.start, sg.end - sg.start, sg.end,
                               sg.is_text ? sg.start : 0, sg.is_text});
      }
    }
    const SharedBuffer& kuse = kv_use ? kf : (tm ? kb : kh);
    const SharedBuffer& vuse = kv_use ? vf : (tm ? vb : vh);
    const int kstride = kv_use ? JT : ROWS;
    if (aparams.size() < groups.size()) {
      return fail("qwen-image-2.1 forward: too few attention params");
    }
    for (std::size_t si = 0; si < groups.size(); ++si) {
      const Group& sg = groups[si];
      const int qL = sg.qL;
      const int kL = sg.kL;
      auto* p = static_cast<SteelAttnParams*>(aparams[si].contents());
      p->B = 1; p->H = NH; p->D = Hd; p->qL = qL; p->kL = kL;
      p->gqa_factor = 1; p->scale = ascale;
      p->NQ = (qL + A_BQ - 1) / A_BQ; p->NK = (kL + A_BK - 1) / A_BK;
      p->NQ_aligned = qL / A_BQ; p->NK_aligned = kL / A_BK;
      p->qL_rem = qL - p->NQ_aligned * A_BQ;
      p->kL_rem = kL - p->NK_aligned * A_BK;
      // The causal kernel measures a row against its GLOBAL position.
      p->qL_off = sg.koff;
      // Q and O stride over the rows THIS step runs; K and V over the
      // rows they span, which differ on a cached step.
      const std::int64_t qs = (std::int64_t)ROWS * Hd;
      const std::int64_t ks = (std::int64_t)kstride * Hd;
      p->Q_strides[0] = (std::int64_t)NH * qs;
      p->Q_strides[1] = qs; p->Q_strides[2] = Hd;
      p->K_strides[0] = (std::int64_t)NH * ks;
      p->K_strides[1] = ks; p->K_strides[2] = Hd;
      p->V_strides[0] = p->K_strides[0];
      p->V_strides[1] = ks; p->V_strides[2] = Hd;
      p->O_strides[0] = p->Q_strides[0];
      p->O_strides[1] = qs; p->O_strides[2] = Hd;
      if (tm) {
        // [rows, heads, head_dim]: a head is Hd along, a row its heads'
        // width (a rank's share; the model's H unsplit).
        p->Q_strides[1] = Hd; p->Q_strides[2] = HI;
        p->K_strides[1] = Hd; p->K_strides[2] = HI;
        p->V_strides[1] = Hd; p->V_strides[2] = HI;
        p->O_strides[1] = Hd; p->O_strides[2] = HI;
      }

      // SOL, for a segment big enough to have something to skip.
      //
      // NON-CAUSAL ONLY: Sol's exact half is the steel kernel under a
      // CSR of kept blocks, built without the causal predicate, so it
      // answers an image block's "everything up to and including me"
      // but not a text run's per-row triangle. The text runs are dozens
      // of rows against an image block's thousands, so what it declines
      // is the cheap part.
      //
      // THE TWO OFFSETS DIFFER HERE and that is not hypothetical: on a
      // cached step `qh` holds only the target rows while those rows
      // sit at ROW0 in the sequence, so the buffer row and the sequence
      // position are different numbers and the local band wants the
      // second.
      if (tap == nullptr && _sol && nax && !sg.causal && _cfg.sol.enabled &&
          L >= _cfg.sol.dense_layers && qL >= kSolMinSegment) {
        const int blk = _cfg.sol.key_block > 0 ? _cfg.sol.key_block
                                               : sol::kBlock;
        if ((kL + blk - 1) / blk >= 16) {
          MetalSolAttention::Band band{qL, kL, ROWS, kstride,
                                       (int)ROW0 + sg.qrow, sg.qrow};
          std::string serr;
          if (_sol->encode(enc, qh, kuse, vuse, ao, NH, NH, band, Hd,
                           ascale, _cfg.sol, &serr)) {
            _flops.add(_sol_flops.routed(
                attention_flops(NH, (long long)qL * kL, Hd),
                _sol->total_blocks()));
            continue;
          }
          if (_mc->session() != nullptr) {
            _mc->session()->log_debug(fmt(
                "qwen-image-2.1: sol declined this segment ({}); dense",
                serr.empty() ? "no reason" : serr));
          }
        }
      }

      // SAGE, PER SEGMENT rather than per block, which is what this
      // model's layout forces. The kernel indexes Q8/K8 by params->qL
      // and params->kL, so the quantized operands belong to ONE
      // segment's geometry; the single-group families prepare once per
      // block and cannot be copied here.
      //
      // Skipped for a segment too small to pay for its own quantization
      // pass -- the text runs are dozens of rows against an image
      // block's thousands, and quantizing them costs more than the
      // dense dispatch they replace. In a text-to-image layout exactly
      // one segment qualifies, which is also what keeps the scratch
      // from being rebuilt inside a block.
      bool i8_ok = false;
      if (tap == nullptr && _sage && nax && _cfg.sage.enabled &&
          L >= _cfg.sage.dense_layers && qL >= kSageMinSegment) {
        const MetalSageAttention::Operand qo =
            tm ? MetalSageAttention::Operand{&qb, (std::size_t)sg.qrow * HI,
                                             HI, Hd}
               : MetalSageAttention::Operand{&qh, (std::size_t)sg.qrow * Hd,
                                             Hd, ROWS * Hd};
        const MetalSageAttention::Operand ko =
            tm ? MetalSageAttention::Operand{&kuse, 0, HI, Hd}
               : MetalSageAttention::Operand{&kuse, 0, Hd, kstride * Hd};
        const MetalSageAttention::Operand vo =
            tm ? MetalSageAttention::Operand{&vuse, 0, HI, Hd}
               : MetalSageAttention::Operand{&vuse, 0, Hd, kstride * Hd};
        std::string gerr;
        i8_ok = _sage->prepare(enc, qo, ko, NH, NH, qL, kL, Hd, A_BQ, A_BK,
                               _cfg.sage, &gerr, &vo);
      }
      metal_compute::FunctionConstants fc;
      fc.set_bool(200, (qL % A_BQ) == 0).set_bool(201, (kL % A_BK) == 0)
          .set_bool(300, false).set_bool(301, sg.causal).set_bool(302, false)
          .set_bool(sage::kQkInt8Constant, i8_ok);
      // ...and its int8 P*V, as the prologue made its operands.
      MetalSageAttention::pv8_constants(fc, i8_ok && _sage->pv8_ready());
      // TRAINING, KEEP: the row statistics the backward's P needs.
      const bool exp_ml =
          keep != nullptr && keep->mlm != nullptr && keep->mls != nullptr;
      if (exp_ml) { fc.set_bool(304, true); }
      metal_compute::ComputeFunction fn =
          nax ? _lib_attn_nax.function("attn_steel_nax_h_bd128_bf16", fc)
              : _lib_attn.function("attn_steel_h_bd128_bf16", fc);
      if (!fn.valid()) {
        return fail("qwen-image-2.1 forward: the steel attention kernel "
                    "did not specialize");
      }
      enc.set_function(fn);
      // Q and O are bound at the segment's row offset; K and V at zero,
      // because a segment's keys always start at the beginning.
      if (tm) {
        enc.set_buffer(0, qb, (std::size_t)sg.qrow * HI * 2);
        enc.set_buffer(3, af, (std::size_t)sg.qrow * HI * 2);
      } else {
        enc.set_buffer(0, qh, (std::size_t)sg.qrow * Hd * 2);
        enc.set_buffer(3, ao, (std::size_t)sg.qrow * Hd * 2);
      }
      enc.set_buffer(1, kuse);
      enc.set_buffer(2, vuse);
      enc.set_buffer(4, aparams[si]);
      if (exp_ml) {
        const std::size_t mo =
            ((std::size_t)L * NH * ROWS + (std::size_t)NH * sg.qrow) * 4;
        enc.set_buffer(12, *keep->mlm, mo);
        enc.set_buffer(13, *keep->mls, mo);
      }
      if (i8_ok) { _sage->bind(enc); }
      enc.dispatch({(unsigned)(32 * ((qL + A_BQ - 1) / A_BQ)),
                    (unsigned)(4 * NH), 1}, {32, 4, 1});
      // A text run's triangle, an image block's rectangle.
      _flops.attention(NH,
                       sg.causal ? causal_pairs(qL, sg.koff)
                                 : (long long)qL * kL,
                       Hd);
    }
    mark("attn");
    // Back to token-major, then the output projection. The token-major
    // path's attention wrote `af` itself.
    if (!tm) {
      enc.set_function(_fn_transpose);
      enc.set_buffer(0, ao); enc.set_buffer(1, af);
      enc.set_constant(2, NH); enc.set_constant(3, ROWS);
      enc.set_constant(4, Hd);
      enc.dispatch({(unsigned)Hd, (unsigned)ROWS, (unsigned)NH},
                   {(unsigned)Hd, 1, 1});
    }
    mark("transpose");
    if (keep != nullptr) {
      kept(keep->ao, ao, (std::size_t)H);
      kept(keep->af, af, (std::size_t)H);
    }
    // The GPU's feed-forward over rows [r0, r0 + n) of `tmp`, its output
    // into `out` from element `oe` -- `tmp`'s own rows, in place, for the
    // whole model (its share of a split, every row of an unsplit block,
    // and the rows the ANE lost); a band's exchange buffer for a RANK. The
    // scratch is used from its first row whatever r0 is.
    auto gpu_ff = [&](int r0, int n, const SharedBuffer& out,
                      std::size_t oe) {
      const std::size_t e0 = (std::size_t)r0 * H;
      if (n > 0 &&
          !fast_shared_(enc, tmp, e0, n, H,
                        {{&b->gate_w, &g1, 0, FF,
                          !LB(&BlockLora::gate).empty()},
                         {&b->proj_w, &u1, 0, FF,
                          !LB(&BlockLora::proj).empty()}})) {
        lin(tmp, e0, b->gate_w, g1, 0, n, FF, H, LB(&BlockLora::gate));
        lin(tmp, e0, b->proj_w, u1, 0, n, FF, H, LB(&BlockLora::proj));
      }
      mark("gemm.ff_up");
      // out(silu(gate_layer(x)) * proj(x)). GATE FIRST: `gate_layer` is
      // the silu'd half and `proj` the multiplicand, which the names do
      // not make obvious and which no shape check can tell apart.
      // The largest elementwise dispatch in the model -- ROWS*FF, which
      // at 1024^2 is 51M elements -- so it is the one that pays most for
      // being four-wide.
      const std::size_t sw_n = (std::size_t)n * FF;
      // FUSED: the down projection's int8 input quantized straight from
      // gate and up, so the product is never stored -- the same codes
      // swiglu + gemm_signed make. Not with an adapter on the down
      // projection (it reads the bf16 product), nor a training keep.
      const lora::Stack lf_out = LB(&BlockLora::out);
      const QWeight& ow = b->out_w;
      const SharedBuffer* oc = nullptr;
      const SharedBuffer* ocs = nullptr;
      if (n > 0 && keep == nullptr && lf_out.empty() && _i8 && !_i8_hold &&
          ow.quantized && (ow.sgn || ow.gc > 0) && !ow.is_fp8() &&
          std::getenv("VPIPE_QWEN_IMAGE21_NO_SWIGLU_FUSE") == nullptr &&
          n <= mma_row_band(H, FF) &&
          (ow.gc > 0
               ? _i8->fast_accepts(n, H, FF) &&
                     fast_operand_(enc, ow, &oc, &ocs) &&
                     _i8->gemm_fast_swiglu(enc, g1, 0, u1, 0, *oc, *ocs,
                                           ow.gc, out, oe, n, H, FF)
               : _i8->gemm_signed_swiglu(enc, g1, 0, u1, 0, ow.codes,
                                         ow.scales, ow.qbias, ow.bits, out,
                                         oe, n, H, FF))) {
        _flops.gemm(n, H, FF);
        mark("gemm.ff_down");
        return;
      }
      if (n > 0 && (sw_n % 4) == 0 && _fn_swiglu4.valid()) {
        enc.set_function(_fn_swiglu4);
        enc.set_buffer(0, g1); enc.set_buffer(1, u1); enc.set_buffer(2, s1);
        enc.set_constant(3, (int)(sw_n / 4));
        enc.dispatch({(unsigned)(sw_n / 4), 1, 1}, {256, 1, 1});
      } else if (n > 0) {
        enc.set_function(_fn_swiglu);
        enc.set_buffer(0, g1); enc.set_buffer(1, u1); enc.set_buffer(2, s1);
        enc.set_constant(3, (int)sw_n);
        enc.dispatch({(unsigned)sw_n, 1, 1}, {256, 1, 1});
      }
      mark("elt");
      if (keep != nullptr && r0 == 0 && n == ROWS) {
        kept(keep->g, g1, (std::size_t)FF);
        kept(keep->u, u1, (std::size_t)FF);
        kept(keep->s, s1, (std::size_t)FF);
      }
      if (n > 0) {
        lin(s1, 0, b->out_w, out, oe, n, H, FF, LB(&BlockLora::out));
      }
      mark("gemm.ff_down");
    };
    // A RANK'S BLOCK TAIL (Config::tp), from the attention's token-major
    // output on. Its out projection and feed-forward are PARTIAL sums --
    // its heads' and rows' share of the block's -- each completed by the
    // other ranks' sum before its gate. The rows are cut into bands
    // (tp_row_bands: one, the block whole, unless the share was given a
    // floor), each band's partial written straight into an EXCHANGE
    // BUFFER (no copy) and POSTED (TpOverlap): the GPU signals it
    // written, the worker hands it to the channel, and the GPU waits for
    // the others' sum only where it adds it -- the encoder never waits. In
    // GPU order step i runs A(i) -- band i's out projection, posted --
    // then B(i - 1) -- that band's sum added, its attention gate, the
    // feed-forward's norm and the feed-forward, posted -- then C(i - 2) --
    // that sum added, its gate. So band i's first partial crosses under
    // A(i + 1) and its second under the next step's work; what stays
    // exposed is the last band's feed-forward, once a block.
    // VPIPE_QWEN_IMAGE21_TP_LAG=0 runs the steps band after band: no
    // overlap, the same arithmetic. Lanes 0 / 1 carry the attention's
    // partials, 2 / 3 the feed-forward's (a whole block: lane 0 both); a
    // lane's next write follows the GPU's read of its sum before it.
    auto rank_tail = [&]() -> bool {
      const int nb = (int)tp_bands.size();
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
      // part += the others' sum.
      auto add = [&](const SharedBuffer& part, const SharedBuffer& recv,
                     int n) {
        const int e = n * H;
        enc.set_function(_fn_residual);
        enc.set_buffer(0, part); enc.set_buffer(1, recv);
        enc.set_buffer(2, part); enc.set_constant(3, e);
        enc.dispatch({(unsigned)e, 1, 1}, {256, 1, 1});
      };
      // The band's rows [r0, r0 + n) of each modulation run, `f` with
      // the run, the row and the count.
      auto each_mod = [&](int r0, int n, const auto& f) {
        for (const Band& bd : bands) {
          const int a = std::max(r0, bd.start);
          const int z = std::min(r0 + n, bd.start + bd.rows);
          if (z > a) { f(bd, a, z - a); }
        }
      };
      auto step_a = [&](int k) {
        const int r0 = tp_bands[(std::size_t)k].first;
        const int n = tp_bands[(std::size_t)k].second;
        // Its adapter's term a partial too: A cut by the share's heads'
        // columns, B whole (QwenImage21Trainer::split_cuts).
        lin(af, (std::size_t)r0 * HI, b->ow, _tp_part[k % la], 0, n, H, HI,
            LB(&BlockLora::o));
        va[(std::size_t)k] = post(k % la, n);
      };
      auto step_b = [&](int k) {
        const int r0 = tp_bands[(std::size_t)k].first;
        const int n = tp_bands[(std::size_t)k].second;
        const SharedBuffer& p = _tp_part[k % la];
        await(va[(std::size_t)k]);
        add(p, _tp_recv[k % la], n);
        each_mod(r0, n, [&](const Band& bd, int a, int c) {
          gated(jh, (std::size_t)a * H,
                modb, (std::size_t)bd.mod_row * 4 * H + H,
                p, (std::size_t)(a - r0) * H, c);
        });
        each_mod(r0, n, [&](const Band& bd, int a, int c) {
          ln_mod(jh, (std::size_t)a * H,
                 modb, (std::size_t)bd.mod_row * 4 * H + 2 * H,
                 tmp, (std::size_t)a * H, c);
        });
        gpu_ff(r0, n, _tp_part[lf + k % la], 0);
        vc[(std::size_t)k] = post(lf + k % la, n);
      };
      auto step_c = [&](int k) {
        const int r0 = tp_bands[(std::size_t)k].first;
        const int n = tp_bands[(std::size_t)k].second;
        const SharedBuffer& p = _tp_part[lf + k % la];
        await(vc[(std::size_t)k]);
        add(p, _tp_recv[lf + k % la], n);
        each_mod(r0, n, [&](const Band& bd, int a, int c) {
          gated(jh, (std::size_t)a * H,
                modb, (std::size_t)bd.mod_row * 4 * H + 3 * H,
                p, (std::size_t)(a - r0) * H, c);
        });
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
        if (kv_fill && req.kv != nullptr) { req.kv->clear(); }
        if (_stream_stop && _stream_stop()) { return SharedBuffer{}; }
        return fail("qwen-image-2.1 forward: tensor parallel: " + tp_err);
      }
    } else {
      lin(af, 0, b->ow, tmp, 0, ROWS, H, HI, LB(&BlockLora::o));
      mark("gemm.out");
      for (const Band& bd : bands) {
        gated(jh, (std::size_t)bd.start * H,
              modb, (std::size_t)bd.mod_row * 4 * H + H,
              tmp, (std::size_t)bd.start * H, bd.rows);
      }

      // --- feed-forward half ---
      if (keep != nullptr) { kept(keep->x1, jh, (std::size_t)H); }
      for (const Band& bd : bands) {
        ln_mod(jh, (std::size_t)bd.start * H,
               modb, (std::size_t)bd.mod_row * 4 * H + 2 * H,
               tmp, (std::size_t)bd.start * H, bd.rows);
      }
      if (keep != nullptr) { kept(keep->h2, tmp, (std::size_t)H); }
      mark("elt");
      // ---- the ANE split point ----------------------------------------
      //
      // `tmp` now holds the modulated feed-forward input for every row.
      // Commit the attention WITHOUT waiting, drain, and start the ANE on
      // the tail rows BEFORE any of the GPU's feed-forward is encoded --
      // encoding gate/up first would put them inside the drained section,
      // where they overlap nothing.
      int a_rows = 0;
      double ane_drain_ms = 0.0;
      if (ane_split || ane_probe) {
        enc.end();
        _flops.flush(stream);
        const auto t_d0 = std::chrono::steady_clock::now();
        std::string ge2;
        if (!stream.commit().wait_ok(&ge2)) {
          return fail("qwen-image-2.1 forward: " + ge2);
        }
        ane_drain_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_d0).count();
        if (ane_split && _ane->join_stage(L)) {
          a_rows = _ane->begin(tmp, tmp, ROWS);
        } else if (ane_split && _mc->session() != nullptr) {
          _mc->session()->warn(fmt(
              "qwen-image-2.1: staging block {}'s weights for the ANE "
              "failed; it keeps the GPU feed-forward", L));
        }
        // The same stream: a fresh one is a new queue, and its first
        // commit costs ~1-1.9 ms against ~0.25 reused (gemm_i8.a_fresh_
        // stream_per_commit_costs).
        enc = stream.begin_compute();
      }
      // The GPU's share. A probe block deliberately takes every row: that
      // is what makes its time comparable with the split's.
      const int g_rows = ROWS - a_rows;
      const auto t_g0 = std::chrono::steady_clock::now();
      gpu_ff(0, g_rows, tmp, 0);
      // ---- rejoin ------------------------------------------------------
      //
      // The GPU's rows have to be DONE before the ANE's are folded in and
      // before the gated residual reads the whole tensor, so this commit
      // is the join and its time is the GPU's share for the balancer.
      if (ane_split || ane_probe) {
        enc.end();
        _flops.flush(stream);
        std::string ge2;
        if (!stream.commit().wait_ok(&ge2)) {
          if (a_rows > 0) { (void)_ane->finish(L, ROWS, 0.0, ane_drain_ms); }
          return fail("qwen-image-2.1 forward: " + ge2);
        }
        const double t_gpu = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_g0).count();
        if (ane_probe) { _ane->note_probe(ane_drain_ms, t_gpu); }
        // THE GPU FALLBACK: `tmp` is the tier's input AND output, and a
        // chunk is written only once it all came back finite, so the rows
        // from lost_row0() on are still the input.
        int ff_lost = -1;
        if (!_ane->finish(L, ROWS, t_gpu, ane_drain_ms) && a_rows > 0) {
          ff_lost = _ane->lost_row0();
          if (ff_lost < 0 || ff_lost >= ROWS) {
            return fail("qwen-image-2.1 forward: the ANE lost feed-forward "
                        "rows it cannot name");
          }
        }
        // The same stream: a fresh one is a new queue, and its first
        // commit costs ~1-1.9 ms against ~0.25 reused (gemm_i8.a_fresh_
        // stream_per_commit_costs).
        enc = stream.begin_compute();
        if (ff_lost >= 0) {
          gpu_ff(ff_lost, ROWS - ff_lost, tmp, (std::size_t)ff_lost * H);
        }
      }
      for (const Band& bd : bands) {
        gated(jh, (std::size_t)bd.start * H,
              modb, (std::size_t)bd.mod_row * 4 * H + 3 * H,
              tmp, (std::size_t)bd.start * H, bd.rows);
      }
    }
    // ---- the streaming boundary --------------------------------------
    //
    // A preloaded run encodes all 32 blocks into ONE stream and commits
    // once, which is both faster and simpler. A STREAMED one cannot: the
    // two slots are reused block after block, so every block encoded but
    // not yet run still points at bytes the next read would overwrite.
    // The commit is therefore a correctness boundary here, not a flush,
    // and it buys the window the prefetch needs.
    if (streaming) {
      enc.end();
      // This block's FLOPs ride the buffer committed and waited on here;
      // flushed at the next block's start they would be credited a block
      // late, on that block's buffer.
      _flops.flush(stream);
      std::string ge;
      {
        CommandStream::Fence bf = stream.commit();
        // BETWEEN THE COMMIT AND THE WAIT the GPU is busy with this
        // block and this thread has nothing to do. That window is where
        // the next block's read goes -- into the OTHER slot, which is
        // the only destination this block is not using.
        //
        // Skip what residency already kept: those blocks are served
        // from `_blocks` and never acquired, and prefetching one would
        // leave a read outstanding that no acquire ever collects.
        int nxt = -1;
        for (int n = L + 1; n < _cfg.n_layers; ++n) {
          const bool h = n < (int)_blocks.size() &&
                         !_blocks[(std::size_t)n].qw.empty();
          if (!h) { nxt = n; break; }
        }
        _slots.prefetch(nxt);
        if (!bf.wait_ok(&ge)) {
          if (kv_fill && req.kv != nullptr) { req.kv->clear(); }
          return fail("qwen-image-2.1 forward: " + ge);
        }
      }
      // ---- keep this block, if the box can hold it -------------------
      //
      // AFTER the wait, so nothing encoded still points at the slot, and
      // promotion CLONES out of it so the slot stays usable for the read
      // already in flight. Past the wire budget there is nothing to
      // gain: the block would be kept UNPROTECTED, the compressor would
      // take it (it is the coldest memory in the process), and the next
      // residency walk would shed a block and ratchet the ceiling over
      // the whole resident set. Better not to hold it at all.
      // KEPT bytes, not the slot's: a promotion drops a dense source and
      // dead pack scales, and converts a held w4 layout (clone_block_).
      const std::size_t nb =
          _slots.last_bytes() > 0 ? kept_block_bytes_(*b) : 0;
      if (nb > 0 && _wire.wirable(nb) && _resid.admit(_mc, nb) &&
          _slots.promote_into(_blocks[(std::size_t)L]) &&
          keep_block_(_blocks[(std::size_t)L])) {
        // Wired LAST, after every write this block will ever get: mlock
        // pins the pages that exist NOW.
        _wire.note_wired(_mc, wire_block_(_blocks[(std::size_t)L], true),
                         nb);
        _resid.note_admitted(nb);
      }
      // The same stream: a fresh one is a new queue, and its first
      // commit costs ~1-1.9 ms against ~0.25 reused (gemm_i8.a_fresh_
      // stream_per_commit_costs).
      enc = stream.begin_compute();
      if (!enc.valid()) {
        return fail("qwen-image-2.1 forward: no compute encoder");
      }
    } else if (_stream_stop && kStopDrainBlocks > 0 &&
               ((L + 1) % kStopDrainBlocks) == 0 && L + 1 < _cfg.n_layers) {
      // A HELD BLOCK COMMITS NOTHING, so without this the stop check
      // at the top of the loop can only ever see a request that was
      // ALREADY set -- the loop encodes the whole stack in
      // microseconds and then waits out the entire forward inside one
      // commit. Draining on a cadence is what lets a request arriving
      // mid-forward be seen at all.
      enc.end();
      _flops.flush(stream);
      std::string ge;
      if (!stream.commit().wait_ok(&ge)) {
        if (kv_fill && req.kv != nullptr) { req.kv->clear(); }
        return fail("qwen-image-2.1 forward: " + ge);
      }
      // The same stream: a fresh one is a new queue, and its first
      // commit costs ~1-1.9 ms against ~0.25 reused (gemm_i8.a_fresh_
      // stream_per_commit_costs).
      enc = stream.begin_compute();
      if (!enc.valid()) {
        return fail("qwen-image-2.1 forward: no compute encoder");
      }
    }
    trace(("blk" + std::to_string(L)).c_str(), jh, (std::size_t)ROWS * H);
  }
  // EVERY BLOCK KEPT: the slot pair has nothing left to serve, so it is
  // given back -- two blocks a preload never held. Every streamed block
  // above committed and waited, and no read is in flight past the last,
  // so nothing still points at it; an eviction later rebuilds the pair at
  // its next acquire.
  if (_stream_blocks) { (void)_slots.release_if_saturated(_blocks); }

  // TRAINING: norm_out's input and the rows the backward modulates by.
  if (tap != nullptr) {
    if (tap->final_hidden != nullptr) {
      copy_rows(jh, 0, *tap->final_hidden, 0, ROWS, H, H, H);
    }
    if (tap->modb != nullptr) {
      copy_rows(modb, 0, *tap->modb, 0, MOD_ROWS, 4 * H, 4 * H, 4 * H);
    }
    if (tap->nsc != nullptr) {
      copy_rows(nsc, 0, *tap->nsc, 0, MOD_ROWS, H, H, H);
    }
  }

  // ---- head ----------------------------------------------------------
  //
  // norm_out is scale-ONLY: LN(x) * (1 + scale), no shift, which is why
  // its Linear emits H rather than 2H.
  for (const Band& bd : bands) {
    ln_mod(jh, (std::size_t)bd.start * H,
           nsc, (std::size_t)bd.mod_row * H,
           tmp, (std::size_t)bd.start * H, bd.rows);
  }
  SharedBuffer out_all = buf((std::size_t)ROWS * _cfg.out_channels);
  SharedBuffer out = buf((std::size_t)lay.target_len * _cfg.out_channels);
  if (out_all.empty() || out.empty()) {
    return fail("qwen-image-2.1 forward: output alloc failed");
  }
  lin(tmp, 0, _proj_out, out_all, 0, ROWS, _cfg.out_channels, H,
      LF(&FixedLora::proj_out));
  // The TARGET rows only -- the tail by construction, so one copy
  // rather than a gather.
  //
  // The offset is a LOCAL index into what this step ran, not the global
  // row: an uncached step ran the whole sequence and the target starts
  // at prefix_len, a cached step ran nothing else and it starts at 0.
  // ROW0 is the global base and is exactly the wrong number here.
  const std::size_t tail = kv_use ? 0 : (std::size_t)lay.prefix_len;
  copy_rows(out_all, tail * _cfg.out_channels,
            out, 0, lay.target_len, _cfg.out_channels, _cfg.out_channels,
            _cfg.out_channels);

  mark("head");
  _flops.flush(stream);
  enc.end();
  std::string ge;
  if (!stream.commit().wait_ok(&ge)) {
    if (kv_fill && req.kv != nullptr) { req.kv->clear(); }
    return fail("qwen-image-2.1 forward: " + ge);
  }
  // A RANK's exchange that failed after its block was encoded let the GPU
  // run on with wrong sums (TpOverlap releases its waits): said here.
  if (rank && _tp_pipe->failed()) {
    if (kv_fill && req.kv != nullptr) { req.kv->clear(); }
    if (_stream_stop && _stream_stop()) { return SharedBuffer{}; }
    return fail("qwen-image-2.1 forward: tensor parallel: " +
                _tp_pipe->error());
  }
  // Every routed layer has run, so Sol's count is this forward's whole.
  if (_sol) { _sol_flops.finish(_sol->exact_blocks()); }
  // An FP8 weight that could not be widened left its projection
  // unwritten: the forward ran and its output is not the model's.
  if (_fast_failed) {
    _fast_failed = false;
    if (kv_fill && req.kv != nullptr) { req.kv->clear(); }
    return fail("qwen-image-2.1 forward: a fast-tier GEMM was declined "
                "after its input was quantized");
  }
  if (_fp8_failed) {
    _fp8_failed = false;
    if (kv_fill && req.kv != nullptr) { req.kv->clear(); }
    return fail("qwen-image-2.1 forward: an FP8 weight could not be "
                "widened for its GEMM");
  }
  if (prof && _mc->session() != nullptr) {
    double tot = 0.0;
    for (const auto& b : pbuckets) { tot += b.second; }
    std::string line = fmt(
        "qwen-image-2.1 profile: joint {}, {} blocks, {:.0f} ms accounted",
        lay.joint_len, _cfg.n_layers, tot)();
    for (const auto& b : pbuckets) {
      line += fmt("; {} {:.0f} ms ({:.1f}%)", b.first, b.second,
                  tot > 0.0 ? 100.0 * b.second / tot : 0.0)();
    }
    _mc->session()->info(fmt("{}", line));
  }
  // Stamped only HERE, after a forward that completed: a half-filled
  // cache flagged valid is worse than none, because the next step reads
  // it instead of refilling.
  if (kv_fill) {
    req.kv->prefix = lay.prefix_len;
    req.kv->joint = lay.joint_len;
    req.kv->target = lay.target_len;
    req.kv->token_major = tm;
  }
  return out;
}

bool
MetalQwenImage21Transformer::fast_shared_(
    ComputeEncoder& enc, const SharedBuffer& x, std::size_t xe, int M, int K,
    std::initializer_list<FastOut> outs)
{
  if (!_i8 || _i8_hold || outs.size() < 2 ||
      std::getenv("VPIPE_QWEN_IMAGE21_NO_FAST_SHARE") != nullptr) {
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
        !_i8->gemm_fast_quantized(enc, *c, *cs, gc, SharedBuffer{}, *o.y, o.ye,
                                  M, o.n, K)) {
      // Unreachable after the checks above; a hole would be silent, so
      // the forward reports it.
      _fast_failed = true;
    }
    _flops.gemm(M, o.n, K);
  }
  return true;
}

// The one GEMM helper; see the header. Everything a route needs beyond
// the operands is on the model, and the bias slot takes the caller's zero
// row -- this model is biasless throughout.
void
MetalQwenImage21Transformer::lin_(ComputeEncoder& enc,
                                  const SharedBuffer& zero,
                                  const SharedBuffer& x, std::size_t xe,
                                  const QWeight& w_in, const SharedBuffer& y,
                                  std::size_t ye, int M, int N, int K,
                                  const lora::Stack& lf)
{
  // The adapters, ACCUMULATED onto whatever the base route wrote --
  // after every exit below, so no route can skip them.
  auto lora_after = [&]() {
    if (!lf.empty()) {
      _lora.apply(enc, x, xe, lf, y, ye, M, N, K, _mma_min_m);
    }
  };
  // FP8: widened into the dequant scratch first, and from here on an
  // ordinary dense weight to every route -- matrix cores, i8, steel.
  QWeight fv;
  const QWeight* wp = fp8_dense_(enc, w_in, fv, N, K);
  if (wp == nullptr) { return; }
  _flops.gemm(M, N, K);
  // Matrix cores first; a decline encodes nothing and falls through.
  if (gemm_mma_(enc, x, xe, *wp, y, ye, M, N, K)) { lora_after(); return; }
  // The steel tiles do not read the signed layout: a signed weight here
  // (a shape matmul2d declines) is dequantized first.
  QWeight sv;
  const QWeight* sp = signed_dense_(enc, *wp, sv, N, K);
  if (sp == nullptr) { return; }
  const QWeight& w = *sp;
  if (!w.quantized) {
    // The tile, which is the whole of this path's performance on a box
    // with no matrix cores.
    int bm = 32, bn = 32;
    const metal_compute::ComputeFunction* fn = &_fn_gemm_t;
    if (_gemm_tile == 1) { fn = &_fn_gemm_bm64; bm = 64; }
    else if (_gemm_tile == 2) {
      fn = &_fn_gemm_bm64bn64; bm = 64; bn = 64;
    }
    enc.set_function(*fn);
    enc.set_buffer(0, x, xe * 2); enc.set_buffer(1, w.w);
    enc.set_buffer(2, zero); enc.set_buffer(3, y, ye * 2);
    enc.set_constant(4, K); enc.set_constant(5, N); enc.set_constant(6, M);
    enc.set_constant(7, 0);
    // THREADGROUP-indexed: x = ceil(N/BN)*32, y = ceil(M/BM)*2, z = 2
    // over a {32,2,2} group. A thread-indexed grid here computes a
    // fraction of the output and leaves the rest as it found it.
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
  lora_after();
}

// Bytes one block costs, taken from the CHECKPOINT rather than from a
// loaded block: while streaming there is no loaded block to measure, and
// the schedule has to be set before the first forward.
// The GEMM on the matrix cores (M5 and later), which is where this
// model's time is.
//
// MEASURED at 1024^2 (joint 4160, 32 blocks) on the steel path: GEMMs
// are 86.4% of the step -- ff_up 39.7%, ff_down 20.5%, qkv 19.5%,
// out 6.7% -- against 4.4% for attention, which already runs the NAX
// flash kernel. So this one function is the whole optimization, and
// nothing else in the forward is worth touching until it is done.
//
// DEQUANT-ONCE, then dense. A quantized weight is expanded to bf16 in
// one pass and the tiles read that, rather than every tile re-decoding
// the codes; the scratch is shared across a block's GEMMs because they
// are serial and Metal tracks the write-after-read.
bool
MetalQwenImage21Transformer::gemm_mma_(ComputeEncoder& enc,
                                       const SharedBuffer& xin,
                                       std::size_t xe, const QWeight& w,
                                       const SharedBuffer& y, std::size_t ye,
                                       int M, int N, int K) const
{
  // Only where the hardware has matrix cores, where M amortizes the
  // 128-row tile, and where N is not degenerate. The timestep and
  // modulation GEMMs are M=2, which is exactly the shape the tile is
  // wrong for -- they stay on steel and cost nothing either way.
  if (!_use_mma2 || N < 16) { return false; }
  // And decline a shape whose operands would not survive the tiles'
  // 32-bit addressing: past 2^31 BYTES on ANY operand the mma tiles
  // stop storing, SILENTLY. Declining rather than banding is right
  // here: the steel path the caller falls back to is int64 and
  // therefore correct, and this line is not reachable at any
  // resolution this model can allocate -- K peaks at the ff-down's
  // 12288, which puts the limit at 87381 joint rows against the 4160 a
  // 1024^2 image has. See shared/mma-tile.h.
  if (M > mma_row_band(N, K)) { return false; }
  // THE FAST TIER's GEMM (a weight held in its layout), at the same
  // floor; below it the weight dequantizes like a signed one.
  if (_i8 && !_i8_hold && w.quantized && w.gc > 0 &&
      _i8->fast_accepts(M, N, K)) {
    const SharedBuffer* c = nullptr;
    const SharedBuffer* cs = nullptr;
    if (fast_operand_(enc, w, &c, &cs) &&
        _i8->gemm_fast(enc, xin, xe, *c, *cs, w.gc, SharedBuffer{}, y, ye,
                       M, N, K)) {
      return true;
    }
  }
  // A signed weight's int8 GEMM, before the matmul2d tile's row gate:
  // its floor is the int8 route's own (I8GemmContext::signed_accepts --
  // 1024 rows, or lower by VPIPE_I8_SIGNED_MIN_M, which it then beats
  // the dequant + matmul2d below at).
  if (_i8 && !_i8_hold && w.quantized && w.sgn &&
      _i8->gemm_signed(enc, xin, xe, w.codes, w.scales, w.qbias, w.bits, y,
                       ye, M, N, K)) {
    return true;
  }
  if (M < _mma_min_m) { return false; }

  const SharedBuffer* wdense = nullptr;
  if (w.quantized && (w.sgn || w.gc > 0)) {
    QWeight view;
    if (signed_dense_(enc, w, view, N, K) == nullptr) { return false; }
    wdense = &_w_deq;
  } else if (w.quantized) {
    const metal_compute::ComputeFunction& dq =
        (w.bits == 8) ? _fn_dequant8 : _fn_dequant4;
    if (!dq.valid()) { return false; }
    const std::size_t need = (std::size_t)N * K * 2;   // bf16
    if (_w_deq.empty() || _w_deq.byte_size() < need) {
      _w_deq = _mc->make_shared_buffer(need);
      if (_w_deq.empty()) { return false; }
    }
    // One thread per packed u32 word: w4 has 8 nibbles to a word and w8
    // four bytes, so K/8 and K/4 respectively.
    enc.set_function(dq);
    enc.set_buffer(0, w.codes); enc.set_buffer(1, w.scales);
    enc.set_buffer(2, w.qbias); enc.set_buffer(3, _w_deq);
    enc.set_constant(4, K); enc.set_constant(5, N);
    const unsigned words = (unsigned)(w.bits == 8 ? (K / 4) : (K / 8));
    enc.dispatch({words, (unsigned)N, 1}, {64, 1, 1});
    wdense = &_w_deq;
  } else {
    wdense = &w.w;
  }

  // Accelerated mode, from the SAME dense operand the tiles below would
  // read -- so it sits after the dequant and before the tile choice,
  // and a shape it declines falls through with nothing encoded.
  if (_i8 && !_i8_hold && _i8->gemm(enc, xin, xe, *wdense, y, ye, M, N,
                                    K)) {
    return true;
  }

  // Tile by REDUCTION DEPTH, which is what decides whether the deeper
  // N-region pays for itself. This model has exactly two depths: 4096
  // for qkv / out / ff-up, and 12288 for ff-down.
  int RN = 256;                                  // TN*BN, the N per group
  const metal_compute::ComputeFunction* fn = &_fn_gemm_mma_deep;
  if (K < 6144) {
    fn = &_fn_gemm_mma; RN = 128;
  } else if (K < 12288 && _fn_gemm_mma_tn2.valid()) {
    fn = &_fn_gemm_mma_tn2; RN = 512;
  }
  if (!fn->valid()) { return false; }
  enc.set_function(*fn);
  enc.set_buffer(0, xin, xe * 2);
  // Bound twice: the kernel takes the weight as both operands of its
  // biasless form.
  enc.set_buffer(1, *wdense); enc.set_buffer(2, *wdense);
  enc.set_buffer(3, y, ye * 2);
  enc.set_constant(4, K); enc.set_constant(5, N); enc.set_constant(6, M);
  enc.set_constant(7, 0);
  enc.dispatch({(unsigned)(((N + RN - 1) / RN) * 256),
                (unsigned)((M + 127) / 128), 1}, {256, 1, 1});
  return true;
}

// ---- the ANE tier ---------------------------------------------------
//
// The feed-forward is row-independent, so the ANE takes the LAST rows of
// a block's feed-forward and the GPU the head rows, concurrently. Exact:
// the two compute the same function over disjoint rows of the same
// tensors, so there is no seam to blend.
//
// The choreography is the family's, and its order is load-bearing --
// stage under the attention, commit, drain, START THE ANE, then encode
// the GPU's rows. Starting it after the GPU's gate/up were encoded
// leaves only the down projection to hide behind.
int
MetalQwenImage21Transformer::ane_chunk_rows() noexcept
{
  return AneFeedForward::chunk_rows("VPIPE_QWEN_IMAGE21_ANE_CHUNK");
}

std::size_t
MetalQwenImage21Transformer::ane_runtime_bytes(const Config& c,
                                               int seq) noexcept
{
  std::size_t n = AneFeedForward::runtime_bytes(
      c.hidden, c.hidden * c.mlp_ratio, seq, ane_chunk_rows());
  // The q/k/v module is a second fixed unit, and it has to be booked:
  // one claimed at zero is memory CoreML holds that no plan can see.
  if (c.ane_qkv) {
    n += AneFeedForward::matmul_runtime_bytes(c.hidden, 3 * c.hidden, seq,
                                              ane_chunk_rows());
  }
  return n;
}

int
MetalQwenImage21Transformer::ane_plan_seq(int width, int height) noexcept
{
  // The joint sequence a picture implies: the /16 latent, unpatched, plus
  // a conditioning run this cannot know. 64 rows is the prompt's order
  // and is noise against the image at any size the tier is for.
  const int w = width > 0 ? width : 1024;
  const int h = height > 0 ? height : 1024;
  return (w / 16) * (h / 16) + 64;
}

bool
MetalQwenImage21Transformer::ane_setup_(int seq)
{
  if (_ane_tried) { return _ane != nullptr; }
  _ane_tried = true;
  if (_mc == nullptr || _mc->session() == nullptr || seq <= 0) {
    return false;
  }
  AneFeedForward::Options o;
  o.session = _mc->session();
  o.mc      = _mc;
  o.tag     = "qwen-image-2.1";
  o.hidden  = _cfg.hidden;
  o.ffn     = _cfg.hidden * _cfg.mlp_ratio;
  o.seq     = seq;
  o.rows    = _cfg.ane_rows;
  o.chunk   = ane_chunk_rows();
  o.int8    = _cfg.ane_int8;
  o.int8_plain = _cfg.ane_int8_plain;
  o.profile = std::getenv("VPIPE_QWEN_IMAGE21_ANE_PROFILE") != nullptr;
  _ane = AneFeedForward::create(o);
  return _ane != nullptr;
}

bool
MetalQwenImage21Transformer::ane_eligible_(int L, const Block& b) const
{
  if (_ane == nullptr) { return false; }
  const int cap = (_cfg.ane_layers > 0)
                      ? std::min(_cfg.ane_layers, _cfg.n_layers)
                      : _cfg.n_layers;
  if (L >= cap) { return false; }
  // Stageable: a dense bf16 matrix, or an affine one whose codes, scales
  // and biases are all present. The module is fp16 either way.
  auto ok = [](const QWeight& q) {
    if (q.empty()) { return false; }
    // NVFP4 has no ANE staging: such a block keeps the GPU.
    if (q.f8 == fp8::Format::kNVFP4) { return false; }
    if (!q.quantized) { return true; }
    // The fast layout is not affine: the stager cannot read it.
    return q.gc == 0 && (q.bits == 4 || q.bits == 8) && !q.scales.empty() &&
           !q.qbias.empty();
  };
  return ok(b.gate_w) && ok(b.proj_w) && ok(b.out_w);
}

void
MetalQwenImage21Transformer::ane_stage_(int L, const Block& b)
{
  if (_ane == nullptr) { return; }
  // This model keeps gate and up as SEPARATE matrices and never fuses
  // them, so each is read whole -- stride 1, offset 0. A family that
  // fuses reads one matrix twice with stride 2.
  auto src = [&](const QWeight& q) {
    AneFfnSource s;
    s.w         = &q.w;
    s.codes     = q.quantized ? &q.codes : nullptr;
    s.scales    = q.quantized ? &q.scales : nullptr;
    s.qbias     = q.quantized ? &q.qbias : nullptr;
    s.quantized = q.quantized;
    s.bits      = q.quantized ? q.bits : 0;
    s.stride    = 1;
    s.offset    = 0;
    fp8_source_(q, s);
    return s;
  };
  // The adapters MERGED into the staged rows, or the ANE's rows would
  // run the base model while the GPU's run the adapted one -- which
  // reads as the adapter at part strength, not as an error.
  auto with = [&](AneFfnSource s, lora::Factors BlockLora::* which) {
    lora_deltas_(lora_blk_(L, which), s);
    return s;
  };
  _ane->stage(L, with(src(b.gate_w), &BlockLora::gate),
              with(src(b.proj_w), &BlockLora::proj),
              with(src(b.out_w), &BlockLora::out), _quant_group);
}

// THE q/k/v TIER: one matmul module, hidden -> 3*hidden, whose single
// weight slot holds q, k and v stacked by rows, and whose output
// COLUMNS scatter straight into qb / kb / vb -- so the three stay the
// separate matrices this model keeps, and nothing is fused on the GPU
// side to feed it. Same row split, balancer and probe as the
// feed-forward's; the ANE's rows are the TAIL of the block's.
bool
MetalQwenImage21Transformer::ane_qkv_setup_(int seq)
{
  if (_ane_qkv_tried) { return _ane_qkv != nullptr; }
  _ane_qkv_tried = true;
  if (_mc == nullptr || _mc->session() == nullptr || seq <= 0) {
    return false;
  }
  AneFeedForward::Options o;
  o.session = _mc->session();
  o.mc      = _mc;
  o.tag     = "qwen-image-2.1-qkv";
  o.hidden  = _cfg.hidden;
  o.ffn     = 3 * _cfg.hidden;       // the matmul's output width
  o.seq     = seq;
  o.rows    = _cfg.ane_rows;
  o.chunk   = ane_chunk_rows();
  o.matmul  = true;
  o.int8    = _cfg.ane_int8;
  o.int8_plain = _cfg.ane_int8_plain;
  o.profile = std::getenv("VPIPE_QWEN_IMAGE21_ANE_PROFILE") != nullptr;
  _ane_qkv = AneFeedForward::create(o);
  return _ane_qkv != nullptr;
}

bool
MetalQwenImage21Transformer::ane_qkv_eligible_(int L, const Block& b) const
{
  if (_ane_qkv == nullptr) { return false; }
  const int cap = (_cfg.ane_layers > 0)
                      ? std::min(_cfg.ane_layers, _cfg.n_layers)
                      : _cfg.n_layers;
  if (L >= cap) { return false; }
  auto ok = [](const QWeight& q) {
    if (q.empty()) { return false; }
    // NVFP4 has no ANE staging: such a block keeps the GPU.
    if (q.f8 == fp8::Format::kNVFP4) { return false; }
    if (!q.quantized) { return true; }
    // The fast layout is not affine: the stager cannot read it.
    return q.gc == 0 && (q.bits == 4 || q.bits == 8) && !q.scales.empty() &&
           !q.qbias.empty();
  };
  return ok(b.qw) && ok(b.kw) && ok(b.vw);
}

void
MetalQwenImage21Transformer::ane_qkv_stage_(int L, const Block& b)
{
  if (_ane_qkv == nullptr) { return; }
  const std::size_t H = (std::size_t)_cfg.hidden;
  // Stacked along the slot's rows in the order the split scatters the
  // output columns: q, then k, then v.
  auto part = [&](const QWeight& q, std::size_t row0,
                  lora::Factors BlockLora::* which) {
    AneFfnSource s;
    s.w         = &q.w;
    s.codes     = q.quantized ? &q.codes : nullptr;
    s.scales    = q.quantized ? &q.scales : nullptr;
    s.qbias     = q.quantized ? &q.qbias : nullptr;
    s.quantized = q.quantized;
    s.bits      = q.quantized ? q.bits : 0;
    s.stride    = 1;
    s.offset    = 0;
    fp8_source_(q, s);
    lora_deltas_(lora_blk_(L, which), s);
    s.slot      = 0;
    s.slot_row  = row0;
    s.rows      = H;
    return s;
  };
  _ane_qkv->stage(L,
                  std::vector<AneFfnSource>{
                      part(b.qw, 0, &BlockLora::q),
                      part(b.kw, H, &BlockLora::k),
                      part(b.vw, 2 * H, &BlockLora::v)},
                  _quant_group);
}

// ---- runtime LoRA ---------------------------------------------------
//
// THE MODULE NAMES ARE THE CHECKPOINT'S OWN, the convention every
// published Qwen-Image-2.1 adapter uses: the base tensor's path without
// `.weight`, under an optional `transformer.` / `diffusion_model.`
// wrapper the shared reader strips, in peft (`lora_A[.default]`),
// diffusers (`lora_A.weight`) or kohya (`lora_down`) spelling. VERIFIED
// by binding Viggle's turbo (diffusers, with the modulation and the
// timestep Linears) and a peft adapter (the seven block projections)
// whole.
//
// alibaba-pai's Fun-Acc files are NOT a LoRA: their "prefused" format
// replaces norms outright and carries a different output head, which a
// factor reader would skip without a word and run a model neither the
// base nor the distillation is. Refused by name.
bool
MetalQwenImage21Transformer::bind_loras_(const std::vector<LoraSpec>& loras)
{
  if (loras.empty()) { return true; }
  if (!_lora.init(_mc, _use_mma2) || !_lora.valid()) { return false; }
  const int H = _cfg.hidden, FF = _cfg.hidden * _cfg.mlp_ratio;
  int slot = 0;
  // An adapter that is not applied still takes its slot, EMPTY, so every
  // later one keeps the index the caller gave it: a live strength is
  // addressed by that index, and closing the gap would send it to the
  // next adapter.
  auto hole = [&] {
    _lora_blk[slot].clear();
    _lora_fix[slot] = FixedLora{};
    _lora_bound[slot] = 0;
    _lora_scale[slot] = 0.0f;
    _lora_rank_prefix[slot] = _lora_rank_total;
    ++slot;
  };
  for (const LoraSpec& spec : loras) {
    if (slot >= kMaxLoraSlots || spec.path.empty()) { break; }
    std::string err;
    auto ad = lora::Adapter::open(spec.path, _mc, &err);
    auto warn = [&](const std::string& m) {
      if (_mc->session() != nullptr) {
        _mc->session()->warn(fmt("MetalQwenImage21Transformer: lora '{}' {}",
                                 spec.path, m));
      }
    };
    if (ad == nullptr) {
      warn("did not open: " + (err.empty() ? std::string("unreadable") : err));
      hole();
      continue;
    }
    {
      // By the file's own tensor names (a header read): a whole weight
      // of this model beside the factors, under any wrapper prefix.
      const auto raw = MetalLlamaWeights::open(spec.path);
      auto whole = [&](const std::string& n) {
        if (!raw.has_value()) { return false; }
        for (const char* pre : {"", "transformer.", "diffusion_model."}) {
          if (raw->has(std::string(pre) + n)) { return true; }
        }
        return false;
      };
      const bool prefused =
          ad->metadata("format").find("prefused") != std::string::npos ||
          whole("proj_out.weight") || whole("txt_in.text_norm.weight") ||
          whole(block_pre_(0) + "attn.norm_q.weight");
      if (prefused) {
        warn("is not a LoRA this family reads: it carries whole weights "
             "(norms, an output head) beside its factors -- a \"prefused\" "
             "distillation checkpoint, which would run as neither model. "
             "NOT applied");
        hole();
        continue;
      }
    }
    // resize, not assign: Factors holds SharedBuffers and is move-only.
    _lora_blk[slot].clear();
    _lora_blk[slot].resize((std::size_t)_cfg.n_layers);
    _lora_fix[slot] = FixedLora{};
    for (int L = 0; L < _cfg.n_layers; ++L) {
      const std::string p = block_pre_(L);
      BlockLora& d = _lora_blk[slot][(std::size_t)L];
      ad->bind(p + "attn.to_q", H, H, &d.q);
      ad->bind(p + "attn.to_k", H, H, &d.k);
      ad->bind(p + "attn.to_v", H, H, &d.v);
      ad->bind(p + "attn.to_out.0", H, H, &d.o);
      ad->bind(p + "img_mlp.gate_layer", FF, H, &d.gate);
      ad->bind(p + "img_mlp.proj", FF, H, &d.proj);
      ad->bind(p + "img_mlp.out", H, FF, &d.out);
    }
    FixedLora& f = _lora_fix[slot];
    ad->bind("img_in", H, _cfg.in_channels, &f.img_in);
    ad->bind("txt_in.in_layer", H, _cfg.txt_dim, &f.txt_a);
    ad->bind("txt_in.out_layer", H, H, &f.txt_b);
    ad->bind("time_text_embed.timestep_embedder.linear_1", H,
             _cfg.time_proj, &f.time_1);
    ad->bind("time_text_embed.timestep_embedder.linear_2", H, H, &f.time_2);
    ad->bind("modulation.1", 4 * H, H, &f.mod);
    ad->bind("norm_out.linear", H, H, &f.norm_out);
    ad->bind("proj_out", _cfg.out_channels, H, &f.proj_out);
    _lora_bound[slot] = ad->modules();
    _lora_scale[slot] = spec.scale;
    _lora_rank_prefix[slot] = _lora_rank_total;
    _lora_rank_total += ad->max_rank();
    if (_mc->session() != nullptr) {
      _mc->session()->log_normal(fmt("MetalQwenImage21Transformer: {}",
                                     ad->summary(spec.path, spec.scale)));
    }
    if (ad->modules() == 0) {
      // LOUD. An adapter for another model binds nothing and would
      // otherwise report success by saying nothing at all.
      warn("bound NO modules -- it is for a different model, or its names "
           "are in a convention this family does not map yet");
    }
    ++slot;
  }
  _lora_slots = slot;
  return true;
}

lora::Stack
MetalQwenImage21Transformer::lora_blk_(int L,
                                       lora::Factors BlockLora::* which) const
{
  lora::Stack st;
  for (int i = 0; i < _lora_slots; ++i) {
    const std::vector<BlockLora>& v = _lora_blk[i];
    if (L < 0 || L >= (int)v.size()) { continue; }
    // Each slot gets its OWN region of the [rows, rank] scratch --
    // sharing one would make the last writer's intermediate the thing
    // every B factor multiplies.
    st.add(v[(std::size_t)L].*which, _lora_scale[i],
           _lora_scratch_rows * (std::size_t)_lora_rank_prefix[i]);
  }
  return st;
}

lora::Stack
MetalQwenImage21Transformer::lora_fix_(lora::Factors FixedLora::* which) const
{
  lora::Stack st;
  for (int i = 0; i < _lora_slots; ++i) {
    st.add(_lora_fix[i].*which, _lora_scale[i],
           _lora_scratch_rows * (std::size_t)_lora_rank_prefix[i]);
  }
  return st;
}

void
MetalQwenImage21Transformer::set_lora_scale(int slot, float s)
{
  if (slot < 0 || slot >= kMaxLoraSlots) { return; }
  _lora_scale[slot] = s;
}

int
MetalQwenImage21Transformer::lora_modules(int slot) const
{
  if (slot < 0 || slot >= kMaxLoraSlots) { return 0; }
  return _lora_bound[slot];
}

std::string
MetalQwenImage21Transformer::block_module(int L, const std::string& leaf)
{
  return block_pre_(L) + leaf;
}

void
MetalQwenImage21Transformer::release_live_lora(int slot)
{
  if (slot < 0 || slot >= kMaxLoraSlots || slot >= _lora_slots) { return; }
  _lora_blk[slot].clear();
  _lora_fix[slot] = FixedLora{};
  _lora_bound[slot] = 0;
  _lora_scale[slot] = 0.0f;
  if (slot == _lora_slots - 1) {
    _lora_rank_total = _lora_rank_prefix[slot];
    _lora_slots = slot;
  }
}

// The same module walk bind_loras_ does for a file, asking a trainer
// instead. Idempotent per slot: a second call replaces the first.
int
MetalQwenImage21Transformer::bind_live_lora(int slot, const LiveLoraFn& fn)
{
  if (slot < 0 || slot >= kMaxLoraSlots || !fn) { return 0; }
  if (!_lora.valid() && !_lora.init(_mc, _use_mma2)) { return 0; }
  // A RANK's at its share's widths: q / k / v and gate / proj its rows,
  // to_out and the down projection its columns (QwenImage21Trainer::
  // split_cuts says which of the whole each is).
  const bool rank = _cfg.tp.active();
  const int H = _cfg.hidden;
  const int HI = rank ? _cfg.tp.heads() * _cfg.head_dim : H;
  const int FF = rank ? _cfg.tp.ffn() : _cfg.hidden * _cfg.mlp_ratio;
  _lora_blk[slot].clear();
  _lora_blk[slot].resize((std::size_t)_cfg.n_layers);
  _lora_fix[slot] = FixedLora{};
  int bound = 0;
  int max_rank = 0;
  auto ask = [&](const std::string& m, int n, int k, lora::Factors* f) {
    if (fn(m, n, k, f) && !f->empty()) {
      ++bound;
      max_rank = std::max(max_rank, f->rank);
    }
  };
  for (int L = 0; L < _cfg.n_layers; ++L) {
    BlockLora& d = _lora_blk[slot][(std::size_t)L];
    ask(block_module(L, "attn.to_q"), HI, H, &d.q);
    ask(block_module(L, "attn.to_k"), HI, H, &d.k);
    ask(block_module(L, "attn.to_v"), HI, H, &d.v);
    ask(block_module(L, "attn.to_out.0"), H, HI, &d.o);
    ask(block_module(L, "img_mlp.gate_layer"), FF, H, &d.gate);
    ask(block_module(L, "img_mlp.proj"), FF, H, &d.proj);
    ask(block_module(L, "img_mlp.out"), H, FF, &d.out);
  }
  FixedLora& f = _lora_fix[slot];
  ask("img_in", H, _cfg.in_channels, &f.img_in);
  ask("txt_in.in_layer", H, _cfg.txt_dim, &f.txt_a);
  ask("txt_in.out_layer", H, H, &f.txt_b);
  ask("time_text_embed.timestep_embedder.linear_1", H, _cfg.time_proj,
      &f.time_1);
  ask("time_text_embed.timestep_embedder.linear_2", H, H, &f.time_2);
  ask("modulation.1", 4 * H, H, &f.mod);
  ask("norm_out.linear", H, H, &f.norm_out);
  ask("proj_out", _cfg.out_channels, H, &f.proj_out);
  // The slot's region of the shared [rows, rank] scratch starts after
  // every slot before it; a re-bind of an existing slot keeps its place
  // only when it is the last one, which is how a trainer uses it.
  if (slot >= _lora_slots) {
    _lora_rank_prefix[slot] = _lora_rank_total;
    _lora_rank_total += max_rank;
    _lora_slots = slot + 1;
  }
  _lora_bound[slot] = bound;
  _lora_scale[slot] = 1.0f;
  return bound;
}

// One block's SHARE as tp_qw_ leaves it, off the headers: its seven
// projections at the share's rows and columns, in the layout each takes
// -- on the int8 fast / token tier (`fast`, the context load() makes
// when the tier engages) an affine share converted where its columns
// take a group (a w4 one only where Config::i8_hold_w4 holds it, else
// its pack) and a dense one quantized (a dense checkpoint's alone);
// else bf16, or an affine pack's codes, scales and biases -- and the two
// q / k norms whole.
std::size_t
MetalQwenImage21Transformer::tp_block_bytes_(const MetalLlamaWeights& src,
                                             const Config& c,
                                             const I8GemmContext* fast,
                                             const std::string& pfx)
{
  const TpShare& t = c.tp;
  const std::size_t H = (std::size_t)c.hidden;
  const std::size_t F = (std::size_t)c.hidden * (std::size_t)c.mlp_ratio;
  const std::size_t hi = (std::size_t)t.heads() * (std::size_t)c.head_dim;
  const std::size_t f = (std::size_t)t.ffn();
  const auto* q0 = src.info(pfx + "attn.to_q.scales");
  const bool pack = q0 != nullptr;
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
  return proj(pfx + "attn.to_q", H, H, hi, H) +
         proj(pfx + "attn.to_k", H, H, hi, H) +
         proj(pfx + "attn.to_v", H, H, hi, H) +
         proj(pfx + "attn.to_out.0", H, H, H, hi) +
         proj(pfx + "img_mlp.gate_layer", F, H, f, H) +
         proj(pfx + "img_mlp.proj", F, H, f, H) +
         proj(pfx + "img_mlp.out", H, F, H, f) +
         2 * (std::size_t)c.head_dim * 2;
}

std::size_t
MetalQwenImage21Transformer::tp_held_bytes(const std::string& dir,
                                          const Config& c, MetalCompute* mc,
                                          std::size_t* floor)
{
  if (floor != nullptr) { *floor = 0; }
  if (!c.tp.active() || dir.empty()) { return 0; }
  auto wts = MetalLlamaWeights::open_model(dir);
  if (!wts.has_value()) { return 0; }
  // The int8 tier as load() decides it, on a context made as it makes
  // one: no matrix cores, the accurate tier, or a pack of another group,
  // and the shares stay as cut.
  std::unique_ptr<I8GemmContext> i8;
  if (mc != nullptr && c.i8_gemm && c.i8_tier > 0 &&
      mc->supports_matrix_cores() &&
      std::getenv("VPIPE_QWEN_IMAGE21_NO_MMA2") == nullptr) {
    i8 = std::make_unique<I8GemmContext>(mc, true, /*bf16=*/true);
    i8->set_tier(c.i8_tier >= 2   ? I8GemmContext::Tier::kToken
                 : c.i8_tier == 1 ? I8GemmContext::Tier::kFast
                                  : I8GemmContext::Tier::kAccurate);
    i8->set_token_rotation(c.i8_tier == 2);
    if (!i8->enabled() || i8->fast_group(c.hidden) <= 0) { i8.reset(); }
  }
  if (i8 != nullptr) {
    const auto* si = wts->info(block_pre_(0) + "attn.to_q.scales");
    if (si != nullptr && si->shape.size() == 2 && si->shape[1] > 0 &&
        c.hidden / (int)si->shape[1] != 64) {
      i8.reset();
    }
  }
  // The trunk: every tensor outside the blocks, bf16 (narrowed from F32
  // or F16) or a pack's codes as stored.
  std::size_t trunk = 0;
  for (const std::string& nm : wts->tensor_names()) {
    if (nm.rfind("transformer_blocks.", 0) == 0) { continue; }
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
    const std::size_t b = tp_block_bytes_(*wts, c, i8.get(), block_pre_(L));
    held += b;
    widest = std::max(widest, b);
  }
  if (floor != nullptr) { *floor = trunk + 2 * widest; }
  return held;
}

std::size_t
MetalQwenImage21Transformer::checkpoint_block_bytes_() const
{
  if (_ws == nullptr) { return 0; }
  // A RANK keeps its share of a block, in its tier's layout.
  if (_cfg.tp.active()) {
    return tp_block_bytes_(_ws->src(), _cfg, _fast ? _i8.get() : nullptr,
                           block_pre_(0));
  }
  const MetalLlamaWeights& w = _ws->src();
  const std::string pre = block_pre_(0);
  std::size_t n = 0;
  for (const std::string& nm : w.tensor_names()) {
    if (nm.rfind(pre, 0) != 0) { continue; }
    const auto* ti = w.info(nm);
    if (ti != nullptr) { n += (std::size_t)ti->nbytes; }
  }
  return n;
}

void
MetalQwenImage21Transformer::set_residency_schedule(int steps)
{
  const std::size_t blk = checkpoint_block_bytes_();
  _wire_block_hint = blk;
  _wire.new_run();
  _resid.set_schedule(steps, _cfg.n_layers, blk, _wire.on(),
                      _mc != nullptr ? _mc->memory_budget()
                                     : metal_compute::MetalCompute::
                                           MemoryBudget{});
}

std::size_t
MetalQwenImage21Transformer::release_resident_blocks(std::size_t bytes)
{
  const std::size_t freed = _resid.release(bytes, [this]() -> std::size_t {
    return evict_tail_block_();
  });
  if (freed > 0 && _mc != nullptr && _mc->session() != nullptr) {
    _mc->session()->log_debug(fmt(
        "MetalQwenImage21Transformer: released {} MB of resident blocks "
        "({} left)", freed >> 20, _resid.count()));
  }
  return freed;
}

std::uint64_t
MetalQwenImage21Transformer::resident_bytes() const
{
  std::uint64_t n = qw_bytes_(_img_in) + qw_bytes_(_txt_in_a) +
                    qw_bytes_(_txt_in_b) + _txt_norm.byte_size() +
                    qw_bytes_(_time_1) + qw_bytes_(_time_2) +
                    qw_bytes_(_mod) + qw_bytes_(_norm_out) +
                    qw_bytes_(_proj_out);
  // `_blocks` IS the answer in both modes, and adding the residency
  // ledger to it would double every promoted block. Preloaded, it holds
  // the whole stack and `_resid` is empty; streaming, it holds exactly
  // what residency promoted -- which is the same set `_resid.bytes()`
  // tallies, counted from the buffers instead of from the ledger.
  for (const Block& b : _blocks) { n += block_bytes_(b); }
  // And the slot pair while it exists: it stays allocated beside every
  // promoted block, and a holding taken without it dropped two blocks
  // from both ledgers once the promoted set passed the floor.
  n += _slots.held_bytes();
  return n;
}

void
MetalQwenImage21Transformer::release_forward_scratch()
{
  _w_deq = {};
  if (_i8) { _i8->release_scratch(); }
}

std::size_t
MetalQwenImage21Transformer::forward_scratch_bytes(const Config& c,
                                                   int img_rows, int txt_rows,
                                                   bool cfg, bool packed,
                                                   bool matrix_cores,
                                                   std::size_t widen)
{
  // Mirrors forward(): every buffer is made up front and held to its
  // return, beside what it keeps between forwards, so the sum IS the
  // peak. Per forward at the joint J = image + prompt rows: ten [J, H]
  // planes (jh, tmp, q / k / v, their head-major copies -- made on the
  // token-major path too -- ao, af), the [J, FF] gate / up / product, the
  // f32 rotary pair, and on a full step img_in's [img, H] and txt_in's
  // three. Held: the prompt's K / V for every block, one cache per CFG
  // branch (all that guidance doubles); a pack's dense stand-in; the
  // int8 context; Sage's int8 Q / K and Sol's routing scratch. A pack's
  // stand-in and an FP8 / NVFP4 weight's widening are one scratch
  // (_w_deq), grown to the larger.
  //
  // A RANK's (c.tp) head planes and prompt K / V are its heads' width,
  // its feed-forward its rows', and it holds its EXCHANGE BUFFERS -- a
  // partial and the others' sum a lane, at the widest band of the joint
  // rows (tp_row_bands; four lanes banded, one whole).
  const bool rank = c.tp.active();
  const std::size_t I = img_rows > 0 ? (std::size_t)img_rows : 0;
  const std::size_t T = txt_rows > 0 ? (std::size_t)txt_rows : 0;
  const std::size_t J = I + T;
  const std::size_t H = (std::size_t)c.hidden;
  const std::size_t F = rank ? (std::size_t)c.tp.ffn()
                             : H * (std::size_t)c.mlp_ratio;
  const std::size_t Hd = (std::size_t)c.head_dim;
  const int nh = rank ? c.tp.heads() : c.n_heads;
  const std::size_t HI = (std::size_t)nh * Hd;
  const std::size_t L = (std::size_t)c.n_layers;
  std::size_t n = J * H * 2 * 2 + J * HI * 2 * 8 + J * F * 2 * 3 +
                  I * H * 2 + T * (std::size_t)c.txt_dim * 2 +
                  T * H * 2 * 2 + J * Hd * 4 * 2;
  if (c.causal_condition) { n += (cfg ? 2u : 1u) * L * 2 * T * HI * 2; }
  n += std::max(packed ? F * H * 2 : (std::size_t)0, widen);
  if (rank && J > 0) {
    const auto bands = tp_row_bands((int)J, tp_band_floor(c.tp));
    std::size_t widest = 0;
    for (const auto& bd : bands) {
      widest = std::max(widest, (std::size_t)bd.second);
    }
    n += (bands.size() > 1 ? 4u : 1u) * 2 * widest * H * 2;
  }
  if (!matrix_cores) { return n; }
  if (c.i8_gemm) {
    n += I8GemmContext::forward_bytes_bound((int)J, (int)F, (int)F, (int)H,
                                            c.i8_tier == 0);
  }
  if (c.sage.enabled) {
    n += MetalSageAttention::scratch_bytes(nh, nh, (int)I, (int)J,
                                           c.head_dim, 64, 32, c.sage.pv8);
  }
  if (c.sol.enabled) {
    n += MetalSolAttention::scratch_bytes(nh, (int)J, c.head_dim,
                                          c.sol.key_block, /*nax=*/true);
  }
  return n;
}

}  // namespace genai
}  // namespace vpipe
