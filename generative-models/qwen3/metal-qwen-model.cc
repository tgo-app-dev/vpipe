#include "generative-models/qwen3/metal-qwen-model.h"
#include "generative-models/shared/fp8-expand.h"
#include "generative-models/shared/fp8-layout.h"
#include "generative-models/shared/fp8.h"
#include "generative-models/shared/ggml-blocks.h"
#include "generative-models/shared/gguf-convert.h"
#include "generative-models/shared/gguf-qwen4exp.h"
#include "generative-models/shared/nvfp4.h"

#include "generative-models/lm-run-memory.h"
#include "generative-models/qwen3/metal-qwen-raw-layers.h"

#include "generative-models/llama3/metal-llama-weights.h"
#include "generative-models/weight-set.h"
#include "generative-models/model-loader.h"
#include "interfaces/session-services-intf.h"
#include "generative-models/generative-model-manager.h"
#include "generative-models/gpu-host-handshake.h"
#include "generative-models/lm-memory-limit.h"
#include "generative-models/moe-expert-cache.h"
#include "generative-models/safetensors-ranges.h"
#include "generative-models/shared/wired-pool.h"
#include "generative-models/shared/dflash-drafter.h"
#include "generative-models/shared/i8-gemm.h"
#include "generative-models/shared/mma-tile.h"
#include "generative-models/shared/stream-sizing.h"
#include "generative-models/shared/tuned-answers.h"
#include "apple-silicon/metal-compute/wire-on-alloc.h"
#include "apple-silicon/metal-compute/command-stream.h"
#include "apple-silicon/metal-compute/compute-encoder.h"
#include "apple-silicon/metal-compute/event.h"
#include "apple-silicon/metal-compute/metal-compute.h"
#include "common/memory-owner.h"
#include "common/flex-bag.h"
#include "common/vpipe-format.h"
#include "interfaces/session-context-intf.h"

#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <limits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <atomic>
#include <thread>

namespace vpipe::genai {

std::string hc_load_profile_take();   // metal-qwen-hc.cc
void hc_load_scratch_release();       // metal-qwen-hc.cc

using metal_compute::ComputeEncoder;
using metal_compute::SharedBuffer;

// The DFlash drafter's view of this model: its token embedding and its
// output head, encoded into the drafter's (= the verify's) encoder.
class MetalQwenModel::DFlashHooks final : public DFlashTarget {
public:
  explicit DFlashHooks(MetalQwenModel* m) : _m(m) {}
  int hidden() const override { return _m->_cfg.hidden; }
  int vocab() const override { return _m->_cfg.vocab; }

  void encode_embed(ComputeEncoder& enc, const SharedBuffer& ids,
                    std::size_t ids_off, const SharedBuffer& out,
                    int n) override
  {
    _m->encode_embed_ids_(enc, ids, ids_off, out, n);
  }

  void encode_head(ComputeEncoder& enc, const SharedBuffer& x,
                   std::size_t x_off, const SharedBuffer& logits,
                   int n) override
  {
    MetalQwenModel& m = *_m;
    // The drafter's head is part of the speculative verify (it can run
    // outside mtp_verify_chunk_ when the drafts go first on their own).
    KsScopeGuard ks_scope(m, KsScope::kVerify);
    const int H = m._cfg.hidden, V = m._cfg.vocab;
    const SharedBuffer xv = x.subview(x_off, (std::size_t)n * H * 2);
    if (m._cfg.hc() && !m._tied &&
        m.hc_nax_rows_(enc, m._lm_w, m._lm_s, m._lm_b, xv, logits, H, V,
                       n)) {
      // the forward's own head rows (hc_nax_rows_)
      return;
    }
    if (m._kquant) {
      m.kqmv_batch_(enc, m.lm_head_kqt_(), m.lm_head_kq_(), xv, logits, H,
                    V, n, V, 0);
      return;
    }
    if (m._dense || m._dense_embed) {
      m.dense_gemm_(enc, m._tied ? m._embed_w : m._lm_w, xv, logits, H, V,
                    n);
      return;
    }
    const int lb = m._tied ? m._embed_bits : m._lm_bits;
    const SharedBuffer& w = m._tied ? m._embed_w : m._lm_w;
    const SharedBuffer& s = m._tied ? m._embed_s : m._lm_s;
    const SharedBuffer& b = m._tied ? m._embed_b : m._lm_b;
    if (m._cfg.hc() && hc_is_w4_(w, s, H, V)) {
      // a 4-bit pack's head, kept as stored: the forward's own GEMV rows
      m.hc_mm4_(enc, w, s, b, xv, logits, H, V, n);
      return;
    }
    if (s.empty()) {     // a head the pack left unquantized
      m.dense_gemm_(enc, w, xv, logits, H, V, n);
    } else if (!m._mixed && lb == m._cfg.quant_bits) {
      m.qmm_auto_(enc, n, w, s, b, xv, logits, H, V);
    } else {
      m.vqmm_(enc, n, w, s, b, lb, xv, logits, H, V);
    }
  }

private:
  MetalQwenModel* _m;
};

namespace {
// The rows a GGUF prefill's matrix-core expert item spans (64 or 128):
// VPIPE_QWEN_XN_NAX_ROWS, read once.
int
xn_nax_rows_()
{
  static const int v = [] {
    const char* e = std::getenv("VPIPE_QWEN_XN_NAX_ROWS");
    return e != nullptr && std::atoi(e) == 64 ? 64 : 128;
  }();
  return v;
}
// Q4_K -> affine-g32 decode/prefill repack: ON by default (lossless, faster
// decode + prefill, and net memory-NEGATIVE since the raw kq is freed after
// repack). VPIPE_QWEN_Q4K_AFFINE=0 opts out (A/B + safety hatch).
bool
q4k_affine_enabled_()
{
  const char* e = std::getenv("VPIPE_QWEN_Q4K_AFFINE");
  return e == nullptr || std::atoi(e) != 0;
}
std::size_t
numel_(const std::vector<std::int64_t>& s)
{
  std::size_t n = 1;
  for (auto d : s) { n *= (std::size_t)d; }
  return n;
}
// Length of the page-id prefix the N branches share (identical leading page
// ids -- they were all branched off one base, so the prefix pages are
// refcount-shared and byte-identical; the first private page differs per
// branch). 0 for N<2. `pgt` is the [N, max_pages, 3] int32 page-table block
// (stride pt_stride = max_pages*3); n_pages_v[i] is branch i's page count.
int
shared_prefix_pages_(const std::int32_t* pgt,
                     const std::vector<int>& n_pages_v, int N,
                     std::size_t pt_stride)
{
  if (N < 2 || pgt == nullptr) { return 0; }
  int minp = n_pages_v[0];
  for (int i = 1; i < N; ++i) {
    if (n_pages_v[(std::size_t)i] < minp) { minp = n_pages_v[(std::size_t)i]; }
  }
  int sp = 0;
  while (sp < minp) {
    const std::int32_t pid0 = pgt[(std::size_t)sp * 3 + 0];
    bool same = true;
    for (int i = 1; i < N && same; ++i) {
      if (pgt[(std::size_t)i * pt_stride + (std::size_t)sp * 3 + 0] != pid0) {
        same = false;
      }
    }
    if (!same) { break; }
    ++sp;
  }
  return sp;
}
inline float
bf16_to_f32_(std::uint16_t b)
{
  std::uint32_t bits = (std::uint32_t)b << 16;
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}
inline std::uint16_t
f32_to_bf16_(float f)
{
  std::uint32_t b;
  std::memcpy(&b, &f, sizeof(b));
  // round-to-nearest-even
  b += 0x7fffu + ((b >> 16) & 1u);
  return (std::uint16_t)(b >> 16);
}
// Read a 16-bit compute-element buffer (f16 or bf16) into f32.
inline void
read_elt_(const void* src, float* dst, std::size_t n, bool bf16)
{
  if (bf16) {
    const auto* s = static_cast<const std::uint16_t*>(src);
    for (std::size_t i = 0; i < n; ++i) { dst[i] = bf16_to_f32_(s[i]); }
  } else {
    const auto* s = static_cast<const _Float16*>(src);
    for (std::size_t i = 0; i < n; ++i) { dst[i] = (float)s[i]; }
  }
}
}  // namespace

// ---- Per-layer weight builder --------------------------------------------
// See MetalQwenModel::LayerLoad in the header for why the per-layer loader is
// an object rather than a block of lambdas inside load(): with
// Config::stream_layers a layer is built from the PREFILL, and the point of
// streaming is that it is built by the SAME code as a resident layer.
//
// Every helper below was a lambda in load(). The bodies are unchanged; the
// names they closed over (cfg / wts / wset / mc / m / bf16 / ...) are members
// bound to the same things.
struct MetalQwenModel::LayerLoad {
  LayerLoad(MetalQwenModel* mm, metal_compute::MetalCompute* c, WeightSet& ws)
      : m(mm), mc(c), wset(ws), wts(&ws.src()), cfg(mm->_cfg) {}

  MetalQwenModel* const              m;
  metal_compute::MetalCompute* const mc;
  WeightSet&                         wset;
  const MetalLlamaWeights* const     wts;
  // The model's OWN config, not the caller's: load()'s copy is a stack
  // local, and a streamed layer is built long after load() returns.
  const Config&                      cfg;

  int affine_bits(const std::string& pfx, int K) {
    const auto* wi = wts->info(pfx + ".weight");
    if (wi == nullptr || wi->shape.size() < 2 || K <= 0) { return 0; }
    return (int)((wi->shape.back() * 32) / K);
  }
  // Qwen 4-bit checkpoints store scales/biases and all the non-quantized
  // tensors (norms, conv1d, dt_bias) as BF16; our kernels want F16 (and
  // F32 for the recurrence's A_log/dt_bias). Convert at load.
  // Convert a tensor to the compute element type (f16 or bf16). In bf16
  // mode the Qwen checkpoint's BF16 scales/norms/conv pass through raw
  // (no conversion); only f32 sources are narrowed.
  const bool bf16 = cfg.use_bf16;
  SharedBuffer to_elt(const std::string& name) {
    const auto* info = wts->info(name);
    if (info == nullptr) { return gptq_dense(name); }
    if (info->dtype == "U8" && nvfp4_source(name)) {
      return nvfp4_dense(name);
    }
    // ComfyUI's int8 (a record, a scale a row) and FP8, plain or scaled
    // -- an NVFP4 checkpoint's token table in a ComfyUI file is int8.
    if (info->dtype == "I8" || info->dtype == "U8" ||
        fp8::format_of(info->dtype) != fp8::Format::kNone) {
      const std::size_t n = numel_(info->shape);
      std::vector<float> f(n);
      if (!fp8::decode_tensor_f32(*wts, name, f.data(), n, nullptr)) {
        return {};
      }
      SharedBuffer out = mc->make_shared_buffer(n * 2);
      if (out.empty()) { return {}; }
      auto* o = static_cast<std::uint16_t*>(out.contents());
      for (std::size_t i = 0; i < n; ++i) { o[i] = elt_bits(f[i]); }
      return out;
    }
    const std::string want = bf16 ? "BF16" : "F16";
    // Already the compute dtype: an owned copy, uncached.
    //
    // Mapping these instead was MEASURED and rejected: load_mapped wraps
    // the WHOLE shard, so the moment one tensor is mapped the entire
    // checkpoint is resident -- and an LM still has to copy every tensor
    // whose dtype needs converting, so it pays for both. On a 4-bit
    // Qwen3.5-4B that was 3.62 -> 5.00 GB peak footprint. The DiTs map
    // profitably because they convert almost nothing; LMs do not.
    if (info->dtype == want) {
      return wset.read(name, mc, WeightSet::Residency::Copied);
    }
    // The source is consumed here and dropped, so it is read UNCACHED --
    // caching it would keep a redundant copy beside the converted one.
    SharedBuffer raw = wset.read(name, mc, WeightSet::Residency::Copied);
    if (raw.empty()) { return {}; }
    const std::size_t n = numel_(info->shape);
    SharedBuffer out = mc->make_shared_buffer(n * 2);
    auto* o = static_cast<std::uint16_t*>(out.contents());
    auto to16 = [&](float f) -> std::uint16_t {
      if (bf16) { return f32_to_bf16_(f); }
      _Float16 h = (_Float16)f; std::uint16_t b; std::memcpy(&b, &h, 2); return b;
    };
    if (info->dtype == "BF16") {
      const auto* s = static_cast<const std::uint16_t*>(raw.contents());
      for (std::size_t i = 0; i < n; ++i) { o[i] = to16(bf16_to_f32_(s[i])); }
    } else if (info->dtype == "F16") {
      const auto* s = static_cast<const _Float16*>(raw.contents());
      for (std::size_t i = 0; i < n; ++i) { o[i] = to16((float)s[i]); }
    } else if (info->dtype == "F32") {
      const auto* s = static_cast<const float*>(raw.contents());
      for (std::size_t i = 0; i < n; ++i) { o[i] = to16(s[i]); }
    } else {
      return {};
    }
    return out;
  }
  // Alias: all callers want the compute element type.
  SharedBuffer to_f16(const std::string& name) { return to_elt(name); }
  // ---- NVFP4 ----------------------------------------------------------
  // <base>.weight U8 [N, K/2] + .weight_scale F8_E4M3 block scales +
  // .weight_scale_2 F32 [], in ModelOpt's spelling or ComfyUI's (high
  // nibble first, scales swizzled), an AWQ .pre_quant_scale [K] beside
  // it or not (shared/fp8.h; generative-models/shared/nvfp4.h). Read
  // whole and uncached, normalized to ModelOpt's layout: consumed into
  // the served super-blocks or, on the dense path, the compute dtype.
  static std::string nvfp4_base(const std::string& name) {
    static constexpr std::string_view kW = ".weight";
    if (name.size() <= kW.size() ||
        name.compare(name.size() - kW.size(), kW.size(), kW) != 0) {
      return {};
    }
    return name.substr(0, name.size() - kW.size());
  }
  bool nvfp4_weight(const std::string& name, fp8::Weight* x) const {
    if (nvfp4_base(name).empty()) { return false; }
    const auto* wi = wts->info(name);
    if (wi == nullptr || wi->dtype != "U8") { return false; }
    fp8::Weight w;
    if (!fp8::resolve(*wts, name, &w, nullptr, /*int8=*/false,
                      /*nvfp4=*/true) ||
        w.format != fp8::Format::kNVFP4) {
      return false;
    }
    if (x != nullptr) { *x = w; }
    return true;
  }
  bool nvfp4_source(const std::string& name) const {
    return nvfp4_weight(name, nullptr);
  }
  // Its AWQ pre_quant_scale, one f32 a column; empty when it has none.
  std::vector<float> nvfp4_pre_quant(const std::string& name) const {
    fp8::Weight x;
    std::vector<float> v;
    if (!nvfp4_weight(name, &x) || x.pre_quant.empty()) { return v; }
    const auto* pi = wts->info(x.pre_quant);
    std::size_t n = 1;
    for (auto d : pi->shape) { n *= (std::size_t)d; }
    fp8::Weight as_scale;
    as_scale.scale = x.pre_quant;
    as_scale.per_row = true;
    if (!fp8::read_scale(*wts, as_scale, n, &v, nullptr)) { v.clear(); }
    return v;
  }
  bool nvfp4_read(const std::string& name, int* N, int* K,
                  std::vector<std::uint8_t>* codes,
                  std::vector<std::uint8_t>* scales, float* g) const {
    fp8::Weight x;
    if (!nvfp4_weight(name, &x)) { return false; }
    const auto* wi = wts->info(name);
    const auto* si = wts->info(x.s_rel);
    if (wi->shape.size() != 2 || si == nullptr) { return false; }
    *N = (int)wi->shape[0];
    *K = (int)wi->shape[1] * 2;
    if (*K % nvfp4::kBlock != 0) { return false; }
    const int B = *K / nvfp4::kBlock;
    codes->resize((std::size_t)*N * (*K / 2));
    std::vector<std::uint8_t> stored((std::size_t)si->nbytes);
    std::vector<float> g2;
    if (!wts->pread_into(name, codes->data(), codes->size(), true) ||
        !wts->pread_into(x.s_rel, stored.data(), stored.size(), true) ||
        !fp8::read_scale(*wts, x, 1, &g2, nullptr) || g2.size() != 1) {
      return false;
    }
    *g = g2[0];
    // ComfyUI's even column is the HIGH nibble; ModelOpt's the low.
    if (x.nibble_hi) {
      for (auto& b : *codes) { b = (std::uint8_t)(b << 4 | b >> 4); }
    }
    scales->resize((std::size_t)*N * B);
    for (int r = 0; r < *N; ++r) {
      for (int b = 0; b < B; ++b) {
        const std::size_t at = fp8::nvfp4_scale_index(
            (std::size_t)r, (std::size_t)b, (std::size_t)B, x.swizzled);
        if (at >= stored.size()) { return false; }
        (*scales)[(std::size_t)r * B + b] = stored[at];
      }
    }
    return true;
  }
  // Its served form (KQ::kNVFP4); empty, said, when K is no multiple of
  // the super-block. `row_mul` (N values, or null): each row's
  // super-block scales multiplied by it -- the next projection's AWQ
  // scale folded into this one's output rows (load_kq_awq). A weight with
  // an AWQ scale of its OWN needs the caller to apply it to its input
  // (`own_pq`), and is refused here otherwise.
  SharedBuffer nvfp4_served(const std::string& name, int* N, int* K,
                            const float* row_mul = nullptr,
                            bool own_pq = false) {
    std::vector<std::uint8_t> codes, scales;
    float g = 0.0f;
    if (!nvfp4_read(name, N, K, &codes, &scales, &g)) { return {}; }
    if (!own_pq && !nvfp4_pre_quant(name).empty()) {
      if (const SessionContextIntf* s = mc->session()) {
        s->warn(fmt("[qwen] NVFP4 '{}' carries an AWQ pre_quant_scale "
                    "this projection cannot take -- not served", name));
      }
      return {};
    }
    if (*K % nvfp4::kSuper != 0) {
      if (const SessionContextIntf* s = mc->session()) {
        s->warn(fmt("[qwen] NVFP4 '{}': {} inputs, not a multiple of {} -- "
                    "not served natively", name, *K, nvfp4::kSuper));
      }
      return {};
    }
    SharedBuffer out = mc->make_shared_buffer(nvfp4::served_bytes(*N, *K));
    if (out.empty() ||
        !nvfp4::pack(codes.data(), scales.data(), g, *N, *K,
                     static_cast<std::uint8_t*>(out.contents()))) {
      return {};
    }
    if (row_mul != nullptr) {
      auto* o = static_cast<std::uint8_t*>(out.contents());
      const int supers = *K / nvfp4::kSuper;
      for (int n = 0; n < *N; ++n) {
        const float gg = g * row_mul[n];
        for (int sb = 0; sb < supers; ++sb) {
          std::memcpy(o + ((std::size_t)n * supers + sb) * nvfp4::kSuperBytes,
                      &gg, 4);
        }
      }
    }
    return out;
  }
  // Dequantized to the compute dtype [N, K], its AWQ scale folded in (the
  // dense path's reference; VPIPE_NVFP4_DENSE). Empty when `name` is no
  // NVFP4 weight.
  SharedBuffer nvfp4_dense(const std::string& name) {
    const std::size_t n = fp8::logical_numel(*wts, name);
    std::vector<float> f(n);
    if (n == 0 || !fp8::decode_tensor_f32(*wts, name, f.data(), n, nullptr)) {
      return {};
    }
    SharedBuffer out = mc->make_shared_buffer(n * 2);
    if (out.empty()) { return {}; }
    auto* o = static_cast<std::uint16_t*>(out.contents());
    for (std::size_t i = 0; i < n; ++i) { o[i] = elt_bits(f[i]); }
    return out;
  }
  // ---- GPTQ int4 (fishaudio/drama-3-int4) ----------------------------
  // <base>.qweight I32 [K/8, N] -- value k at bits 4(k%8) of word k/8,
  // offset 8 -- and .scales F16 [K/128, N]: symmetric, no act order (a
  // dense one also carries qzeros, all 8, and g_idx = k/128, which are
  // checked). The layout the checkpoint's quantize.py writes. Read whole,
  // uncached: it is consumed into the model's own layout.
  static constexpr int kGptqGroup = 128;
  bool gptq_read(const std::string& base, int* N, int* K,
                 std::vector<std::uint32_t>* qw,
                 std::vector<_Float16>* sc) const {
    const auto* qi = wts->info(base + ".qweight");
    const auto* si = wts->info(base + ".scales");
    if (qi == nullptr || si == nullptr || qi->dtype != "I32" ||
        si->dtype != "F16" || qi->shape.size() != 2 ||
        si->shape.size() != 2) {
      return false;
    }
    *K = (int)qi->shape[0] * 8;
    *N = (int)qi->shape[1];
    if (*K % kGptqGroup != 0 || si->shape[0] != *K / kGptqGroup ||
        si->shape[1] != *N) {
      return false;
    }
    qw->resize((std::size_t)*K / 8 * *N);
    sc->resize((std::size_t)*K / kGptqGroup * *N);
    return wts->pread_into(base + ".qweight", qw->data(), qw->size() * 4,
                           /*uncached=*/true) &&
           wts->pread_into(base + ".scales", sc->data(), sc->size() * 2,
                           /*uncached=*/true);
  }
  std::uint16_t elt_bits(float f) const {
    if (bf16) { return f32_to_bf16_(f); }
    _Float16 h = (_Float16)f;
    std::uint16_t b;
    std::memcpy(&b, &h, 2);
    return b;
  }
  // A dense GPTQ projection asked for as <base>.weight: dequantized to the
  // compute dtype [N, K] (w = s (q - 8); exact but for one rounding of the
  // product). Empty when `name` is no such tensor.
  SharedBuffer gptq_dense(const std::string& name) {
    static constexpr std::string_view kW = ".weight";
    if (name.size() <= kW.size() ||
        name.compare(name.size() - kW.size(), kW.size(), kW) != 0) {
      return {};
    }
    const std::string base = name.substr(0, name.size() - kW.size());
    if (wts->info(base + ".qweight") == nullptr) { return {}; }
    int N = 0, K = 0;
    std::vector<std::uint32_t> qw;
    std::vector<_Float16> sc;
    if (!gptq_read(base, &N, &K, &qw, &sc)) { return {}; }
    if (const auto* zi = wts->info(base + ".qzeros")) {
      std::vector<std::uint32_t> z(numel_(zi->shape));
      if (zi->dtype != "I32" ||
          !wts->pread_into(base + ".qzeros", z.data(), z.size() * 4, true)) {
        return {};
      }
      for (std::uint32_t v : z) {
        if (v != 0x88888888u) { return {}; }     // symmetric: every zero 8
      }
    }
    if (const auto* gi = wts->info(base + ".g_idx")) {
      std::vector<std::int32_t> g(numel_(gi->shape));
      if (gi->dtype != "I32" || (int)g.size() != K ||
          !wts->pread_into(base + ".g_idx", g.data(), g.size() * 4, true)) {
        return {};
      }
      for (int k = 0; k < K; ++k) {
        if (g[(std::size_t)k] != k / kGptqGroup) { return {}; }  // no act order
      }
    }
    SharedBuffer out = mc->make_shared_buffer((std::size_t)N * K * 2);
    if (out.empty()) { return {}; }
    auto* o = static_cast<std::uint16_t*>(out.contents());
    for (int j = 0; j < K / 8; ++j) {
      const std::uint32_t* row = qw.data() + (std::size_t)j * N;
      for (int n = 0; n < N; ++n) {
        const float s =
            (float)sc[(std::size_t)(j * 8 / kGptqGroup) * N + n];
        const std::uint32_t w = row[n];
        for (int b = 0; b < 8; ++b) {
          const int q = (int)((w >> (4 * b)) & 0xF) - 8;
          o[(std::size_t)n * K + j * 8 + b] = elt_bits(s * (float)q);
        }
      }
    }
    return out;
  }
  // One layer's GPTQ int4 routed experts into the affine w4 group-64 slabs
  // the MoE kernels read (as an MLX 4-bit MoE's): codes [N, K/8] -- the
  // words transposed, the nibble order already MLX's -- and per 64 a scale
  // (each 128-group's, twice) and a bias -8 s. EXACT but for the f16
  // scale's rounding to the compute dtype. gate|up interleaved by row (2g
  // gate g, 2g+1 up g) into eguw/egus/egub [E, 2I, ..]; down edw/eds/edb.
  bool gptq_experts(const std::string& p, int E, int I, int H, Layer& ly) {
    const std::vector<std::size_t> pb = affine_expert_parts(I, H, 4, 4);
    SharedBuffer* bufs[6] = {&ly.eguw, &ly.egus, &ly.egub,
                             &ly.edw, &ly.eds, &ly.edb};
    for (int k = 0; k < 6; ++k) {
      *bufs[k] = mc->make_shared_buffer((std::size_t)E * pb[(std::size_t)k]);
      if (bufs[k]->empty()) { return false; }
    }
    // Experts in parallel, each thread its own (disjoint slab rows; the
    // reads are pread, the staging per thread): one thread transposing
    // 16 GB of codes was ~30 s of a load.
    std::atomic<bool> ok{true};
    auto work = [&](int t, int nt) {
      for (int e = t; e < E && ok.load(); e += nt) {
        std::uint8_t* dst[6];
        for (int k = 0; k < 6; ++k) {
          dst[k] = static_cast<std::uint8_t*>(bufs[k]->contents()) +
                   (std::size_t)e * pb[(std::size_t)k];
        }
        if (!gptq_expert(p, e, I, H, dst)) { ok = false; return; }
      }
    };
    const int nt = (int)std::clamp(std::thread::hardware_concurrency(), 1u,
                                   8u);
    std::vector<std::thread> pool;
    for (int t = 1; t < nt; ++t) { pool.emplace_back(work, t, nt); }
    work(0, nt);
    for (auto& th : pool) { th.join(); }
    if (!ok) { return false; }
    ly.eg_bits = ly.eu_bits = ly.ed_bits = 4;
    ly.moe_split = false;
    return true;
  }
  // One affine expert's bytes in each of its six parts (the MLX MoE
  // layout, gate|up interleaved): gate|up codes [2I, H*gb/32] u32, their
  // scales and biases [2I, H/g] (the compute dtype), down codes [H,
  // I*db/32], scales and biases [H, I/g]; g the group (64, or 32 in
  // Qwen3.8-Flash-Next's MLX 4-bit packs).
  static std::vector<std::size_t> affine_expert_parts(int I, int H, int gb,
                                                      int db, int g = 64) {
    return {(std::size_t)2 * I * H * gb / 8, (std::size_t)2 * I * (H / g) * 2,
            (std::size_t)2 * I * (H / g) * 2, (std::size_t)H * I * db / 8,
            (std::size_t)H * (I / g) * 2, (std::size_t)H * (I / g) * 2};
  }
  // The tensors an expert is read from, fetched: ONE read through `rr`
  // when they lie together in a shard (as a checkpoint written in name
  // order keeps an expert's), else each with pread_into. `src[i]` points
  // at names[i]'s bytes, in the thread's own staging.
  bool fetch_(const SafetensorsRanges* rr,
              const std::vector<std::string>& names,
              std::vector<const std::uint8_t*>& src) const {
    thread_local std::vector<std::uint8_t> stage;
    thread_local std::vector<std::vector<std::uint8_t>> each;
    if (rr != nullptr && rr->read_together(names, stage, src)) { return true; }
    each.resize(names.size());
    src.resize(names.size());
    for (std::size_t i = 0; i < names.size(); ++i) {
      const auto* ti = wts->info(names[i]);
      if (ti == nullptr) { return false; }
      if (each[i].size() < ti->nbytes) { each[i].resize(ti->nbytes); }
      if (!wts->pread_into(names[i], each[i].data(), ti->nbytes,
                           /*uncached=*/true)) {
        return false;
      }
      src[i] = each[i].data();
    }
    return true;
  }
  // GPTQ expert `e` of the layer at `p` into its six affine parts.
  // Thread-safe (scratch per thread).
  bool gptq_expert(const std::string& p, int e, int I, int H,
                   std::uint8_t* const* dst,
                   const SafetensorsRanges* rr = nullptr) const {
    const std::string ep = p + "mlp.experts." + std::to_string(e) + ".";
    const std::string proj[3] = {ep + "gate_proj", ep + "up_proj",
                                 ep + "down_proj"};
    // Shapes first: qweight I32 [K/8, N], scales F16 [K/128, N].
    const int Ns[3] = {I, I, H}, Ks[3] = {H, H, I};
    std::vector<std::string> names;
    for (int t = 0; t < 3; ++t) {
      const auto* qi = wts->info(proj[t] + ".qweight");
      const auto* si = wts->info(proj[t] + ".scales");
      if (qi == nullptr || si == nullptr || qi->dtype != "I32" ||
          si->dtype != "F16" || qi->shape.size() != 2 ||
          si->shape.size() != 2 || qi->shape[0] * 8 != Ks[t] ||
          qi->shape[1] != Ns[t] || si->shape[0] != Ks[t] / kGptqGroup ||
          si->shape[1] != Ns[t]) {
        return false;
      }
      names.push_back(proj[t] + ".qweight");
      names.push_back(proj[t] + ".scales");
    }
    std::vector<const std::uint8_t*> src;
    if (!fetch_(rr, names, src)) { return false; }
    // [N, K] of one tensor into row `r0 + stride * n` of the parts: the
    // words transposed in 32 x 32 blocks.
    auto put = [&](const std::uint32_t* qw, const _Float16* sc, int N, int K,
                   std::uint32_t* w, std::uint16_t* sp, std::uint16_t* bp,
                   int r0, int stride) {
      const std::size_t kw = (std::size_t)K / 8, kg = (std::size_t)K / 64;
      constexpr std::size_t B = 32;
      for (std::size_t j0 = 0; j0 < kw; j0 += B) {
        for (std::size_t n0 = 0; n0 < (std::size_t)N; n0 += B) {
          const std::size_t j1 = std::min(kw, j0 + B);
          const std::size_t n1 = std::min((std::size_t)N, n0 + B);
          for (std::size_t n = n0; n < n1; ++n) {
            std::uint32_t* wr =
                w + ((std::size_t)r0 + (std::size_t)stride * n) * kw;
            for (std::size_t j = j0; j < j1; ++j) {
              wr[j] = qw[j * (std::size_t)N + n];
            }
          }
        }
      }
      for (int n = 0; n < N; ++n) {
        const std::size_t r = (std::size_t)r0 + (std::size_t)stride * n;
        for (std::size_t g = 0; g < kg; ++g) {
          const float v = (float)sc[(g / 2) * (std::size_t)N + n];
          sp[r * kg + g] = elt_bits(v);
          bp[r * kg + g] = elt_bits(-8.0f * v);
        }
      }
    };
    for (int t = 0; t < 3; ++t) {
      const auto* qw = reinterpret_cast<const std::uint32_t*>(src[2 * t]);
      const auto* sc = reinterpret_cast<const _Float16*>(src[2 * t + 1]);
      const int k0 = t < 2 ? 0 : 3;
      put(qw, sc, Ns[t], Ks[t], reinterpret_cast<std::uint32_t*>(dst[k0]),
          reinterpret_cast<std::uint16_t*>(dst[k0 + 1]),
          reinterpret_cast<std::uint16_t*>(dst[k0 + 2]), t < 2 ? t : 0,
          t < 2 ? 2 : 1);
    }
    return true;
  }
  // An MLX affine expert (mlp.switch_mlp.{gate,up,down}_proj, stacked [E,
  // rows, ..]) into its six parts: expert e's rows of each stacked tensor
  // read as a RANGE, gate|up interleaved by row as interleave_moe lays a
  // layer slab out, scales and biases in the compute dtype as to_elt
  // converts them. Thread-safe (scratch per thread; `rr` is).
  // Its nine ranges are read AT ONCE (each lands in parts no other range
  // writes): a miss is then the drive's wide reads, not one stream of
  // nine -- DeepSeek-V4.1's experts read 1.47x faster so on an M5 Ultra.
  // VPIPE_QWEN_SERIAL_READS=1 reads them in turn (an A/B).
  bool affine_expert(const SafetensorsRanges& rr, const std::string& p,
                     int e, int I, int H, int gb, int db,
                     std::uint8_t* const* dst, int group = 64) const {
    const std::size_t gw = (std::size_t)H * gb / 8;          // a gate row
    const std::size_t gg = (std::size_t)H / group;           // its groups
    // A range of expert e's rows into the thread's own staging.
    auto slice = [&](const std::string& nm, std::size_t row_bytes,
                     int rows) -> const std::uint8_t* {
      thread_local std::vector<std::uint8_t> to;
      const std::size_t n = row_bytes * (std::size_t)rows;
      if (to.size() < n) { to.resize(n); }
      return rr.read(nm, (std::size_t)e * n, n, to.data()) ? to.data()
                                                           : nullptr;
    };
    // The compute dtype from a stored 16/32-bit scale (to_elt's rule).
    auto elt_rows = [&](const std::string& nm, std::size_t count,
                        int rows, std::uint16_t* out, int stride,
                        int r0) -> bool {
      const auto* ti = wts->info(nm);
      if (ti == nullptr) { return false; }
      const std::size_t esz = ti->dtype == "F32" ? 4 : 2;
      const std::uint8_t* t0 = slice(nm, count * esz, rows);
      if (t0 == nullptr) { return false; }
      for (int r = 0; r < rows; ++r) {
        std::uint16_t* o =
            out + ((std::size_t)r0 + (std::size_t)stride * r) * count;
        const std::uint8_t* src = t0 + (std::size_t)r * count * esz;
        for (std::size_t i = 0; i < count; ++i) {
          float f;
          if (ti->dtype == "F32") {
            std::memcpy(&f, src + i * 4, 4);
          } else if (ti->dtype == "BF16") {
            std::uint16_t u;
            std::memcpy(&u, src + i * 2, 2);
            f = bf16_to_f32_(u);
          } else {
            _Float16 h;
            std::memcpy(&h, src + i * 2, 2);
            f = (float)h;
          }
          o[i] = elt_bits(f);
        }
      }
      return true;
    };
    const std::string sw = p + "mlp.switch_mlp.";
    const std::size_t dwb = (std::size_t)I * db / 8;
    const std::size_t dg = (std::size_t)I / group;
    // Range j: gate (0-2) and up (3-5) codes / scales / biases, each
    // interleaved by row into the gate|up parts, then down's (6-8).
    auto range = [&](int j) -> bool {
      if (j < 6) {
        const int half = j / 3, t = j % 3;
        const std::string nm = sw + (half == 0 ? "gate_proj" : "up_proj");
        if (t == 0) {
          const std::uint8_t* t1 = slice(nm + ".weight", gw, I);
          if (t1 == nullptr) { return false; }
          for (int g = 0; g < I; ++g) {
            std::memcpy(dst[0] + ((std::size_t)2 * g + half) * gw,
                        t1 + (std::size_t)g * gw, gw);
          }
          return true;
        }
        return elt_rows(nm + (t == 1 ? ".scales" : ".biases"), gg, I,
                        reinterpret_cast<std::uint16_t*>(dst[t]), 2, half);
      }
      if (j == 6) {
        return rr.read(sw + "down_proj.weight", (std::size_t)e * H * dwb,
                       (std::size_t)H * dwb, dst[3]);
      }
      return elt_rows(sw + (j == 7 ? "down_proj.scales" : "down_proj.biases"),
                      dg, H, reinterpret_cast<std::uint16_t*>(dst[j - 3]), 1,
                      0);
    };
    static const bool kSerial =
        std::getenv("VPIPE_QWEN_SERIAL_READS") != nullptr;
    std::atomic<bool> ok{true};
    if (kSerial) {
      for (int j = 0; j < 9 && ok.load(); ++j) {
        if (!range(j)) { ok = false; }
      }
      return ok.load();
    }
    auto job = [&](std::size_t j) {
      if (!range((int)j)) { ok = false; }
    };
    auto* const jp = &job;
    dispatch_apply(9, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(std::size_t j) { (*jp)(j); });
    return ok.load();
  }
  // One layer's block-FP8 routed experts (mlp.experts.<e>.<proj>.weight,
  // E4M3 [rows, cols], + .weight_scale_inv, f32 [rows/128, cols/128]) into
  // the slabs dense_moe_gather_{swiglu,down}_fp8 read: gate|up codes with
  // their rows interleaved (2g gate g, 2g+1 up g) [E, 2I, H], down codes
  // [E, H, I]; scales per tensor, x256 (the widening's exponent offset).
  // Read straight into the slabs, UNCACHED: these are 0.75 GB a layer, 32
  // GB a model, consumed as they arrive. A cached read leaves the file's
  // pages in the page cache beside the slabs -- MEASURED on a 64 GB box, a
  // 38 GB model so loaded left ~20 GB of file cache competing with it,
  // free memory fell to a few MB, and the first prefill's allocations
  // waited on reclaim (8-10 s against 3 s).
  bool fp8_experts(const std::string& p, int E, int I, int H, Layer& ly) {
    if (I % 128 != 0 || H % 128 != 0) { return false; }
    const std::vector<std::size_t> pb = fp8_expert_parts(I, H);
    ly.eguw = mc->make_shared_buffer((std::size_t)E * pb[0]);
    ly.egus = mc->make_shared_buffer((std::size_t)E * pb[1]);
    ly.edw = mc->make_shared_buffer((std::size_t)E * pb[2]);
    ly.eds = mc->make_shared_buffer((std::size_t)E * pb[3]);
    if (ly.eguw.empty() || ly.egus.empty() || ly.edw.empty() ||
        ly.eds.empty()) {
      return false;
    }
    SharedBuffer* bufs[4] = {&ly.eguw, &ly.egus, &ly.edw, &ly.eds};
    for (int e = 0; e < E; ++e) {
      std::uint8_t* dst[4];
      for (int k = 0; k < 4; ++k) {
        dst[k] = static_cast<std::uint8_t*>(bufs[k]->contents()) +
                 (std::size_t)e * pb[(std::size_t)k];
      }
      if (!fp8_expert(p, e, I, H, dst)) { return false; }
    }
    return true;
  }
  // One FP8 expert's bytes in each of its four parts: gate|up codes [2I,
  // H], their scales [2, I/128, H/128] f32, down codes [H, I], their
  // scales [H/128, I/128] f32. A layer slab is E of these, part by part --
  // and so is an expert-cache slot.
  static std::vector<std::size_t> fp8_expert_parts(int I, int H) {
    const std::size_t IB = (std::size_t)I / 128, HB = (std::size_t)H / 128;
    return {(std::size_t)2 * I * H, 2 * IB * HB * 4, (std::size_t)H * I,
            HB * IB * 4};
  }
  // Expert `e` of the layer at prefix `p` into its four parts (dst[k]),
  // straight from the checkpoint (one read through `rr` where it can).
  // Thread-safe: the scratch is the thread's own, and the reads are.
  bool fp8_expert(const std::string& p, int e, int I, int H,
                  std::uint8_t* const* dst,
                  const SafetensorsRanges* rr = nullptr) const {
    const std::size_t IB = (std::size_t)I / 128, HB = (std::size_t)H / 128;
    const std::string ep = p + "mlp.experts." + std::to_string(e) + ".";
    const std::string proj[3] = {ep + "gate_proj", ep + "up_proj",
                                 ep + "down_proj"};
    // Codes E4M3 [rows, cols], checked for the shape the slab assumes;
    // scales F32 [rows/128, cols/128].
    const int rows[3] = {I, I, H}, cols[3] = {H, H, I};
    std::vector<std::string> names;
    for (int t = 0; t < 3; ++t) {
      const auto* wi = wts->info(proj[t] + ".weight");
      const auto* si = wts->info(proj[t] + ".weight_scale_inv");
      if (wi == nullptr || wi->dtype != "F8_E4M3" || wi->shape.size() != 2 ||
          wi->shape[0] != rows[t] || wi->shape[1] != cols[t] ||
          si == nullptr || si->dtype != "F32" ||
          numel_(si->shape) != IB * HB) {
        return false;
      }
      names.push_back(proj[t] + ".weight");
      names.push_back(proj[t] + ".weight_scale_inv");
    }
    std::vector<const std::uint8_t*> src;
    if (!fetch_(rr, names, src)) { return false; }
    auto scales = [&](const std::uint8_t* from, float* to) {
      std::memcpy(to, from, IB * HB * 4);
      for (std::size_t i = 0; i < IB * HB; ++i) { to[i] *= 256.0f; }
    };
    for (int half = 0; half < 2; ++half) {
      const std::uint8_t* codes = src[(std::size_t)2 * half];
      for (int g = 0; g < I; ++g) {
        std::memcpy(dst[0] + ((std::size_t)2 * g + half) * H,
                    codes + (std::size_t)g * H, (std::size_t)H);
      }
      scales(src[(std::size_t)2 * half + 1],
             reinterpret_cast<float*>(dst[1]) + (std::size_t)half * IB * HB);
    }
    std::memcpy(dst[2], src[4], (std::size_t)H * I);
    scales(src[5], reinterpret_cast<float*>(dst[3]));
    return true;
  }
  SharedBuffer to_f32(const std::string& name) {
    const auto* info = wts->info(name);
    if (info == nullptr) { return {}; }
    if (info->dtype == "F32") {
      return wset.read(name, mc, WeightSet::Residency::Copied);
    }
    SharedBuffer raw = wset.read(name, mc, WeightSet::Residency::Copied);
    if (raw.empty()) { return {}; }
    const std::size_t n = numel_(info->shape);
    SharedBuffer out = mc->make_shared_buffer(n * 4);
    auto* o = static_cast<float*>(out.contents());
    if (info->dtype == "BF16") {
      const auto* s = static_cast<const std::uint16_t*>(raw.contents());
      for (std::size_t i = 0; i < n; ++i) { o[i] = bf16_to_f32_(s[i]); }
    } else if (info->dtype == "F16") {
      // An all-F16 pack (prism-ml's ternary MLX pack stores A_log and
      // dt_bias so).
      const auto* s = static_cast<const _Float16*>(raw.contents());
      for (std::size_t i = 0; i < n; ++i) { o[i] = (float)s[i]; }
    } else {
      return {};
    }
    return out;
  }
  // Quantized linear: U32 weight (raw), F16 scales+biases (converted).
  bool qtri(const std::string& pfx, SharedBuffer& w, SharedBuffer& s,
            SharedBuffer& b) {
    // Raw U32 codes. Uncached: several of these are row-concatenated
    // into one fused matrix and then dropped, and a cache would hold the
    // pieces alive next to the product.
    w = wset.read(pfx + ".weight", mc, WeightSet::Residency::Copied);
    s = to_f16(pfx + ".scales");
    b = to_f16(pfx + ".biases");
    return !w.empty() && !s.empty() && !b.empty();
  }
  // Fuse several quantized projections that share the input (K = hidden)
  // into ONE [sum(N_i), K] matrix by row-concatenation -- one wide GEMM
  // replaces N separate ones (MLX issues them individually). Rows are
  // contiguous in the packed/scale/bias layout so concat is a memcpy.
  // Kc/8 u32 per weight row, Kc/64 (16-bit) per scale & bias row.
  bool fuse_q(const std::vector<std::string>& names,
              SharedBuffer& fw, SharedBuffer& fs, SharedBuffer& fb) {
    // u32 words per weight row = K * bits / 32 (4-bit: K/8, 8-bit: K/4,
    // 2-bit: K/16); 16-bit scales a row = K / group.
    const std::size_t wrow =
        (std::size_t)cfg.hidden * cfg.quant_bits / 32;
    const std::size_t grow = (std::size_t)cfg.hidden / cfg.quant_group;
    std::vector<SharedBuffer> ws, ss, bs;
    std::size_t Ntot = 0;
    for (const auto& nm : names) {
      SharedBuffer w, s, b;
      if (!qtri(nm, w, s, b)) { return false; }
      const auto* info = wts->info(nm + ".scales");   // [N, Kc/64]
      if (info == nullptr) { return false; }
      Ntot += (std::size_t)info->shape[0];
      ws.push_back(std::move(w)); ss.push_back(std::move(s));
      bs.push_back(std::move(b));
    }
    fw = mc->make_shared_buffer(Ntot * wrow * 4);
    fs = mc->make_shared_buffer(Ntot * grow * 2);
    fb = mc->make_shared_buffer(Ntot * grow * 2);
    if (fw.empty() || fs.empty() || fb.empty()) { return false; }
    std::size_t wo = 0, go = 0;
    for (std::size_t i = 0; i < ws.size(); ++i) {
      const std::size_t wn = ws[i].byte_size();
      const std::size_t gn = ss[i].byte_size();
      std::memcpy((char*)fw.contents() + wo, ws[i].contents(), wn);
      std::memcpy((char*)fs.contents() + go, ss[i].contents(), gn);
      std::memcpy((char*)fb.contents() + go, bs[i].contents(), gn);
      wo += wn; go += gn;
    }
    return true;
  }

  // Fused interleaved gate/up (row 2g=gate g, 2g+1=up g) -- same as the
  // Llama path; scales/biases are already F16 here.
  const int Kc = cfg.hidden, Fc = cfg.ffn_inner;
  const std::size_t wrow = (std::size_t)Kc * cfg.quant_bits / 32,
                    grow = (std::size_t)Kc / cfg.quant_group;
  bool interleave(const SharedBuffer& gw, const SharedBuffer& gs,
                  const SharedBuffer& gb, const SharedBuffer& uw,
                  const SharedBuffer& us, const SharedBuffer& ub,
                  SharedBuffer& ow, SharedBuffer& os,
                  SharedBuffer& ob) {
    ow = mc->make_shared_buffer((std::size_t)2 * Fc * wrow * 4);
    os = mc->make_shared_buffer((std::size_t)2 * Fc * grow * 2);
    ob = mc->make_shared_buffer((std::size_t)2 * Fc * grow * 2);
    if (ow.empty() || os.empty() || ob.empty()) { return false; }
    const auto* gwp = static_cast<const std::uint32_t*>(gw.contents());
    const auto* uwp = static_cast<const std::uint32_t*>(uw.contents());
    auto* owp = static_cast<std::uint32_t*>(ow.contents());
    const auto* gsp = static_cast<const std::uint16_t*>(gs.contents());
    const auto* usp = static_cast<const std::uint16_t*>(us.contents());
    auto* osp = static_cast<std::uint16_t*>(os.contents());
    const auto* gbp = static_cast<const std::uint16_t*>(gb.contents());
    const auto* ubp = static_cast<const std::uint16_t*>(ub.contents());
    auto* obp = static_cast<std::uint16_t*>(ob.contents());
    for (std::size_t g = 0; g < (std::size_t)Fc; ++g) {
      std::memcpy(owp + (2 * g) * wrow, gwp + g * wrow, wrow * 4);
      std::memcpy(owp + (2 * g + 1) * wrow, uwp + g * wrow, wrow * 4);
      std::memcpy(osp + (2 * g) * grow, gsp + g * grow, grow * 2);
      std::memcpy(osp + (2 * g + 1) * grow, usp + g * grow, grow * 2);
      std::memcpy(obp + (2 * g) * grow, gbp + g * grow, grow * 2);
      std::memcpy(obp + (2 * g + 1) * grow, ubp + g * grow, grow * 2);
    }
    return true;
  }

  // ---- Unquantized dense f16 loaders (raw-HF bf16 checkpoint) -------
  // Each helper narrows the raw bf16/f16 `.weight` to the compute element
  // (2 bytes/elt) and writes the SAME fused/interleaved layout the affine
  // path produces, but as a plain [N,K] f16 weight (no scales/biases). The
  // forward dispatches the dense GEMM/GEMV whenever the scales slot is empty.
  //
  // Row-concatenate several [N_i, K] f16 weights into one [sum(N_i), K]
  // matrix (q|k|v fuse, in_proj qkv|z|a|b fuse): the dense GEMM reads it as
  // one taller weight. Each row is K elements = K*2 bytes.
  bool fuse_f16(const std::vector<std::string>& names,
                SharedBuffer& out) {
    std::vector<SharedBuffer> ws;
    std::size_t total_bytes = 0;
    for (const auto& nm : names) {
      SharedBuffer w = to_f16(nm + ".weight");
      if (w.empty()) { return false; }
      total_bytes += w.byte_size();
      ws.push_back(std::move(w));
    }
    out = mc->make_shared_buffer(total_bytes);
    if (out.empty()) { return false; }
    std::size_t off = 0;
    for (auto& w : ws) {
      std::memcpy((char*)out.contents() + off, w.contents(), w.byte_size());
      off += w.byte_size();
    }
    return true;
  }
  // +1 RMSNorm fold: raw-HF Qwen stores zero-centered norm weights; the model
  // applies (1+weight) while vpipe's rms kernel multiplies by weight directly.
  // Add 1.0 to every element of a loaded f16/bf16 norm buffer. EXCLUDES the
  // gated GDN norm (linear_attn.norm, ones-init -- already absolute).
  // Dense raw-HF norm fold applies only when the checkpoint is zero-centered
  // (Qwen3.5 family). Plain-Qwen3 backbones (MOSS) use standard RMSNorm.
  const bool fold_norm_plus_one = cfg.zero_centered_norm;
  void add_one_f16(SharedBuffer& buf) {
    if (buf.empty()) { return; }
    auto* p = static_cast<std::uint16_t*>(buf.contents());
    const std::size_t n = buf.byte_size() / 2;
    for (std::size_t i = 0; i < n; ++i) {
      if (bf16) {
        p[i] = f32_to_bf16_(bf16_to_f32_(p[i]) + 1.0f);
      } else {
        _Float16 h; std::memcpy(&h, &p[i], 2);
        h = (_Float16)((float)h + 1.0f);
        std::memcpy(&p[i], &h, 2);
      }
    }
  }

  // ---- Dense f16 MoE interleave (raw-HF bf16 MoE) ------------------
  // Mirror the affine interleave/interleave_moe layouts but with plain f16
  // rows (2 bytes/elt, no scales/biases). gate|up -> [2*rows, H] interleaved
  // (row 2g=gate g, 2g+1=up g); the per-expert dense_gemv forward reads gate
  // at slab row 2g, up at 2g+1. K = cfg.hidden, each row H elements.
  const std::size_t wrowHf = (std::size_t)cfg.hidden;          // f16 elts/row
  bool interleave_w4_f16(const SharedBuffer& gw, const SharedBuffer& uw,
                         int rows, SharedBuffer& ow) {
    ow = mc->make_shared_buffer((std::size_t)2 * rows * wrowHf * 2);
    if (ow.empty() || gw.empty() || uw.empty()) { return false; }
    const auto* gp = static_cast<const std::uint16_t*>(gw.contents());
    const auto* up = static_cast<const std::uint16_t*>(uw.contents());
    auto* op = static_cast<std::uint16_t*>(ow.contents());
    for (std::size_t g = 0; g < (std::size_t)rows; ++g) {
      std::memcpy(op + (2 * g) * wrowHf, gp + g * wrowHf, wrowHf * 2);
      std::memcpy(op + (2 * g + 1) * wrowHf, up + g * wrowHf, wrowHf * 2);
    }
    return true;
  }
  // Batched-expert twin: gate/up are 3D f16 [E, rows, H]; interleave each
  // expert slab -> [E, 2*rows, H] f16. Slab e's gate rows live at
  // e*rows*wrowHf f16 elements.
  bool interleave_moe_f16(const SharedBuffer& gw, const SharedBuffer& uw,
                          int E, int rows, SharedBuffer& ow) {
    ow = mc->make_shared_buffer((std::size_t)E * 2 * rows * wrowHf * 2);
    if (ow.empty() || gw.empty() || uw.empty()) { return false; }
    const auto* gp = static_cast<const std::uint16_t*>(gw.contents());
    const auto* up = static_cast<const std::uint16_t*>(uw.contents());
    auto* op = static_cast<std::uint16_t*>(ow.contents());
    for (std::size_t e = 0; e < (std::size_t)E; ++e) {
      const std::size_t ob = e * 2 * rows * wrowHf;
      const std::size_t ib = e * rows * wrowHf;
      for (std::size_t g = 0; g < (std::size_t)rows; ++g) {
        std::memcpy(op + ob + (2 * g) * wrowHf, gp + ib + g * wrowHf,
                    wrowHf * 2);
        std::memcpy(op + ob + (2 * g + 1) * wrowHf, up + ib + g * wrowHf,
                    wrowHf * 2);
      }
    }
    return true;
  }

  // ---- MoE weight interleave (Qwen3.5-MoE) -------------------------
  // Interleave two affine [rows, H] matrices (gate, up) into one
  // [2*rows, H] (row 2g=gate g, 2g+1=up g) -- the layout the SwiGLU-fused
  // matvec/GEMM reads. K = cfg.hidden. Used for the shared expert and (slab
  // by slab) for the batched experts. The packed weight-row width depends on
  // the expert quant width `bw` (w4: H/8 u32, w8: H/4 u32); pass it in so
  // 4-bit and 8-bit experts both interleave correctly (a hardcoded w4 width
  // corrupted + under-allocated w8 slabs).
  const std::size_t growH = (std::size_t)cfg.hidden / 64;      // 32 (g64)
  bool interleave_w4(int bw, const SharedBuffer& gw,
                     const SharedBuffer& gs,
                     const SharedBuffer& gb, const SharedBuffer& uw,
                     const SharedBuffer& us, const SharedBuffer& ub,
                     int rows, SharedBuffer& ow, SharedBuffer& os,
                     SharedBuffer& ob) {
    const std::size_t wrowH = (std::size_t)cfg.hidden * bw / 32;
    ow = mc->make_shared_buffer((std::size_t)2 * rows * wrowH * 4);
    os = mc->make_shared_buffer((std::size_t)2 * rows * growH * 2);
    ob = mc->make_shared_buffer((std::size_t)2 * rows * growH * 2);
    if (ow.empty() || os.empty() || ob.empty()) { return false; }
    const auto* gwp = static_cast<const std::uint32_t*>(gw.contents());
    const auto* uwp = static_cast<const std::uint32_t*>(uw.contents());
    auto* owp = static_cast<std::uint32_t*>(ow.contents());
    const auto* gsp = static_cast<const std::uint16_t*>(gs.contents());
    const auto* usp = static_cast<const std::uint16_t*>(us.contents());
    auto* osp = static_cast<std::uint16_t*>(os.contents());
    const auto* gbp = static_cast<const std::uint16_t*>(gb.contents());
    const auto* ubp = static_cast<const std::uint16_t*>(ub.contents());
    auto* obp = static_cast<std::uint16_t*>(ob.contents());
    for (std::size_t g = 0; g < (std::size_t)rows; ++g) {
      std::memcpy(owp + (2 * g) * wrowH, gwp + g * wrowH, wrowH * 4);
      std::memcpy(owp + (2 * g + 1) * wrowH, uwp + g * wrowH, wrowH * 4);
      std::memcpy(osp + (2 * g) * growH, gsp + g * growH, growH * 2);
      std::memcpy(osp + (2 * g + 1) * growH, usp + g * growH, growH * 2);
      std::memcpy(obp + (2 * g) * growH, gbp + g * growH, growH * 2);
      std::memcpy(obp + (2 * g + 1) * growH, ubp + g * growH, growH * 2);
    }
    return true;
  }
  // Batched-expert twin: gate/up are 3D [E, rows, H]; interleave each expert
  // slab -> [E, 2*rows, H]. Slab e's gate rows live at e*rows*wrowH words.
  bool interleave_moe(int bw, const SharedBuffer& gw,
                      const SharedBuffer& gs, const SharedBuffer& gb,
                      const SharedBuffer& uw, const SharedBuffer& us,
                      const SharedBuffer& ub, int E, int rows,
                      SharedBuffer& ow, SharedBuffer& os,
                      SharedBuffer& ob) {
    const std::size_t wrowH = (std::size_t)cfg.hidden * bw / 32;
    ow = mc->make_shared_buffer((std::size_t)E * 2 * rows * wrowH * 4);
    os = mc->make_shared_buffer((std::size_t)E * 2 * rows * growH * 2);
    ob = mc->make_shared_buffer((std::size_t)E * 2 * rows * growH * 2);
    if (ow.empty() || os.empty() || ob.empty()) { return false; }
    const auto* gwp = static_cast<const std::uint32_t*>(gw.contents());
    const auto* uwp = static_cast<const std::uint32_t*>(uw.contents());
    auto* owp = static_cast<std::uint32_t*>(ow.contents());
    const auto* gsp = static_cast<const std::uint16_t*>(gs.contents());
    const auto* usp = static_cast<const std::uint16_t*>(us.contents());
    auto* osp = static_cast<std::uint16_t*>(os.contents());
    const auto* gbp = static_cast<const std::uint16_t*>(gb.contents());
    const auto* ubp = static_cast<const std::uint16_t*>(ub.contents());
    auto* obp = static_cast<std::uint16_t*>(ob.contents());
    for (std::size_t e = 0; e < (std::size_t)E; ++e) {
      const std::size_t wob = e * 2 * rows * wrowH, gob = e * 2 * rows * growH;
      const std::size_t wib = e * rows * wrowH,     gib = e * rows * growH;
      for (std::size_t g = 0; g < (std::size_t)rows; ++g) {
        std::memcpy(owp + wob + (2 * g) * wrowH,
                    gwp + wib + g * wrowH, wrowH * 4);
        std::memcpy(owp + wob + (2 * g + 1) * wrowH,
                    uwp + wib + g * wrowH, wrowH * 4);
        std::memcpy(osp + gob + (2 * g) * growH,
                    gsp + gib + g * growH, growH * 2);
        std::memcpy(osp + gob + (2 * g + 1) * growH,
                    usp + gib + g * growH, growH * 2);
        std::memcpy(obp + gob + (2 * g) * growH,
                    gbp + gib + g * growH, growH * 2);
        std::memcpy(obp + gob + (2 * g + 1) * growH,
                    ubp + gib + g * growH, growH * 2);
      }
    }
    return true;
  }

  // ---- Native k-quant (GGUF) weight loaders ------------------------
  // The .weight tensors are raw k-quant blocks (no scales/biases); the
  // dtype tag picks the family. Q4_K_M is heterogeneous, so only same-type
  // projections fuse (q+k); v / o / in_proj parts / mlp stay separate.
  static KQ kq_of(const std::string& dt) {
    if (dt == "Q4K") { return KQ::kQ4K; }
    if (dt == "Q5K") { return KQ::kQ5K; }
    if (dt == "Q6K") { return KQ::kQ6K; }
    return KQ::kNone;
  }
  // `row_mul` / `own_pq`: an NVFP4 weight's AWQ arrangement
  // (nvfp4_served).
  bool load_kq(const std::string& name, SharedBuffer& buf,
               KQ& ty, const float* row_mul = nullptr, bool own_pq = false) {
    if (nvfp4_source(name)) {
      ty = KQ::kNVFP4;
      int N = 0, K = 0;
      buf = nvfp4_served(name, &N, &K, row_mul, own_pq);
      return !buf.empty();
    }
    const auto* info = wts->info(name);
    if (info == nullptr) {
      // Required k-quant tensor absent. The GGUF converter DROPS tensors of an
      // unsupported quant type (Q2_K/Q3_K/Q4_0/Q8_0-linear/IQ*), so a missing
      // tensor here is most often exactly that. Fail loud with the name (no
      // direct stderr -- via the session, mirroring the affine-quant guard).
      if (const SessionContextIntf* s = mc->session()) {
        s->warn(fmt("[qwen] k-quant load failed: required tensor '{}' is "
                    "absent -- wrong checkpoint, or an unsupported GGUF quant "
                    "type was dropped at conversion (only Q4_K/Q5_K/Q6_K "
                    "linears are supported)", name));
      }
      return false;
    }
    ty = kq_of(info->dtype);
    if (ty == KQ::kNone) {
      if (const SessionContextIntf* s = mc->session()) {
        s->warn(fmt("[qwen] k-quant load failed: tensor '{}' has unsupported "
                    "type '{}' (only Q4_K/Q5_K/Q6_K)", name, info->dtype));
      }
      return false;
    }
    buf = wset.read(name, mc, WeightSet::Residency::Copied);
    return !buf.empty();
  }
  // Fuse two same-family raw k-quant weights by row (byte) concatenation:
  // [N1+N2, K] -- the qmv reads it as one taller matrix. nrows = N1+N2.
  bool fuse_kq(const std::string& n1, const std::string& n2,
               SharedBuffer& buf, KQ& ty, int& nrows) {
    if (nvfp4_source(n1) && nvfp4_source(n2)) {
      // Served super-blocks are whole rows, each carrying its own
      // tensor's scale_2: the fused weight is the two back to back.
      int N1 = 0, N2 = 0, K1 = 0, K2 = 0;
      SharedBuffer b1 = nvfp4_served(n1, &N1, &K1),
                   b2 = nvfp4_served(n2, &N2, &K2);
      if (b1.empty() || b2.empty() || K1 != K2) { return false; }
      buf = mc->make_shared_buffer(b1.byte_size() + b2.byte_size());
      if (buf.empty()) { return false; }
      std::memcpy(buf.contents(), b1.contents(), b1.byte_size());
      std::memcpy(static_cast<char*>(buf.contents()) + b1.byte_size(),
                  b2.contents(), b2.byte_size());
      ty = KQ::kNVFP4;
      nrows = N1 + N2;
      return true;
    }
    const auto* i1 = wts->info(n1);
    const auto* i2 = wts->info(n2);
    if (i1 == nullptr || i2 == nullptr || i1->dtype != i2->dtype) {
      return false;
    }
    ty = kq_of(i1->dtype);
    if (ty == KQ::kNone) { return false; }
    // Consumed into the concatenated buffer below, then dropped.
    SharedBuffer b1 = wset.read(n1, mc, WeightSet::Residency::Copied),
                 b2 = wset.read(n2, mc, WeightSet::Residency::Copied);
    if (b1.empty() || b2.empty()) { return false; }
    buf = mc->make_shared_buffer(b1.byte_size() + b2.byte_size());
    if (buf.empty()) { return false; }
    std::memcpy(buf.contents(), b1.contents(), b1.byte_size());
    std::memcpy(static_cast<char*>(buf.contents()) + b1.byte_size(),
                b2.contents(), b2.byte_size());
    nrows = static_cast<int>(i1->shape[0] + i2->shape[0]);
    return true;
  }
  // The two tiny Q8_0 alpha/beta projections come from the converter as
  // f32; narrow to f16 and concat into one [2*Hv, H] dense GEMV weight.
  bool load_ab(const std::string& na, const std::string& nb,
               SharedBuffer& buf) {
    SharedBuffer a = to_f16(na), b = to_f16(nb);
    if (a.empty() || b.empty()) { return false; }
    buf = mc->make_shared_buffer(a.byte_size() + b.byte_size());
    if (buf.empty()) { return false; }
    std::memcpy(buf.contents(), a.contents(), a.byte_size());
    std::memcpy(static_cast<char*>(buf.contents()) + a.byte_size(),
                b.contents(), b.byte_size());
    return true;
  }
  // Repack a raw Q4_K weight [N rows, K cols] -> affine-4bit-g32 (aw/as/ab)
  // on the GPU, for the faster affine decode matvec. Lossless. Caller keeps
  // the raw buffer (prefill still dequant->GEMMs it).
  bool repack_q4k(const SharedBuffer& raw, int N, int K,
                  SharedBuffer& aw, SharedBuffer& as,
                  SharedBuffer& ab) {
    if (!m->_fn_repack_q4k.valid() || !m->_fn_qmv_w4g32.valid()) { return false; }
    if (K % 256 != 0 || N % 8 != 0 || raw.empty()) { return false; }
    aw = mc->make_shared_buffer((std::size_t)N * (K / 8) * 4);
    as = mc->make_shared_buffer((std::size_t)N * (K / 32) * 2);
    ab = mc->make_shared_buffer((std::size_t)N * (K / 32) * 2);
    if (aw.empty() || as.empty() || ab.empty()) { return false; }
    const int nsb = K / 256;
    auto st = mc->make_command_stream();
    { auto enc = st.begin_compute();
      enc.set_function(m->_fn_repack_q4k);
      enc.set_buffer(0, raw); enc.set_buffer(1, aw); enc.set_buffer(2, as);
      enc.set_buffer(3, ab); enc.set_constant(4, K); enc.set_constant(5, N);
      enc.dispatch({(unsigned)nsb, (unsigned)N, 1}, {(unsigned)nsb, 1, 1});
    }
    st.commit().wait();
    return true;
  }
  // Build _layers[L] from the checkpoint. Run by load() for a resident layer
  // and by the prefill for a streamed one -- one function, so streaming
  // cannot drift from preloading.
  bool build_layer(int L);
};

std::unique_ptr<MetalQwenModel>
MetalQwenModel::load(const std::string& model_dir,
                     metal_compute::MetalCompute* mc, const Config& cfg_in)
{
  return load(WeightSet::open(model_dir, nullptr), mc, cfg_in);
}

std::unique_ptr<MetalQwenModel>
MetalQwenModel::load(std::shared_ptr<WeightSet> ws_in,
                     metal_compute::MetalCompute* mc, const Config& cfg_in)
{
  if (mc == nullptr || !mc->valid() || !ws_in) {
    return nullptr;
  }
  // A looped stack (Config::visits) runs the plain prefill and decode
  // paths: refuse what indexes the context's state by physical layer.
  if (cfg_in.looped()) {
    for (int v : cfg_in.visits) {
      if (v < 0 || v >= cfg_in.n_layers) { return nullptr; }
    }
    if (cfg_in.stream_layers || cfg_in.stream_decode ||
        cfg_in.calib_stream || cfg_in.hc() || cfg_in.is_moe() ||
        !cfg_in.mtp_dir.empty() || !cfg_in.backbone_only) {
      if (const SessionContextIntf* s = mc->session()) {
        s->warn(fmt("[qwen] a looped stack loads backbone-only, "
                    "resident, dense or affine: no streaming, experts "
                    "or MTP"));
      }
      return nullptr;
    }
  }
  // The load's scratch on this thread (hc_load_scratch_release) goes with
  // it, whichever way out -- a hyper-connection model's MTP head, built
  // after the layers here, had refilled it and kept it (544 MB on Qwen4's
  // w8 pack) for the thread's life.
  struct ScratchGone {
    ~ScratchGone() { hc_load_scratch_release(); }
  } scratch_gone;
  // VPIPE_LOAD_PROFILE: each stretch of the load, timed.
  static const bool kLoadProf = std::getenv("VPIPE_LOAD_PROFILE") != nullptr;
  auto lp_t = std::chrono::steady_clock::now();
  auto lp = [&](const char* what) {
    if (!kLoadProf) { return; }
    const auto now = std::chrono::steady_clock::now();
    if (const SessionContextIntf* s = mc->session()) {
      s->info(fmt("[load-profile] qwen {}: {:.1f} ms", what,
                  std::chrono::duration<double, std::milli>(now - lp_t)
                      .count()));
    }
    lp_t = now;
  };
  // Held for the model's lifetime below (m->_ws). This model reads its
  // tensors as owned COPIES (see the Copied residency below), so the
  // hold is not about keeping views alive -- it is the reference count
  // that decides when the checkpoint is closed.
  WeightSet& wset = *ws_in;
  const MetalLlamaWeights* wts = &wset.src();
  const std::string model_dir = wset.dir();
  // The MTP head's file and how it is written (found with the layout).
  std::optional<MetalLlamaWeights> mtp_file;
  std::string mtp_pfx = "mtp.";
  bool mtp_true_norms = false;

  // Working copy: auto-correct the LM weight prefix for naming variants.
  // config_from() guesses "language_model." + "model." (the 4B/9B layout); a
  // newer checkpoint (the 27B) uses the REVERSED "model.language_model.". If
  // the configured prefix doesn't locate layer 0, probe the tensor names
  // (every layer, full-attn or GDN, has input_layernorm).
  Config cfg = cfg_in;
  // Streaming calibration implies a backbone-only load (no lm_head / muxer):
  // the per-layer forward never reaches the output head.
  if (cfg.calib_stream) { cfg.backbone_only = true; }
  {
    // Anchor on the LAST layer's input_layernorm so we lock onto the main LM
    // stack and not a smaller co-resident stack that reuses "layers.N." names
    // (the 27B's 1-layer MTP draft head lives at "mtp.layers.0."). Falls back
    // to layer 0 only if n_layers is unknown.
    const int aL = cfg.n_layers > 0 ? cfg.n_layers - 1 : 0;
    // (A hyper-connection model has no input norm: its layers' attention
    // gated residual -- MLX's "language_model.model.", Hugging Face's
    // "model.language_model.".)
    const std::string anchor =
        "layers." + std::to_string(aL) +
        (cfg.hc() ? ".attn_hyper_connection.hc_norm.weight"
                  : ".input_layernorm.weight");
    if (!wts->has(cfg.weight_prefix + cfg.model_seg + anchor)) {
      for (const std::string& n : wts->tensor_names()) {
        if (n.size() > anchor.size() &&
            n.compare(n.size() - anchor.size(), anchor.size(), anchor) == 0) {
          cfg.weight_prefix = n.substr(0, n.size() - anchor.size());
          cfg.model_seg     = "";
          break;
        }
      }
    }
  }
  // Untied lm_head can live at "<prefix>lm_head" (4B/VLM convention) or be
  // hoisted to a top-level "lm_head" (the 27B). Resolve whichever exists.
  std::string lm_head_base;   // name minus the ".weight"/".scales"/... suffix
  for (const std::string& cand : {cfg.weight_prefix + "lm_head",
                                  std::string("lm_head"),
                                  cfg.weight_prefix + cfg.model_seg + "lm_head"}) {
    if (wts->has(cand + ".weight") || wts->has(cand + ".scales") ||
        wts->has(cand + ".q6k") || wts->has(cand + ".q4k")) {
      lm_head_base = cand;
      break;
    }
  }

  auto m = std::unique_ptr<MetalQwenModel>(new MetalQwenModel());
  m->_ws = std::move(ws_in);
  m->_cfg = cfg;
  m->_mc = mc;
  // Prefill streaming: build/free layers inside the forward instead of
  // holding the stack. Mutually exclusive with the calibration streamer,
  // which owns the same per-layer slots on its own schedule.
  m->_stream_layers = cfg.stream_layers && !cfg.calib_stream;
  if (m->_stream_layers && !cfg.backbone_only) {
    // A model with an lm_head is there to DECODE, and decode re-reading the
    // checkpoint per token is not a trade anyone wants. Fall back to
    // resident -- wrong on memory, never wrong on output -- and say so.
    if (const SessionContextIntf* s = mc->session()) {
      s->warn(fmt("[qwen] stream_layers is a prefill mechanism and needs "
                  "backbone_only (a taps/hidden-state consumer); this "
                  "checkpoint has an output head, so it loads resident"));
    }
    m->_stream_layers = false;
  }

  // The per-layer weight builder. It reads m->_cfg (assigned above), so it
  // must come after that; a streaming model keeps it for the prefill, a
  // preloading one drops it once the stack is built.
  // Bound to the set the MODEL holds, not to load()'s reference: the
  // builder outlives this frame whenever streaming is on.
  m->_lload = std::make_unique<LayerLoad>(m.get(), mc, *m->_ws);
  LayerLoad& H = *m->_lload;

  // ---- Mixed-precision affine (OptiQ) detection ----------------------
  // Infer an affine linear's bit width from its packed-weight column count
  // vs its input dim K: weight is [..., N, K*bits/32], so bits = wcols*32/K
  // where wcols is the LAST (packed) dim. 2D linears ([N, K*bits/32]) and 3D
  // batched MoE experts ([E, N, K*bits/32]) both pack K last, so use the
  // trailing dim -- NOT shape[1], which for a 3D expert tensor is N (the
  // per-expert row count, bit-width-independent) and would misreport the
  // width (e.g. a w4 MoE looking like w8). A k-quant weight (raw blocks, no
  // .scales) returns 0. If a checkpoint mixes 4-bit and 8-bit linears
  // (mlx-optiq sensitivity quant), take the de-fused per-tensor path; uniform
  // 4-bit and uniform 8-bit both stay on the fused single-width path.
  auto affine_bits = [&](const std::string& pfx, int K) {
    return H.affine_bits(pfx, K);
  };
  // Affine group size from the .scales shape [N, K/group]; 0 if not affine.
  auto affine_group = [&](const std::string& pfx, int K) -> int {
    const auto* si = wts->info(pfx + ".scales");
    if (si == nullptr || si->shape.empty() || si->shape.back() <= 0
        || K <= 0) {
      return 0;
    }
    return (int)(K / si->shape.back());
  };
  {
    bool saw4 = false, saw8 = false, saw2 = false;
    // Reject any AFFINE linear that isn't 4/8-bit group-64 -- or, in a
    // stack that is 2-bit group-128 THROUGHOUT (the ternary packs, every
    // projection at that width), 2-bit group-128: every dispatch picks the
    // model's one width, and every mixed kernel is g64, so any other width
    // or group would silently bind the wrong kernel -> garbage. Only
    // affine weights (with .scales) are checked; k-quant / dense / bf16 (no
    // .scales) take their own paths and are skipped. Fail the load loudly.
    std::string quant_err;
    auto note = [&](const std::string& nm, int K) {
      // A hyper-connection model re-encodes every non-expert projection to
      // w8g64 at load (build_layer_hc_), whatever its stored width.
      if (cfg.hc()) { return; }
      if (!wts->has(nm + ".scales")) { return; }   // non-affine: not our path
      // GPTQ (qweight + scales, fishaudio/drama-3-int4) is not MLX affine:
      // the dense path dequantizes it (LayerLoad::gptq_dense).
      if (wts->has(nm + ".qweight")) { return; }
      const int b = affine_bits(nm, K);
      const int g = affine_group(nm, K);
      if (b == 2 && g == 128 && cfg.quant_bits == 2 &&
          cfg.quant_group == 128) {
        saw2 = true;
        return;
      }
      if (b != 4 && b != 8) {
        if (quant_err.empty()) {
          quant_err = nm + " is " + std::to_string(b)
                    + "-bit (only 4/8-bit affine supported)";
        }
        return;
      }
      if (g != 64) {
        if (quant_err.empty()) {
          quant_err = nm + " has group " + std::to_string(g)
                    + " (only group-64 affine supported)";
        }
        return;
      }
      if (b == 4) { saw4 = true; } else { saw8 = true; }
    };
    for (int L = 0; L < cfg.n_layers; ++L) {
      const std::string p =
          cfg.weight_prefix + cfg.model_seg + "layers." + std::to_string(L) + ".";
      if (cfg.layer_is_full(L)) {
        note(p + "self_attn.q_proj", cfg.hidden);
        note(p + "self_attn.k_proj", cfg.hidden);
        note(p + "self_attn.v_proj", cfg.hidden);
        note(p + "self_attn.o_proj", cfg.qd());
      } else {
        note(p + "linear_attn.in_proj_qkv", cfg.hidden);
        note(p + "linear_attn.in_proj_z", cfg.hidden);
        note(p + "linear_attn.out_proj", cfg.value_dim());
      }
      note(p + "mlp.gate_proj", cfg.hidden);
      note(p + "mlp.up_proj", cfg.hidden);
      note(p + "mlp.down_proj", cfg.ffn_inner);
    }
    // A 2-bit stack is uniform or nothing: the mixed path's kernels are
    // 4/8-bit.
    if (saw2 && (saw4 || saw8) && quant_err.empty()) {
      quant_err = "the stack mixes 2-bit group-128 projections with 4/8-bit "
                  "ones";
    }
    // ---- MTP head: found before the layout is chosen ------------------
    // Three places, in order: a SEPARATE drafter (cfg.mtp_dir -- mlx-
    // community's *-MTP-4bit: bare names fc / layers.0 / norm, TRUE norm
    // weights, fc quantized), a sibling mtp.safetensors at the model root
    // or under optiq/ (mtp.*, raw (w-1) norms, fc dense), the main
    // weights' own mtp.* tensors (model-quantize output).
    if (!cfg.mtp_dir.empty()) {
      auto d = MetalLlamaWeights::open(cfg.mtp_dir + "/model.safetensors");
      if (d && d->has("fc.weight") &&
          d->has("layers.0.self_attn.q_proj.weight")) {
        mtp_file = std::move(d);
        mtp_pfx = "";
        mtp_true_norms = true;
      }
    }
    if (!mtp_file) {
      auto f = MetalLlamaWeights::open(model_dir + "/mtp.safetensors");
      if (!(f && f->has("mtp.fc.weight"))) {
        f = MetalLlamaWeights::open(model_dir + "/optiq/mtp.safetensors");
      }
      if (f && f->has("mtp.fc.weight")) { mtp_file = std::move(f); }
    }
    const bool mtp_here = mtp_file.has_value() || wts->has("mtp.fc.weight");
    // mtp_decode verifies drafts on the DE-FUSED (mixed) layout: a uniform
    // affine model carrying a head takes it too -- token-exact with the
    // fused one (the FORCE_MIXED hook below verifies that), its plain
    // decode ~1% slower on a 27B, and its MTP then runs (2.5 tokens a
    // round on Qwen3.8 27B).
    m->_mixed = (saw4 && saw8) || ((saw4 || saw8) && mtp_here);
    // TEST HOOK: force the mixed/de-fused paths on a UNIFORM affine model so
    // they can be token-exact-verified against the fused path (a uniform layer
    // then takes qkv_fused / mlp_fused, the GDN in_proj de-fuses, etc. -- all
    // must reproduce the fused output). Only meaningful for affine models.
    if ((saw4 || saw8) && std::getenv("VPIPE_QWEN_FORCE_MIXED") != nullptr) {
      m->_mixed = true;
    }
    // Embed/lm_head bit width (q6k k-quant -> 0 -> fall back to the scalar).
    const std::string ebn =
        cfg.weight_prefix + cfg.model_seg + "embed_tokens";
    const int eb = affine_bits(ebn, cfg.hidden);
    // MOSS-TTS text artifact: a bf16 embed (a plain [vocab,H] .weight, no
    // .scales / k-quant blocks) atop an AFFINE backbone. The embed + its tied
    // lm_head are kept in full precision -- bind them via the dense f16 path
    // (muxer gather + dense GEMV head) while the backbone stays affine, so the
    // output logits are not double-quantized. The on-disk embed stays bf16,
    // so the TTS path's host-side gather is unaffected (one artifact serves
    // both). Detected purely from tensor names, so it never fires for a normal
    // affine LM (embed has .scales) or the raw-HF dense MOSS (no affine
    // linears in the backbone -> saw4/saw8 false).
    const bool embed_bf16 = (eb != 4 && eb != 8) &&
        wts->has(ebn + ".weight") && !wts->has(ebn + ".scales") &&
        !wts->has(ebn + ".q6k") && !wts->has(ebn + ".q4k");
    // ...and a hyper-connection model's unquantized table and head (Qwen4's
    // release): the dense gather and GEMV head, whatever its layers are.
    m->_dense_embed = embed_bf16 && (saw4 || saw8 || cfg.hc());
    // A hyper-connection model re-encodes its table and head to w8 at its
    // group (load_hc_table_), whatever their stored width.
    m->_embed_bits =
        cfg.hc() ? 8 : (eb == 4 || eb == 8 || eb == 2) ? eb : cfg.quant_bits;
    m->_lm_bits = m->_embed_bits;
    // An AFFINE embed (has .scales; not the bf16/k-quant artifacts above) must
    // also be 4/8-bit group-64 -- the gather picks w8 iff _embed_bits==8 --
    // or, in a 2-bit stack, 2-bit group-128 (its own gather).
    if (quant_err.empty() && wts->has(ebn + ".scales") && !cfg.hc()) {
      const int eg = affine_group(ebn, cfg.hidden);
      if (eb == 2 && eg == 128 && saw2) {
        // the ternary packs' table
      } else if (eb != 4 && eb != 8) {
        quant_err = ebn + " is " + std::to_string(eb)
                  + "-bit (only 4/8-bit affine supported)";
      } else if (eg != 64) {
        quant_err = ebn + " has group " + std::to_string(eg)
                  + " (only group-64 affine supported)";
      }
    }
    if (!quant_err.empty()) {
      // Every affine dispatch is a binary bits==8?w8:w4 over g64 kernels, so an
      // unsupported width/group would silently mis-bind -> garbage. Fail loudly
      // via the session log delegate (no direct stderr) instead.
      if (const SessionContextIntf* s = mc->session()) {
        s->warn(fmt("[qwen] unsupported affine quantization: {} -- model not "
                    "loaded (only 4/8-bit group-64, or 2-bit group-128 "
                    "throughout)", quant_err));
      }
      return nullptr;
    }
  }

  const std::string sfx = cfg.use_bf16 ? "_bf16" : "";
  m->_lib_qmv = mc->load_library("affine_qmv" + sfx);
  m->_lib_qmm = mc->load_library("affine_qmm_steel" + sfx);
  m->_lib_rms = mc->load_library("rms_norm" + sfx);
  m->_lib_elt = mc->load_library("llm_elementwise" + sfx);
  m->_lib_rope = mc->load_library("rope" + sfx);
  m->_lib_sdpa = mc->load_library("sdpa" + sfx);
  m->_lib_gdn = mc->load_library("qwen3_5_gated_delta" + sfx);
  // MLX steel register-resident flash (attn_steel) is half-only; load it for
  // f16 models so head_dim-256 fresh prefill can hand attention to it.
  if (!cfg.use_bf16) {
    // MLX steel register-softmax flash, paged-KV variant -- the head_dim-256
    // full-attention prefill kernel (fresh + mid-context). half-only -> f16
    // models; bf16 keeps the paged flash. No function constants -> bind once.
    m->_lib_attn = mc->load_library("attn_steel");
    m->_fn_steel_paged = m->_lib_attn.function("attn_steel_paged_bd256");
    // The same kernel at head_dim 128 (Ministral-3 and the other dense
    // 128-wide heads): their long prompts fell to the key-split flash.
    m->_fn_steel_paged128 = m->_lib_attn.function("attn_steel_paged_bd128");
  }
  // 4-bit (Qwen3.5/Llama) vs 8-bit (Qwen3-ASR) quantized-linear kernels.
  // A hyper-connection model's projections are w8 at its own group (64,
  // or 32 for MLX's 4-bit packs: Config::hc_group).
  const std::string g8 =
      cfg.hc() && cfg.hc_group == 32 ? "w8g32" : "w8g64";
  // A 2-bit stack (the ternary packs) is group 128 throughout (the load
  // guard above refuses anything else).
  const bool w2 = cfg.quant_bits == 2;
  const std::string g = cfg.quant_bits == 8 ? g8 : w2 ? "w2g128" : "w4g64";
  m->_fn_qmv = m->_lib_qmv.function("affine_qmv_" + g);
  m->_fn_qmv_add = m->_lib_qmv.function("affine_qmv_" + g + "_add");
  m->_fn_qmv_swiglu = m->_lib_qmv.function("affine_qmv_swiglu_" + g);
  m->_fn_qmm = m->_lib_qmm.function("affine_qmm_steel_" + g);
  m->_fn_qmm_swiglu = m->_lib_qmm.function("affine_qmm_swiglu_" + g);
  // Batched-decode GEMV (M-row qmv): weights read once across N branches,
  // at qmv bandwidth (steel GEMM is ~3x slower per weight-read at small M).
  // MAXM=2 (N>2 tiles along grid.z; N==1 stays on plain qmv). A dense
  // 8-bit stack takes the MAXM=2 pair below; the ladder above it is w4's.
  if (cfg.quant_bits == 8 && g == "w8g64") {
    m->_fn_qmv_batch = m->_lib_qmv.function("affine_qmv_batch_w8g64");
    m->_fn_qmv_batch_swiglu =
        m->_lib_qmv.function("affine_qmv_batch_swiglu_w8g64");
  }
  if (w2) {
    // A ternary GGUF's dense in_proj a|b and the rotation; both take the
    // dense GEMV / GEMM (a|b) beside the affine stack.
    m->_lib_dense = mc->load_library("dense_gemm" + sfx);
    m->_fn_dense_gemm = m->_lib_dense.function("dense_gemm_t_f16");
    m->_fn_dense_gemv = m->_lib_dense.function("dense_gemv_t_f16");
    m->_fn_prism = m->_lib_elt.function("prism_hadamard_rows_1024");
    if (!m->_fn_dense_gemm.valid() || !m->_fn_dense_gemv.valid() ||
        (m->_prism && !m->_fn_prism.valid())) {
      return nullptr;
    }
  }
  if (w2) {
    // The MAXM=2 pair alone: the 4/8-row tiers, split-K and the fused
    // single-row split are w4/w8 kernels, so they stay unbound and their
    // gates (_qmv4/8_enabled, _ks*_loaded, _ks1_ok) stay off -- more rows
    // than two tile along grid.z on the pair, as a w4 stack without them.
    m->_fn_qmv_batch = m->_lib_qmv.function("affine_qmv_batch_w2g128");
    m->_fn_qmv_batch_swiglu =
        m->_lib_qmv.function("affine_qmv_batch_swiglu_w2g128");
  }
  if (cfg.quant_bits != 8 && !w2) {
    m->_fn_qmv_batch = m->_lib_qmv.function("affine_qmv_batch_w4g64");
    m->_fn_qmv_batch_swiglu =
        m->_lib_qmv.function("affine_qmv_batch_swiglu_w4g64");
    // MAXM=4 twins for the MTP verify at draft depth>=2 (see _qmv4_* gate).
    // The m=3..4 tier defaults to the grouped-x xp form (weight packs in
    // registers, x resident 2 rows at a time): same ALU as the register-
    // resident batch4 but ~70 regs instead of ~120, so the occupancy that
    // capped batch4 at ~67 GB/s/pass comes back -> ~84 GB/s, ~1.25x on the
    // MTP verify's >SLC lm_head (the depth-2 cliff). BIT-IDENTICAL
    // (qmv_batch_tg_matches_batch); VPIPE_QMV_XP4=0 reverts for A/B.
    m->_fn_qmv_batch4 = m->_lib_qmv.function("affine_qmv_batch4_xp_w4g64");
    if (const char* e = std::getenv("VPIPE_QMV_XP4");
        (e && std::atoi(e) == 0) || !m->_fn_qmv_batch4.valid()) {
      m->_fn_qmv_batch4 = m->_lib_qmv.function("affine_qmv_batch4_w4g64");
    }
    // Fused-SwiGLU twins follow the same tiers (bit-exact epilogue
    // mirror of the register form); the same VPIPE_QMV_XP4 knob reverts.
    m->_fn_qmv_batch4_swiglu =
        m->_lib_qmv.function("affine_qmv_batch4_xp_swiglu_w4g64");
    if (const char* e = std::getenv("VPIPE_QMV_XP4");
        (e && std::atoi(e) == 0) || !m->_fn_qmv_batch4_swiglu.valid()) {
      m->_fn_qmv_batch4_swiglu =
          m->_lib_qmv.function("affine_qmv_batch4_swiglu_w4g64");
    }
    m->_fn_qmv_batch8_xp_swiglu =
        m->_lib_qmv.function("affine_qmv_batch8_xp2_swiglu_w4g64");
    // MAXM=8 tall-tile GEMV for m=7..8: one weight read for all rows.
    // VPIPE_QMV_XP8 picks the tier: 1 (DEFAULT) = xp2, the grouped-x form
    // -- BIT-IDENTICAL to the MAXM=2 kernel, ~43 GB/s/pass, ~1.3x over
    // the MAXM=2 tiling on the FFN/lm_head-size matrices whose grid.z
    // re-reads are NOT cache-served; 2 = xh16, the half-dot hoisted
    // kernel (~52 GB/s/pass, ~1.6x) whose f16 in-quad sums are rel-L2
    // ~4e-4 off the reference -- measured NOT greedy token-exact
    // (qwen_batched_decode_token_exact N=8: 93/96, a near-tie argmax
    // flip), so it stays OPT-IN for tolerance-accepting workloads;
    // 0 = off (MAXM=2 tiling).
    int xp8_mode = 1;
    if (const char* e = std::getenv("VPIPE_QMV_XP8")) {
      xp8_mode = std::atoi(e);
      if (xp8_mode < 0 || xp8_mode > 2) { xp8_mode = 1; }
    }
    if (xp8_mode == 2) {
      m->_fn_qmv_batch8_xp =
          m->_lib_qmv.function("affine_qmv_batch8_xh16_w4g64");
    }
    if (xp8_mode == 1 || (xp8_mode == 2 && !m->_fn_qmv_batch8_xp.valid())) {
      m->_fn_qmv_batch8_xp =
          m->_lib_qmv.function("affine_qmv_batch8_xp2_w4g64");
    }
    // Split-K tiles (see _ks_verify): VPIPE_QMV_KSPLIT=0 off, 1 the
    // speculative verify only, 2 verify + batched decode (default).
    bool ok = true, ok8 = true, okadd = true;
    for (int r : {2, 3, 4, 6, 8}) {
      const std::string n = std::to_string(r);
      m->_fn_qmv_ks[r] =
          m->_lib_qmv.function("affine_qmv_ks" + n + "_w4g64");
      m->_fn_qmv_ks_swiglu[r] =
          m->_lib_qmv.function("affine_qmv_ks" + n + "_swiglu_w4g64");
      m->_fn_qmv8_ks[r] =
          m->_lib_qmv.function("affine_qmv_ks" + n + "_w8g64");
      m->_fn_qmv_ks_add[r] =
          m->_lib_qmv.function("affine_qmv_ks" + n + "_add_w4g64");
      m->_fn_qmv8_ks_add[r] =
          m->_lib_qmv.function("affine_qmv_ks" + n + "_add_w8g64");
      ok = ok && m->_fn_qmv_ks[r].valid()
           && m->_fn_qmv_ks_swiglu[r].valid();
      ok8 = ok8 && m->_fn_qmv8_ks[r].valid();
      okadd = okadd && m->_fn_qmv_ks_add[r].valid()
              && m->_fn_qmv8_ks_add[r].valid();
    }
    m->_fn_ks1[0][0] = m->_lib_qmv.function("affine_qmv_ks1_w4g64");
    m->_fn_ks1[0][1] = m->_lib_qmv.function("affine_qmv_ks1_w8g64");
    m->_fn_ks1[1][0] = m->_lib_qmv.function("affine_qmv_ks1_add_w4g64");
    m->_fn_ks1[1][1] = m->_lib_qmv.function("affine_qmv_ks1_add_w8g64");
    m->_fn_ks1_swiglu = m->_lib_qmv.function("affine_qmv_ks1_swiglu_w4g64");
    m->_ks1_ok = true;
    for (const auto* f : {&m->_fn_ks1[0][0], &m->_fn_ks1[0][1],
                          &m->_fn_ks1[1][0], &m->_fn_ks1[1][1],
                          &m->_fn_ks1_swiglu}) {
      if (!f->valid()) { m->_ks1_ok = false; }
    }
    if (const char* e = std::getenv("VPIPE_QWEN_DECODE_KS");
        e != nullptr && std::atoi(e) == 0) {
      m->_ks1_ok = false;
    }
    m->_ks_loaded = ok;
    m->_ks8_loaded = ok && ok8;
    m->_ks_add_loaded = ok && ok8 && okadd;
    if (const char* e = std::getenv("VPIPE_QMV_KS_ADD");
        e != nullptr && std::atoi(e) == 0) {
      m->_ks_add_loaded = false;
    }
    if (const char* e = std::getenv("VPIPE_QMV_KS_TALL")) {
      m->_ks_tall = std::atoi(e) != 0;
    }
    int ks_mode = 2;
    if (const char* e = std::getenv("VPIPE_QMV_KSPLIT")) {
      ks_mode = std::atoi(e);
    }
    m->set_qmv_ksplit(ks_mode >= 1, ks_mode >= 2);
  }
  // simd_sum RMSNorm (dispatched at 256). The gemma tree rms_norm_f16 (f1ab287)
  // strides by a fixed 512 -> silently wrong at 256; rms_norm_fast_f16 is the
  // threadgroup-size-agnostic simd_sum (== pre-f1ab287, no RMS_PAD cap).
  m->_fn_rms = m->_lib_rms.function("rms_norm_fast_f16");
  if (const char* e = std::getenv("VPIPE_QWEN_RMS_VEC");
      e == nullptr || std::atoi(e) != 0) {
    m->_fn_rms_vec = m->_lib_rms.function("rms_norm_vec_f16");
  }
  m->_fn_swiglu = m->_lib_elt.function("swiglu_f16");
  // Generic f16 copy (used by the k-quant dequant fold AND the Leviathan-Chen
  // MTP logit stash). Load unconditionally so the mixed-affine (OptiQ) path has
  // it too -- it lives in the always-loaded elementwise lib.
  m->_fn_copy = m->_lib_elt.function("copy_f16");
  m->_fn_residual = m->_lib_elt.function("residual_add_f16");
  m->_fn_bias_add = m->_lib_elt.function("bias_add_rows_f16");
  m->_fn_mul_sigmoid = m->_lib_elt.function("mul_sigmoid_f16");
  // Mixture-of-Experts (Qwen3.5-MoE). Gather GEMVs + the shared-expert gate
  // live in affine_qmv.metal (_lib_qmv); router/combine/finalize in
  // llm_elementwise.metal (_lib_elt). Present in every Qwen build; only the
  // MoE forward dispatches them, so loading unconditionally is harmless.
  m->_fn_moe_route = m->_lib_elt.function("moe_route_f16");
  // The router holds 16 logits a lane in registers: experts past 512 would
  // never be read, so a model with more is refused, not routed short.
  if (cfg.n_experts > 512) {
    if (const SessionContextIntf* s = mc->session()) {
      s->warn(fmt("[qwen] {} routed experts: the router reads at most 512",
                  cfg.n_experts));
    }
    return nullptr;
  }
  m->_fn_moe_combine = m->_lib_elt.function("moe_combine_f16");
  m->_fn_moe_finalize = m->_lib_elt.function("moe_finalize_f16");
  m->_fn_moe_finalize_combined =
      m->_lib_elt.function("moe_finalize_combined_f16");
  m->_fn_moe_gather_swiglu =
      m->_lib_qmv.function("affine_gather_qmv_swiglu_w4g64");
  m->_fn_moe_gather_down =
      m->_lib_qmv.function("affine_gather_down_qmv_w4g64");
  m->_fn_moe_gate = m->_lib_qmv.function("affine_moe_gate_" + g8);
  // Grouped-prefill kernels (counting sort + segmented expert GEMV).
  m->_fn_moe_grouped_swiglu =
      m->_lib_qmv.function("affine_grouped_swiglu_w4g64");
  m->_fn_moe_grouped_down = m->_lib_qmv.function("affine_grouped_down_w4g64");
  m->_fn_moe_ifill = m->_lib_elt.function("moe_ifill_i32");
  m->_fn_moe_hist = m->_lib_elt.function("moe_hist_i32");
  m->_fn_moe_sort_setup = m->_lib_elt.function("moe_sort_setup_i32");
  m->_fn_moe_tile_items = m->_lib_elt.function("moe_tile_items_i32");
  m->_fn_moe_scatter = m->_lib_elt.function("moe_scatter_i32");
  m->_fn_moe_scatter_back = m->_lib_elt.function("moe_scatter_back_f16");
  m->_fn_moe_qmm_grouped = m->_lib_qmm.function("affine_qmm_grouped_w4g64");
  m->_fn_moe_qmm_grouped_swiglu =
      m->_lib_qmm.function("affine_qmm_grouped_swiglu_w4g64");
  // 8-bit twins (used when the routed experts are w8-quantized). Validated
  // unconditionally so an 8-bit MoE never silently no-ops on an unbuilt fn.
  m->_fn_moe_gather_swiglu_w8 =
      m->_lib_qmv.function("affine_gather_qmv_swiglu_w8g64");
  m->_fn_moe_gather_down_w8 =
      m->_lib_qmv.function("affine_gather_down_qmv_w8g64");
  m->_fn_moe_grouped_swiglu_w8 =
      m->_lib_qmv.function("affine_grouped_swiglu_w8g64");
  m->_fn_moe_grouped_down_w8 =
      m->_lib_qmv.function("affine_grouped_down_w8g64");
  m->_fn_moe_qmm_grouped_w8 =
      m->_lib_qmm.function("affine_qmm_grouped_w8g64");
  m->_fn_moe_qmm_grouped_swiglu_w8 =
      m->_lib_qmm.function("affine_qmm_grouped_swiglu_w8g64");
  // Mixed-width fused expert SwiGLU: gate and up at DIFFERENT widths, each
  // read at its native width (no widening, so no extra DRAM traffic) and
  // joined in registers. Two flavors cover every {4,8} pair.
  m->_fn_moe_gather_swiglu_g4u8 =
      m->_lib_qmv.function("affine_gather_qmv_swiglu_w4w8g64");
  m->_fn_moe_gather_swiglu_g8u4 =
      m->_lib_qmv.function("affine_gather_qmv_swiglu_w8w4g64");
  // w8 shared-expert SwiGLU twins: the shared expert has its own width, so a
  // w4-global model can still need these.
  m->_fn_qmv_swiglu8 = m->_lib_qmv.function("affine_qmv_swiglu_" + g8);
  m->_fn_qmm_swiglu8 = m->_lib_qmm.function("affine_qmm_swiglu_" + g8);
  if (!m->_fn_moe_gather_swiglu_g4u8.valid() ||
      !m->_fn_moe_gather_swiglu_g8u4.valid() ||
      !m->_fn_qmv_swiglu8.valid() || !m->_fn_qmm_swiglu8.valid()) {
    return nullptr;
  }
  if (!m->_fn_moe_gather_swiglu_w8.valid() ||
      !m->_fn_moe_gather_down_w8.valid() ||
      !m->_fn_moe_grouped_swiglu_w8.valid() ||
      !m->_fn_moe_grouped_down_w8.valid() ||
      !m->_fn_moe_qmm_grouped_w8.valid() ||
      !m->_fn_moe_qmm_grouped_swiglu_w8.valid()) {
    return nullptr;
  }
  // 5-bit routed experts (MLX affine w5 g64).
  m->_fn_moe_gather_swiglu_w5 =
      m->_lib_qmv.function("affine_gather_qmv_swiglu_w5g64");
  m->_fn_moe_gather_down_w5 =
      m->_lib_qmv.function("affine_gather_down_qmv_w5g64");
  m->_fn_moe_grouped_swiglu_w5 =
      m->_lib_qmv.function("affine_grouped_swiglu_w5g64");
  m->_fn_moe_grouped_down_w5 =
      m->_lib_qmv.function("affine_grouped_down_w5g64");
  m->_fn_moe_qmm_grouped_w5 =
      m->_lib_qmm.function("affine_qmm_grouped_w5g64");
  m->_fn_moe_qmm_grouped_swiglu_w5 =
      m->_lib_qmm.function("affine_qmm_grouped_swiglu_w5g64");
  // Hyper-connections + the n-gram PLE (Qwen3.8-Flash-Next).
  if (cfg.hc()) {
    m->_lib_hc = mc->load_library("qwen4_hc" + sfx);
    m->_fn_hc_rms = m->_lib_hc.function("hc_group_rms_f16");
    m->_fn_hc_rms8 = m->_lib_hc.function("hc_group_rms8_f16");
    m->_fn_hc_rms8_pre = m->_lib_hc.function("hc_group_rms8_pre_f16");
    m->_fn_hc_act = m->_lib_hc.function("hc_act_f16");
    m->_fn_hc_act_fused = m->_lib_hc.function("hc_act_fused_f16");
    m->_fn_hc_mix = m->_lib_hc.function("hc_mix_f16");
    m->_fn_hc_inject = m->_lib_hc.function("hc_inject_f16");
    // The fused blocks at the model's width (Flash-Next's 2560 unnamed,
    // Qwen4's 2048 `_b4`): w8 at the model's group, and dense.
    const std::string bs = cfg.hidden == 2048 ? "_b4" : "";
    for (int a = 0; a < 3; ++a) {
      const std::string w = std::to_string(1 << a);
      // ...at the model's group (the fused kernels read w8 codes).
      const std::string gs = cfg.hc_group == 32 ? "_g32" : "";
      m->_fn_hcf_pre[a] =
          m->_lib_hc.function("hc_pre_down_r" + w + gs + bs + "_f16");
      m->_fn_hcf_up[a] =
          m->_lib_hc.function("hc_up_mix_h" + w + gs + "_f16");
      m->_fn_hcf_pre_d[a] =
          m->_lib_hc.function("hc_pre_down_r" + w + "_dense" + bs + "_f16");
      m->_fn_hcf_up_d[a] =
          m->_lib_hc.function("hc_up_mix_h" + w + "_dense_f16");
    }
    {
      const std::string gs = cfg.hc_group == 32 ? "_g32" : "";
      m->_fn_hcf_pre_half[0] =
          m->_lib_hc.function("hc_pre_half_m1" + gs + bs + "_f16");
      m->_fn_hcf_pre_half[1] =
          m->_lib_hc.function("hc_pre_half_m2" + gs + bs + "_f16");
      m->_fn_hcf_up_all = m->_lib_hc.function("hc_up_all_m2" + gs + "_f16");
      m->_fn_hcf_pre_half_d[0] =
          m->_lib_hc.function("hc_pre_half_m1_dense" + bs + "_f16");
      m->_fn_hcf_pre_half_d[1] =
          m->_lib_hc.function("hc_pre_half_m2_dense" + bs + "_f16");
      m->_fn_hcf_up_all_d = m->_lib_hc.function("hc_up_all_m2_dense_f16");
    }
    m->_fn_hc_tile = m->_lib_hc.function("hc_tile_f16");
    m->_fn_hc_attn_prework = m->_lib_hc.function("hc_attn_prework_f16");
    m->_fn_hc_attn_post = m->_lib_hc.function("hc_attn_post_f16");
    // Only a DFlash drafter asks for it (attach_dflash checks).
    m->_fn_hc_stream_mean = m->_lib_hc.function("hc_stream_mean_f16");
    m->_fn_moe_finalize_set = m->_lib_hc.function("moe_finalize_set_f16");
    m->_fn_ple_gate = m->_lib_hc.function("ple_gate_f16");
    m->_fn_ple_conv = m->_lib_hc.function("ple_conv_f16");
    m->_fn_ple_state = m->_lib_hc.function("ple_state_f16");
    m->_fn_ple_rows_gpu = m->_lib_hc.function("ple_rows_gpu_f16");
    m->_fn_ple_ids_note = m->_lib_hc.function("ple_ids_note_f16");
    m->_fn_qsa_store = m->_lib_hc.function("qsa_store_f16");
    m->_fn_qsa_pool = m->_lib_hc.function("qsa_pool_f16");
    m->_fn_qsa_query = m->_lib_hc.function("qsa_query_f16");
    m->_fn_qsa_score = m->_lib_hc.function("qsa_score_f16");
    m->_fn_qsa_score_mma = m->_lib_hc.function("qsa_score_mma_f16");
    m->_fn_qsa_score_simd = m->_lib_hc.function("qsa_score_simd_f16");
    m->_fn_qsa_select = m->_lib_hc.function("qsa_select_f16");
    // A few rows' select in two phases past 8 chunks (optional: without
    // them the one-threadgroup select).
    m->_fn_qsa_topk_chunk = m->_lib_hc.function("qsa_topk_chunk_f16");
    m->_fn_qsa_topk_merge = m->_lib_hc.function("qsa_topk_merge_f16");
    m->_fn_qsa_attn = m->_lib_hc.function("qsa_attn_f16");
    m->_fn_qsa_attn_split = m->_lib_hc.function("qsa_attn_split_f16");
    // ...and in chunks over many threadgroups, then combined (optional:
    // without them the split kernel).
    m->_fn_qsa_attn_part = m->_lib_hc.function("qsa_attn_part_f16");
    m->_fn_qsa_attn_comb = m->_lib_hc.function("qsa_attn_comb_f16");
    // A draft tree's verify rows (hc_tree_ready: optional -- without them
    // a round drafts chains).
    m->_fn_qsa_store_tree = m->_lib_hc.function("qsa_store_tree_f16");
    m->_fn_qsa_pool_tree = m->_lib_hc.function("qsa_pool_tree_f16");
    m->_fn_qsa_score_simd_tree =
        m->_lib_hc.function("qsa_score_simd_tree_f16");
    m->_fn_qsa_attn_part_tree = m->_lib_hc.function("qsa_attn_part_tree_f16");
    m->_fn_qsa_attn_split_tree =
        m->_lib_hc.function("qsa_attn_split_tree_f16");
    m->_fn_ple_conv_tree = m->_lib_hc.function("ple_conv_tree_f16");
    m->_fn_hc_kv_move = m->_lib_hc.function("hc_kv_move_f16");
    m->_fn_hc_row_move = m->_lib_hc.function("hc_row_move_u32");
    // A prefill's sparse rows: a kv head's q-heads together, matrix-core
    // tiles (optional: without it they take the split kernel).
    m->_fn_qsa_attn_mma = m->_lib_hc.function("qsa_attn_mma_f16");
    // A few rows (a speculative verify, a short prefill) take the batched
    // GEMV, every row computed as the one-row qmv computes it.
    m->_fn_hc_qmv8_b4 = m->_lib_qmv.function("affine_qmv_batch4_" + g8);
    // ...and a 4-bit pack's projections kept as stored (hc_w4_set_).
    m->_fn_hc_qmv4 = m->_lib_qmv.function("affine_qmv_w4g64");
    // ...and a decode's and a verify's few rows of every projection on
    // the matrix units, where the GPU has them (hc_nax_rows_).
    m->load_nax_rows_(sfx);
    m->_fn_hc_qmv4_b4 = m->_lib_qmv.function("affine_qmv_batch4_w4g64");
    m->_fn_hc_qmm4 = m->_lib_qmm.function("affine_qmm_steel_w4g64");
    m->_fn_hc_qmv8_sk8 = m->_lib_qmv.function("affine_qmv_splitk8_" + g8);
    m->_fn_hc_qmv8_sk16 = m->_lib_qmv.function("affine_qmv_splitk16_" + g8);
    m->_fn_moe_up_fused = m->_lib_qmv.function("affine_moe_up_fused_w5g64");
    m->_fn_moe_down_fused =
        m->_lib_qmv.function("affine_moe_down_fused_w5g64");
    m->_fn_moe_down_units =
        m->_lib_qmv.function("affine_moe_down_units_w5g64");
    // The bf16 router's verify rows in one dispatch (the library is the
    // cached one the dense kernels below load).
    m->_fn_hc_dense_gemv_rows = mc->load_library("dense_gemm" + sfx)
                                    .function("dense_gemv_rows_t_f16");
    for (const auto* f : {&m->_fn_hc_rms, &m->_fn_hc_act,
                          &m->_fn_hc_act_fused, &m->_fn_hc_mix,
                          &m->_fn_hc_inject, &m->_fn_hc_tile,
                          &m->_fn_moe_finalize_set, &m->_fn_ple_gate,
                          &m->_fn_ple_conv, &m->_fn_ple_state,
                          &m->_fn_qsa_store, &m->_fn_qsa_pool,
                          &m->_fn_qsa_query, &m->_fn_qsa_score,
                          &m->_fn_qsa_select, &m->_fn_qsa_attn,
                          &m->_fn_qsa_attn_split, &m->_fn_hc_qmv8_b4,
                          &m->_fn_hc_qmv8_sk8,
                          &m->_fn_hc_qmv8_sk16, &m->_fn_hc_dense_gemv_rows,
                          &m->_fn_moe_gather_swiglu_w5,
                          &m->_fn_moe_gather_down_w5,
                          &m->_fn_moe_grouped_swiglu_w5,
                          &m->_fn_moe_grouped_down_w5,
                          &m->_fn_moe_qmm_grouped_w5,
                          &m->_fn_moe_qmm_grouped_swiglu_w5}) {
      if (!f->valid()) {
        if (const SessionContextIntf* s = mc->session()) {
          s->warn(fmt("[qwen] a Qwen3.8-Flash-Next kernel (qwen4_hc / the "
                      "w5 expert set) did not load -- model not loaded"));
        }
        return nullptr;
      }
    }
    if (cfg.ple_layer < -1 || cfg.qsa_heads < 0 || cfg.hc_lowrank <= 0 ||
        cfg.hidden % 8 != 0) {
      if (const SessionContextIntf* s = mc->session()) {
        s->warn(fmt("[qwen] Qwen3.8-Flash-Next config this build does not "
                    "take (more than one PLE layer, a multi-head QSA key, "
                    "no hyper-connection rank, or a hidden size the mixers' "
                    "8-wide kernels do not divide) -- model not loaded"));
      }
      return nullptr;
    }
  }
  // The routed-expert formats every MoE model has run (group 64 at 4, 5
  // and 8 bits) in the table the dispatch reads; a layer of another
  // format adds its own as it is built (ensure_expert_fns_).
  for (const int b : {4, 5, 8}) { m->ensure_expert_fns_(b, 64); }
  m->_fn_head_slice = m->_lib_elt.function("head_slice_f16");
  m->_fn_transpose = m->_lib_elt.function("transpose_abd_f16");
  m->_fn_kv_write_paged = m->_lib_elt.function("kv_write_paged_f16");
  m->_fn_rope_partial = m->_lib_rope.function("rope_partial_f16");
  // The queries' RoPE under the Llama-4 attention temperature.
  if (cfg.attn_temp_beta != 0.0f) {
    m->_fn_rope_qscale = m->_lib_rope.function("rope_partial_qscale_f16");
    if (!m->_fn_rope_qscale.valid() || cfg.attn_temp_orig <= 0) {
      if (const SessionContextIntf* s = mc->session()) {
        s->warn(fmt("[qwen] the attention temperature's RoPE kernel "
                    "(rope_partial_qscale_f16) did not load -- model not "
                    "loaded"));
      }
      return nullptr;
    }
  }
  // Fused per-head RMSNorm + partial RoPE (decode): folds q_norm+rope_q
  // and k_norm+rope_k into one dispatch each. Optional -> falls back to
  // the separate rms + rope kernels.
  m->_fn_rms_rope = m->_lib_rope.function("rms_rope_partial_f16");
  m->_fn_mrope = m->_lib_rope.function("mrope_partial_f16");
  m->_fn_sdpa_paged = m->_lib_sdpa.function("sdpa_paged_causal_f16");
  m->_fn_sdpa_paged_split =
      m->_lib_sdpa.function("sdpa_paged_causal_split16_f16");
  m->_fn_sdpa_paged_kvl = m->_lib_sdpa.function("sdpa_paged_causal_kvl_f16");
  m->_fn_sdpa_paged_mb256 = m->_lib_sdpa.function("sdpa_paged_mb256_f16");
  // D<=128 multi-simdgroup paged decode (shared with the Llama path);
  // optional -- decode falls back to the scalar kernel if absent.
  m->_fn_sdpa_paged_mb = m->_lib_sdpa.function("sdpa_paged_mb_f16");
  m->_fn_sdpa_paged_qtile = m->_lib_sdpa.function("sdpa_paged_qtile_f16");
  // simdgroup_matrix key-split flash prefill (head_dim 256) -- M4-capable
  // (runs on every Apple GPU; the matmul2d sdpa_mma is M5-only).
  m->_fn_sdpa_paged_flash = m->_lib_sdpa.function("sdpa_paged_flash_f16");
  // Register-resident simdgroup_matrix flash prefill (paged KV, head_dim 256):
  // O stays in registers across the key scan (no per-block tg round-trip) ->
  // ~closes the 2x-roofline gap of the key-split sdpa_paged_flash at long ctx.
  m->_fn_sdpa_paged_mma = m->_lib_sdpa.function("sdpa_paged_mma_d256_f16");
  // Shared-prefix batched decode attention (head_dim 256). Optional: the
  // batched step falls back to the per-branch SDPA when either is absent.
  m->_fn_sdpa_shared_mb256 = m->_lib_sdpa.function("sdpa_shared_mb256_f16");
  m->_fn_sdpa_merge_mb256 = m->_lib_sdpa.function("sdpa_merge_mb256_f16");
  // Flash-decode-GQA serial attention (head_dim 256). Optional: serial decode
  // falls back to mb256 when either is absent or the shape is unsupported.
  m->_fn_sdpa_gqa = m->_lib_sdpa.function("sdpa_paged_gqa_mb256_f16");
  // Latency-optimal decode form (per-head simdgroup, UK key-unroll + vec4):
  // ~2x the all-G mb256 form at decode (head_dim % 128 == 0; D=256/128).
  m->_fn_sdpa_gqa_vec = m->_lib_sdpa.function("sdpa_paged_gqa_vec_f16");
  // Key-across-lanes block decode: each lane owns a key, NL/NE tiling -> no
  // per-key simd_sum (llama flash_attn_ext_vec port). head_dim 256 + 128.
  m->_fn_sdpa_gqa_kbl = m->_lib_sdpa.function("sdpa_paged_gqa_kbl_f16");
  // MLX-sdpa_vector port (head_dim 256): one TG per qhead, 32-simd key stripe
  // (32-lane head-dim), intra-TG merge -> partial; 2-pass split + merge.
  // ~10-13% faster than kbl at decode depth (8k-32k). Same oacc/m/l contract.
  m->_fn_sdpa_gqa_vec1 = m->_lib_sdpa.function("sdpa_paged_gqa_vec1_f16");
  // FAITHFUL MLX sdpa_vector_2pass (vec2 pass-1 = per-kvhead/G-simdgroup, no
  // intra-TG merge, block-strided keys; merge2 = MLX's coalesced 2pass_2).
  // 16-25% faster than kbl @8k-32k -- the production decode attention (D=256).
  m->_fn_sdpa_gqa_vec2  = m->_lib_sdpa.function("sdpa_paged_gqa_vec2_f16");
  m->_fn_sdpa_gqa_merge2 = m->_lib_sdpa.function("sdpa_gqa_merge2_f16");
  m->_fn_sdpa_gqa_kbl128 = m->_lib_sdpa.function("sdpa_paged_gqa_kbl128_f16");
  m->_fn_sdpa_gqa_merge = m->_lib_sdpa.function("sdpa_gqa_merge_f16");
  // The decode GQA attention kernel set loads its own member handles (dtype-
  // correct library); it's tuned + sized later in ensure_decode_scratch_.
  m->_decode_set.load(m->_lib_sdpa, cfg.use_bf16);
  m->_fn_gdn_step = m->_lib_gdn.function("qwen3_5_gated_delta_step_f16");
  // Prefill GDN step variant: 4 dv per simdgroup, k/q loaded once/step ->
  // 1.33x the per-dv kernel at prefill T (token-exact, plain MSL so it runs
  // on every GPU). Used only for prefill (T large); decode (T=1) keeps v1.
  m->_fn_gdn_step_ndv4 =
      m->_lib_gdn.function("qwen3_5_gated_delta_step_ndv4_f16");
  m->_fn_gdn_step_ndv2 =
      m->_lib_gdn.function("qwen3_5_gated_delta_step_ndv2_f16");
  if (const char* e = std::getenv("VPIPE_QWEN_GDN_V1")) {
    m->_gdn_force_v1 = (std::atoi(e) != 0);   // diagnostic A/B
  }
  if (mc->supports_matrix_cores() && cfg.gdn_k_dim == 128 &&
      cfg.gdn_v_dim == 128 && cfg.gdn_v_heads > 0) {
    if (const char* e = std::getenv("VPIPE_QWEN_GDN_CHUNK_MIN")) {
      m->_gdn_chunk_min = std::atoi(e);
    }
    if (m->_gdn_chunk_min > 0) {
      m->_lib_gdn_nax = mc->load_library("gdn_chunk_nax" + sfx);
      // VPIPE_QWEN_GDN_CHUNK_SP=<mask>: the kernel's split study arms
      std::string fn = "qwen3_5_gated_delta_chunk16_nax";
      if (const char* e = std::getenv("VPIPE_QWEN_GDN_CHUNK_SP")) {
        fn += std::string("_s") + e;
      }
      m->_fn_gdn_chunk16 = m->_lib_gdn_nax.function(fn);
    }
  }
  m->_fn_gdn_conv1d = m->_lib_gdn.function("qwen3_5_gdn_conv1d_silu_f16");
  m->_fn_gdn_prework = m->_lib_gdn.function("qwen3_5_gdn_prework_f16");
  m->_fn_gdn_step_ng =
      m->_lib_gdn.function("qwen3_5_gdn_step_norm_gate_f16");
  m->_fn_gdn_prework_tree =
      m->_lib_gdn.function("qwen3_5_gdn_prework_tree_f16");
  m->_fn_gdn_step_ng_tree =
      m->_lib_gdn.function("qwen3_5_gdn_step_norm_gate_tree_f16");
  m->_fn_gdn_prework_ctx =
      m->_lib_gdn.function("qwen3_5_gdn_prework_ctx_f16");
  m->_fn_gdn_step_ng_ctx =
      m->_lib_gdn.function("qwen3_5_gdn_step_norm_gate_ctx_f16");
  // A prefill's tokens a thread each, then the state tail (optional).
  m->_fn_gdn_conv1d_rows =
      m->_lib_gdn.function("qwen3_5_gdn_conv1d_silu_rows_f16");
  m->_fn_gdn_conv1d_tail = m->_lib_gdn.function("qwen3_5_gdn_conv1d_tail_f16");
  m->_fn_gdn_conv1d_ring =
      m->_lib_gdn.function("qwen3_5_gdn_conv1d_silu_ring_f16");
  m->_fn_gdn_step_ring =
      m->_lib_gdn.function("qwen3_5_gated_delta_step_ndv4_ring_f16");
  m->_fn_gdn_g_beta = m->_lib_gdn.function("qwen3_5_gdn_g_beta_f32");
  m->_fn_gdn_qk_norm = m->_lib_gdn.function("qwen3_5_gdn_qk_norm_f16");
  m->_fn_gdn_gated_rms = m->_lib_gdn.function("qwen3_5_gdn_gated_rms_f16");
  // Matrix-core (M5+) prefill GEMM: only when the GPU has hardware matrix
  // units. dequant a projection weight -> dense compute-elt scratch, then
  // run dense matmul2d (matrix units). Gated so older GPUs keep the steel
  // quantized GEMM (byte-identical behaviour). VPIPE_QWEN_NO_MMA=1 forces
  // the steel path even on M5 (A/B + safety).
  //
  // BOTH WIDTHS. This was 4-bit only, so every w8 checkpoint -- Qwen3-ASR,
  // every MOSS-TTS backbone, in-memory w8 included -- prefilled on the
  // steel GEMM on M5 and never reached the matrix units, nor the int8 tier
  // that lives inside this path. A w8 model dequantizes at its own width
  // (affine_dequant_w8g64, 4 values per word); the mixed (OptiQ) fused MLP
  // is 4-bit by construction and keeps the w4 kernel.
  if (mc->supports_matrix_cores()) {
    m->_lib_dequant = mc->load_library("affine_dequant" + sfx);
    m->_lib_dense_mma = mc->load_library("dense_gemm_mma" + sfx);
    // A 2-bit stack dequantizes at its own width (16 values a word); the
    // prefill's dequant grids read the width off quant_bits.
    m->_fn_dequant = m->_lib_dequant.function(w2 ? "affine_dequant_w2g128"
                                                 : "affine_dequant_w4g64");
    if (cfg.quant_bits == 8) {
      m->_fn_dequant8 = m->_lib_dequant.function("affine_dequant_" + g8);
    }
    if (cfg.hc()) {
      m->_fn_hc_dequant4 = m->_lib_dequant.function("affine_dequant_w4g64");
    }
    // Tile-adaptive dense matmul2d: 128x128 (8 simdgroups) for K <= 4096,
    // 128x256 for deeper K (down_proj) -- the 128x128 tile degrades past
    // K~4096 while 128x256 stays ~10 TFLOP/s at all depths (M5 tile sweep,
    // gemm_mma.tune). ~1.3-1.7x the prior 64x64 tile at prefill shapes.
    m->_fn_dense_mma = m->_lib_dense_mma.function("dense_gemm_mma_t_n128_f16");
    m->_fn_dense_mma_deep =
        m->_lib_dense_mma.function("dense_gemm_mma_t_n128x256_f16");
    if (cfg.hc()) {
      m->_fn_hc_down_silu =
          m->_lib_dense_mma.function("hc_down_silu_mma_m128_f16");
      m->_fn_hc_up_mix = m->_lib_dense_mma.function("hc_up_mix_mma_m64_f16");
    }
    m->_fn_swiglu_inter = m->_lib_elt.function("swiglu_interleaved_f16");
    m->_use_mma = m->_fn_dequant.valid() && m->_fn_dense_mma.valid() &&
                  m->_fn_dense_mma_deep.valid() &&
                  m->_fn_swiglu_inter.valid() &&
                  (cfg.quant_bits != 8 || m->_fn_dequant8.valid());
    // Matrix-core (matmul2d) flash attention: head_dim 256 (Qwen3.5) and 128
    // (Llama-3 / the Krea-2 Qwen3-VL text encoder). Optional: its absence just
    // leaves prefill attention on the key-split simdgroup flash / scalar path.
    if (cfg.head_dim == 256 || cfg.head_dim == 128) {
      m->_lib_sdpa_mma = mc->load_library("sdpa_mma" + sfx);
      m->_fn_sdpa_mma = m->_lib_sdpa_mma.function("sdpa_mma_f16");
      m->_fn_sdpa_mma_d128 = m->_lib_sdpa_mma.function("sdpa_mma_d128_f16");
      // The QSA prefill rows' attention on the matrix units (qwen4_exp).
      if (cfg.qsa_heads > 0) {
        m->_fn_qsa_attn_nax = m->_lib_sdpa_mma.function("qsa_attn_nax_f16");
        m->_fn_qsa_attn_nax2 =
            m->_lib_sdpa_mma.function("qsa_attn_nax2_f16");
      }
    }
    if (const char* e = std::getenv("VPIPE_QWEN_MMA_MIN_M")) {
      m->_mma_min_m = std::atoi(e);
    }
    if (const char* e = std::getenv("VPIPE_QWEN_MMA_ATTN_MIN_N")) {
      m->_mma_attn_min_n = std::atoi(e);
    }
    if (const char* e = std::getenv("VPIPE_QWEN_NO_MMA")) {
      if (std::atoi(e) != 0) { m->_use_mma = false; }
    }
    if (const char* e = std::getenv("VPIPE_QWEN_MMA_NODQ")) {
      m->_skip_dequant = (std::atoi(e) != 0);   // diagnostic only
    }
    // Split-K for the very deep down_proj contractions (fires only at
    // ffn = 17408 / 21504; inert on every other checkpoint).
    m->_splitk.load(mc, m->_lib_dense_mma, m->_lib_elt);
  // The hyper-connections' 10240-deep mixers split too: their 320 outputs
  // gave the single-op tile 2 x 16 threadgroups at a 2048-row piece.
  if (cfg.hc_lowrank > 0) { m->_splitk.min_k = 8192; }
  }
  // MoE prefill on the matrix cores: the routed experts' grouped GEMMs on
  // their NAX twins (the steel kernels' buffers and sorted tiles, weight
  // tiles staged by the same loader), and the shared expert on dequant +
  // matmul2d (encode_moe_mlp_). Optional per width -- a twin that does not
  // load leaves that width on steel. VPIPE_QWEN_MOE_NAX=0 keeps a forward
  // on steel (read per forward, so one load serves both arms of an A/B).
  m->_moe_nax = m->_use_mma && cfg.is_moe();
  if (m->_moe_nax) {
    m->_lib_moe_nax = mc->load_library("affine_qmm_grouped_nax" + sfx);
    auto fn = [&](const char* name) {
      return m->_lib_moe_nax.function(name);
    };
    m->_fn_moe_nax_swiglu_w4 = fn("affine_qmm_grouped_swiglu_nax_w4g64");
    m->_fn_moe_nax_swiglu_w5 = fn("affine_qmm_grouped_swiglu_nax_w5g64");
    m->_fn_moe_nax_swiglu_w8 = fn("affine_qmm_grouped_swiglu_nax_w8g64");
    m->_fn_moe_nax_down_w4 = fn("affine_qmm_grouped_nax_w4g64");
    m->_fn_moe_nax_down_w5 = fn("affine_qmm_grouped_nax_w5g64");
    m->_fn_moe_nax_down_w8 = fn("affine_qmm_grouped_nax_w8g64");
    // The formats registered before the library loaded take their 64-row
    // items' twins now.
    for (auto& [key, f] : m->_xfns) {
      m->attach_nax64_fns_(key / 1000, key % 1000, f);
    }
  }
  // The prefill GQA attention set loads its members now that mma/use_mma are
  // resolved (it's tuned later in ensure_decode_scratch_).
  // The M5 NAX attentions (plain + MLX's head-dim split) for the head_dim-256
  // full-attention layers: strided K/V the set gathers from the pool, so they
  // serve fresh and mid-context prefill alike. Matrix-core GPUs only.
  // Head dim 128 (Ministral-3, Qwen3-ASR) has the plain NAX entry too.
  if (m->_use_mma && (cfg.head_dim == 256 || cfg.head_dim == 128)) {
    m->_lib_attn_nax = mc->load_library("attn_steel_nax");
  }
  m->_prefill_set.load(m->_lib_sdpa, &m->_lib_attn, &m->_lib_sdpa_mma,
                       m->_use_mma, &m->_lib_attn_nax, cfg.use_bf16,
                       cfg.head_dim == 128 ? 128 : 256);
  // Pipelined-decode kernels (validated lazily in decode_pipelined, not
  // here, so non-pipelined model loads never depend on them).
  m->_fn_embed = m->_lib_elt.function(
      m->_embed_bits == 2 ? "dequant_embed_gather_w2_g128_f16"
      : m->_embed_bits != 8 ? "dequant_embed_gather_f16"
      : cfg.hc() && cfg.hc_group == 32 ? "dequant_embed_gather_w8_g32_f16"
                                       : "dequant_embed_gather_w8_f16");
  m->_fn_argmax = m->_lib_elt.function("argmax_f16");
  m->_fn_sample = m->_lib_elt.function("sample_topp_f16");
  // Two-stage parallel argmax + histogram multi-tg sampler (defaults; the
  // single-tg _fn_argmax/_fn_sample are the ARGMAX1/SAMPLE1 fallbacks).
  m->_fn_argmax_partial    = m->_lib_elt.function("argmax_partial_f16");
  m->_fn_argmax_combine    = m->_lib_elt.function("argmax_combine_f16");
  m->_fn_smp_max_partial   = m->_lib_elt.function("sample_max_partial_f16");
  m->_fn_smp_max_combine   = m->_lib_elt.function("sample_max_combine_f16");
  m->_fn_smp_zhist_partial = m->_lib_elt.function("sample_zhist_partial_f16");
  m->_fn_smp_zhist_combine = m->_lib_elt.function("sample_zhist_combine_f16");
  m->_fn_smp_thresh        = m->_lib_elt.function("sample_thresh_f16");
  m->_fn_smp_pick_partial  = m->_lib_elt.function("sample_pick_partial_f16");
  m->_fn_smp_pick_combine  = m->_lib_elt.function("sample_pick_combine_f16");
  m->_fn_seen_rows = m->_lib_elt.function("seen_rows_from_ids");
  m->_fn_lc_sample = m->_lib_elt.function("lc_sample_f16");
  m->_fn_lc_accept = m->_lib_elt.function("lc_accept_f16");
  m->_fn_lc_sample_batch = m->_lib_elt.function("lc_sample_batch_f16");
  if (!m->_fn_qmv.valid() || !m->_fn_qmv_add.valid() ||
      !m->_fn_qmv_swiglu.valid() || !m->_fn_qmm.valid() ||
      !m->_fn_qmm_swiglu.valid() || !m->_fn_transpose.valid() ||
      !m->_fn_rms.valid() ||
      !m->_fn_swiglu.valid() || !m->_fn_residual.valid() ||
      !m->_fn_mul_sigmoid.valid() ||
      !m->_fn_head_slice.valid() ||
      !m->_fn_kv_write_paged.valid() || !m->_fn_rope_partial.valid() ||
      !m->_fn_mrope.valid() || !m->_fn_sdpa_paged_mb256.valid() ||
      !m->_fn_sdpa_paged_qtile.valid() ||
      !m->_fn_sdpa_paged.valid() || !m->_fn_gdn_step.valid() ||
      !m->_fn_gdn_conv1d.valid() || !m->_fn_gdn_g_beta.valid() ||
      !m->_fn_gdn_qk_norm.valid() ||
      !m->_fn_gdn_gated_rms.valid()) {
    return nullptr;
  }
  if (const char* e = std::getenv("VPIPE_SDPA_MB_MIN")) {
    const int v = std::atoi(e);
    if (v >= 0) { m->_sdpa_mb_min = v; }
  }
  // Key-split flash prefill (M4 scalar path): on when the kernel loaded;
  // VPIPE_QWEN_NO_FLASH=1 forces the scalar qtile (A/B + safety).
  m->_flash_attn = m->_fn_sdpa_paged_flash.valid();
  if (const char* e = std::getenv("VPIPE_QWEN_NO_FLASH")) {
    if (std::atoi(e) != 0) { m->_flash_attn = false; }
  }
  // Shared-prefix batched decode attention: default ON, requires both
  // kernels; VPIPE_QWEN_SHARED_ATTN=0 forces the per-branch path (A/B).
  m->_shared_attn = m->_fn_sdpa_shared_mb256.valid()
                 && m->_fn_sdpa_merge_mb256.valid();
  if (const char* e = std::getenv("VPIPE_QWEN_SHARED_ATTN")) {
    if (std::atoi(e) == 0) { m->_shared_attn = false; }
  }
  // Flash-decode-GQA serial attention (head_dim <= 256, GQA G=Hq/Hkv<=4):
  // read each KV head once for all G query heads. Covers Qwen3.5 (D=256) and
  // the dense Qwen3-ASR text decoder (D=128, G=2), which both route here.
  // Default ON when capable; VPIPE_GQA_ATTN=0/1 overrides (legacy alias
  // VPIPE_QWEN_GQA_ATTN), VPIPE_GQA_SPLIT sets the split.
  const int gqa_g =
      (cfg.n_kv_heads > 0) ? cfg.n_heads / cfg.n_kv_heads : 0;
  const bool gqa_capable =
      m->_fn_sdpa_gqa.valid() && m->_fn_sdpa_gqa_merge.valid()
      && cfg.head_dim >= 32 && cfg.head_dim <= 256
      && (cfg.head_dim % 32 == 0) && cfg.n_kv_heads > 0
      && (cfg.n_heads % cfg.n_kv_heads == 0) && gqa_g >= 1 && gqa_g <= 8;
  m->_gqa_attn = gqa_capable;
  const char* gqa_e = std::getenv("VPIPE_GQA_ATTN");
  if (!gqa_e) { gqa_e = std::getenv("VPIPE_QWEN_GQA_ATTN"); }
  if (gqa_e) { m->_gqa_attn = gqa_capable && (std::atoi(gqa_e) != 0); }
  const char* gqa_nv = std::getenv("VPIPE_GQA_NO_VEC");
  if (gqa_nv && std::atoi(gqa_nv) != 0) { m->_gqa_vec = false; }
  // Key-across-lanes block decode: ON by default for head_dim 256/128
  // (token-exact + flatter long-ctx decode: +4.8% @8k on the 27B).
  // VPIPE_GQA_BLK=0 opts out.
  const bool kbl_ok =
      m->_fn_sdpa_gqa_kbl.valid() && m->_fn_sdpa_gqa_kbl128.valid();
  m->_gqa_blk = kbl_ok;
  if (const char* gb = std::getenv("VPIPE_GQA_BLK")) {
    m->_gqa_blk = (std::atoi(gb) != 0) && kbl_ok;
  }
  const char* gqa_s = std::getenv("VPIPE_GQA_SPLIT");
  if (!gqa_s) { gqa_s = std::getenv("VPIPE_QWEN_GQA_SPLIT"); }
  if (gqa_s) {
    const int v = std::atoi(gqa_s);
    if (v >= 1 && v <= 256) { m->_gqa_split = v; m->_gqa_split_fixed = true; }
  }
  // MAXM=4 / grouped-x MAXM=8 batched GEMV: read each weight ONCE per 4/8
  // rows vs the MAXM=2 form's ceil(m/2) grid.z tiles. Selected ADAPTIVELY by
  // row count in qmm_auto_ et al. (m=7..8 -> xp2, m in 3..4 -> MAXM=4, else
  // MAXM=2) for BOTH the MTP verify (n=3..4) and realtime-vqa batched decode.
  // _qmv4_enabled gates the MAXM=4 tier (VPIPE_MTP_QMV4).
  m->_qmv4_enabled = m->_fn_qmv_batch4.valid();
  if (const char* e = std::getenv("VPIPE_MTP_QMV4")) {
    m->_qmv4_enabled = m->_fn_qmv_batch4.valid() && (std::atoi(e) != 0);
  }
  // _qmv8_enabled gates the m=7..8 tall-tile tier (VPIPE_QMV_XP8: 0 = off
  // -> MAXM=2 tiling, 1 = bit-identical xp2 (default), 2 = half-dot xh16
  // opt-in; the function was picked at load above).
  m->_qmv8_enabled = m->_fn_qmv_batch8_xp.valid();
  if (const char* e = std::getenv("VPIPE_QMV_XP8")) {
    m->_qmv8_enabled = m->_fn_qmv_batch8_xp.valid() && (std::atoi(e) != 0);
  }
  // m=5..6 mixed 4+rest tiling (see _qmv_mix56). Worth it only when the
  // head tile is the fast xp4 form, so it shares the MAXM=4 tier gate.
  m->_qmv_mix56 =
      m->_qmv4_enabled && m->_fn_qmv_batch.valid();
  if (const char* e = std::getenv("VPIPE_QMV_MIX56")) {
    m->_qmv_mix56 = m->_qmv_mix56 && (std::atoi(e) != 0);
  }
  // Seed the per-m batched-GEMV plans with the static (M5-measured)
  // ladder; the first decode refines them per machine via the probe.
  m->qmv_ladder_defaults_();
  // Leviathan-Chen MTP sampling (opt-in; default off keeps the exact-match
  // sampler that's token-exact vs serial). VPIPE_MTP_LEVIATHAN=1 enables.
  if (const char* e = std::getenv("VPIPE_MTP_LEVIATHAN")) {
    m->_leviathan = (std::atoi(e) != 0) && m->_fn_copy.valid();
  }
  // Decode category profiler: only when VPIPE_QWEN_CATPROF is set does the
  // decode step read VPIPE_QWEN_DUP_CAT (so production never pays a
  // per-step getenv). See encode_decode_step_ / metal_asr_decode_catprof.
  m->_catprof = std::getenv("VPIPE_QWEN_CATPROF") != nullptr;

  // Native k-quant (GGUF) detection: GgufQwen35Converter tags linear
  // weights with a k-quant family dtype ("Q4K"/"Q5K"/"Q6K") instead of the
  // affine U32+scales+biases triple. Probe a tensor present on every layer.
  {
    const std::string pn =
        cfg.weight_prefix + cfg.model_seg + "layers.0.mlp.gate_proj.weight";
    const auto* probe = wts->info(pn);
    m->_kquant = probe != nullptr &&
        (probe->dtype == "Q4K" || probe->dtype == "Q5K" ||
         probe->dtype == "Q6K");
    // ModelOpt NVFP4 (its codes U8 beside an E4M3 scale per 16): the
    // k-quant route as KQ::kNVFP4, unless VPIPE_NVFP4_DENSE asks for the
    // dense reference (the dense probe below then takes it, to_elt
    // dequantizing each NVFP4 weight).
    if (probe != nullptr && probe->dtype == "U8" &&
        H.nvfp4_source(pn)) {
      const char* e = std::getenv("VPIPE_NVFP4_DENSE");
      if (e == nullptr || std::atoi(e) == 0) {
        m->_kquant = true;
        m->_nvfp4 = true;
      }
    }
    // GDN v-head order follows the FILE, not the quantization -- see
    // _gdn_strided_v. Every GGUF is strided; an all-Q8_0 one is repacked
    // to affine and so is NOT _kquant, which is why this is a separate
    // probe rather than a reuse of the flag above.
    // A hyper-connection model's GGUF converter puts the heads back in
    // the release's order (gguf-qwen4exp.h): its GDN runs that layout.
    m->_gdn_strided_v = wts != nullptr && wts->is_gguf() && !cfg.hc();
  }
  // The GDN's q / k normalization: the reference (transformers, fla) is
  // an L2 norm with its eps on the SUM of squares, rsqrt(sum + eps); MLX
  // -- which this path was verified token-exact against -- an RMSNorm
  // with it on the mean, rsqrt(sum / Dk + eps): an eps Dk times larger,
  // which reaches a q or k of small norm. A ternary stack has them: its
  // coarse conv taps leave a sequence's first rows on one tap, and there
  // MLX's form put Bonsai 1 0.0071 from the fp32 reference against 0.0006
  // with the reference's (f16; layer 0's first row 0.045). So a 2-bit
  // stack takes the reference's form. MEASURED on Qwen3.5-4B the two
  // forms are 6.4e-3 apart in logits too; that family keeps MLX's.
  // VPIPE_QWEN_GDN_L2_EPS=0|1 forces either.
  const bool l2_eps = [&] {
    const char* e = std::getenv("VPIPE_QWEN_GDN_L2_EPS");
    return e != nullptr && *e != 0 ? std::atoi(e) != 0
                                   : cfg.quant_bits == 2 || cfg.gdn_l2_sum_eps;
  }();
  m->_gdn_qk_eps = l2_eps && cfg.gdn_k_dim > 0
                       ? cfg.rms_eps / (float)cfg.gdn_k_dim
                       : cfg.rms_eps;
  // Prism Hadamard v1 (see _prism): the converter states the contract it
  // checked as pseudo-tensors, or that it could not.
  if (wts->has("prism.hadamard.unsupported")) {
    if (const SessionContextIntf* s = mc->session()) {
      s->warn(fmt("[qwen] this GGUF's prism.hadamard rotation is not one this "
              "model runs (version 1, block 1024, explicit signs over the "
              "known projections) -- model not loaded"));
    }
    return nullptr;
  }
  if (wts->has("prism.hadamard.signs." + std::to_string(cfg.hidden))) {
    m->_prism = true;
    m->_prism_grouped = wts->has("prism.hadamard.gdn_v_grouped");
    // Every width a rotated input has: the hidden (q|k|v, the GDN in_proj,
    // gate|up, the head, the table's inverse), the attention output, the
    // GDN output, the feed-forward.
    std::vector<int> widths = {cfg.hidden, cfg.qd(), cfg.ffn_inner};
    if (cfg.gdn_v_heads > 0) { widths.push_back(cfg.value_dim()); }
    for (int K : widths) {
      if (m->prism_signs_(K) != nullptr) { continue; }
      const std::string n = "prism.hadamard.signs." + std::to_string(K);
      SharedBuffer b = K % 1024 == 0 ? H.to_f32(n) : SharedBuffer{};
      if (b.empty() || b.byte_size() != (std::size_t)K * 4) {
        if (const SessionContextIntf* s = mc->session()) {
          s->warn(fmt("[qwen] prism.hadamard: no {}-wide signs (or the "
                      "width is not a multiple of 1024) -- model not "
                      "loaded", K));
        }
        return nullptr;
      }
      m->_prism_signs.emplace_back(K, std::move(b));
    }
  }
  // Unquantized dense (raw-HF bf16/f16) detection: a representative linear has
  // a `.weight` but NO `.scales` (the affine triple). Probe the last layer's
  // mlp.down_proj (present on every layer). Dense routes the plain f16 GEMM/
  // GEMV; force the quant/mixed flags off so it never takes those paths.
  {
    const int dL = cfg.n_layers > 0 ? cfg.n_layers - 1 : 0;
    // Dense MLP has mlp.down_proj; a MoE layer has only mlp.switch_mlp.
    // down_proj (the per-expert slab) -- probe whichever exists.
    const std::string base = cfg.weight_prefix + cfg.model_seg + "layers." +
                             std::to_string(dL) + ".";
    std::string dp = base + "mlp.down_proj";
    bool moe_raw = false;
    if (!wts->has(dp + ".weight") && !wts->has(dp + ".scales")) {
      // Raw-HF MoE: fused 3D experts (no .weight suffix, no .scales).
      dp = base + "mlp.experts.down_proj";
      moe_raw = wts->has(dp) && !wts->has(dp + ".scales");
    }
    // (A hyper-connection model's loader takes a dense module or dense
    // experts per tensor -- build_hc_layer_ -- inside its own forward.)
    if (!m->_kquant && !cfg.hc() &&
        ((wts->has(dp + ".weight") && !wts->has(dp + ".scales")) || moe_raw)) {
      m->_dense = true;
      m->_kquant = false;
      m->_mixed = false;
    }
    // Per-expert block-FP8 routed experts (Fish Audio Drama 3): a dense
    // bf16 backbone whose experts are E4M3 codes + 128x128 block scales,
    // one tensor per expert. Dense in every other respect.
    const std::string ep = base + "mlp.experts.0.down_proj";
    const auto* epi = wts->info(ep + ".weight");
    if (!m->_kquant && cfg.is_moe() && epi != nullptr &&
        epi->dtype == "F8_E4M3" && wts->has(ep + ".weight_scale_inv")) {
      m->_dense = true;
      m->_mixed = false;
      m->_fp8_experts = true;
    }
    // ...or GPTQ int4 per expert (fishaudio/drama-3-int4): the experts
    // converted to the affine w4 path's slabs, the GPTQ projections of the
    // dense layers dequantized where the dense path reads them.
    const auto* eqi = wts->info(ep + ".qweight");
    if (!m->_kquant && cfg.is_moe() && eqi != nullptr &&
        eqi->dtype == "I32" && wts->has(ep + ".scales")) {
      m->_dense = true;
      m->_mixed = false;
      m->_gptq_experts = true;
    }
  }
  // An affine stack whose GDN in_proj a|b are dense (the ternary GGUF):
  // probed on the first linear-attention layer.
  if (!m->_kquant && !m->_dense && !m->_mixed && !cfg.hc()) {
    for (int L = 0; L < cfg.n_layers; ++L) {
      if (cfg.layer_is_full(L)) { continue; }
      const std::string a = cfg.weight_prefix + cfg.model_seg + "layers." +
                            std::to_string(L) + ".linear_attn.in_proj_a";
      m->_ab_dense = wts->has(a + ".weight") && !wts->has(a + ".scales");
      break;
    }
  }
  if (m->_prism && (m->_kquant || m->_dense || m->_mixed || cfg.hc() ||
                    cfg.is_moe() || cfg.quant_bits != 2)) {
    if (const SessionContextIntf* s = mc->session()) {
      s->warn(fmt("[qwen] prism.hadamard rotation is run for a uniform 2-bit "
              "dense-MLP stack only -- model not loaded"));
    }
    return nullptr;
  }
  // RAW-SOURCE LAYERS (metal-qwen-raw-layers.h): in-memory w8 and/or
  // decode-capable streaming of a raw dense backbone. Decided HERE -- once
  // the checkpoint is known to be raw, before the layers are built and
  // before the dense kernels load -- because quantizing changes which
  // path the whole forward takes: the model becomes an affine w8 one, not
  // a dense one. The affine kernels above were loaded for cfg.quant_bits,
  // so a quantizing build needs that to be 8 too.
  if (m->_dense && (cfg.load_quant_bits == 8 || cfg.stream_decode)) {
    // A hybrid also needs its checkpoint laid out as the config says --
    // the rule streams_raw() gives a caller before it builds.
    if (!raw_eligible_(cfg) || (!cfg.dense && !hyb_servable_(*wts, cfg))) {
      if (const SessionContextIntf* s = mc->session()) {
        s->info(fmt("[qwen] in-memory quantization / decode streaming need "
                    "a backbone_only bf16 model with per-head q/k norms and "
                    "no attention bias -- dense full attention with plain "
                    "RMSNorm, or (decode streaming only) a gated-DeltaNet "
                    "hybrid; this one loads {}",
                    m->_stream_layers ? "prefill-streamed" : "resident"));
      }
    } else if (cfg.load_quant_bits == 8 && cfg.quant_bits != 8) {
      if (const SessionContextIntf* s = mc->session()) {
        s->warn(fmt("[qwen] load_quant_bits 8 needs quant_bits 8 (the "
                    "affine kernels were chosen for {}); loading dense",
                    cfg.quant_bits));
      }
    } else {
      m->_raw = true;
      m->_raw_quant = cfg.load_quant_bits == 8;
      if (m->_raw_quant) { m->_dense = false; }
      // Decode streaming takes the place of the prefill-only mechanism and
      // its pinned prefix: the resident set is grown by measurement.
      m->_stream_layers = cfg.stream_decode;
      m->_rs = std::make_unique<RawStream>(m.get(), mc, m->_raw_quant,
                                           cfg.stream_decode);
      if (!m->_rs->init()) {
        if (const SessionContextIntf* s = mc->session()) {
          s->warn(fmt("[qwen] raw-source layers: the build kernel did not "
                      "load (affine_quant_rows_w8g64 / copy_f16); model not "
                      "loaded"));
        }
        return nullptr;
      }
    }
  }
  // A STREAMED PACK: an affine w8 group-64 checkpoint whose layers the plan
  // said cannot all be held. They are the products already, short of the
  // q|k|v and gate|up fusions, so they stream through the same slots at
  // half a raw bf16 source's bytes (metal-qwen-raw-layers.h).
  if (!m->_raw && !m->_dense && !m->_kquant && !m->_mixed &&
      cfg.stream_decode) {
    if (cfg.quant_bits == 8 && raw_eligible_(cfg) &&
        pack_streamable_(*wts, cfg)) {
      m->_raw = true;
      m->_raw_quant = true;
      m->_raw_pack = true;
      m->_stream_layers = true;
      m->_rs = std::make_unique<RawStream>(m.get(), mc, /*quantize=*/true,
                                           /*stream=*/true, /*pack=*/true);
      if (!m->_rs->init()) {
        if (const SessionContextIntf* s = mc->session()) {
          s->warn(fmt("[qwen] streaming a w8 pack: copy_rows_u32 did not "
                      "load; model not loaded"));
        }
        return nullptr;
      }
    } else if (const SessionContextIntf* s = mc->session()) {
      s->info(fmt("[qwen] decode streaming of a pack needs a dense "
                  "full-attention backbone_only bf16 model quantized "
                  "uniformly to affine w8 group 64; this {}-bit one loads "
                  "{}", cfg.quant_bits,
                  m->_stream_layers ? "prefill-streamed" : "resident"));
    }
  }
  // AN NVFP4 STACK streams through the slots or not at all: its sources
  // are the codes and block scales as they sit, its products the served
  // super-blocks (RawStream's nv kind), and residency grows the kept set.
  // It never takes the prefill path's pinned prefix, which no format
  // added since pin_frac's retirement does: where the slots cannot serve
  // it, it loads resident, said.
  if (m->_nvfp4 && (cfg.stream_decode || m->_stream_layers)) {
    if (cfg.stream_decode && nv_servable_(*wts, cfg)) {
      m->_raw = true;
      m->_raw_nv = true;
      m->_stream_layers = true;
      m->_rs = std::make_unique<RawStream>(m.get(), mc, /*quantize=*/false,
                                           /*stream=*/true, /*pack=*/false,
                                           /*nvfp4=*/true);
      if (!m->_rs->init()) {
        if (const SessionContextIntf* s = mc->session()) {
          s->warn(fmt("[qwen] streaming an NVFP4 stack: nvfp4_serve did "
                      "not load; model not loaded"));
        }
        return nullptr;
      }
    } else {
      m->_stream_layers = false;
      if (const SessionContextIntf* s = mc->session()) {
        s->info(fmt("[qwen] an NVFP4 stack streams through the slots only "
                    "as a dense full-attention backbone_only bf16 model, "
                    "every projection NVFP4 of one spelling, a multiple of "
                    "256 inputs; this one loads resident"));
      }
    }
  }
  if (m->_dense) {
    // Dense f16 GEMM/GEMV (the same kernels the k-quant prefill runs post-
    // dequant) + the in-stream embed gather. dense_gemm_ rides the matrix
    // units when present (_use_mma, resolved above); the steel GEMM is the
    // M4 / small-M fallback.
    m->_lib_dense = mc->load_library("dense_gemm" + sfx);
    m->_fn_dense_gemm = m->_lib_dense.function("dense_gemm_t_f16");
    m->_fn_dense_gemv = m->_lib_dense.function("dense_gemv_t_f16");
    m->_fn_embed_dense = m->_lib_elt.function("embed_gather_f16");
    if (!m->_fn_dense_gemm.valid() || !m->_fn_dense_gemv.valid() ||
        !m->_fn_embed_dense.valid()) {
      return nullptr;
    }
    if (cfg.is_moe()) {
      // Dense f16 MoE gather GEMVs (raw-HF bf16 MoE); reuse the affine path's
      // weight-free route/combine/finalize kernels (loaded for any is_moe()).
      m->_fn_moe_gather_swiglu_dense =
          m->_lib_dense.function("dense_moe_gather_swiglu_f16");
      m->_fn_moe_gather_down_dense =
          m->_lib_dense.function("dense_moe_gather_down_f16");
      m->_fn_moe_gate_dense = m->_lib_dense.function("dense_moe_gate_f16");
      if (!m->_fn_moe_gather_swiglu_dense.valid() ||
          !m->_fn_moe_gather_down_dense.valid() ||
          !m->_fn_moe_gate_dense.valid()) {
        return nullptr;
      }
      m->_fn_swiglu_il = m->_lib_elt.function("swiglu_interleaved_f16");
      if (!m->_fn_swiglu_il.valid()) { return nullptr; }
      if (m->_fp8_experts) {
        m->_fn_moe_gather_swiglu_fp8 =
            m->_lib_dense.function("dense_moe_gather_swiglu_fp8");
        m->_fn_moe_gather_down_fp8 =
            m->_lib_dense.function("dense_moe_gather_down_fp8");
        // The kernels read a lane's 16 codes inside one 128-wide block.
        const bool shape_ok = cfg.hidden % 512 == 0 &&
                              cfg.moe_inner % 512 == 0 &&
                              cfg.moe_inner % 128 == 0;
        m->_fn_moe_qmm_grouped_swiglu_fp8 =
            m->_lib_qmm.function("fp8_qmm_grouped_swiglu_b128");
        m->_fn_moe_qmm_grouped_fp8 =
            m->_lib_qmm.function("fp8_qmm_grouped_down_b128");
        if (const char* e = std::getenv("VPIPE_QWEN_MOE_FP8_GROUPED_MIN")) {
          m->_fp8_grouped_min = std::max(1, std::atoi(e));
        }
        if (!m->_fn_moe_gather_swiglu_fp8.valid() ||
            !m->_fn_moe_gather_down_fp8.valid() ||
            !m->_fn_moe_qmm_grouped_swiglu_fp8.valid() ||
            !m->_fn_moe_qmm_grouped_fp8.valid() || !shape_ok) {
          if (const SessionContextIntf* s = mc->session()) {
            s->error(fmt("[qwen] block-FP8 experts: {}",
                         shape_ok ? "the fp8 gather kernels did not load"
                                  : "hidden and moe_inner must be "
                                    "multiples of 512"));
          }
          return nullptr;
        }
      }
      // Single-zero pair_eid for the shared-expert gather (slab 0, top_k=1).
      m->_moe_zero_eid = mc->make_shared_buffer(sizeof(std::int32_t));
      if (m->_moe_zero_eid.empty()) { return nullptr; }
      *static_cast<std::int32_t*>(m->_moe_zero_eid.contents()) = 0;
    }
  } else if (m->_dense_embed) {
    // MOSS-TTS affine backbone with a bf16 embed/tied-head: the backbone runs
    // the affine kernels, but the muxer gather + tied lm_head need the dense
    // f16 GEMV/GEMM (full-precision head). Load just those.
    m->_lib_dense = mc->load_library("dense_gemm" + sfx);
    m->_fn_dense_gemm = m->_lib_dense.function("dense_gemm_t_f16");
    m->_fn_dense_gemv = m->_lib_dense.function("dense_gemv_t_f16");
    m->_fn_embed_dense = m->_lib_elt.function("embed_gather_f16");
    if (!m->_fn_dense_gemm.valid() || !m->_fn_dense_gemv.valid() ||
        !m->_fn_embed_dense.valid()) {
      return nullptr;
    }
  }
  if (m->_kquant) {
    m->_fn_qmv_q4k = m->_lib_elt.function("qmv_q4k_f16");
    m->_fn_qmv_q5k = m->_lib_elt.function("qmv_q5k_f16");
    // q6_K decode qmv: r2n8 (RPS=2, NSG=8 -> 16 rows/tg) is the sweep winner
    // across the real Q6_K shapes (best on gdn_qkv, ~tied on ffn_down/lm_head).
    // Fall back to r4n2 (the original v2, 8 rows/tg) then the scalar q6k.
    m->_fn_qmv_q6k = m->_lib_elt.function("qmv_q6k_v2_r2n8_f16");
    m->_q6k_nsg = 8;  m->_q6k_rpt = 16;
    if (!m->_fn_qmv_q6k.valid()) {
      m->_fn_qmv_q6k = m->_lib_elt.function("qmv_q6k_v2_f16");
      m->_q6k_nsg = 2;  m->_q6k_rpt = 8;
    }
    if (!m->_fn_qmv_q6k.valid()) {
      m->_fn_qmv_q6k = m->_lib_elt.function("qmv_q6k_f16");
      m->_q6k_nsg = 2;  m->_q6k_rpt = 8;
    }
    // Batched k-quant GEMV (MTP verify weight-bound matmul, weight read once
    // across the 2-row tile). Optional -- kqmv_batch_ loops single-row qmv when
    // unavailable or when VPIPE_GGUF_MTP_LOOPED_GEMV is set (A/B baseline).
    m->_fn_qmv_q4k_batch = m->_lib_elt.function("qmv_q4k_batch_f16");
    m->_fn_qmv_q5k_batch = m->_lib_elt.function("qmv_q5k_batch_f16");
    m->_fn_qmv_q6k_batch = m->_lib_elt.function("qmv_q6k_batch_f16");
    // MAXM=4 twins: the depth-2 MTP verify (n=3..4) reads the weight ONCE (one
    // tile) vs the MAXM=2 form's 2 grid.z tiles. The _qmv4_enabled gate above
    // keyed off the affine batch4 (absent on the k-quant path), so re-derive it
    // here from the k-quant twins, honoring the same VPIPE_MTP_QMV4 override.
    m->_fn_qmv_q4k_batch4 = m->_lib_elt.function("qmv_q4k_batch4_f16");
    m->_fn_qmv_q5k_batch4 = m->_lib_elt.function("qmv_q5k_batch4_f16");
    m->_fn_qmv_q6k_batch4 = m->_lib_elt.function("qmv_q6k_batch4_f16");
    {
      const bool kq4 = m->_fn_qmv_q4k_batch4.valid()
          && m->_fn_qmv_q5k_batch4.valid() && m->_fn_qmv_q6k_batch4.valid();
      bool qmv4_on = true;
      if (const char* e = std::getenv("VPIPE_MTP_QMV4")) {
        qmv4_on = std::atoi(e) != 0;
      }
      m->_qmv4_enabled = m->_qmv4_enabled || (kq4 && qmv4_on);
    }
    m->_fn_embed_q6k = m->_lib_elt.function("embed_gather_q6k_f16");
    m->_fn_embed_q4k = m->_lib_elt.function("embed_gather_q4k_f16");
    m->_fn_dequant_q4k = m->_lib_elt.function("dequant_q4k_f16");
    m->_fn_dequant_q5k = m->_lib_elt.function("dequant_q5k_f16");
    m->_fn_dequant_q6k = m->_lib_elt.function("dequant_q6k_f16");
    m->_fn_copy = m->_lib_elt.function("copy_f16");
    // Q4_K->affine-g32 repack (opt-in): decode qmv (+fused-add), the GPU
    // repack kernel, and the affine g32 prefill dequant.
    m->_fn_qmv_w4g32 = m->_lib_qmv.function("affine_qmv_w4g32");
    m->_fn_qmv_w4g32_add = m->_lib_qmv.function("affine_qmv_w4g32_add");
    m->_fn_repack_q4k = m->_lib_elt.function("repack_q4k_to_affine_g32");
    m->_lib_dequant = mc->load_library("affine_dequant" + sfx);
    m->_fn_dequant_w4g32 = m->_lib_dequant.function("affine_dequant_w4g32");
    m->_lib_dense = mc->load_library("dense_gemm" + sfx);
    m->_fn_dense_gemm = m->_lib_dense.function("dense_gemm_t_f16");
    m->_fn_dense_gemv = m->_lib_dense.function("dense_gemv_t_f16");
    // NVFP4: its qmv, the batched pair (optional, as the k-quants'), its
    // dequant; its bf16 token table through the dense gather.
    m->_fn_qmv_nvfp4 = m->_lib_elt.function("qmv_nvfp4_f16");
    m->_fn_qmv_nvfp4_batch = m->_lib_elt.function("qmv_nvfp4_batch_f16");
    m->_fn_qmv_nvfp4_batch4 = m->_lib_elt.function("qmv_nvfp4_batch4_f16");
    m->_fn_dequant_nvfp4 = m->_lib_elt.function("dequant_nvfp4_f16");
    m->_fn_scale_cols = m->_lib_elt.function("scale_cols_inplace_f16");
    if (m->_nvfp4) {
      m->_fn_embed_dense = m->_lib_elt.function("embed_gather_f16");
      if (!m->_fn_qmv_nvfp4.valid() || !m->_fn_dequant_nvfp4.valid() ||
          !m->_fn_embed_dense.valid() || !m->_fn_scale_cols.valid()) {
        return nullptr;
      }
    }
    if (!m->_fn_qmv_q4k.valid() || !m->_fn_qmv_q5k.valid() ||
        !m->_fn_qmv_q6k.valid() || !m->_fn_embed_q6k.valid() ||
        !m->_fn_embed_q4k.valid() ||
        !m->_fn_dequant_q4k.valid() || !m->_fn_dequant_q5k.valid() ||
        !m->_fn_dequant_q6k.valid() || !m->_fn_copy.valid() ||
        !m->_fn_dense_gemm.valid() || !m->_fn_dense_gemv.valid()) {
      return nullptr;
    }
  }

  // Mixed-precision affine (OptiQ): the de-fused per-tensor path needs BOTH
  // bit widths' kernels (the 4-bit set is already loaded above as _fn_qmv/
  // _add/_qmm). Add the 8-bit qmv/qmv_add/steel-qmm, the affine dequant
  // (w4+w8) and the dense f16 GEMM/GEMV for the heterogeneous-bit prefill
  // (dequant each part into one f16 scratch -> one dense GEMM, the k-quant
  // strategy). The dequant + dense path is needed on EVERY GPU here, so load
  // them independent of matrix cores (M5 already loaded _fn_dequant +
  // dense_mma in the block above; dense_gemm_ picks the matrix units there).
  // MoE needs the w8 set too (router mlp.gate + shared_expert_gate are w8):
  // qmv8 for decode-router, qmm8 for prefill-router, dequant8/dense for the
  // prefill router dequant->GEMM fallback.
  if (m->_mixed || cfg.is_moe()) {
    // (A hyper-connection model's router and shared-expert gate are w8 at
    // its own group, as its projections are.)
    m->_fn_qmv8 = m->_lib_qmv.function("affine_qmv_" + g8);
    m->_fn_qmv8_add = m->_lib_qmv.function("affine_qmv_" + g8 + "_add");
    m->_fn_qmv8_batch = m->_lib_qmv.function("affine_qmv_batch_w8g64");
    // w8 tiers mirror the w4 ladder: xp forms by default (bit-identical
    // per row; VPIPE_QMV_XP4=0 reverts the MAXM=4 tier), plus the tall
    // xp8 twin (used by vqmm_ per the probed _qmv_plan).
    m->_fn_qmv8_batch4 = m->_lib_qmv.function("affine_qmv_batch4_xp_w8g64");
    if (const char* e = std::getenv("VPIPE_QMV_XP4");
        (e && std::atoi(e) == 0) || !m->_fn_qmv8_batch4.valid()) {
      m->_fn_qmv8_batch4 = m->_lib_qmv.function("affine_qmv_batch4_w8g64");
    }
    m->_fn_qmv8_batch8_xp =
        m->_lib_qmv.function("affine_qmv_batch8_xp2_w8g64");
    m->_fn_qmm8 = m->_lib_qmm.function("affine_qmm_steel_" + g8);
    if (!m->_fn_dequant.valid()) {       // not taken the M5 mma path above
      m->_lib_dequant = mc->load_library("affine_dequant" + sfx);
      m->_fn_dequant = m->_lib_dequant.function("affine_dequant_w4g64");
    }
    m->_fn_dequant8 = m->_lib_dequant.function("affine_dequant_" + g8);
    m->_fn_requant_w8w4 =
        m->_lib_dequant.function("affine_requant_w8_to_w4_g64");
    if (!m->_fn_dense_gemm.valid()) {    // not taken the k-quant path
      m->_lib_dense = mc->load_library("dense_gemm" + sfx);
      m->_fn_dense_gemm = m->_lib_dense.function("dense_gemm_t_f16");
      m->_fn_dense_gemv = m->_lib_dense.function("dense_gemv_t_f16");
    }
    if (!m->_fn_qmv8.valid() || !m->_fn_qmv8_add.valid() ||
        !m->_fn_qmm8.valid() || !m->_fn_dequant.valid() ||
        !m->_fn_dequant8.valid() || !m->_fn_dense_gemm.valid() ||
        !m->_fn_dense_gemv.valid()) {
      return nullptr;
    }
    if (cfg.hc()) {
      // A shared expert a pack left unquantized (MLX's 4-bit pack's MTP
      // head): its gate and the interleaved SwiGLU (encode_moe_mlp_).
      m->_fn_moe_gate_dense = mc->load_library("dense_gemm" + sfx)
                                  .function("dense_moe_gate_f16");
      m->_fn_swiglu_il = m->_lib_elt.function("swiglu_interleaved_f16");
      if (!m->_fn_moe_gate_dense.valid() || !m->_fn_swiglu_il.valid()) {
        return nullptr;
      }
    }
  }

  // The per-layer weight helpers live on LayerLoad (see the header) so the
  // streaming prefill runs the same code. These aliases keep the call sites
  // below spelled as they were.
  const bool bf16 = H.bf16;
  const bool fold_norm_plus_one = H.fold_norm_plus_one;
  auto to_f16 = [&](const std::string& n) { return H.to_f16(n); };
  auto qtri = [&](const std::string& pfx, SharedBuffer& w, SharedBuffer& s,
                  SharedBuffer& b) { return H.qtri(pfx, w, s, b); };
  auto fuse_f16 = [&](const std::vector<std::string>& names,
                      SharedBuffer& out) { return H.fuse_f16(names, out); };
  auto add_one_f16 = [&](SharedBuffer& b) { H.add_one_f16(b); };
  auto load_kq = [&](const std::string& n, SharedBuffer& b, KQ& t) {
    return H.load_kq(n, b, t);
  };
  auto fuse_kq = [&](const std::string& n1, const std::string& n2,
                     SharedBuffer& b, KQ& t, int& nrows) {
    return H.fuse_kq(n1, n2, b, t, nrows);
  };

  // ---- routed experts in a cache (Config::expert_cache_bytes) ---------
  // Decided before the stack is built: a streamed model's layers load
  // everything but their routed experts. The cache serves the per-expert
  // layouts (block FP8, GPTQ int4) and MLX affine at one gate|up width and
  // one down width throughout; anything else loads resident, and says so.
  // VPIPE_MOE_EXPERT_CACHE_MB is the A/B: a cache of that size whatever
  // the engine decided (0 = every expert resident).
  if (const char* e = std::getenv("VPIPE_MOE_EXPERT_CACHE_MB")) {
    m->_cfg.expert_cache_bytes =
        (std::size_t)std::max(0LL, std::atoll(e)) << 20;
  }
  // A GGUF whose routed experts are all formats the native kernels read:
  // they run from their own blocks, so through the cache whatever its size
  // (every expert resident where nothing else was asked).
  const std::size_t asked_cache = m->_cfg.expert_cache_bytes;
  if (cfg.is_moe() && m->_ws->src().is_gguf() &&
      gguf_native_experts_(m->_ws->dir(), cfg.n_layers, cfg.hidden,
                           cfg.moe_inner, &m->_x_types, cfg.gguf_head)) {
    m->_x_native = true;
    if (m->_cfg.expert_cache_bytes == 0) {
      m->_cfg.expert_cache_bytes = std::numeric_limits<std::size_t>::max() / 4;
    }
  }
  // A hyper-connection model's UNQUANTIZED routed experts (Qwen4's release:
  // experts.gate_up_proj / down_proj, Hugging Face's stacks), read as
  // stored, resident or cached (Layer::e_dense).
  m->_x_dense =
      cfg.hc() && cfg.is_moe() &&
      wts->has(cfg.weight_prefix + cfg.model_seg +
               "layers.0.mlp.experts.gate_up_proj");
  if (m->_cfg.expert_cache_bytes > 0 && cfg.is_moe()) {
    std::string why;
    if (m->_kquant || m->_raw || m->_stream_layers || cfg.calib_stream) {
      why = "this load already streams or converts its layers another way";
    } else if (m->_fp8_experts || m->_gptq_experts || m->_x_native ||
               m->_x_dense) {
      // One tensor per expert, or a GGUF's own blocks: nothing more to ask.
    } else if (m->_dense) {
      why = "a dense (bf16) MoE has no expert-cache layout yet";
    } else if (m->_mixed) {
      why = "its routed experts are not one width throughout";
    } else {
      for (int L = 0; L < cfg.n_layers && why.empty(); ++L) {
        const std::string p = cfg.weight_prefix + cfg.model_seg + "layers." +
                              std::to_string(L) + ".mlp.switch_mlp.";
        const int gb = H.affine_bits(p + "gate_proj", cfg.hidden);
        const int ub = H.affine_bits(p + "up_proj", cfg.hidden);
        const int db = H.affine_bits(p + "down_proj", cfg.moe_inner);
        const int gg = affine_group(p + "gate_proj", cfg.hidden);
        const int dg = affine_group(p + "down_proj", cfg.moe_inner);
        // A hyper-connection model's experts at 5 or 6 bits, or at group
        // 32, run the kernels that offset a slot in 64 bits.
        // Gate|up and down may differ there (a GGUF's: gate|up at its
        // format's width, down at its own): each runs its own kernels.
        auto w_ok = [](int b) { return b == 4 || b == 5 || b == 6 || b == 8; };
        const bool hc_ok = cfg.hc() && w_ok(gb) && w_ok(db) &&
                           (gg == 32 || gg == 64);
        if (gb != ub || gg != dg ||
            (((gb != 4 && gb != 8) || (db != 4 && db != 8) || gg != 64) &&
             !hc_ok)) {
          why = "its routed experts are not one width throughout";
        } else if (L == 0) {
          m->_x_gb = gb;
          m->_x_db = db;
          m->_x_group = gg;
        } else if (gb != m->_x_gb || db != m->_x_db || gg != m->_x_group) {
          why = "its routed experts are not one width throughout";
        }
      }
    }
    if (why.empty()) {
      m->_xstream = true;
    } else if (const SessionContextIntf* s = mc->session()) {
      s->warn(fmt("[qwen] routed experts load resident, not cached: {}",
                  why));
    }
  }
  // not through the cache after all: converted as before
  if (m->_x_native && !m->_xstream) {
    m->_x_native = false;
    m->_cfg.expert_cache_bytes = asked_cache;
  }

  lp("config + kernels");
  // THE ATTENTION SETS' TUNERS BESIDE THE LAYER READS: they time their
  // candidates on synthetic buffers, not the weights, and the reads leave
  // the GPU idle -- ~0.5 s of a Qwen4 load's first forward on an M5
  // Ultra, now under its reads. Joined on the way out of load(), every
  // early return included (declared after `m`, so destroyed first).
  // VPIPE_QWEN_TUNE_BG=0 runs them at the first forward, as before.
  struct Joiner {
    std::thread t;
    ~Joiner() { if (t.joinable()) { t.join(); } }
  } attn_tune;
  {
    static const bool kBg = [] {
      const char* e = std::getenv("VPIPE_QWEN_TUNE_BG");
      return e == nullptr || std::atoi(e) != 0;
    }();
    // ...and the GPU<->host handshake's probe, once a process (~0.28 s
    // on an M5 Ultra, most of it a timed wait nobody answers -- it spins
    // the GPU, so before the tuners, not beside them), for a model whose
    // expert cache will take turns through it.
    const bool probe = m->_xstream && [] {
      const char* e = std::getenv("VPIPE_QWEN_HANDSHAKE");
      return e == nullptr || std::atoi(e) != 0;
    }();
    const bool tune = m->_gqa_attn && !m->_stream_layers;
    if (kBg && (tune || probe)) {
      MetalQwenModel* mp = m.get();
      const metal_compute::WireOnAlloc::Share share =
          metal_compute::WireOnAlloc::share();
      const MemoryOwnerId owner = memory_owner_now();
      attn_tune.t = std::thread([mp, mc, share, owner, tune, probe] {
        metal_compute::WireOnAlloc::Join join(share);
        MemoryOwnerScope own(owner);
        if (probe) { (void)host_handshake::probe(mc); }
        if (tune) { mp->prepare_attn_sets_(); }
      });
    }
  }
  // THE EXPERT CACHE BESIDE THE LAYERS: its setup and fill read the
  // routed experts (a GGUF's own blocks, through its own descriptors)
  // and need nothing of the layers but whether an MTP head comes, so
  // they run on a worker in this thread's scopes while the layers, the
  // tables and the head build; joined before the wiring. Not where a
  // layer streams (it calls back into the builder). VPIPE_QWEN_XC_BESIDE
  // =0 sets it up after them, as before.
  m->_hc_mtp_planned = cfg.hc() && wts->has("mtp.fc_hidden.weight") &&
                       std::getenv("VPIPE_QWEN_HC_NO_MTP") == nullptr;
  struct XcBeside {
    std::thread t;
    bool ran = false, ok = false;
    std::string err;
    ~XcBeside() { if (t.joinable()) { t.join(); } }
  } xc_beside;
  {
    static const bool kXcBeside = [] {
      const char* e = std::getenv("VPIPE_QWEN_XC_BESIDE");
      return e == nullptr || std::atoi(e) != 0;
    }();
    if (kXcBeside && m->_xstream && cfg.hc() && !m->_stream_layers) {
      MetalQwenModel* mp = m.get();
      const metal_compute::WireOnAlloc::Share share =
          metal_compute::WireOnAlloc::share();
      const MemoryOwnerId owner = memory_owner_now();
      const MemoryUse use = memory_use_now();
      xc_beside.ran = true;
      xc_beside.t = std::thread([mp, share, owner, use, &xc_beside] {
        metal_compute::WireOnAlloc::Join join(share);
        MemoryOwnerScope own(owner);
        MemoryUseScope as(use);
        xc_beside.ok = mp->setup_expert_cache_(&xc_beside.err);
      });
    }
  }
  m->_layers.resize(cfg.n_layers);
  // Pinned prefix (streaming only): as many leading layers as fit resident
  // beside the in-flight one, so a roomy box re-reads only the tail.
  if (m->_stream_layers && !m->_raw) {
    m->_pinned_layers = pinned_layer_count(*wts, cfg);
  }
  // THE LAYERS ON SEVERAL THREADS (a resident hyper-connection stack):
  // a layer's build reads its tensors one at a time and converts between
  // reads, so one thread leaves the drive short of its rate and the CPU
  // work in line with it. Layer 0 first, on this thread -- it settles the
  // lazily loaded kernel tables and the norm reading -- then the rest
  // shared by kLoadThreads workers, each in this thread's WireOnAlloc
  // scope (its buffers wired and counted as the load's). The same
  // buffers, the same bytes, whichever thread builds a layer.
  // VPIPE_QWEN_LOAD_THREADS=1 is the A/B.
  const int kLoadThreads = [] {   // read per load: a test's A/B
    const char* e = std::getenv("VPIPE_QWEN_LOAD_THREADS");
    return e == nullptr ? 4 : std::clamp(std::atoi(e), 1, 16);
  }();
  const bool par_layers = cfg.hc() && !m->_stream_layers &&
                          kLoadThreads > 1 && cfg.n_layers > 2;
  // ...AND THE TOKEN TABLE, THE HEAD AND THE MODEL-LEVEL HYPER-CONNECTION
  // TENSORS (the final mixer, the n-gram PLE) beside them, on a thread of
  // their own: read after the layers they were ~0.14 s of a load with the
  // drive otherwise idle (an M5 Ultra, an MLX 4-bit Qwen4's 0.55 GB).
  // Taken where the HC path below would read them; the results are used
  // there. VPIPE_QWEN_REST_BESIDE=0 reads them after the layers (an A/B).
  // (And the MTP head, a layer of its own.)
  struct RestBeside {
    std::thread t;
    bool ran = false, embed_ok = false, glob_ok = false, head_ok = false;
    bool mtp_ran = false, mtp_ok = false;
    std::string embed_err, glob_err, head_err, mtp_err;
    void join() { if (t.joinable()) { t.join(); } }
    ~RestBeside() { join(); }
  } rest;
  // the routes below, decided as they decide them: an HC table, or a
  // dense one in the compute dtype (the bf16 release)
  const bool rest_dense = m->_dense || m->_dense_embed;
  const bool rest_tied = cfg.tie_embeddings && lm_head_base.empty();
  const bool rest_head_dense =
      !rest_tied && rest_dense && !lm_head_base.empty() &&
      wts->has(lm_head_base + ".weight") &&
      !wts->has(lm_head_base + ".scales");
  const bool rest_beside =
      par_layers && !cfg.backbone_only && !m->_nvfp4 && !m->_kquant &&
      (rest_tied || rest_head_dense || !rest_dense) && [] {
        const char* e = std::getenv("VPIPE_QWEN_REST_BESIDE");
        return e == nullptr || std::atoi(e) != 0;
      }();
  if (rest_beside) {
    const metal_compute::WireOnAlloc::Share share =
        metal_compute::WireOnAlloc::share();
    const MemoryOwnerId owner = memory_owner_now();
    const MemoryUse use = memory_use_now();
    MetalQwenModel* mp = m.get();
    const std::string table =
        cfg.weight_prefix + cfg.model_seg + "embed_tokens";
    rest.ran = true;
    rest.mtp_ran = m->_hc_mtp_planned;
    rest.t = std::thread([&rest, &to_f16, mp, table, rest_dense,
                          rest_tied, rest_head_dense, lm_head_base, share,
                          owner, use] {
      metal_compute::WireOnAlloc::Join join(share);
      MemoryOwnerScope own(owner);
      MemoryUseScope as(use);
      if (rest_dense) {
        mp->_embed_w = to_f16(table + ".weight");
        rest.embed_ok = !mp->_embed_w.empty();
      } else {
        rest.embed_ok = mp->load_hc_table_(table, mp->_embed_w,
                                           mp->_embed_s, mp->_embed_b,
                                           &rest.embed_err) &&
                        !mp->_embed_s.empty();
      }
      rest.glob_ok = mp->load_hc_globals_(&rest.glob_err);
      if (rest_tied) {
        rest.head_ok = true;
      } else if (rest_head_dense) {
        mp->_lm_w = to_f16(lm_head_base + ".weight");
        rest.head_ok = !mp->_lm_w.empty();
      } else {
        rest.head_ok = mp->load_hc_table_(lm_head_base, mp->_lm_w,
                                          mp->_lm_s, mp->_lm_b,
                                          &rest.head_err, /*head=*/true);
      }
      if (rest.mtp_ran) {
        rest.mtp_ok = mp->load_hc_mtp_(&rest.mtp_err);
        hc_load_scratch_release();
      }
    });
  }
  if (par_layers) {
    for (int L = 0; L < cfg.n_layers; ++L) {
      m->_layers[(std::size_t)L].is_full = cfg.layer_is_full(L);
    }
    std::atomic<int> next{0};
    std::atomic<bool> failed{false};
    std::mutex emu;
    std::string ferr;
    int fl = -1;
    // ...and as this thread's in the memory counters (owner, use).
    const metal_compute::WireOnAlloc::Share share =
        metal_compute::WireOnAlloc::share();
    const MemoryOwnerId owner = memory_owner_now();
    const MemoryUse use = memory_use_now();
    std::vector<std::thread> ts;
    const int nt = std::min(kLoadThreads, cfg.n_layers);
    for (int t = 0; t < nt; ++t) {
      ts.emplace_back([&] {
        metal_compute::WireOnAlloc::Join join(share);
        MemoryOwnerScope own(owner);
        MemoryUseScope as(use);
        for (int L = next.fetch_add(1); L < cfg.n_layers && !failed.load();
             L = next.fetch_add(1)) {
          std::string e;
          const bool built = m->build_layer_hc_(L, &e);
          if (!built) {
            std::lock_guard<std::mutex> lk(emu);
            if (!failed.exchange(true)) {
              ferr = std::move(e);
              fl = L;
            }
          }
        }
        hc_load_scratch_release();
      });
    }
    for (auto& t : ts) { t.join(); }
    if (failed.load()) {
      if (const SessionContextIntf* s = mc->session()) {
        s->warn(fmt("[qwen] layer {}: {} -- model not loaded", fl, ferr));
      }
      return nullptr;
    }
  } else {
    for (int L = 0; L < cfg.n_layers; ++L) {
      Layer& ly = m->_layers[(std::size_t)L];
      ly.is_full = cfg.layer_is_full(L);
      // Streaming calibration: leave the layer's weights EMPTY (loaded one at a
      // time later by calib_build_layer) so the full model never resides.
      if (cfg.calib_stream) { continue; }
      if (m->_raw) {
        // Streaming: every layer starts streamed and residency grows the
        // kept set by measurement. Preloaded: built here, from the raw
        // tensors, by the same builder a streamed use runs.
        if (m->_rs->streaming) { continue; }
        if (!m->_rs->build_resident(L)) { return nullptr; }
        continue;
      }
      // Streamed tail: built on demand by the prefill, freed after use.
      if (m->_stream_layers && L >= m->_pinned_layers) { continue; }
      if (cfg.hc()) {
        std::string err;
        if (!m->build_layer_hc_(L, &err)) {
          if (const SessionContextIntf* s = mc->session()) {
            s->warn(fmt("[qwen] layer {}: {} -- model not loaded", L, err));
          }
          return nullptr;
        }
        continue;
      }
      if (!H.build_layer(L)) { return nullptr; }
    }
    hc_load_scratch_release();
  }
  if (kLoadProf) {
    const WeightSet::Stats st = m->_ws->stats();
    if (const SessionContextIntf* s = mc->session()) {
      s->info(fmt("[load-profile] qwen layers' reads so far: {} reads, "
                  "{:.0f} MB, allocating {:.1f} ms, fetching {:.1f} ms; {}",
                  st.streamed_reads, st.streamed_bytes / 1048576.0,
                  st.streamed_alloc_ms, st.streamed_fetch_ms,
                  hc_load_profile_take()));
    }
  }
  rest.join();
  lp("layers");

  bool ok = true;
  if (!cfg.backbone_only) {
    if (m->_nvfp4) {
      // NVFP4: the token table stays bf16 in the checkpoint (ModelOpt
      // leaves embed_tokens out), gathered dense; the untied head is an
      // NVFP4 linear, loaded below as one.
      m->_embed_w = to_f16(cfg.weight_prefix + cfg.model_seg +
                           "embed_tokens.weight");
      m->_kq_embed_dense = !m->_embed_w.empty();
      ok = m->_kq_embed_dense;
    } else if (m->_kquant) {
      // token_embd is a raw k-quant table: gathered + matvec'd natively
      // (embed_gather_q{4,6}k / qmv_q6k), no affine requant. Q6_K on tied
      // checkpoints (lm_head == embed); Q4_K on untied ones (the 27B), whose
      // lm_head is the separate Q6_K output.weight loaded below.
      const std::string ep = cfg.weight_prefix + cfg.model_seg + "embed_tokens.";
      if (wts->has(ep + "q6k")) {
        m->_embed_q6k =
            wset.read(ep + "q6k", mc, WeightSet::Residency::Copied);
        m->_embed_kqt = KQ::kQ6K;
      } else if (wts->has(ep + "q4k")) {
        m->_embed_q6k =
            wset.read(ep + "q4k", mc, WeightSet::Residency::Copied);
        m->_embed_kqt = KQ::kQ4K;
      }
      m->_embed_is_q6k = !m->_embed_q6k.empty();
      if (!m->_embed_is_q6k) {
        // Only Q4_K / Q6_K token_embd have a native gather kernel. A Q5_K embed
        // (the converter emits a .q5k tag) is intentionally unsupported -- fail
        // loud with the reason instead of an opaque nullptr. (Q5_K works for
        // every LINEAR; only the embedding table lacks a q5k gather.)
        if (const SessionContextIntf* s = mc->session()) {
          s->warn(fmt("[qwen] unsupported k-quant embedding table: {} -- only "
                      "Q4_K / Q6_K token_embd is supported (re-quantize the "
                      "embedding table to Q6_K or Q4_K)",
                      wts->has(ep + "q5k") ? "token_embd is Q5_K"
                          : "token_embd is missing or an unknown k-quant type"));
        }
      }
      ok = m->_embed_is_q6k;
    } else if ((m->_dense || m->_dense_embed) && rest.ran) {
      ok = rest.embed_ok;   // read beside the layers
    } else if (m->_dense || m->_dense_embed) {
      // Dense f16 embed table [vocab, H] (scales/biases left empty). The
      // _dense_embed (MOSS-TTS) case keeps the bf16 embed/tied-head in full
      // precision atop an affine backbone -- the muxer + lm_head take the
      // dense path below; the backbone linears stay affine.
      m->_embed_w = to_f16(cfg.weight_prefix + cfg.model_seg +
                           "embed_tokens.weight");
      ok = !m->_embed_w.empty();
    } else if (cfg.hc()) {
      std::string err;
      if (rest.ran) {
        ok = rest.embed_ok;
        err = rest.embed_err;
      } else {
        ok = m->load_hc_table_(cfg.weight_prefix + cfg.model_seg +
                                   "embed_tokens",
                               m->_embed_w, m->_embed_s, m->_embed_b,
                               &err) &&
             !m->_embed_s.empty();
      }
      if (!ok) {
        if (const SessionContextIntf* s = mc->session()) {
          s->warn(fmt("[qwen] embed_tokens: {} -- model not loaded",
                      err.empty() ? "an unquantized table this model's "
                                    "gather does not take"
                                  : err));
        }
      }
    } else {
      ok = qtri(cfg.weight_prefix + cfg.model_seg + "embed_tokens", m->_embed_w,
                m->_embed_s, m->_embed_b);
    }
  }
  m->_final_ln = to_f16(cfg.weight_prefix + cfg.model_seg + "norm.weight");
  // +1 RMSNorm fold (raw-HF)
  if ((m->_dense || m->_nvfp4) && fold_norm_plus_one) {
    add_one_f16(m->_final_ln);
  }
  if (!ok) {
    return nullptr;
  }
  // The final norm may legitimately be ABSENT on a backbone-only load.
  // It belongs to the head, and a checkpoint published for an
  // intermediate tap has no head: MiniMax-H3's conditioning is
  // `hidden_states[50]`, the UN-NORMED residual stream, so Comfy-Org's
  // repack of that encoder ships no `norm.weight` at all. Requiring it
  // would reject a checkpoint over a tensor this configuration never
  // applies. A model that DOES run to the head still needs it.
  if (m->_final_ln.empty() && !cfg.backbone_only && !cfg.hc()) {
    return nullptr;
  }
  if (cfg.hc()) {
    std::string err = rest.glob_err;
    if (rest.ran ? !rest.glob_ok : !m->load_hc_globals_(&err)) {
      if (const SessionContextIntf* s = mc->session()) {
        s->warn(fmt("[qwen] {} -- model not loaded", err));
      }
      return nullptr;
    }
  }
  if (!cfg.backbone_only) {
    m->_tied = cfg.tie_embeddings && lm_head_base.empty();
    // A dense (bf16) untied lm_head: has a plain `.weight` but no affine
    // `.scales`. Bind it via the f16 GEMV head when the logits path already
    // runs dense -- either the whole model is dense (_dense) or the bf16
    // embed/head sit atop an affine backbone (_dense_embed, the AWQ 27B: its
    // embed_tokens + lm_head are bf16 while the layers are w4). Without this
    // the untied bf16 head fell into the affine `qtri` branch below and failed
    // to bind (the AWQ-4bit load failure).
    const bool lm_dense = !lm_head_base.empty() &&
        wts->has(lm_head_base + ".weight") &&
        !wts->has(lm_head_base + ".scales");
    if (!m->_tied && lm_dense && (m->_dense || m->_dense_embed)) {
      // Dense f16 untied lm_head [vocab, H] (scales/biases empty).
      if (!rest.ran) { m->_lm_w = to_f16(lm_head_base + ".weight"); }
      if (m->_lm_w.empty()) { return nullptr; }
    } else if (!m->_tied && !m->_kquant && cfg.hc()) {
      std::string err = rest.head_err;
      if (rest.ran ? !rest.head_ok
                   : !m->load_hc_table_(lm_head_base, m->_lm_w, m->_lm_s,
                                        m->_lm_b, &err, /*head=*/true)) {
        if (const SessionContextIntf* s = mc->session()) {
          s->warn(fmt("[qwen] lm_head: {} -- model not loaded", err));
        }
        return nullptr;
      }
    } else if (!m->_tied && !m->_kquant) {
      if (m->_mixed) {
        m->_lm_bits = affine_bits(lm_head_base, cfg.hidden);
        if (m->_lm_bits != 4 && m->_lm_bits != 8) { m->_lm_bits = 4; }
      }
      ok = qtri(lm_head_base, m->_lm_w, m->_lm_s, m->_lm_b);
      if (!ok) { return nullptr; }
    }
    if (!m->_tied && m->_kquant) {
      // Untied k-quant lm_head: the GGUF's separate output.weight (raw Q6_K
      // on the 27B). The matvec reads it natively via lm_head_kq_() /
      // lm_head_kqt_(); when _tied these fall back to the embed table.
      if (!load_kq(lm_head_base + ".weight", m->_lm_q6k, m->_lm_kqt)) {
        return nullptr;
      }
    }
  }

  // Standard RoPE inv_freq over rotary_dim (base = rope_theta). Qwen3.5
  // has no rope scaling -- the partial rotary fraction is the only twist.
  const int half = cfg.rotary_dim / 2;
  m->_inv_freq = mc->make_shared_buffer((std::size_t)half * sizeof(float));
  auto* invf = static_cast<float*>(m->_inv_freq.contents());
  for (int i = 0; i < half; ++i) {
    invf[i] = 1.0f / std::pow(cfg.rope_theta,
                              (2.0f * (float)i) / (float)cfg.rotary_dim);
  }
  // YaRN (Ministral-3). The correction band [low, high] is in rotary
  // pair index, from the dims that complete beta_fast / beta_slow turns
  // over the ORIGINAL context; inside it the frequency ramps from
  // extrapolated (unscaled) to interpolated (/factor). Built the way
  // mlx-lm's YarnRoPE builds its `_freqs` (f32, then 1/freq as its rope
  // kernel takes it), which is HF's inv_freq rearranged.
  if (cfg.rope_yarn_factor > 1.0f) {
    if (cfg.rope_yarn_orig_ctx <= 0
        || std::fabs(cfg.rope_yarn_attn_factor - 1.0f) > 1e-6f) {
      if (const SessionContextIntf* s = mc->session()) {
        s->warn(fmt("[qwen] YaRN with attention factor {} / original "
                    "context {} is not supported -- model not loaded",
                    cfg.rope_yarn_attn_factor, cfg.rope_yarn_orig_ctx));
      }
      return nullptr;
    }
    const double dims = cfg.rotary_dim;
    const double base = cfg.rope_theta;
    auto corr_dim = [&](double rotations) {
      return dims * std::log((double)cfg.rope_yarn_orig_ctx
                             / (rotations * 2.0 * M_PI))
          / (2.0 * std::log(base));
    };
    double low  = std::floor(corr_dim(cfg.rope_yarn_beta_fast));
    double high = std::ceil(corr_dim(cfg.rope_yarn_beta_slow));
    low  = std::max(low, 0.0);
    high = std::min(high, dims - 1.0);
    if (low == high) { high += 0.001; }   // HF/mlx: avoid the 0/0
    const float f = cfg.rope_yarn_factor;
    for (int i = 0; i < half; ++i) {
      const float ramp = std::clamp(
          (float)(((double)i - low) / (high - low)), 0.0f, 1.0f);
      const float mask  = 1.0f - ramp;   // weight of extrapolation
      const float extra = std::pow((float)base,
                                   (2.0f * (float)i) / (float)dims);
      const float inter = f * extra;
      const float freq =
          (inter * extra) / (inter * mask + extra * (1.0f - mask));
      invf[i] = 1.0f / freq;
    }
  }

  // mROPE axis lookup over the rotary_dim/2 pairs. Two layouts:
  //  - interleaved (Qwen3-VL, mlx-vlm apply_interleaved_mrope): T everywhere,
  //    then H overrides slots 1+3k (mrope_section[1] of them), W overrides
  //    2+3k (mrope_section[2]).
  //  - sectioned (Qwen2.5-VL, classic HF apply_multimodal_rotary_pos_emb):
  //    contiguous blocks [T x sec0 | H x sec1 | W x sec2].
  // Used only by the multimodal prefill.
  m->_mrope_axis.assign((std::size_t)half, 0);
  if (cfg.mrope_section.size() >= 3) {
    if (cfg.mrope_interleaved) {
      for (int k = 0; k < cfg.mrope_section[1]; ++k) {
        const int idx = 1 + 3 * k;
        if (idx < half) { m->_mrope_axis[(std::size_t)idx] = 1; }
      }
      for (int k = 0; k < cfg.mrope_section[2]; ++k) {
        const int idx = 2 + 3 * k;
        if (idx < half) { m->_mrope_axis[(std::size_t)idx] = 2; }
      }
    } else {
      int off = 0;
      for (std::uint8_t axis = 0; axis < 3; ++axis) {
        for (int k = 0; k < cfg.mrope_section[axis] && off < half; ++k) {
          m->_mrope_axis[(std::size_t)off++] = axis;
        }
      }
    }
  }

  // GDN q/k RMS-no-weight is rms_norm_f16 with a constant weight vector:
  // q uses inv_scale^2, k uses inv_scale, inv_scale = 1/sqrt(k_head_dim).
  const float inv_scale = 1.0f / std::sqrt((float)cfg.gdn_k_dim);
  m->_gdn_qscale = mc->make_shared_buffer((std::size_t)cfg.gdn_k_dim * 2);
  m->_gdn_kscale = mc->make_shared_buffer((std::size_t)cfg.gdn_k_dim * 2);
  auto* qsc = static_cast<std::uint16_t*>(m->_gdn_qscale.contents());
  auto* ksc = static_cast<std::uint16_t*>(m->_gdn_kscale.contents());
  auto store_elt = [&](float f) -> std::uint16_t {
    if (bf16) { return f32_to_bf16_(f); }
    _Float16 h = (_Float16)f; std::uint16_t b; std::memcpy(&b, &h, 2); return b;
  };
  for (int i = 0; i < cfg.gdn_k_dim; ++i) {
    qsc[i] = store_elt(inv_scale * inv_scale);
    ksc[i] = store_elt(inv_scale);
  }

  if (!cfg.backbone_only) {
    if (m->_embed_is_q6k) {
      // Raw k-quant embed table: the 5-arg ctor picks the Q4_K / Q6_K gather.
      m->_muxer = std::make_unique<MetalTokenMuxer>(
          mc, &m->_embed_q6k, cfg.hidden, bf16,
          m->_embed_kqt == KQ::kQ4K);
    } else if (m->_dense || m->_dense_embed || m->_kq_embed_dense) {
      // Unquantized dense f16 embed table -> embed_gather_f16 (full precision;
      // _dense_embed keeps the MOSS bf16 embed even though the backbone is
      // affine).
      m->_muxer = std::make_unique<MetalTokenMuxer>(
          MetalTokenMuxer::DenseTag{}, mc, &m->_embed_w, cfg.hidden, bf16);
    } else {
      m->_muxer = std::make_unique<MetalTokenMuxer>(
          mc, &m->_embed_w, &m->_embed_s, &m->_embed_b, cfg.hidden, bf16,
          m->_embed_bits,
          cfg.hc() ? cfg.hc_group : m->_embed_bits == 2 ? 128 : 64);
    }
    if (!m->_muxer->valid()) {
      return nullptr;
    }
    if (m->_prism &&
        !m->_muxer->set_inverse_rotation(m->prism_signs_(cfg.hidden))) {
      return nullptr;
    }
  }

  // Shared ContextManager with its metal-compute backend (Spec::metal).
  // is_linear_layer marks the GDN layers (no paged K/V; conv/ssm state
  // instead); the SSM dims map the Qwen GDN config onto the generic
  // ssm_* spec fields.
  ContextManager::Spec cspec;
  cspec.metal = mc;
  cspec.n_layers = cfg.n_visits();
  // The QSA indexer's keys: PSEUDO full layers past the model's own, four
  // full layers' raw and pooled keys to one (qwen4_hc.metal, "QSA").
  int qsa_pseudo = 0;
  if (cfg.hc() && cfg.qsa_heads > 0) {
    int full = 0;
    for (int L = 0; L < cfg.n_layers; ++L) { full += cfg.layer_is_full(L); }
    qsa_pseudo = (full + 3) / 4;
    cspec.n_layers += qsa_pseudo;
  }
  cspec.n_kv_heads = cfg.n_kv_heads;
  cspec.head_dim = cfg.head_dim;
  cspec.max_seq = cfg.max_seq;
  cspec.page_tokens = cfg.page_tokens;
  cspec.max_pages = cfg.max_pages;
  cspec.is_linear_layer.assign((std::size_t)cspec.n_layers, false);
  for (int V = 0; V < cfg.n_visits(); ++V) {
    if (!cfg.layer_is_full(cfg.visit_layer(V))) {
      cspec.is_linear_layer[(std::size_t)V] = true;
    }
  }
  cspec.ssm_conv_dim    = cfg.gdn_conv_dim;
  // The n-gram PLE keeps its conv history and the last two token ids
  // in its layer's conv state, past the GDN rows (Ple::hist_off / ids_off):
  // the context manager then branches, rolls back and saves it with the
  // rest. Every linear layer's state is sized alike.
  if (m->_ple) {
    const std::size_t need = m->_ple->ids_off + 8;
    const std::size_t per = (std::size_t)(cfg.gdn_conv_kernel - 1) * 2;
    cspec.ssm_conv_dim = (int)std::max<std::size_t>(
        (std::size_t)cfg.gdn_conv_dim, (need + per - 1) / per);
  }
  cspec.ssm_conv_kernel = cfg.gdn_conv_kernel;
  cspec.ssm_num_v_heads = cfg.gdn_v_heads;
  cspec.ssm_v_head_dim  = cfg.gdn_v_dim;
  cspec.ssm_k_head_dim  = cfg.gdn_k_dim;
  m->_ctx = std::make_unique<ContextManager>(cspec, nullptr);
  m->_cid = m->_ctx->acquire_root();
  if (!m->_cid.valid()) {
    return nullptr;
  }
  m->_pgtab = mc->make_shared_buffer(
      (std::size_t)m->_ctx->max_pages() * 3 * sizeof(std::int32_t));
  lp("table + head + context");
  // Qwen3.8-Flash-Next's Lightning MTP head (mtp.* in the checkpoint):
  // loaded where it is carried, before the expert cache, which takes its
  // experts as its last layer. VPIPE_QWEN_HC_NO_MTP leaves it out.
  if (cfg.hc() && wts->has("mtp.fc_hidden.weight") &&
      std::getenv("VPIPE_QWEN_HC_NO_MTP") == nullptr) {
    std::string err = rest.mtp_err;   // read beside the layers
    if (rest.mtp_ran ? !rest.mtp_ok : !m->load_hc_mtp_(&err)) {
      if (const SessionContextIntf* s = mc->session()) {
        s->warn(fmt("[qwen] the MTP head: {} -- model not loaded", err));
      }
      return nullptr;
    }
  }
  lp("MTP head");
  if (cfg.hc()) {
    if (const SessionContextIntf* s = mc->session()) {
      s->info(fmt("[qwen] {} weights: {}", cfg.hc_family,
                  m->hc_layout()));
    }
  }

  // ---- MTP head (mtp.safetensors), optional --------------------------
  // A bundled Multi-Token-Prediction drafter: the eh-fusion fc + pre-norms,
  // ONE full-attn decoder layer (4-bit affine, same shape as a main full
  // layer), and a final norm before the shared lm_head. Loaded if present;
  // its absence just leaves has_mtp() false. The head is read either from a
  // sibling mtp.safetensors (the OptiQ/MLX convention) or, when that's absent,
  // from the MAIN weights when they carry the mtp.* tensors in-shard (the
  // model-quantize output, mirroring the raw-HF dense layout). The 4-bit
  // helpers below bind to whichever handle `W` is. Embed/lm_head are shared
  // with the main model (already loaded).
  if (!m->_kquant && !m->_dense) {   // affine MTP (a file, or in-shard)
    // Found with the layout (above): a separate drafter, a sibling file at
    // the model-dir root (Qwen3.5-4B/9B OptiQ) or under optiq/ (the newer
    // packs), else the in-shard mtp.* tensors.
    const MetalLlamaWeights* Wp =
        mtp_file                       ? &*mtp_file
      : (wts->has("mtp.fc.weight"))    ? wts
                                       : nullptr;
    const std::string& P = mtp_pfx;   // "mtp." -- or "" in a drafter
    if (Wp != nullptr) {
      auto& W = *Wp;
      // The MTP eh-fusion fc is a dense f16 GEMV; ensure the kernel is loaded
      // (it already is when _mixed/_kquant; a uniform-4-bit MTP model needs it
      // here). If unavailable the MTP head stays off (has_mtp() false).
      if (!m->_fn_dense_gemv.valid()) {
        m->_lib_dense = mc->load_library("dense_gemm" + sfx);
        m->_fn_dense_gemv = m->_lib_dense.function("dense_gemv_t_f16");
      }
      auto mto_elt = [&](const std::string& name) -> SharedBuffer {
        const auto* info = W.info(name);
        if (info == nullptr) { return {}; }
        const std::string want = bf16 ? "BF16" : "F16";
        if (info->dtype == want) { return W.load(name, mc); }
        SharedBuffer raw = W.load(name, mc);
        if (raw.empty()) { return {}; }
        const std::size_t n = numel_(info->shape);
        SharedBuffer out = mc->make_shared_buffer(n * 2);
        auto* o = static_cast<std::uint16_t*>(out.contents());
        auto to16 = [&](float f) -> std::uint16_t {
          if (bf16) { return f32_to_bf16_(f); }
          _Float16 h = (_Float16)f; std::uint16_t b;
          std::memcpy(&b, &h, 2); return b;
        };
        if (info->dtype == "BF16") {
          const auto* s = static_cast<const std::uint16_t*>(raw.contents());
          for (std::size_t i = 0; i < n; ++i) { o[i] = to16(bf16_to_f32_(s[i])); }
        } else if (info->dtype == "F16") {
          const auto* s = static_cast<const _Float16*>(raw.contents());
          for (std::size_t i = 0; i < n; ++i) { o[i] = to16((float)s[i]); }
        } else if (info->dtype == "F32") {
          const auto* s = static_cast<const float*>(raw.contents());
          for (std::size_t i = 0; i < n; ++i) { o[i] = to16(s[i]); }
        } else { return {}; }
        return out;
      };
      // RMSNorm weight loaded with the +1 shift. The base Qwen3.5 stores norm
      // weights as (w-1) and adds 1 at runtime; mlx-optiq baked the +1 into the
      // MAIN model's norms during conversion (they read back as true weights),
      // but the MTP head's norms are stripped by mlx-lm so they were never
      // shifted -- they're still raw (w-1) here and need the +1 applied.
      auto mto_norm = [&](const std::string& name) -> SharedBuffer {
        SharedBuffer buf = mto_elt(name);
        if (buf.empty()) { return buf; }
        // A separate drafter (mlx-vlm's) stores TRUE weights: no shift.
        if (mtp_true_norms) { return buf; }
        const std::size_t n = buf.byte_size() / 2;
        auto* o = static_cast<std::uint16_t*>(buf.contents());
        for (std::size_t i = 0; i < n; ++i) {
          if (bf16) {
            o[i] = f32_to_bf16_(bf16_to_f32_(o[i]) + 1.0f);
          } else {
            _Float16 h; std::memcpy(&h, &o[i], 2);
            h = (_Float16)((float)h + 1.0f); std::memcpy(&o[i], &h, 2);
          }
        }
        return buf;
      };
      // 4-bit affine triple (raw u32 weight + f16 scales/biases).
      auto mqtri = [&](const std::string& pfx, SharedBuffer& w,
                       SharedBuffer& s, SharedBuffer& b) -> bool {
        w = W.load(pfx + ".weight", mc);
        s = mto_elt(pfx + ".scales");
        b = mto_elt(pfx + ".biases");
        return !w.empty() && !s.empty() && !b.empty();
      };
      const int Hh = cfg.hidden, Fc = cfg.ffn_inner;
      // MTP layer bit-width: usually matches the backbone, but infer it from
      // the packed q_proj (weight is [N, Hh*bits/32]) so an 8-bit checkpoint's
      // 8-bit MTP head is sized correctly. Hardcoding 4-bit here undersized the
      // fused qkv / gate-up buffers by 2x for a w8 head -> heap overflow +
      // segfault at load (the 27B-8bit crash).
      int mtp_bits = cfg.quant_bits;
      if (const auto* qi = W.info(P + "layers.0.self_attn.q_proj.weight");
          qi != nullptr && qi->shape.size() >= 2 && Hh > 0) {
        mtp_bits = (int)((qi->shape.back() * 32) / Hh);
      }
      if (mtp_bits != 4 && mtp_bits != 8) { mtp_bits = 4; }
      const std::size_t wrow = (std::size_t)Hh * mtp_bits / 32, grow = Hh / 64;
      // Row-concat q|k|v into one [2*qd+2*kd, H], like the main fuse_q.
      auto mfuse = [&](const std::vector<std::string>& names, SharedBuffer& fw,
                       SharedBuffer& fs, SharedBuffer& fb) -> bool {
        std::vector<SharedBuffer> ws, ss, bs; std::size_t Nt = 0;
        for (const auto& nm : names) {
          SharedBuffer w, s, b;
          if (!mqtri(nm, w, s, b)) { return false; }
          const auto* in = W.info(nm + ".scales");
          if (in == nullptr) { return false; }
          Nt += (std::size_t)in->shape[0];
          ws.push_back(std::move(w)); ss.push_back(std::move(s));
          bs.push_back(std::move(b));
        }
        fw = mc->make_shared_buffer(Nt * wrow * 4);
        fs = mc->make_shared_buffer(Nt * grow * 2);
        fb = mc->make_shared_buffer(Nt * grow * 2);
        if (fw.empty() || fs.empty() || fb.empty()) { return false; }
        std::size_t wo = 0, go = 0;
        for (std::size_t i = 0; i < ws.size(); ++i) {
          std::memcpy((char*)fw.contents() + wo, ws[i].contents(),
                      ws[i].byte_size());
          std::memcpy((char*)fs.contents() + go, ss[i].contents(),
                      ss[i].byte_size());
          std::memcpy((char*)fb.contents() + go, bs[i].contents(),
                      bs[i].byte_size());
          wo += ws[i].byte_size(); go += ss[i].byte_size();
        }
        return true;
      };
      // Interleave gate|up (row 2g=gate, 2g+1=up) -> [2*ffn, H] (4-bit).
      auto minter = [&](const SharedBuffer& gw, const SharedBuffer& gs,
                        const SharedBuffer& gb, const SharedBuffer& uw,
                        const SharedBuffer& us, const SharedBuffer& ub,
                        SharedBuffer& ow, SharedBuffer& os,
                        SharedBuffer& ob) -> bool {
        ow = mc->make_shared_buffer((std::size_t)2 * Fc * wrow * 4);
        os = mc->make_shared_buffer((std::size_t)2 * Fc * grow * 2);
        ob = mc->make_shared_buffer((std::size_t)2 * Fc * grow * 2);
        if (ow.empty() || os.empty() || ob.empty()) { return false; }
        const auto* gwp = static_cast<const std::uint32_t*>(gw.contents());
        const auto* uwp = static_cast<const std::uint32_t*>(uw.contents());
        auto* owp = static_cast<std::uint32_t*>(ow.contents());
        const auto* gsp = static_cast<const std::uint16_t*>(gs.contents());
        const auto* usp = static_cast<const std::uint16_t*>(us.contents());
        auto* osp = static_cast<std::uint16_t*>(os.contents());
        const auto* gbp = static_cast<const std::uint16_t*>(gb.contents());
        const auto* ubp = static_cast<const std::uint16_t*>(ub.contents());
        auto* obp = static_cast<std::uint16_t*>(ob.contents());
        for (std::size_t g = 0; g < (std::size_t)Fc; ++g) {
          std::memcpy(owp + (2 * g) * wrow, gwp + g * wrow, wrow * 4);
          std::memcpy(owp + (2 * g + 1) * wrow, uwp + g * wrow, wrow * 4);
          std::memcpy(osp + (2 * g) * grow, gsp + g * grow, grow * 2);
          std::memcpy(osp + (2 * g + 1) * grow, usp + g * grow, grow * 2);
          std::memcpy(obp + (2 * g) * grow, gbp + g * grow, grow * 2);
          std::memcpy(obp + (2 * g + 1) * grow, ubp + g * grow, grow * 2);
        }
        return true;
      };
      MtpHead& M = m->_mtp;
      Layer& ly = M.lyr;
      ly.is_full = true;
      // The head is uniform mtp_bits (fused qkv / interleaved gate-up / o /
      // down all packed at wrow above); record it so the forward dispatches
      // the matching-width kernel instead of a hardcoded 4-bit.
      ly.q_bits = ly.k_bits = ly.v_bits = ly.o_bits = mtp_bits;
      ly.gate_bits = ly.up_bits = ly.down_bits = mtp_bits;
      bool ok = true;
      // fc is [H, 2H]; split each output row into its embedding half
      // (cols 0:H) and hidden half (cols H:2H), both contiguous [H, H].
      {
        // Dense in an OptiQ head; QUANTIZED (affine, group 64) in a
        // separate drafter, and then KEPT as its codes: a group never
        // straddles column H, so each half is an [H, H] affine weight of
        // the head's own width, run by the head's projections' kernels
        // (mtp_fc_). Dequantized it read 4x the bytes an application --
        // ~0.9 of a head pass's ~19 ms on the M4 Pro. VPIPE_MTP_FC_DENSE=1
        // dequantizes it once into the dense [H, 2H], as before.
        static const bool fc_dense =
            std::getenv("VPIPE_MTP_FC_DENSE") != nullptr;
        SharedBuffer fcw;
        if (const auto* qi = W.info(P + "fc.weight");
            qi != nullptr && W.has(P + "fc.scales") &&
            qi->shape.size() == 2 && qi->shape[0] == (std::size_t)Hh) {
          const std::size_t K = 2 * (std::size_t)Hh;
          const int fbits = (int)(qi->shape[1] * 32 / K);
          SharedBuffer qw = W.load(P + "fc.weight", mc);
          SharedBuffer qs = mto_elt(P + "fc.scales");
          SharedBuffer qb = mto_elt(P + "fc.biases");
          const auto* si = W.info(P + "fc.scales");
          const bool g64 = si != nullptr && si->shape.size() == 2 &&
                           si->shape[1] == K / 64;
          if (!fc_dense && fbits == mtp_bits && g64 && Hh % 64 == 0 &&
              !qw.empty() && !qs.empty() && !qb.empty()) {
            const std::size_t hw = (std::size_t)Hh * fbits / 32;   // words
            const std::size_t hg = (std::size_t)Hh / 64;           // groups
            auto half = [&](const SharedBuffer& src, std::size_t row,
                            std::size_t col0, std::size_t cols,
                            std::size_t esz) {
              SharedBuffer d =
                  mc->make_shared_buffer((std::size_t)Hh * cols * esz);
              if (d.empty()) { return d; }
              const auto* sp = static_cast<const char*>(src.contents());
              auto* dp = static_cast<char*>(d.contents());
              for (std::size_t r = 0; r < (std::size_t)Hh; ++r) {
                std::memcpy(dp + r * cols * esz,
                            sp + (r * row + col0) * esz, cols * esz);
              }
              return d;
            };
            M.fc_ew = half(qw, 2 * hw, 0, hw, 4);
            M.fc_hw = half(qw, 2 * hw, hw, hw, 4);
            M.fc_es = half(qs, 2 * hg, 0, hg, 2);
            M.fc_hs = half(qs, 2 * hg, hg, hg, 2);
            M.fc_eb = half(qb, 2 * hg, 0, hg, 2);
            M.fc_hb = half(qb, 2 * hg, hg, hg, 2);
            if (!M.fc_ew.empty() && !M.fc_hw.empty() && !M.fc_es.empty() &&
                !M.fc_hs.empty() && !M.fc_eb.empty() && !M.fc_hb.empty()) {
              M.fc_bits = fbits;
            }
          } else if ((fbits == 4 || fbits == 8) && K % 64 == 0 &&
                     !qw.empty() && !qs.empty() && !qb.empty()) {
            fcw = mc->make_shared_buffer((std::size_t)Hh * K * 2);
            const auto* w = static_cast<const std::uint32_t*>(qw.contents());
            const auto* sc = static_cast<const std::uint16_t*>(qs.contents());
            const auto* bi = static_cast<const std::uint16_t*>(qb.contents());
            auto* o = static_cast<std::uint16_t*>(fcw.contents());
            auto f16 = [&](std::uint16_t v) -> float {
              if (bf16) { return bf16_to_f32_(v); }
              _Float16 h; std::memcpy(&h, &v, 2); return (float)h;
            };
            auto to16 = [&](float f) -> std::uint16_t {
              if (bf16) { return f32_to_bf16_(f); }
              _Float16 h = (_Float16)f; std::uint16_t b;
              std::memcpy(&b, &h, 2); return b;
            };
            const std::size_t per = 32 / (std::size_t)fbits;
            const std::uint32_t mask = (1u << fbits) - 1;
            const std::size_t wrow_fc = K / per, grow_fc = K / 64;
            for (std::size_t r = 0; r < (std::size_t)Hh; ++r) {
              for (std::size_t k = 0; k < K; ++k) {
                const std::uint32_t word = w[r * wrow_fc + k / per];
                const float q = (float)((word >> (fbits * (k % per))) & mask);
                const std::size_t g = r * grow_fc + k / 64;
                o[r * K + k] = to16(q * f16(sc[g]) + f16(bi[g]));
              }
            }
          }
        } else {
          fcw = mto_elt(P + "fc.weight");
        }
        if (M.fc_bits == 0 && !fcw.empty()) {
          M.fc_e = mc->make_shared_buffer((std::size_t)Hh * Hh * 2);
          M.fc_h = mc->make_shared_buffer((std::size_t)Hh * Hh * 2);
          const auto* src = static_cast<const std::uint16_t*>(fcw.contents());
          auto* de = static_cast<std::uint16_t*>(M.fc_e.contents());
          auto* dh = static_cast<std::uint16_t*>(M.fc_h.contents());
          for (int i = 0; i < Hh; ++i) {
            std::memcpy(de + (std::size_t)i * Hh,
                        src + (std::size_t)i * 2 * Hh, (std::size_t)Hh * 2);
            std::memcpy(dh + (std::size_t)i * Hh,
                        src + (std::size_t)i * 2 * Hh + Hh, (std::size_t)Hh * 2);
          }
        }
      }
      M.prenorm_e = mto_norm(P + "pre_fc_norm_embedding.weight");
      M.prenorm_h = mto_norm(P + "pre_fc_norm_hidden.weight");
      M.final_norm = mto_norm(P + "norm.weight");
      ly.in_ln = mto_norm(P + "layers.0.input_layernorm.weight");
      ly.post_ln = mto_norm(P + "layers.0.post_attention_layernorm.weight");
      ly.q_norm = mto_norm(P + "layers.0.self_attn.q_norm.weight");
      ly.k_norm = mto_norm(P + "layers.0.self_attn.k_norm.weight");
      ok = ok && (M.fc_bits != 0 || (!M.fc_e.empty() && !M.fc_h.empty())) &&
           !M.prenorm_e.empty() && !M.prenorm_h.empty() &&
           !M.final_norm.empty() && !ly.in_ln.empty() && !ly.post_ln.empty() &&
           !ly.q_norm.empty() && !ly.k_norm.empty();
      ok = ok && mfuse({P + "layers.0.self_attn.q_proj",
                        P + "layers.0.self_attn.k_proj",
                        P + "layers.0.self_attn.v_proj"},
                       ly.qw, ly.qs, ly.qb);
      ok = ok && mqtri(P + "layers.0.self_attn.o_proj", ly.ow, ly.os, ly.ob);
      {
        SharedBuffer gw, gs, gb, uw, us, ub;
        ok = ok && mqtri(P + "layers.0.mlp.gate_proj", gw, gs, gb);
        ok = ok && mqtri(P + "layers.0.mlp.up_proj", uw, us, ub);
        // Interleave gate|up for the 4-bit fused swiglu; an 8-bit head has no
        // fused w8 swiglu kernel, so keep gate/up de-fused (own w8 GEMVs +
        // plain swiglu in the forward), mirroring the backbone MLP.
        if (mtp_bits == 4) {
          ok = ok && minter(gw, gs, gb, uw, us, ub, ly.guw, ly.gus, ly.gub);
          ly.mlp_fused = true;
        } else {
          ly.guw = std::move(gw); ly.gus = std::move(gs);
          ly.gub = std::move(gb);
          ly.uw = std::move(uw); ly.us = std::move(us); ly.ub = std::move(ub);
          ly.mlp_fused = false;
        }
        ok = ok && mqtri(P + "layers.0.mlp.down_proj", ly.dw, ly.ds, ly.db);
      }
      ok = ok && m->_fn_dense_gemv.valid();
      if (ok && m->_lib_dequant.valid()) {
        M.deq = m->_lib_dequant.function(
            mtp_bits == 8 ? "affine_dequant_w8g64" : "affine_dequant_w4g64");
      }
      if (ok) {
        // The MTP layer's own 1-layer full-attn paged context. ONE large page
        // so the persistent path (mtp_persist) can keep the draft head's KV
        // over the committed decode history without straddling pages (the
        // kv-write/sdpa here are single-page); a long decode that overflows
        // resets the ctx and continues (graceful loss of older history).
        ContextManager::Spec ms;
        ms.metal = mc;
        ms.n_layers = 1;
        ms.n_kv_heads = cfg.n_kv_heads;
        ms.head_dim = cfg.head_dim;
        ms.max_seq = MtpHead::kCtxTokens;
        ms.page_tokens = MtpHead::kCtxTokens;
        ms.max_pages = 0;
        ms.is_linear_layer.assign(1, false);
        M.ctx = std::make_unique<ContextManager>(ms, nullptr);
        M.cid = M.ctx->acquire_root();
        M.ok = M.cid.valid();
        if (M.ok) {
          m->_mtp_h = mc->make_shared_buffer((std::size_t)cfg.hidden * 2);
          M.pgt = mc->make_shared_buffer(
              (std::size_t)M.ctx->max_pages() * 3 * sizeof(std::int32_t));
        }
      }
    }
  }

  // ---- MTP head (GGUF NextN block), optional -------------------------
  // The k-quant twin of the affine block above. The bundled NextN draft layer
  // lives in the SAME GGUF (exposed by the converter under the mtp.* names) as
  // native k-quant / q8_0 payloads, so it loads with the main k-quant helpers
  // off `wts` (not a sibling file). GGUF norms are TRUE weights (the +1 is
  // baked at conversion), so they load via plain to_f16 -- no (w-1)+1 shift
  // like the stripped mtp.safetensors norms. The eh-fusion fc arrives as f32
  // (q8_0 dequant), narrowed to f16 and split into its embedding/hidden halves.
  if (m->_kquant && wts->has("mtp.fc.weight")) {
    MtpHead& M = m->_mtp;
    Layer& ly = M.lyr;
    ly.is_full = true;
    const int Hh = cfg.hidden;
    bool ok = true;
    {
      SharedBuffer fcw = to_f16("mtp.fc.weight");   // [H, 2H] f16
      if (!fcw.empty()) {
        M.fc_e = mc->make_shared_buffer((std::size_t)Hh * Hh * 2);
        M.fc_h = mc->make_shared_buffer((std::size_t)Hh * Hh * 2);
        const auto* src = static_cast<const std::uint16_t*>(fcw.contents());
        auto* de = static_cast<std::uint16_t*>(M.fc_e.contents());
        auto* dh = static_cast<std::uint16_t*>(M.fc_h.contents());
        for (int i = 0; i < Hh; ++i) {
          std::memcpy(de + (std::size_t)i * Hh,
                      src + (std::size_t)i * 2 * Hh, (std::size_t)Hh * 2);
          std::memcpy(dh + (std::size_t)i * Hh,
                      src + (std::size_t)i * 2 * Hh + Hh, (std::size_t)Hh * 2);
        }
      }
    }
    M.prenorm_e = to_f16("mtp.pre_fc_norm_embedding.weight");
    M.prenorm_h = to_f16("mtp.pre_fc_norm_hidden.weight");
    M.final_norm = to_f16("mtp.norm.weight");
    ly.in_ln = to_f16("mtp.layers.0.input_layernorm.weight");
    ly.post_ln = to_f16("mtp.layers.0.post_attention_layernorm.weight");
    ly.q_norm = to_f16("mtp.layers.0.self_attn.q_norm.weight");
    ly.k_norm = to_f16("mtp.layers.0.self_attn.k_norm.weight");
    ok = ok && !M.fc_e.empty() && !M.fc_h.empty() && !M.prenorm_e.empty() &&
         !M.prenorm_h.empty() && !M.final_norm.empty() &&
         !ly.in_ln.empty() && !ly.post_ln.empty() &&
         !ly.q_norm.empty() && !ly.k_norm.empty();
    // q+k fuse (both q4_K); v / o / mlp parts stay separate raw k-quant.
    ok = ok && fuse_kq("mtp.layers.0.self_attn.q_proj.weight",
                       "mtp.layers.0.self_attn.k_proj.weight",
                       ly.kqk, ly.kqk_t, ly.kqk_n);
    ok = ok && load_kq("mtp.layers.0.self_attn.v_proj.weight",
                       ly.kqv, ly.kqv_t);
    ok = ok && load_kq("mtp.layers.0.self_attn.o_proj.weight",
                       ly.kqo, ly.kqo_t);
    ok = ok && load_kq("mtp.layers.0.mlp.gate_proj.weight",
                       ly.kqgate, ly.kqgate_t);
    ok = ok && load_kq("mtp.layers.0.mlp.up_proj.weight", ly.kqup, ly.kqup_t);
    ok = ok && load_kq("mtp.layers.0.mlp.down_proj.weight",
                       ly.kqdown, ly.kqdown_t);
    if (ok) {
      // The MTP layer's own 1-layer full-attn paged context. ONE large page so
      // the persistent path keeps the draft head's KV over the committed decode
      // history (single-page kv-write/sdpa); overflow resets + continues.
      ContextManager::Spec ms;
      ms.metal = mc;
      ms.n_layers = 1;
      ms.n_kv_heads = cfg.n_kv_heads;
      ms.head_dim = cfg.head_dim;
      ms.max_seq = MtpHead::kCtxTokens;
      ms.page_tokens = MtpHead::kCtxTokens;
      ms.max_pages = 0;
      ms.is_linear_layer.assign(1, false);
      M.ctx = std::make_unique<ContextManager>(ms, nullptr);
      M.cid = M.ctx->acquire_root();
      M.ok = M.cid.valid();
      if (M.ok) {
        m->_mtp_h = mc->make_shared_buffer((std::size_t)cfg.hidden * 2);
        M.pgt = mc->make_shared_buffer(
            (std::size_t)M.ctx->max_pages() * 3 * sizeof(std::int32_t));
      }
    }
  }

  // ---- MTP head (raw-HF dense bf16/f16), optional --------------------
  // The dense twin of the two blocks above. The raw-HF Qwen3.6 checkpoint
  // carries the MTP head's mtp.* tensors in the MAIN safetensors (not a sibling
  // file), all bf16/f16 with NO scales, so they load with the main to_f16 off
  // `wts`. Layout mirrors the backbone dense load: q|k|v fused into ly.qw,
  // o_proj plain, gate/up de-fused (guw/uw) + down, empty scales/biases ->
  // the mtp_step forward dispatches the dense GEMV/GEMM on s.empty(). fc is
  // f16 [H,2H], split into embedding/hidden halves. ALL the MTP RMSNorm
  // weights are Qwen3_5RMSNorm zero-centered -> +1 fold (add_one_f16); the
  // MTP layer has no gated norm, so every norm here gets the +1.
  if (m->_dense && wts->has("mtp.fc.weight")) {
    MtpHead& M = m->_mtp;
    Layer& ly = M.lyr;
    ly.is_full = true;
    const int Hh = cfg.hidden;
    bool ok = true;
    {
      SharedBuffer fcw = to_f16("mtp.fc.weight");   // [H, 2H] f16
      if (!fcw.empty()) {
        M.fc_e = mc->make_shared_buffer((std::size_t)Hh * Hh * 2);
        M.fc_h = mc->make_shared_buffer((std::size_t)Hh * Hh * 2);
        const auto* src = static_cast<const std::uint16_t*>(fcw.contents());
        auto* de = static_cast<std::uint16_t*>(M.fc_e.contents());
        auto* dh = static_cast<std::uint16_t*>(M.fc_h.contents());
        for (int i = 0; i < Hh; ++i) {
          std::memcpy(de + (std::size_t)i * Hh,
                      src + (std::size_t)i * 2 * Hh, (std::size_t)Hh * 2);
          std::memcpy(dh + (std::size_t)i * Hh,
                      src + (std::size_t)i * 2 * Hh + Hh, (std::size_t)Hh * 2);
        }
      }
    }
    // All MTP norms are zero-centered raw-HF -> +1 fold (no gated norm here).
    auto mnorm = [&](const char* name) -> SharedBuffer {
      SharedBuffer b = to_f16(name);
      add_one_f16(b);
      return b;
    };
    M.prenorm_e = mnorm("mtp.pre_fc_norm_embedding.weight");
    M.prenorm_h = mnorm("mtp.pre_fc_norm_hidden.weight");
    M.final_norm = mnorm("mtp.norm.weight");
    ly.in_ln = mnorm("mtp.layers.0.input_layernorm.weight");
    ly.post_ln = mnorm("mtp.layers.0.post_attention_layernorm.weight");
    ly.q_norm = mnorm("mtp.layers.0.self_attn.q_norm.weight");
    ly.k_norm = mnorm("mtp.layers.0.self_attn.k_norm.weight");
    ok = ok && !M.fc_e.empty() && !M.fc_h.empty() && !M.prenorm_e.empty() &&
         !M.prenorm_h.empty() && !M.final_norm.empty() &&
         !ly.in_ln.empty() && !ly.post_ln.empty() &&
         !ly.q_norm.empty() && !ly.k_norm.empty();
    // Dense f16: fuse q|k|v into ONE [2*qd+2*kd, H] weight (q gated), o_proj
    // plain, gate/up de-fused, down -- all empty scales/biases.
    ok = ok && fuse_f16({"mtp.layers.0.self_attn.q_proj",
                         "mtp.layers.0.self_attn.k_proj",
                         "mtp.layers.0.self_attn.v_proj"}, ly.qw);
    ly.ow = to_f16("mtp.layers.0.self_attn.o_proj.weight");
    ok = ok && !ly.ow.empty();
    ok = ok && !(ly.guw = to_f16("mtp.layers.0.mlp.gate_proj.weight")).empty();
    ok = ok && !(ly.uw = to_f16("mtp.layers.0.mlp.up_proj.weight")).empty();
    ok = ok && !(ly.dw = to_f16("mtp.layers.0.mlp.down_proj.weight")).empty();
    ok = ok && m->_fn_dense_gemv.valid();
    if (ok) {
      // The MTP layer's own 1-layer full-attn paged context (ONE large page;
      // same as the affine/GGUF blocks above).
      ContextManager::Spec ms;
      ms.metal = mc;
      ms.n_layers = 1;
      ms.n_kv_heads = cfg.n_kv_heads;
      ms.head_dim = cfg.head_dim;
      ms.max_seq = MtpHead::kCtxTokens;
      ms.page_tokens = MtpHead::kCtxTokens;
      ms.max_pages = 0;
      ms.is_linear_layer.assign(1, false);
      M.ctx = std::make_unique<ContextManager>(ms, nullptr);
      M.cid = M.ctx->acquire_root();
      M.ok = M.cid.valid();
      if (M.ok) {
        m->_mtp_h = mc->make_shared_buffer((std::size_t)cfg.hidden * 2);
        M.pgt = mc->make_shared_buffer(
            (std::size_t)M.ctx->max_pages() * 3 * sizeof(std::int32_t));
      }
    }
  }

  // Optional 4-bit DRAFT lm_head for the MTP draft (affine path, 8-bit tied
  // embed source): requant the 8-bit head to 4-bit ONCE here so the draft's
  // vocab GEMV reads half the bytes (the verifier keeps the 8-bit head). The
  // draft is verify-corrected -> output stays exact; the lossy 4-bit quant
  // costs a little draft acceptance. VPIPE_MTP_NO_DRAFT_HEAD disables.
  if (m->_mtp.ok && m->_mixed && m->_fn_requant_w8w4.valid() &&
      std::getenv("VPIPE_MTP_NO_DRAFT_HEAD") == nullptr) {
    const bool tied = m->_tied;
    const int src_bits = tied ? m->_embed_bits : m->_lm_bits;
    const SharedBuffer& sw = tied ? m->_embed_w : m->_lm_w;
    const SharedBuffer& ss = tied ? m->_embed_s : m->_lm_s;
    const SharedBuffer& sb = tied ? m->_embed_b : m->_lm_b;
    const int V = cfg.vocab, H = cfg.hidden;
    if (src_bits == 8 && !sw.empty() && (H % 64) == 0) {
      MtpHead& M = m->_mtp;
      M.dlm_w = mc->make_shared_buffer((std::size_t)V * (H / 8) * 4);
      M.dlm_s = mc->make_shared_buffer((std::size_t)V * (H / 64) * 2);
      M.dlm_b = mc->make_shared_buffer((std::size_t)V * (H / 64) * 2);
      if (!M.dlm_w.empty() && !M.dlm_s.empty() && !M.dlm_b.empty()) {
        metal_compute::CommandStream stream = mc->make_command_stream();
        ComputeEncoder enc = stream.begin_compute();
        enc.set_function(m->_fn_requant_w8w4);
        enc.set_buffer(0, sw); enc.set_buffer(1, ss); enc.set_buffer(2, sb);
        enc.set_buffer(3, M.dlm_w); enc.set_buffer(4, M.dlm_s);
        enc.set_buffer(5, M.dlm_b);
        enc.set_constant(6, H); enc.set_constant(7, V);
        enc.dispatch({(unsigned)(H / 64), (unsigned)V, 1}, {8, 32, 1});
        enc.end();
        stream.commit().wait();
        M.draft_head = true;
      }
    }
  }
  // Dynamic-int8 accelerated prefill GEMMs: default OFF; the stage opts
  // in via set_i8_gemm (exec) and VPIPE_I8_GEMM=1 force-enables for
  // benches/A-B (the context handles the env override internally).
  m->set_i8_gemm(false);
  lp("drafters + the rest");
  if (m->_xstream) {
    std::string xerr;
    bool xok = false;
    if (xc_beside.ran) {
      xc_beside.t.join();
      xok = xc_beside.ok;
      xerr = xc_beside.err;
    } else {
      xok = m->setup_expert_cache_(&xerr);
    }
    if (!xok) {
      if (const SessionContextIntf* s = mc->session()) {
        s->error(fmt("[qwen] the routed-expert cache: {} -- model not "
                     "loaded", xerr));
      }
      return nullptr;
    }
    lp("expert cache");
    m->wire_for_experts_();
    lp("wired");
  }
  // A LOOPED dense stack (ACE-Music's LM): its decode GEMVs 32 values a
  // lane, as Qwen4's release decodes (dense_gemv_t_v32_f16; the 8-value
  // kernel read a bf16 2B's projections at ~1/3 of the M5 Ultra's
  // bandwidth). The one-row GEMV and the verify's rows swap together
  // (one kernel, a row from tid.x), so a verify row is still a decode
  // row. VPIPE_QWEN_GEMV32=0 keeps the 8-value kernel.
  if (m->_cfg.looped() && m->_dense) {
    const char* e = std::getenv("VPIPE_QWEN_GEMV32");
    if (e == nullptr || std::atoi(e) != 0) {
      if (!m->_lib_dense_decode.valid()) {
        m->_lib_dense_decode =
            mc->load_library(std::string("dense_decode") + sfx);
      }
      auto f1 = m->_lib_dense_decode.function("dense_gemv_t_v32_f16");
      auto f2 = m->_lib_dense_decode.function("dense_gemv_t_v32_f16");
      if (f1.valid() && f2.valid()) {
        m->_fn_dense_gemv = std::move(f1);
        m->_fn_hc_dense_gemv_rows = std::move(f2);
      }
    }
  }
  // A LOOPED stack's few rows on the matrix units (loop_nax_): its decode
  // and verify alike. VPIPE_QWEN_LOOP_NAX=<mask of kLnQkv..kLnDown> (0
  // off); a dense stack only under VPIPE_QWEN_LOOP_NAX_DENSE=1. By
  // default a w8 stack only: MEASURED on the M5 Ultra (ACE's LM, a
  // 3-minute song), w8 drafted 26.9 s against 30.5 on the GEMVs (plain
  // 30.2 / 29.4); w4 lost either way (plain 24.1 against 20.9 s, its
  // decode step 3.37 against 2.79 ms), so it keeps the GEMVs.
  if (m->_cfg.looped() && !m->_kquant && !m->_mixed && !m->_prism &&
      m->_fn_swiglu_inter.valid()) {
    const char* e = std::getenv("VPIPE_QWEN_LOOP_NAX");
    const bool w8 = !m->_layers.empty() && m->_layers[0].gate_bits == 8;
    const unsigned mask =
        e != nullptr ? (unsigned)std::atoi(e) : (w8 ? 63u : 0u);
    const char* d = std::getenv("VPIPE_QWEN_LOOP_NAX_DENSE");
    m->_loop_nax_dense = d != nullptr && std::atoi(d) != 0;
    if (mask != 0 && (!m->_dense || m->_loop_nax_dense) &&
        m->load_nax_rows_(sfx)) {
      m->_loop_nax = mask & 63u;
      if (m->_dec_ready) {   // (decode scratch made before this)
        const std::size_t H = m->_cfg.hidden, F = m->_cfg.ffn_inner;
        m->_loop_gu = mc->make_shared_buffer(8 * 2 * F * 2);
        if (m->_d_radd.empty()) { m->_d_radd = mc->make_shared_buffer(H * 2); }
        if (m->_d_up.empty()) { m->_d_up = mc->make_shared_buffer(F * 2); }
      }
    }
  }
  // A resident stack has no further use for the builder; only a streaming
  // one (layers or experts) calls back into it.
  if (!m->_stream_layers && !m->_xstream) { m->_lload.reset(); }
  return m;
}

MetalQwenModel::Config
MetalQwenModel::config_from(const ModelConfig& c)
{
  Config m;
  m.n_layers   = c.n_layers;
  m.hidden     = c.hidden;
  m.n_heads    = c.n_heads;
  m.n_kv_heads = c.n_kv_heads;
  m.head_dim   = c.head_dim;
  m.ffn_inner  = c.ffn_inner;
  m.vocab      = c.vocab_size;
  m.rope_theta = c.rope_theta;
  m.rms_eps    = c.rms_eps;
  m.rotary_dim =
      static_cast<int>(c.head_dim * c.partial_rotary_factor);
  m.tie_embeddings = c.tie_word_embeddings;
  if (c.mrope_section.size() >= 3) {
    m.mrope_section = c.mrope_section;
  }
  // Dense = no linear-attention layers (Qwen3-ASR text decoder).
  bool any_linear = false;
  for (bool b : c.is_linear_layer) { any_linear = any_linear || b; }
  m.dense = !any_linear;
  m.attn_output_gate = c.attn_output_gate;
  // Mixture-of-Experts (Qwen3.5-MoE): every layer's MLP becomes a
  // SparseMoeBlock. Backbone (GDN+full-attn) is unchanged.
  m.n_experts        = c.num_experts;
  m.top_k            = c.num_experts_per_tok;
  m.moe_inner        = c.moe_intermediate_size;
  m.moe_shared_inner = c.shared_expert_inter;
  m.moe_norm_topk    = c.norm_topk_prob;
  m.quant_bits = c.quantization.bits > 0 ? c.quantization.bits : 4;
  m.quant_group =
      c.quantization.group_size > 0 ? c.quantization.group_size : 64;
  m.weight_prefix =
      (c.architecture == "Qwen3ASRForConditionalGeneration")
          ? "" : "language_model.";
  m.full_attn_interval =
      c.full_attention_interval > 0 ? c.full_attention_interval : 4;
  if (!m.dense) {
    m.gdn_conv_kernel = c.linear_conv_kernel;
    m.gdn_k_heads = c.linear_num_k_heads;
    m.gdn_v_heads = c.linear_num_v_heads;
    m.gdn_k_dim   = c.linear_k_head_dim;
    m.gdn_v_dim   = c.linear_v_head_dim;
    m.gdn_conv_dim =
        2 * c.linear_num_k_heads * c.linear_k_head_dim +
        c.linear_num_v_heads * c.linear_v_head_dim;
  }
  // Per-context logical length cap. The KV page pool grows lazily up to
  // a cap derived from this (max_pages = ceil(max_seq/page_tokens) * 16),
  // so a generous value costs only page-table bytes -- no KV memory until
  // the tokens are actually appended. 2048 was too small for streaming
  // video QA: realtime-vqa accumulates one ~160-256-token grid per
  // (fused) frame up to its max_frames_per_scene safety cap (default 64),
  // so the multimodal base prefill could need ~10k+ tokens. Overflowing
  // the cap made append() return an invalid slot -> empty logits ->
  // prefill returned -1 (every scene failed). 16384 holds 64 grids at up
  // to 256 tokens each plus the describe decode, so the stage's own frame
  // cap -- not the LM context -- is the binding limit; text / audio
  // decoders never approach it. This mirrors the MLX path, whose context
  // manager grows on demand with no fixed per-context cap.
  m.max_seq    = 16384;

  // Mistral3 / Ministral-3: a plain dense decoder -- no q/k norm, no
  // output gate, standard RMSNorm, full RoPE -- under "language_model.",
  // with YaRN RoPE and the Llama-4 query temperature in rope_parameters.
  if (c.architecture == "Mistral3ForConditionalGeneration") {
    m.qk_norm            = false;
    m.attn_output_gate   = false;
    m.zero_centered_norm = false;
    m.rotary_dim         = m.head_dim;
    m.weight_prefix      = "language_model.";
    const FlexData rp = bag::value(c.extra, model_config::kRopeParameters);
    const std::string kind =
        bag::text(rp, "rope_type", bag::text(rp, "type"));
    if (kind == "yarn") {
      const double factor = bag::real(rp, "factor", 1.0);
      m.rope_yarn_factor   = (float)factor;
      m.rope_yarn_orig_ctx = (int)bag::integer(
          rp, "original_max_position_embeddings", 0);
      m.rope_yarn_beta_fast = (float)bag::real(rp, "beta_fast", 32.0);
      m.rope_yarn_beta_slow = (float)bag::real(rp, "beta_slow", 1.0);
      // HF: attention_factor if stated, else get_mscale(factor, mscale) /
      // get_mscale(factor, mscale_all_dim) when both are set, else
      // get_mscale(factor).
      auto get_mscale = [](double s, double ms) {
        return s <= 1.0 ? 1.0 : 0.1 * ms * std::log(s) + 1.0;
      };
      const double ms  = bag::real(rp, "mscale", 0.0);
      const double msa = bag::real(rp, "mscale_all_dim", 0.0);
      double af = get_mscale(factor, 1.0);
      if (bag::has(rp, "attention_factor")) {
        af = bag::real(rp, "attention_factor", 1.0);
      } else if (ms != 0.0 && msa != 0.0) {
        af = get_mscale(factor, ms) / get_mscale(factor, msa);
      }
      m.rope_yarn_attn_factor = (float)af;
    }
    // The Llama-4 query temperature, q *= 1 + beta*log(1 + floor(pos /
    // orig)) -- exactly 1 below `orig` (16384), 1.069 to 32767, 1.110 to
    // 49151, ... -- applied with the queries' RoPE.
    m.attn_temp_beta = (float)bag::real(rp, "llama_4_scaling_beta", 0.0);
    m.attn_temp_orig = (int)bag::integer(
        rp, "original_max_position_embeddings", 0);
    if (m.attn_temp_orig <= 0) { m.attn_temp_beta = 0.0f; }
    // The model's own context (262144) is the per-context cap. KV pages
    // are still allocated as tokens arrive, up to the pool the caller
    // sizes (max_pages * page_tokens), so a large cap costs nothing
    // until it is used.
    if (c.max_position_embeddings > m.max_seq) {
      m.max_seq = c.max_position_embeddings;
    }
  }
  // Qwen3.8-Flash-Next (model_type qwen4_exp): the Qwen3.5-MoE backbone
  // under hyper-connections, an n-gram PLE on one linear layer, the QSA
  // indexer on the full ones. The fields the struct has no member for come
  // from the LM's own config section (model_config::kTextConfig).
  if (qwen4_hc_architecture(c.architecture)) {
    const FlexData tc = bag::value(c.extra, model_config::kTextConfig);
    // An int array the JSON reader may hold either way.
    auto ints = [](const FlexData& v) {
      std::vector<std::int64_t> out;
      if (v.is_array()) {
        const auto a = v.as_array();
        for (std::size_t i = 0; i < a.size(); ++i) {
          out.push_back(a.at(i).as_int(0));
        }
      }
      if (out.empty()) {
        for (std::int64_t x : v.as_int_span()) { out.push_back(x); }
      }
      if (out.empty() && v.is_int()) { out.push_back(v.as_int(0)); }
      return out;
    };
    // q_proj always carries the per-head output gate (Qwen3_5Attention).
    m.attn_output_gate = true;
    // Every non-expert projection is re-encoded to w8 at load, so the
    // backbone runs the w8 kernels whatever the pack's default width (the
    // routed experts keep theirs, per layer) -- at group 64, or 32 where a
    // non-expert projection comes at a group 64 does not divide (the
    // quantization section's default, or a module's own entry; `false`
    // marks a module left unquantized).
    m.quant_bits = 8;
    m.hc_group = 64;
    {
      const FlexData q = bag::value(c.extra, model_config::kQuantization);
      if (q.is_object()) {
        auto odd = [](const FlexData& v) {
          if (!v.is_object()) { return false; }
          const auto o = v.as_object();
          const int g = o.contains("group_size")
                            ? (int)o.at("group_size").as_int(64)
                            : 64;
          return g % 64 != 0;
        };
        if (odd(q)) { m.hc_group = 32; }
        for (const auto& [k, v] : q.as_object()) {
          const std::string_view key = k;
          if (key.find("switch_mlp") != std::string_view::npos ||
              key.find("ngram_embedding") != std::string_view::npos) {
            continue;
          }
          if (odd(v)) { m.hc_group = 32; }
        }
      }
    }
    m.hc_count = (int)bag::integer(tc, "hc_count", 4);
    if (c.architecture == "Qwen4MoeForConditionalGeneration") {
      m.hc_family = "Qwen4";
    }
    m.hc_lowrank = (int)bag::integer(tc, "hc_lowrank", 0);
    m.gdn_gate_sigmoid =
        bag::text(tc, "output_gate_type", bag::text(tc, "hidden_act")) ==
        "sigmoid";
    const FlexData ple_ids = bag::value(tc, "ple_layer_ids");
    const std::vector<std::int64_t> pl = ints(ple_ids);
    // One-indexed in the config. Only one PLE layer is supported; load()
    // refuses more (ple_layer = -2).
    m.ple_layer = pl.empty() ? -1 : (pl.size() == 1 ? (int)pl[0] - 1 : -2);
    m.ple_ngram = (int)bag::integer(tc, "ngram_size", 3);
    m.ple_heads_per_ngram = (int)bag::integer(tc, "heads_per_ngram", 8);
    m.ple_dim = (int)bag::integer(tc, "ple_embed_dim", c.hidden);
    m.ple_conv_kernel = (int)bag::integer(tc, "ple_conv_kernel_size", 4);
    m.ple_seed = bag::integer(tc, "seed", 1234);
    m.ple_vocab_base = bag::integer(tc, "ngram_vocab_size_base", 10000000);
    const FlexData eos = bag::value(tc, "eos_token_id");
    const std::vector<std::int64_t> ev = ints(eos);
    m.ple_eos = ev.empty() ? -1 : (int)ev[0];
    m.qsa_heads = (int)bag::integer(tc, "indexer_n_heads", 0);
    m.qsa_head_dim = (int)bag::integer(tc, "indexer_head_dim", 0);
    m.qsa_budget = (int)bag::integer(tc, "indexer_budget", 0);
    m.qsa_ratio = (int)bag::integer(tc, "indexer_compress_ratio", 0);
    if (bag::integer(tc, "indexer_kv_heads", 1) != 1) { m.qsa_heads = -1; }
    if (c.max_position_embeddings > m.max_seq) {
      m.max_seq = c.max_position_embeddings;
    }
  }
  return m;
}

// Hybrid dispatch (DEFAULT ON; VPIPE_QWEN_NO_HYBRID=1 disables for A/B): keep the
// decode encoder SERIAL (cheap native ordering, no explicit barriers) but wrap
// each de-fused sibling group (unfused q|k|v, GDN in_proj qkv|z|a|b, de-fused
// gate|up -- in the mixed-precision OptiQ and k-quant/GGUF paths) in a short
// CONCURRENT sub-encoder so those independent GEMVs overlap. Cross-group ordering
// rides Metal's automatic hazard tracking across the encoder boundaries (Tracked
// buffers). Token-exact; measured +2-3% on the de-fused decode paths.
static bool decode_hybrid_()
{
  static const bool hybrid = std::getenv("VPIPE_QWEN_NO_HYBRID") == nullptr;
  return hybrid;
}

// Batched-decode per-branch concurrency (DEFAULT ON; VPIPE_QWEN_NO_BATCH_
// CONCURRENT=1 disables for A/B): the N branches' per-stream attention
// (shared-prefix phase-B merge) and GDN recurrence write DISJOINT output slices
// and use their OWN KV / conv / ssm state, so across branches they are
// independent. Dispatch them into concurrent sub-encoders (attention: one scope
// over the N branch merges; GDN: phase-interleaved -- all conv1d+g_beta, then
// all qk_norm, then all ssm, then all gated_rms, each phase a concurrent scope)
// so the N branches overlap instead of serializing. Only helps N>1. Measured
// aggregate batched decode: +2.5-3% @N=4 (typical realtime-vqa), growing to
// ~+8% @N=32 (more branches -> more independent work to overlap). Token-exact.
static bool decode_batch_concurrent_()
{
  static const bool on =
      std::getenv("VPIPE_QWEN_NO_BATCH_CONCURRENT") == nullptr;
  return on;
}


// No-hslice GDN views (DEFAULT ON; VPIPE_QWEN_HSLICE_COPY=1 restores the copy
// path for A/B): skip the 3 GDN hslice COPY dispatches that materialize z/a/b out
// of the contiguous _d_mixqkv [qkv|z|a|b] buffer; instead bind _d_mixqkv directly
// at the right byte offset to g_beta (a,b) and gated_rms (z) -- a free "view" the
// way MLX's mx.split works. Removes 72 launch-bound copies/token; token-exact.
// Applies to every Qwen3.x variant (all share this GDN recurrence block).
static bool decode_no_hslice_()
{
  static const bool on = std::getenv("VPIPE_QWEN_HSLICE_COPY") == nullptr;
  return on;
}

// GDN recurrence overlap (DEFAULT ON; VPIPE_QWEN_NO_GDN_OVERLAP=1 disables for
// A/B): in the GDN recurrence block the g_beta dispatch (reads the a|b slices of
// the in_proj output) is independent of the conv1d -> qk_norm sub-chain, yet the
// serial order conv1d -> qk_norm -> g_beta -> gdn_step puts g_beta's launch
// latency fully on the critical path. Issue {conv1d, g_beta} in one CONCURRENT
// sub-encoder so g_beta overlaps conv1d (and rides the encoder boundary into the
// serial qk_norm -> gdn_step tail). Removes one dispatch from the critical path
// per GDN layer (x24). Token-exact; measured a small consistent win (+0.3-0.4%,
// strongest at short ctx where the context-independent GDN recurrence is a larger
// fraction of the step). Rides decode_hybrid_ (no-op if hybrid dispatch is off).
static bool decode_gdn_overlap_()
{
  static const bool on = std::getenv("VPIPE_QWEN_NO_GDN_OVERLAP") == nullptr;
  return on && decode_hybrid_();
}

// No-hslice full-attention K/V views (DEFAULT ON; VPIPE_QWEN_ATTN_HSLICE_COPY=1
// restores the copy for A/B): the fused qkv matvec writes [q|k|v] (or
// [q|gate|...|k|v]) into _d_qfull; k and v are the CONTIGUOUS tail (byte offsets
// qdo*2, (qdo+kd)*2), so bind _d_qfull directly there for the k-path
// (qk_norm+rope in place) and the K/V-cache write instead of COPYING them out
// first. Removes 2 hslice copies per full-attn layer (x8). q/gate always stay
// copied -- Qwen3.5's output gate interleaves them ([q|gate] per head), a
// strided de-interleave not expressible as an offset view. Token-exact; a small
// win at short ctx, neutral at long ctx (fewer copies, never a regression).
static bool decode_attn_nohs_()
{
  static const bool on = std::getenv("VPIPE_QWEN_ATTN_HSLICE_COPY") == nullptr;
  return on;
}

bool
MetalQwenModel::load_nax_rows_(const std::string& sfx)
{
  if (_nax_rows) { return true; }
  static const bool kNaxRows = [] {
    const char* e = std::getenv("VPIPE_QWEN_NAX_ROWS");
    return e == nullptr || std::atoi(e) != 0;
  }();
  if (!kNaxRows || !_mc->supports_matrix_cores()) { return false; }
  _lib_nax_rows = _mc->load_library("qmv_nax_rows" + sfx);
  // (a dense row a thread's 32 values a step unless
  // VPIPE_QWEN_NAX_DENSE128=0: the 16 of the other formats -- an A/B)
  static const bool kD128 = [] {
    const char* e = std::getenv("VPIPE_QWEN_NAX_DENSE128");
    return e == nullptr || std::atoi(e) != 0;
  }();
  const char* kFmt[4] = {"w4g64", "w8g64", "w8g32",
                         kD128 ? "dense128" : "dense"};
  bool all = _lib_nax_rows.valid();
  for (int f = 0; f < 4 && all; ++f) {
    for (int k = 0; k < 4; ++k) {
      for (int r = 0; r < 2; ++r) {
        _fn_nax_rows[f][k][r] = _lib_nax_rows.function(
            std::string("qmv_nax_") + kFmt[f] + "_s" +
            std::to_string(1 << k) + (r != 0 ? "_r16" : ""));
        all = all && _fn_nax_rows[f][k][r].valid();
      }
      _fn_nax_rows32[f][k] = _lib_nax_rows.function(
          std::string("qmv_nax_") + kFmt[f] + "_s" +
          std::to_string(1 << k) + "_r32");
    }
  }
  _nax_rows = all;
  return all;
}

bool
MetalQwenModel::loop_nax_(ComputeEncoder& enc, unsigned which,
                          const SharedBuffer& w, const SharedBuffer& s,
                          const SharedBuffer& b, const SharedBuffer& xin,
                          const SharedBuffer& yo, int K, int N, int rows)
{
  if ((_loop_nax & which) == 0 || rows < 1 || rows > 8) { return false; }
  if (s.empty() && !_loop_nax_dense) { return false; }
  if (!hc_nax_rows_(enc, w, s, b, xin, yo, K, N, rows,
                    _loop_nax_dense ? 1 : 0)) {
    return false;
  }
  ++_loop_nax_count;
  return true;
}

bool
MetalQwenModel::ensure_decode_scratch_()
{
  if (_dec_ready) { return true; }
  const Config& c = _cfg;
  const int H = c.hidden, qd = c.qd(), kd = c.kd();
  const int Cd = c.gdn_conv_dim, vald = c.value_dim(), Hv = c.gdn_v_heads;
  auto b = [&](std::size_t elems) {
    return _mc->make_shared_buffer(elems * 2);
  };
  _d_x = b((std::size_t)H);
  _d_hn = b((std::size_t)H);
  _d_logits = b((std::size_t)c.vocab);
  _d_qfull = b((std::size_t)(2 * qd + 2 * kd));
  _d_kbuf = b((std::size_t)kd);
  _d_vbuf = b((std::size_t)kd);
  _d_q3 = b((std::size_t)qd);
  _d_gate3 = b((std::size_t)qd);
  _d_attn = b((std::size_t)qd);
  _d_mixqkv = b((std::size_t)(Cd + vald + 2 * Hv));
  _d_zbuf = b((std::size_t)vald);
  _d_abuf = b((std::size_t)Hv);
  _d_bbuf = b((std::size_t)Hv);
  _d_convout = b((std::size_t)Cd);
  _d_gbuf = _mc->make_shared_buffer((std::size_t)Hv * 4);
  _d_betabuf = _mc->make_shared_buffer((std::size_t)Hv * 4);
  _d_ygdn = b((std::size_t)vald);
  _d_normout = b((std::size_t)vald);
  _d_sg = b((std::size_t)c.ffn_inner);
  if (_loop_nax != 0) {
    // (a looped stack's projections on the matrix units: a residual's
    // GEMV lands in _d_radd; gate|up's rows interleaved, a verify's eight)
    _loop_gu = b((std::size_t)8 * 2 * c.ffn_inner);
  }
  if (_kquant || _mixed || _dense || _loop_nax != 0) {
    // k-quant / mixed-affine / dense decode temps: [H] for the GEMV-then-
    // residual-add (the dense/k-quant path has no fused-add GEMV), [ffn]
    // up-proj temp (gate/up run as two GEMVs + SwiGLU, no fused-swiglu).
    _d_radd = b((std::size_t)H);
    _d_up = b((std::size_t)c.ffn_inner);
  }
  if (c.is_moe()) {
    // MoE decode scratch (ffn_inner is 0 for MoE; the shared expert reuses
    // _d_moe_ssg sized to moe_shared_inner). Router/experts run on-GPU.
    const int E = c.n_experts, K = c.top_k, I = c.moe_inner;
    auto i32 = [&](std::size_t e) {
      return _mc->make_shared_buffer(e * sizeof(std::int32_t));
    };
    _d_moe_logits = b((std::size_t)E);
    _d_moe_ids  = i32((std::size_t)K);
    _d_moe_w    = b((std::size_t)K);
    _d_moe_act  = b((std::size_t)K * I);
    _d_moe_part = b((std::size_t)K * H);
    _d_moe_out  = b((std::size_t)H);
    _d_moe_ssg  = b((std::size_t)c.moe_shared_inner);
    _d_moe_sout = b((std::size_t)H);
    _d_moe_gate = b((std::size_t)1);
    // MoE grouped-GEMM GEMV->steel crossover: by routing density
    // (moe_steel_); VPIPE_QWEN_MOE_STEEL_MIN=<rows> pins a row line.
    if (const char* e = std::getenv("VPIPE_QWEN_MOE_STEEL_MIN")) {
      _moe_steel_min = std::max(0, std::atoi(e));
    }
  }
  _d_tok_in = _mc->make_shared_buffer(sizeof(std::int32_t));
  _d_argmax_id = _mc->make_shared_buffer(sizeof(std::int32_t));
  // Flash-decode-GQA partials (f32): O [Hq,split,D], m/l [Hq,split]. Sized for
  // the MAX split (256) so the context-adaptive split (gqa_split_for) can grow
  // with depth without reallocating.
  if (_gqa_attn) {
    const std::size_t sp = 256;
    const std::size_t Hq = (std::size_t)c.n_heads, Dd = (std::size_t)c.head_dim;
    _d_gqa_oacc = _mc->make_shared_buffer(Hq * sp * Dd * sizeof(float));
    _d_gqa_m = _mc->make_shared_buffer(Hq * sp * sizeof(float));
    _d_gqa_l = _mc->make_shared_buffer(Hq * sp * sizeof(float));
    prepare_attn_sets_();
  }
  // Per-machine batched-GEMV ladder probe (one-shot; also triggered by
  // ensure_bscratch_ for callers that batch without a serial decode).
  autotune_qmv_ladder_();
  _dec_ready = !_d_logits.empty();
  return _dec_ready;
}

void
MetalQwenModel::prepare_attn_sets_()
{
  std::call_once(_attn_sets_once, [this] {
    const Config& c = _cfg;
    // Let the decode GQA attention set size its own scratch + autotune
    // kernel+split for this GPU; debug-log the resolved choice + a
    // tuning-time summary (more sets append to the same report).
    TuningReport tuning;
    const DecodeGqaAttnSet::Dims dd{c.head_dim, c.n_heads, c.n_kv_heads};
    _decode_set.prepare(_mc, dd, tuning, _cfg.autotune);
    // Head dim 128 tunes its prefill set at its first long chunk instead
    // (tune_prefill_set_): most such models never see one.
    if (c.head_dim == 256) {
      _prefill_set.prepare(_mc, {c.head_dim, c.n_heads, c.n_kv_heads},
                           tuning, _cfg.autotune);
    }
    log_decode_attn_choice_();
    const SessionContextIntf* s = _mc ? _mc->session() : nullptr;
    if (s != nullptr && !tuning.empty()) {
      s->log_debug(fmt("[qwen] load-time kernel tuning {}ms: {}",
          (int)(tuning.total_ms() + 0.5), tuning.summary()));
    }
  });
}

std::int32_t
MetalQwenModel::decode_step_fast(ContextId cid, std::int32_t token_id,
                                 int rope_pos)
{
  const Config& c = _cfg;
  // A hyper-connection model decodes through forward() (forward_hc_).
  if (c.hc()) { return std::numeric_limits<std::int32_t>::min(); }
  // Requires the in-stream embed gather + on-GPU argmax kernels. Checked
  // BEFORE any state mutation so the caller's fallback re-runs cleanly.
  // k-quant gathers from the raw Q6_K table (embed_q6k_); affine uses the
  // muxer's dequant gather. Both fold into the decode command buffer so the
  // token never round-trips to host (vs forward()'s separate embed submit).
  if (!embed_in_stream_ok_() || !_fn_argmax.valid()) {
    return std::numeric_limits<std::int32_t>::min();
  }
  if (!ensure_decode_scratch_() || _d_tok_in.empty() ||
      _d_argmax_id.empty()) {
    return std::numeric_limits<std::int32_t>::min();
  }

  ContextManager::AppendSlot slot = _ctx->append(cid, 1);
  if (!slot.valid()) { return -1; }
  const int pos = slot.position;
  const int rpos = (rope_pos < 0) ? pos : rope_pos;
  const std::size_t page_off =
      (std::size_t)slot.page_id.v * _ctx->page_stride_bytes();
  const int n_pages =
      _ctx->fill_page_table(cid, static_cast<std::int32_t*>(_pgtab.contents()));

  *static_cast<std::int32_t*>(_d_tok_in.contents()) = token_id;

  metal_compute::CommandStream& stream = spec_stream_();
  {
    ComputeEncoder enc = stream.begin_compute();
    // In-stream embed gather (token id -> _d_x), folded into the decode
    // command buffer. Same table as the muxer -> identical embedding.
    encode_embed_ids_(enc, _d_tok_in, 0, _d_x, 1);

    encode_decode_step_(enc, cid, pos, rpos, page_off, n_pages, slot,
                        _pgtab, 0);

    // On-GPU greedy argmax -> _d_argmax_id (1 int): no full [vocab] host
    // logit pull + host scan. Two-stage parallel argmax (lowest-index tie-
    // break), matching the synchronous host argmax exactly.
    encode_argmax_(enc, _d_logits, 0, _d_argmax_id, 0, c.vocab);
  }
  stream.commit().wait();
  if (_row_hash_on) {
    note_row_hash_(cid, pos, _d_logits.contents(), (std::size_t)c.vocab * 2);
  }
  return *static_cast<const std::int32_t*>(_d_argmax_id.contents());
}

// ---------------------------------------------------------------------
// Native k-quant (GGUF) matmul dispatch.
// ---------------------------------------------------------------------
void
MetalQwenModel::scale_cols_(ComputeEncoder& enc, const SharedBuffer& x,
                            std::size_t xoff, const SharedBuffer& s, int cols,
                            int rows)
{
  const int total = cols * rows;
  enc.set_function(_fn_scale_cols);
  enc.set_buffer(0, x, xoff * 2);
  enc.set_buffer(1, s);
  enc.set_constant(2, cols);
  enc.set_constant(3, total);
  enc.dispatch({(unsigned)total, 1, 1}, {256, 1, 1});
}

void
MetalQwenModel::kqmv_(ComputeEncoder& enc, KQ type, const SharedBuffer& w,
                      const SharedBuffer& x, std::size_t xoff,
                      const SharedBuffer& y, std::size_t yoff, int K, int N)
{
  // Defensive: kNone must never reach dispatch (load_kq aborts the load on an
  // unsupported/absent tensor). The kernel-selection else below maps any
  // non-Q6K/Q5K tag to the Q4_K kernel, so a kNone would silently mis-decode.
  assert(type != KQ::kNone && "k-quant dispatch received kNone");
  // y[0:N] = dequant(w[N,K]) @ x[0:K]. q4_K/q5_K: one simdgroup per row
  // (grid (32,N,1)); q6_K: the optimized v2 form (grid (32,ceil(N/8)*2,1),
  // tg (32,2,1)). Offsets are in elements (the helper converts to bytes).
  enc.set_buffer(0, w);
  enc.set_buffer(1, x, xoff * 2);
  enc.set_buffer(2, y, yoff * 2);
  enc.set_constant(3, K);
  enc.set_constant(4, N);
  if (type == KQ::kNVFP4) {
    // 1 row/simdgroup x NSG=2, as q4k.
    enc.set_function(_fn_qmv_nvfp4);
    enc.dispatch({32, (unsigned)(((N + 1) / 2) * 2), 1}, {32, 2, 1});
  } else if (type == KQ::kQ6K) {
    // q6k_v2: _q6k_rpt rows/threadgroup (RPS*NSG), _q6k_nsg simdgroups -- the
    // tuned variant chosen at load.
    enc.set_function(_fn_qmv_q6k);
    const unsigned nsg = (unsigned)_q6k_nsg, rpt = (unsigned)_q6k_rpt;
    enc.dispatch({32, ((unsigned)N + rpt - 1) / rpt * nsg, 1}, {32, nsg, 1});
  } else {
    // q4k/q5k full-byte: 1 row/simdgroup x NSG=2 = 2 rows/threadgroup.
    enc.set_function(type == KQ::kQ5K ? _fn_qmv_q5k : _fn_qmv_q4k);
    enc.dispatch({32, (unsigned)(((N + 1) / 2) * 2), 1}, {32, 2, 1});
  }
}

void
MetalQwenModel::kqmv_batch_(ComputeEncoder& enc, KQ type, const SharedBuffer& w,
                            const SharedBuffer& x, const SharedBuffer& y, int K,
                            int N, int M, int ystride, int yoff)
{
  assert(type != KQ::kNone && "k-quant batch dispatch received kNone");
  // y[base+m, yoff + 0:N] = dequant(w[N,K]) @ x[base+m, 0:K] with the raw
  // k-quant weight read ONCE across each tile. MAXM=2 (depth-1 draft window M=2:
  // one tile, weight read once -> ~1 decode step) or, in the MTP verify at
  // draft depth>=2 (M=3..4, _qmv4_active), the MAXM=4 twin (one tile vs the
  // MAXM=2 form's ceil(M/2)=2 tiles = the depth-2 cliff). Per-row math is
  // bit-identical across MAXM (token-exact). Falls back to looped single-row qmv
  // when the batched kernel is unavailable or VPIPE_GGUF_MTP_LOOPED_GEMV is set
  // (the A/B baseline). M==1 -> plain qmv.
  static const bool force_looped =
      std::getenv("VPIPE_GGUF_MTP_LOOPED_GEMV") != nullptr;
  if (M == 1) {
    kqmv_(enc, type, w, x, 0, y, (std::size_t)yoff, K, N);
    return;
  }
  // Adaptive MAXM by row count (mirrors qmm_auto_): m in 3..4 -> MAXM=4 (the
  // MTP verify depth-2 cliff needs one weight read for 3-4 rows), else MAXM=2.
  // m>=5 stays on MAXM=2: larger MAXM blew occupancy (a net loss for the
  // realtime-vqa batched decode). Per-row math is bit-identical (token-exact).
  // Invalid selected fn -> the looped single-row fallback below.
  const bool use4 = _qmv4_enabled && M > 2 && M <= 4;
  const metal_compute::ComputeFunction& fn =
      type == KQ::kNVFP4
          ? (use4 ? _fn_qmv_nvfp4_batch4 : _fn_qmv_nvfp4_batch)
      : use4 ? (type == KQ::kQ6K ? _fn_qmv_q6k_batch4
                               : (type == KQ::kQ5K ? _fn_qmv_q5k_batch4
                                                   : _fn_qmv_q4k_batch4))
           : (type == KQ::kQ6K ? _fn_qmv_q6k_batch
                               : (type == KQ::kQ5K ? _fn_qmv_q5k_batch
                                                   : _fn_qmv_q4k_batch));
  if (force_looped || !fn.valid()) {
    for (int m = 0; m < M; ++m) {
      kqmv_(enc, type, w, x, (std::size_t)m * K, y,
            (std::size_t)m * ystride + yoff, K, N);
    }
    return;
  }
  const int maxm = use4 ? 4 : 2;
  enc.set_function(fn);
  enc.set_buffer(0, w);
  enc.set_buffer(1, x);
  enc.set_buffer(2, y);
  enc.set_constant(3, K);
  enc.set_constant(4, N);
  enc.set_constant(5, M);
  enc.set_constant(6, ystride);
  enc.set_constant(7, yoff);
  enc.dispatch({32, (unsigned)(((N + 1) / 2) * 2),
               (unsigned)((M + maxm - 1) / maxm)}, {32, 2, 1});
}

const SharedBuffer*
MetalQwenModel::prism_signs_(int K) const
{
  for (const auto& [w, b] : _prism_signs) {
    if (w == K) { return &b; }
  }
  return nullptr;
}

void
MetalQwenModel::prism_rows_(ComputeEncoder& enc, const SharedBuffer& x,
                            std::size_t xoff, const SharedBuffer& y,
                            std::size_t yoff, int rows, int K, bool inverse,
                            bool grouped) const
{
  // The load checked every width a rotated input has (prism_signs_ is
  // never null here) and that each is a multiple of 1024.
  const SharedBuffer* sg = prism_signs_(K);
  const int inv = inverse ? 1 : 0;
  const int hd = _cfg.gdn_v_dim;
  const int nk = _cfg.gdn_k_heads;
  const int rep = grouped && nk > 0 ? _cfg.gdn_v_heads / nk : 1;
  enc.set_function(_fn_prism);
  enc.set_buffer(0, x, xoff * 2);
  enc.set_buffer(1, y, yoff * 2);
  enc.set_buffer(2, *sg);
  enc.set_constant(3, K);
  enc.set_constant(4, inv);
  enc.set_constant(5, K);
  enc.set_constant(6, K);
  enc.set_constant(7, hd);
  enc.set_constant(8, nk);
  enc.set_constant(9, rep);
  enc.dispatch({(unsigned)(K / 1024 * 256), (unsigned)rows, 1},
               {256, 1, 1});
}

void
MetalQwenModel::dense_gemv_(ComputeEncoder& enc, const SharedBuffer& w,
                            const SharedBuffer& x, std::size_t xoff,
                            const SharedBuffer& y, std::size_t yoff,
                            int K, int N)
{
  // y[0:N] = w[N,K] @ x[0:K], all f16 (dense_gemv_t_f16: RPS=4 rows/simd).
  enc.set_function(_fn_dense_gemv);
  enc.set_buffer(0, x, xoff * 2);
  enc.set_buffer(1, w);
  enc.set_buffer(2, y, yoff * 2);
  enc.set_constant(3, K);
  enc.set_constant(4, N);
  enc.dispatch({32, (unsigned)(((N + 7) / 8) * 2), 1}, {32, 2, 1});
}

bool
MetalQwenModel::LayerLoad::build_layer(int L)
{
  const std::string p =
      cfg.weight_prefix + cfg.model_seg + "layers." + std::to_string(L) + ".";
  Layer& ly = m->_layers[L];
  ly.is_full = cfg.layer_is_full(L);
  ly.in_ln = to_f16(p + "input_layernorm.weight");
  ly.post_ln = to_f16(p + "post_attention_layernorm.weight");
  bool ok = !ly.in_ln.empty() && !ly.post_ln.empty();
  if ((m->_dense || m->_nvfp4) && fold_norm_plus_one) {
    add_one_f16(ly.in_ln); add_one_f16(ly.post_ln);
  }
  if (ly.is_full) {
    if (m->_dense) {
      // Dense f16: fuse q|k|v into ONE [2*qd+2*kd, H] weight (q_proj gated,
      // 2*qd), o_proj plain. No scales/biases -> the forward dispatches the
      // dense GEMM/GEMV when the s slot is empty.
      ok = ok && fuse_f16({p + "self_attn.q_proj", p + "self_attn.k_proj",
                           p + "self_attn.v_proj"}, ly.qw);
      ok = ok && !(ly.ow = to_f16(p + "self_attn.o_proj.weight")).empty();
    } else if (m->_kquant) {
      // q+k fuse (both q4_K); v is often q6_K in Q4_K_M -> separate.
      ok = ok && fuse_kq(p + "self_attn.q_proj.weight",
                         p + "self_attn.k_proj.weight",
                         ly.kqk, ly.kqk_t, ly.kqk_n);
      ok = ok && load_kq(p + "self_attn.v_proj.weight", ly.kqv, ly.kqv_t);
      // NVFP4 AWQ on o_proj: its scale is the attention output's, a
      // column of a head of a GQA group each -- no projection before it
      // can take it, so the forward multiplies the output by it.
      {
        const std::string on = p + "self_attn.o_proj.weight";
        const std::vector<float> pq = nvfp4_pre_quant(on);
        if (!pq.empty()) {
          ly.o_pq = mc->make_shared_buffer(pq.size() * sizeof(float));
          ok = ok && !ly.o_pq.empty() && (int)pq.size() == cfg.qd();
          if (ok) {
            std::memcpy(ly.o_pq.contents(), pq.data(),
                        pq.size() * sizeof(float));
          }
        }
        ok = ok && load_kq(on, ly.kqo, ly.kqo_t, nullptr, !pq.empty());
      }
      static const bool kAff = q4k_affine_enabled_();
      if (ok && kAff && ly.kqk_t == KQ::kQ4K) {
        ly.qk_q4k_aff = repack_q4k(ly.kqk, ly.kqk_n, cfg.hidden,
                                   ly.qk_aw, ly.qk_as, ly.qk_ab);
        if (ly.qk_q4k_aff) { ly.kqk = {}; }
      }
      if (ok && kAff && ly.kqo_t == KQ::kQ4K) {
        // o_proj: [hidden, qd]; K = qd (attention output width).
        ly.o_q4k_aff = repack_q4k(ly.kqo, cfg.hidden, cfg.qd(),
                                  ly.o_aw, ly.o_as, ly.o_ab);
        if (ly.o_q4k_aff) { ly.kqo = {}; }
      }
    } else if (m->_mixed) {
      const int qb = affine_bits(p + "self_attn.q_proj", cfg.hidden);
      const int kb = affine_bits(p + "self_attn.k_proj", cfg.hidden);
      const int vb = affine_bits(p + "self_attn.v_proj", cfg.hidden);
      ok = ok && qtri(p + "self_attn.o_proj", ly.ow, ly.os, ly.ob);
      ly.o_bits = affine_bits(p + "self_attn.o_proj", cfg.qd());
      if (qb == kb && kb == vb && qb == cfg.quant_bits) {
        // Uniform q/k/v at the BASE width: FUSE into one [2*qd+2*kd, H] GEMM
        // like the non-mixed path -- the forward's fused branch (gated on
        // !ly.qkv_fused) then dispatches it with the base-width qmv/qmm, so
        // no per-bits handling is needed. o_proj stays per-tensor.
        ok = ok && fuse_q({p + "self_attn.q_proj", p + "self_attn.k_proj",
                           p + "self_attn.v_proj"}, ly.qw, ly.qs, ly.qb);
        ly.qkv_fused = true;
        ly.q_bits = ly.k_bits = ly.v_bits = qb;
      } else {
        // Genuinely mixed q/k/v -> de-fused per-tensor: q|k|v each keep their
        // own triple + bits, the decode writes them into the same
        // _d_qfull[q|k|v] offsets the fused path produces, the prefill
        // dequants each into _w_deq for one GEMM.
        ok = ok && qtri(p + "self_attn.q_proj", ly.qw, ly.qs, ly.qb);
        ok = ok && qtri(p + "self_attn.k_proj", ly.kw, ly.ks, ly.kb);
        ok = ok && qtri(p + "self_attn.v_proj", ly.vw, ly.vs, ly.vb);
        ly.q_bits = qb; ly.k_bits = kb; ly.v_bits = vb;
      }
    } else {
      // Fuse q|k|v into ONE [2*qd+2*kd, H] GEMM (q_proj is gated, 2*qd).
      ok = ok && fuse_q({p + "self_attn.q_proj", p + "self_attn.k_proj",
                         p + "self_attn.v_proj"}, ly.qw, ly.qs, ly.qb);
      ok = ok && qtri(p + "self_attn.o_proj", ly.ow, ly.os, ly.ob);
    }
    if (cfg.attention_bias) {
      // Qwen2.5-VL (Qwen-Image-Edit encoder): q/k/v carry a bias. Fuse into
      // one [qdo+2*kd] vector in the SAME order as the fused q|k|v weight;
      // the forward adds it after the projection GEMM, before the head split.
      const SharedBuffer qbb = to_f16(p + "self_attn.q_proj.bias");
      const SharedBuffer kbb = to_f16(p + "self_attn.k_proj.bias");
      const SharedBuffer vbb = to_f16(p + "self_attn.v_proj.bias");
      ok = ok && !qbb.empty() && !kbb.empty() && !vbb.empty();
      if (ok) {
        const std::size_t nq = qbb.byte_size() / 2, nk = kbb.byte_size() / 2,
                          nv = vbb.byte_size() / 2;
        ly.qkv_bias = mc->make_shared_buffer((nq + nk + nv) * 2);
        auto* d = static_cast<_Float16*>(ly.qkv_bias.contents());
        std::memcpy(d, qbb.contents(), nq * 2);
        std::memcpy(d + nq, kbb.contents(), nk * 2);
        std::memcpy(d + nq + nk, vbb.contents(), nv * 2);
      }
    }
    if (cfg.qk_norm) {
      ly.q_norm = to_f16(p + "self_attn.q_norm.weight");
      ly.k_norm = to_f16(p + "self_attn.k_norm.weight");
      ok = ok && !ly.q_norm.empty() && !ly.k_norm.empty();
      if ((m->_dense || m->_nvfp4) && fold_norm_plus_one) {
        add_one_f16(ly.q_norm); add_one_f16(ly.k_norm);
      }
    }
  } else {
    if (m->_dense) {
      // Dense f16: fuse the four in_proj projections into ONE
      // [Cd+vald+2Hv, H] weight (qkv|z|a|b order), out_proj plain.
      ok = ok && fuse_f16({p + "linear_attn.in_proj_qkv",
                           p + "linear_attn.in_proj_z",
                           p + "linear_attn.in_proj_a",
                           p + "linear_attn.in_proj_b"}, ly.iqw);
      ly.gow = to_f16(p + "linear_attn.out_proj.weight");
      ok = ok && !ly.gow.empty();
    } else if (m->_kquant) {
      // in_proj is heterogeneous (qkv q5_K | z q4_K | a,b q8_0) -> the
      // decode path runs one qmv per part into the mixqkv offsets.
      ok = ok && load_kq(p + "linear_attn.in_proj_qkv.weight",
                         ly.kqkv, ly.kqkv_t);
      ok = ok && load_kq(p + "linear_attn.in_proj_z.weight",
                         ly.kqz, ly.kqz_t);
      ok = ok && load_ab(p + "linear_attn.in_proj_a.weight",
                         p + "linear_attn.in_proj_b.weight", ly.kqab);
      ok = ok && load_kq(p + "linear_attn.out_proj.weight",
                         ly.kqout, ly.kqout_t);
    } else if (m->_mixed) {
      // De-fused per-tensor in_proj: qkv->iqw, z->izw, a->iaw, b->ibw, each
      // its own triple + bits, written to the same _d_mixqkv[qkv|z|a|b]
      // offsets the fused path produces; out_proj->gow.
      ok = ok && qtri(p + "linear_attn.in_proj_qkv", ly.iqw, ly.iqs, ly.iqb);
      ok = ok && qtri(p + "linear_attn.in_proj_z", ly.izw, ly.izs, ly.izb);
      ok = ok && qtri(p + "linear_attn.in_proj_a", ly.iaw, ly.ias, ly.iab);
      ok = ok && qtri(p + "linear_attn.in_proj_b", ly.ibw, ly.ibs, ly.ibb);
      ok = ok && qtri(p + "linear_attn.out_proj", ly.gow, ly.gos, ly.gob);
      ly.qkv_bits = affine_bits(p + "linear_attn.in_proj_qkv", cfg.hidden);
      ly.z_bits = affine_bits(p + "linear_attn.in_proj_z", cfg.hidden);
      ly.a_bits = affine_bits(p + "linear_attn.in_proj_a", cfg.hidden);
      ly.b_bits = affine_bits(p + "linear_attn.in_proj_b", cfg.hidden);
      ly.gout_bits = affine_bits(p + "linear_attn.out_proj", cfg.value_dim());
    } else if (m->_ab_dense) {
      // Affine q|k|v|z fused [Cd+vald, H]; the dense a|b [2Hv, H] beside
      // it, rotated to read the rotated row where the input is (W x =
      // (W D H)(H D x): a row of W D H is the row's own forward rotation).
      ok = ok && fuse_q({p + "linear_attn.in_proj_qkv",
                         p + "linear_attn.in_proj_z"},
                        ly.iqw, ly.iqs, ly.iqb);
      ok = ok && load_ab(p + "linear_attn.in_proj_a.weight",
                         p + "linear_attn.in_proj_b.weight", ly.kqab);
      if (ok && m->_prism) {
        auto st = mc->make_command_stream();
        { auto enc = st.begin_compute();
          m->prism_rows_(enc, ly.kqab, 0, ly.kqab, 0, 2 * cfg.gdn_v_heads,
                         cfg.hidden); }
        st.commit().wait();
      }
      ok = ok && qtri(p + "linear_attn.out_proj", ly.gow, ly.gos, ly.gob);
    } else {
      // Fuse the four in_proj projections into ONE [Cd+vald+2Hv, H] GEMM.
      ok = ok && fuse_q({p + "linear_attn.in_proj_qkv",
                         p + "linear_attn.in_proj_z",
                         p + "linear_attn.in_proj_a",
                         p + "linear_attn.in_proj_b"},
                        ly.iqw, ly.iqs, ly.iqb);
      ok = ok && qtri(p + "linear_attn.out_proj", ly.gow, ly.gos, ly.gob);
    }
    ly.conv_w = to_f16(p + "linear_attn.conv1d.weight");
    ly.A_log = to_f32(p + "linear_attn.A_log");
    ly.dt_bias = to_f32(p + "linear_attn.dt_bias");
    ly.gdn_norm = to_f16(p + "linear_attn.norm.weight");
    ok = ok && !ly.conv_w.empty() && !ly.A_log.empty() &&
         !ly.dt_bias.empty() && !ly.gdn_norm.empty();
  }
  // MLP (every layer).
  if (m->_dense && cfg.is_moe() && (m->_fp8_experts || m->_gptq_experts)) {
    // Routed experts one tensor per expert (Fish Audio Drama 3): block-FP8
    // codes, or GPTQ int4 converted to the affine w4 slabs; router, shared
    // expert and its gate are the dense path's below.
    const int E = cfg.n_experts, I = cfg.moe_inner, S = cfg.moe_shared_inner;
    ok = ok && !(ly.rgw = to_f16(p + "mlp.gate.weight")).empty();  // [E,H]
    if (m->_xstream) {
      // Cached: the experts come through MoeExpertCache, a slot at a time.
      ly.eg_bits = ly.eu_bits = ly.ed_bits = 4;
    } else {
      ok = ok && (m->_fp8_experts ? fp8_experts(p, E, I, cfg.hidden, ly)
                                  : gptq_experts(p, E, I, cfg.hidden, ly));
    }
    {
      SharedBuffer gw = to_f16(p + "mlp.shared_expert.gate_proj.weight");
      SharedBuffer uw = to_f16(p + "mlp.shared_expert.up_proj.weight");
      ok = ok && interleave_w4_f16(gw, uw, S, ly.sguw);        // [2S,H]
    }
    ok = ok && !(ly.sdw =
                 to_f16(p + "mlp.shared_expert.down_proj.weight")).empty();
    ok = ok && !(ly.segw =
                 to_f16(p + "mlp.shared_expert_gate.weight")).empty();
  } else if (m->_dense && cfg.is_moe()) {
    // Dense f16 Mixture-of-Experts (raw-HF bf16 MoE). Router (mlp.gate),
    // batched experts (switch_mlp gate|up interleaved per slab + down), the
    // dense shared expert (gate|up interleaved + down) and the shared sigmoid
    // gate -- ALL plain f16 (no scales). The forward runs a per-expert
    // dense_gemv loop + the existing weight-free routing/combine kernels.
    const int E = cfg.n_experts, I = cfg.moe_inner, S = cfg.moe_shared_inner;
    ok = ok && !(ly.rgw = to_f16(p + "mlp.gate.weight")).empty();  // [E,H]
    {
      SharedBuffer gw = to_f16(p + "mlp.switch_mlp.gate_proj.weight");
      SharedBuffer uw = to_f16(p + "mlp.switch_mlp.up_proj.weight");
      ok = ok && interleave_moe_f16(gw, uw, E, I, ly.eguw);   // [E,2I,H]
    }
    ok = ok && !(ly.edw =
                 to_f16(p + "mlp.switch_mlp.down_proj.weight")).empty();
    {
      SharedBuffer gw = to_f16(p + "mlp.shared_expert.gate_proj.weight");
      SharedBuffer uw = to_f16(p + "mlp.shared_expert.up_proj.weight");
      ok = ok && interleave_w4_f16(gw, uw, S, ly.sguw);        // [2S,H]
    }
    ok = ok && !(ly.sdw =
                 to_f16(p + "mlp.shared_expert.down_proj.weight")).empty();
    ok = ok && !(ly.segw =
                 to_f16(p + "mlp.shared_expert_gate.weight")).empty();
  } else if (m->_dense) {
    // Dense f16: gate->guw, up->uw, down->dw (de-fused, like the mixed
    // path -- two GEMVs + plain SwiGLU, no interleaved-swiglu kernel needed
    // so it runs on every GPU). The forward dispatches dense (s empty).
    ok = ok && !(ly.guw = to_f16(p + "mlp.gate_proj.weight")).empty();
    ok = ok && !(ly.uw = to_f16(p + "mlp.up_proj.weight")).empty();
    ok = ok && !(ly.dw = to_f16(p + "mlp.down_proj.weight")).empty();
  } else if (m->_kquant) {
    // gate/up stay separate raw q4_K (two qmv + swiglu at decode); the
    // affine path's interleaved-swiglu kernel has no k-quant variant.
    ok = ok && load_kq(p + "mlp.gate_proj.weight", ly.kqgate, ly.kqgate_t);
    // NVFP4 AWQ on down_proj: its input is silu(gate) * up, so its scale
    // is up_proj's rows' -- folded into their super-block scales, exact
    // but for the f32 product's order.
    {
      const std::vector<float> pq =
          nvfp4_pre_quant(p + "mlp.down_proj.weight");
      ok = ok && (pq.empty() || (int)pq.size() == cfg.ffn_inner);
      ok = ok && load_kq(p + "mlp.up_proj.weight", ly.kqup, ly.kqup_t,
                         pq.empty() ? nullptr : pq.data());
      ok = ok && (pq.empty() || ly.kqup_t == KQ::kNVFP4);
      ok = ok && load_kq(p + "mlp.down_proj.weight", ly.kqdown, ly.kqdown_t,
                         nullptr, !pq.empty());
    }
    // Opt-in: repack the Q4_K gate/up to affine-g32 for the ~1.9x faster
    // affine decode matvec (decode is FFN-dominated). Prefill keeps the raw.
    static const bool kAff = q4k_affine_enabled_();
    if (ok && kAff && ly.kqgate_t == KQ::kQ4K && ly.kqup_t == KQ::kQ4K) {
      ly.ffn_q4k_aff =
          repack_q4k(ly.kqgate, cfg.ffn_inner, cfg.hidden,
                     ly.gate_aw, ly.gate_as, ly.gate_ab) &&
          repack_q4k(ly.kqup, cfg.ffn_inner, cfg.hidden,
                     ly.up_aw, ly.up_as, ly.up_ab);
      // Repacked for BOTH decode (amv_g32) and prefill (aqmm_g32_): free the
      // raw Q4_K (the affine triple is the only copy now).
      if (ly.ffn_q4k_aff) { ly.kqgate = {}; ly.kqup = {}; }
    }
  } else if (m->_mixed && !cfg.is_moe()) {
    // Mixed per-tensor MLP -- DENSE only. A mixed MoE checkpoint (OptiQ
    // quantizes per tensor, MoE or not) has no mlp.gate_proj at all; it
    // must fall through to the MoE branch below, which now carries its own
    // per-tensor widths. Without the is_moe() guard the bind looked for the
    // dense projections and failed outright.
    // When gate/up share the (4-bit) width, interleave
    // them into guw and run the FUSED swiglu qmv/qmm (the same kernels the
    // uniform path uses -- recovers the fusion the de-fused path drops on
    // 28/32 OptiQ layers). Otherwise keep gate->guw, up->uw de-fused (the 4
    // genuinely mixed-bit layers). down->dw always per-tensor (own bits).
    ly.gate_bits = affine_bits(p + "mlp.gate_proj", cfg.hidden);
    ly.up_bits = affine_bits(p + "mlp.up_proj", cfg.hidden);
    ly.down_bits = affine_bits(p + "mlp.down_proj", cfg.ffn_inner);
    if (ly.gate_bits == 4 && ly.up_bits == 4) {
      SharedBuffer gw, gs, gb, uw, us, ub;
      ok = ok && qtri(p + "mlp.gate_proj", gw, gs, gb);
      ok = ok && qtri(p + "mlp.up_proj", uw, us, ub);
      ok = ok && interleave(gw, gs, gb, uw, us, ub, ly.guw, ly.gus, ly.gub);
      ly.mlp_fused = true;
    } else {
      ok = ok && qtri(p + "mlp.gate_proj", ly.guw, ly.gus, ly.gub);
      ok = ok && qtri(p + "mlp.up_proj", ly.uw, ly.us, ly.ub);
    }
    ok = ok && qtri(p + "mlp.down_proj", ly.dw, ly.ds, ly.db);
  } else if (cfg.is_moe()) {
    // Mixture-of-Experts MLP (Qwen3.5-MoE). Router (w8) + batched experts
    // (w4, gate|up interleaved per slab + down) + dense shared expert (w4,
    // gate|up interleaved + down) + shared-expert sigmoid gate (w8).
    const int E = cfg.n_experts, I = cfg.moe_inner, S = cfg.moe_shared_inner;
    // Routed-expert quant widths, PER TENSOR (OptiQ quantizes each linear on
    // its own sensitivity, so gate/up/down within one layer can disagree).
    // down is a standalone tensor -> always just its own width; gate|up
    // share the interleaved slab, so they must be made to agree.
    const int egb = affine_bits(p + "mlp.switch_mlp.gate_proj", cfg.hidden);
    const int eub = affine_bits(p + "mlp.switch_mlp.up_proj", cfg.hidden);
    const int edb = affine_bits(p + "mlp.switch_mlp.down_proj",
                                cfg.moe_inner);
    ly.ed_bits = (edb == 8) ? 8 : 4;
    ok = ok && qtri(p + "mlp.gate", ly.rgw, ly.rgs, ly.rgb);   // router
    ly.r_bits = affine_bits(p + "mlp.gate", cfg.hidden) == 8 ? 8 : 4;
    if (m->_xstream) {
      // Cached: the routed experts come through MoeExpertCache, a slot at
      // a time (load() checked they are one width throughout).
      ly.eg_bits = (egb == 8) ? 8 : 4;
      ly.eu_bits = (eub == 8) ? 8 : 4;
      ly.moe_split = false;
    }
    if (!m->_xstream) {
      SharedBuffer gw, gs, gb, uw, us, ub;
      ok = ok && qtri(p + "mlp.switch_mlp.gate_proj", gw, gs, gb);
      ok = ok && qtri(p + "mlp.switch_mlp.up_proj", uw, us, ub);
      ly.eg_bits = (egb == 8) ? 8 : 4;
      ly.eu_bits = (eub == 8) ? 8 : 4;
      ly.moe_split = egb != eub;
      if (!ly.moe_split) {
        // Equal widths: interleave into the one gate|up slab and run the
        // cheaper fused kernel, exactly as a uniform checkpoint does.
        ok = ok && interleave_moe(ly.eg_bits, gw, gs, gb, uw, us, ub, E, I,
                                  ly.eguw, ly.egus, ly.egub);
      } else {
        // Widths disagree, so the interleaved slab (one packed row stride)
        // is impossible. Keep BOTH tensors at their native width in their
        // own [E, I, H] slabs and let the mixed-width kernel widen in
        // registers: same DRAM bytes as a uniform layer, no scratch, still
        // one fused dispatch. Widening w4->w8 at load would also be exact,
        // but it doubles that tensor's per-token read -- the thing decode
        // is actually bound on.
        ly.eguw = std::move(gw); ly.egus = std::move(gs);
        ly.egub = std::move(gb);
        ly.euw  = std::move(uw); ly.eus  = std::move(us);
        ly.eub  = std::move(ub);
      }
    }
    if (!m->_xstream) {
      ok = ok && qtri(p + "mlp.switch_mlp.down_proj", ly.edw, ly.eds,
                      ly.edb);
    }
    {
      SharedBuffer gw, gs, gb, uw, us, ub;
      ok = ok && qtri(p + "mlp.shared_expert.gate_proj", gw, gs, gb);
      ok = ok && qtri(p + "mlp.shared_expert.up_proj", uw, us, ub);
      // The shared expert carries its OWN width -- OptiQ keeps it at w8 on
      // every layer of a w4-global checkpoint -- so derive it here and let
      // the forward dispatch the matching swiglu/qmv twins, rather than
      // assuming the model-global cfg.quant_bits (which mis-strides it).
      // Its gate|up are interleaved like the uniform path, so the two must
      // agree; every pack seen so far keeps the shared expert uniform, and
      // a future one that doesn't is refused here rather than mis-read.
      const int sgb = affine_bits(p + "mlp.shared_expert.gate_proj",
                                  cfg.hidden);
      const int sub = affine_bits(p + "mlp.shared_expert.up_proj",
                                  cfg.hidden);
      if (sgb != sub) { return false; }
      ly.se_bits = (sgb == 8) ? 8 : 4;
      ok = ok && interleave_w4(ly.se_bits, gw, gs, gb, uw, us, ub, S,
                               ly.sguw, ly.sgus, ly.sgub);
    }
    ok = ok && qtri(p + "mlp.shared_expert.down_proj", ly.sdw, ly.sds, ly.sdb);
    // down is its own tensor with its own dispatch, so it may differ from
    // the shared gate|up width.
    ly.sd_bits = affine_bits(p + "mlp.shared_expert.down_proj",
                             cfg.moe_shared_inner) == 8 ? 8 : 4;
    ok = ok && qtri(p + "mlp.shared_expert_gate", ly.segw, ly.segs, ly.segb);
  } else {
    SharedBuffer gw, gs, gb, uw, us, ub;
    ok = ok && qtri(p + "mlp.gate_proj", gw, gs, gb);
    ok = ok && qtri(p + "mlp.up_proj", uw, us, ub);
    ok = ok && interleave(gw, gs, gb, uw, us, ub, ly.guw, ly.gus, ly.gub);
    ok = ok && qtri(p + "mlp.down_proj", ly.dw, ly.ds, ly.db);
  }
  return ok;
}

MetalQwenModel::~MetalQwenModel()
{
  // The n-gram table's fill reads through the weight set: it stops first.
  if (_ple) {
    _ple->res_stop.store(true);
    if (_ple->res_fill.joinable()) { _ple->res_fill.join(); }
  }
  // Give the wired pool back and join any streamed read BEFORE the layers
  // go: only unwire_from_pool decrements the pool's counter.
  if (_rs) { _rs->shutdown(); }
  // The expert cache's readers call into the builder: they go first.
  // What _xwire charged goes back through the pool while its buffers live:
  // noted unwired in the window alone, the pool counted it as held for the
  // rest of the process. (The weight set's own buffers among them: another
  // model on the same checkpoint that found them wired reads them unwired
  // from here on -- reclaimable, its wiring lost, its arithmetic the same.)
  if (_xwire && _xwire->on()) {
    std::size_t freed = 0;
    each_expert_wire_([&](SharedBuffer& b) {
      if (!b.empty() && b.is_wired() && _x_wired.count(b.contents()) != 0) {
        freed += _xwire->wire_one(_mc, b, false);
      }
    });
    _xwire->note_unwired(freed);
    _x_wired.clear();
  }
  // What the cache did over the model's life: the figure that says whether
  // it was sized well (a stage that wants it per request reads stats()).
  const SessionContextIntf* sess = _mc != nullptr ? _mc->session() : nullptr;
  if (_xc && sess != nullptr && _xc->stats().picks > 0) {
    const MoeExpertCache::Stats& st = _xc->stats();
    sess->info(fmt("[qwen] expert cache: {:.1f}% hits over {} picks, {} "
                   "admitted, {} evicted, {} one-off; {} MB read, {:.0f} "
                   "ms of it waited for{}", 100.0 * st.hit_rate(), st.picks,
                   st.admitted, st.evicted, st.transient,
                   st.bytes_read >> 20, st.read_ms + st.wait_ms,
                   st.ahead_read > 0
                       ? fmt("; {} read ahead, {} of them picked, width "
                             "now {}", st.ahead_read, st.ahead_hits,
                             _xc->ahead_width())()
                       : std::string()));
  }
  _xc.reset();
}

namespace {

// Every weight buffer of a layer that a resident (non-k-quant) layer may
// hold, the routed experts' included (empty when they are cached).
template <typename L, typename F>
void
each_layer_buffer_(L& y, F&& f)
{
  for (auto* p : {&y.in_ln, &y.post_ln, &y.qw, &y.qs, &y.qb, &y.kw, &y.ks,
                  &y.kb, &y.vw, &y.vs, &y.vb, &y.ow, &y.os, &y.ob,
                  &y.q_norm, &y.k_norm, &y.qkv_bias, &y.iqw, &y.iqs, &y.iqb,
                  &y.izw, &y.izs, &y.izb, &y.ibw, &y.ibs, &y.ibb, &y.iaw,
                  &y.ias, &y.iab, &y.gow, &y.gos, &y.gob, &y.conv_w,
                  &y.A_log, &y.dt_bias, &y.gdn_norm, &y.guw, &y.gus, &y.gub,
                  &y.uw, &y.us, &y.ub, &y.dw, &y.ds, &y.db, &y.rgw, &y.rgs,
                  &y.rgb, &y.eguw, &y.egus, &y.egub, &y.euw, &y.eus, &y.eub,
                  &y.edw, &y.eds, &y.edb, &y.sguw, &y.sgus, &y.sgub, &y.sdw,
                  &y.sds, &y.sdb, &y.segw, &y.segs, &y.segb}) {
    f(*p);
  }
}

}  // namespace

int
MetalQwenModel::x_ahead_rows_()
{
  // The most rows a step reads ahead for: a verify's (it computes each row
  // as a decode step, at most eight; VPIPE_QWEN_AHEAD_ROWS=1 a decode
  // step's alone).
  static const int rows = [] {
    const char* e = std::getenv("VPIPE_QWEN_AHEAD_ROWS");
    return e != nullptr ? std::clamp(std::atoi(e), 1, 8) : 8;
  }();
  return rows;
}

MetalQwenModel::GgufSrc::~GgufSrc()
{
  for (int f : fd) { if (f >= 0) { ::close(f); } }
  for (int f : fd_nc) { if (f >= 0) { ::close(f); } }
}

bool
MetalQwenModel::gguf_native_experts_(
    const std::string& dir, int layers, int H, int I,
    std::vector<std::array<std::uint32_t, 3>>* types,
    const std::string& head)
{
  const char* v = std::getenv("VPIPE_QWEN_GGUF_NATIVE");
  if (v != nullptr && std::atoi(v) == 0) { return false; }
  const std::string first = find_gguf_in_dir(dir);
  if (first.empty()) { return false; }
  auto g = GgufFile::open(first);
  if (!g) { return false; }
  // the MTP head's experts as the head laid over it holds them
  if (!head.empty() && !gguf_qwen4exp_take_head(*g, head, nullptr)) {
    return false;
  }
  // the formats ops/ggml_native.h reads
  auto native = [](std::uint32_t t) {
    switch (t) {
      case 8: case 11: case 12: case 13: case 14: case 16: case 17:
      case 18: case 20: case 21: case 22: case 23: case 29: return true;
      default: return false;
    }
  };
  static const char* kRole[3] = {"ffn_gate_exps", "ffn_up_exps",
                                 "ffn_down_exps"};
  types->clear();
  // every layer the file has (its MTP head's past the model's own)
  for (int L = 0; L <= layers; ++L) {
    std::array<std::uint32_t, 3> ts{};
    for (int r = 0; r < 3; ++r) {
      const GgufFile::Tensor* t =
          g->tensor(fmt("blk.{}.{}.weight", L, kRole[r])());
      if (t == nullptr) {
        if (L == layers && r == 0) { return !types->empty(); }
        return false;
      }
      const ggml::Geom geo = ggml::geom(t->type);
      const std::int64_t K = r < 2 ? H : I;
      if (!native(t->type) || geo.elems == 0 || K % geo.elems != 0 ||
          K % 32 != 0) {
        return false;
      }
      ts[(std::size_t)r] = t->type;
    }
    types->push_back(ts);
  }
  return true;
}

namespace {
// The page-aligned staging a cache's reader thread keeps between a GGUF's
// expert fills, freed when the thread ends (the cache's readers end with
// it: a raw thread_local leaked it every load).
struct ExpertStaging {
  std::array<std::uint8_t*, 3> buf{};
  std::array<std::size_t, 3> cap{};
  ~ExpertStaging() { for (std::uint8_t* b : buf) { std::free(b); } }
};
}  // namespace

MetalQwenModel::GgufSrc*
MetalQwenModel::gguf_src_(std::string* err)
{
  if (_gguf_src) { return _gguf_src.get(); }
  auto g = std::make_unique<GgufSrc>();
  const std::string path = find_gguf_in_dir(_ws->dir());
  g->g = path.empty() ? std::nullopt : GgufFile::open(path);
  if (!g->g) {
    if (err != nullptr) { *err = "the GGUF did not open: " + _ws->dir(); }
    return nullptr;
  }
  // the MTP head's experts read where the weights took them from
  if (!_cfg.gguf_head.empty() &&
      !gguf_qwen4exp_take_head(*g->g, _cfg.gguf_head, err)) {
    return nullptr;
  }
  for (std::size_t i = 0; i < g->g->file_count(); ++i) {
    const std::string& f = g->g->file_path((int)i);
    const int a = ::open(f.c_str(), O_RDONLY);
    const int b = ::open(f.c_str(), O_RDONLY);
    g->fd.push_back(a);
    g->fd_nc.push_back(b);
    if (a < 0 || b < 0) {
      if (err != nullptr) { *err = "cannot open " + f; }
      return nullptr;
    }
    ::fcntl(b, F_NOCACHE, 1);
  }
  _gguf_src = std::move(g);
  return _gguf_src.get();
}

bool
MetalQwenModel::setup_expert_cache_(std::string* err)
{
  // VPIPE_LOAD_PROFILE: the setup's stretches, timed.
  static const bool kXcProf = std::getenv("VPIPE_LOAD_PROFILE") != nullptr;
  auto xp_t = std::chrono::steady_clock::now();
  auto xp = [&](const char* what) {
    if (!kXcProf) { return; }
    const auto now = std::chrono::steady_clock::now();
    if (const SessionContextIntf* s = _mc->session()) {
      s->info(fmt("[load-profile] expert cache {}: {:.1f} ms", what,
                  std::chrono::duration<double, std::milli>(now - xp_t)
                      .count()));
    }
    xp_t = now;
  };
  const Config& c = _cfg;
  const int E = c.n_experts, I = c.moe_inner, H = c.hidden;
  LayerLoad* ld = _lload.get();
  if (ld == nullptr) {
    if (err != nullptr) { *err = "no weight reader"; }
    return false;
  }
  const std::string root = c.weight_prefix + c.model_seg + "layers.";
  // The MTP head's layer is the cache's last (encode_moe_mlp_).
  const int nl =
      c.n_layers + (_hc_mtp_planned || _hc_mtp != nullptr ? 1 : 0);
  auto prefix = [root, nl0 = c.n_layers](int L) {
    return L < nl0 ? root + std::to_string(L) + "." : "mtp.layers.0.";
  };
  std::vector<std::size_t> parts;
  MoeExpertCache::Fill fill;
  const char* what = "";
  // A llama.cpp GGUF: an expert's three slabs read from its files and
  // converted, exactly, into the affine parts as they fill.
  const bool gguf = _ws->src().is_gguf();
  if (!gguf) {
    // Every layout reads through the ranges: an expert's tensors in one
    // read where they lie together, a stacked tensor's rows as a range.
    _xranges = SafetensorsRanges::open(_ws->dir(), _ws->src(), err);
    if (!_xranges) { return false; }
  }
  const SafetensorsRanges* rr = _xranges.get();
  if (gguf) {
    GgufSrc* gs = gguf_src_(err);
    if (gs == nullptr) { return false; }
    struct Slab {
      std::uint32_t type = 0;
      int fd = -1;
      std::uint64_t off = 0;
      std::size_t bytes = 0;
    };
    // [layer][gate, up, down]
    auto slabs = std::make_shared<std::vector<std::array<Slab, 3>>>(nl);
    const char* role[3] = {"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"};
    for (int L = 0; L < nl; ++L) {
      for (int r = 0; r < 3; ++r) {
        const std::string nm =
            fmt("blk.{}.{}.weight", L, role[r])();
        const GgufFile::Tensor* t = gs->g->tensor(nm);
        const ggml::Geom geo = t != nullptr ? ggml::geom(t->type)
                                            : ggml::Geom{};
        const std::int64_t K = r < 2 ? H : I, N = r < 2 ? I : H;
        if (t == nullptr || t->dims.size() != 3 || t->dims[0] != K ||
            t->dims[1] != N || t->dims[2] != E || geo.elems == 0) {
          if (err != nullptr) { *err = nm + ": not a routed-expert stack"; }
          return false;
        }
        Slab& sl = (*slabs)[(std::size_t)L][(std::size_t)r];
        sl.type = t->type;
        sl.fd = gs->fd_nc[(std::size_t)t->file];
        sl.off = t->file_offset;
        sl.bytes = (std::size_t)(N * (K / geo.elems) * geo.bytes);
      }
    }
    if (_x_native) {
      // parts: the gate slab, the up slab, the down slab, each as wide as
      // the widest layer's; each read straight into its part
      std::size_t w[3] = {0, 0, 0};
      for (int L = 0; L < nl; ++L) {
        for (int r = 0; r < 3; ++r) {
          w[r] = std::max(w[r], (*slabs)[(std::size_t)L][(std::size_t)r].bytes);
        }
      }
      parts = {w[0], w[1], w[2]};
      for (int r = 0; r < 3; ++r) { _x_cw[r] = (long)w[r]; }
      what = "GGUF, its own blocks";
      fill = [slabs](int L, int e, std::uint8_t* const* dst,
                     std::string* er) {
        thread_local ExpertStaging stg;
        std::array<std::uint8_t*, 3>& buf = stg.buf;
        std::array<std::size_t, 3>& cap = stg.cap;
        for (int r = 0; r < 3; ++r) {
          if (dst[r] == nullptr) { continue; }   // the split read's
          const Slab& sl = (*slabs)[(std::size_t)L][(std::size_t)r];
          const std::uint64_t at = sl.off + (std::uint64_t)e * sl.bytes;
          const std::uint64_t a0 = at & ~(std::uint64_t)4095;
          const std::size_t len = (std::size_t)(
              ((at + sl.bytes - a0) + 4095) & ~(std::uint64_t)4095);
          std::uint8_t*& b = buf[(std::size_t)r];
          if (cap[(std::size_t)r] < len) {
            std::free(b);
            b = nullptr;
            if (posix_memalign(reinterpret_cast<void**>(&b), 16384, len) !=
                0) {
              cap[(std::size_t)r] = 0;
              if (er != nullptr) { *er = "out of memory"; }
              return false;
            }
            cap[(std::size_t)r] = len;
          }
          std::size_t got = 0;
          while (got < len) {
            const ssize_t k =
                ::pread(sl.fd, b + got, len - got, (off_t)(a0 + got));
            if (k <= 0) { break; }
            got += (std::size_t)k;
          }
          if (got < (std::size_t)(at - a0) + sl.bytes) {
            if (er != nullptr) {
              *er = fmt("layer {} expert {}: its blocks did not read", L,
                        e)();
            }
            return false;
          }
          std::memcpy(dst[r], b + (at - a0), sl.bytes);
        }
        return true;
      };
    }
    if (!_x_native) {
    parts = LayerLoad::affine_expert_parts(I, H, _x_gb, _x_db, _x_group);
    what = "GGUF";
    const int gb = _x_gb, db = _x_db;
    const bool bf16 = c.use_bf16;
    fill = [slabs, I, H, gb, db, bf16](int L, int e, std::uint8_t* const* dst,
                                       std::string* er) {
      // Each slab read whole, the window widened to the page grid so an
      // uncached read goes straight into the (page-aligned) staging.
      thread_local ExpertStaging stg;
      std::array<std::uint8_t*, 3>& buf = stg.buf;
      std::array<std::size_t, 3>& cap = stg.cap;
      const std::uint8_t* src[3];
      for (int r = 0; r < 3; ++r) {
        const Slab& sl = (*slabs)[(std::size_t)L][(std::size_t)r];
        const std::uint64_t at = sl.off + (std::uint64_t)e * sl.bytes;
        const std::uint64_t a0 = at & ~(std::uint64_t)4095;
        const std::size_t len =
            (std::size_t)(((at + sl.bytes - a0) + 4095) & ~(std::uint64_t)4095);
        if (cap[(std::size_t)r] < len) {
          std::free(buf[(std::size_t)r]);
          buf[(std::size_t)r] = nullptr;
          if (posix_memalign(reinterpret_cast<void**>(&buf[(std::size_t)r]),
                             16384, len) != 0) {
            cap[(std::size_t)r] = 0;
            if (er != nullptr) { *er = "out of memory"; }
            return false;
          }
          cap[(std::size_t)r] = len;
        }
        std::size_t got = 0;
        while (got < len) {
          const ssize_t k = ::pread(sl.fd, buf[(std::size_t)r] + got,
                                    len - got, (off_t)(a0 + got));
          if (k <= 0) { break; }
          got += (std::size_t)k;
        }
        if (got < (std::size_t)(at - a0) + sl.bytes) {
          if (er != nullptr) {
            *er = fmt("layer {} expert {}: its blocks did not read", L, e)();
          }
          return false;
        }
        src[r] = buf[(std::size_t)r] + (at - a0);
      }
      const auto& sl = (*slabs)[(std::size_t)L];
      if (qwen4exp_expert_to_affine(sl[0].type, src[0], sl[1].type, src[1],
                                    sl[2].type, src[2], I, H, gb, db, bf16,
                                    dst)) {
        return true;
      }
      if (er != nullptr) {
        *er = fmt("layer {} expert {}: its blocks have no affine form at "
                  "w{} / w{}", L, e, gb, db)();
      }
      return false;
    };
    }
  } else if (_x_dense) {
    // UNQUANTIZED experts: an expert's split gate|up [2I, H] and down
    // [H, I] read where the stacks hold them, as stored when the stored
    // dtype is the compute dtype, else converted through the thread's
    // staging (an f16 run of a bf16 release).
    const std::size_t esz = 2;
    parts = {(std::size_t)2 * I * H * esz, (std::size_t)H * I * esz};
    what = "unquantized";
    const bool bf16 = c.use_bf16;
    const MetalLlamaWeights& src = _ws->src();
    fill = [rr, &src, prefix, I, H, bf16](int L, int e,
                                         std::uint8_t* const* dst,
                                         std::string* er) {
      const std::string xp = prefix(L) + "mlp.experts.";
      const char* nm[2] = {"gate_up_proj", "down_proj"};
      const std::size_t elems[2] = {(std::size_t)2 * I * H,
                                    (std::size_t)H * I};
      for (int k = 0; k < 2; ++k) {
        const std::string t = xp + nm[k];
        const auto* ti = src.info(t);
        if (ti == nullptr) {
          if (er != nullptr) { *er = t + ": missing"; }
          return false;
        }
        const std::size_t sz = ti->dtype == "F32" ? 4 : 2;
        const std::size_t n = elems[k] * sz;
        const bool as_is =
            (ti->dtype == "BF16" && bf16) || (ti->dtype == "F16" && !bf16);
        if (as_is) {
          if (!rr->read(t, (std::size_t)e * n, n, dst[k])) {
            if (er != nullptr) {
              *er = fmt("layer {} expert {}: {} did not read", L, e, nm[k])();
            }
            return false;
          }
          continue;
        }
        thread_local std::vector<std::uint8_t> stg;
        if (stg.size() < n) { stg.resize(n); }
        if (!rr->read(t, (std::size_t)e * n, n, stg.data())) {
          if (er != nullptr) {
            *er = fmt("layer {} expert {}: {} did not read", L, e, nm[k])();
          }
          return false;
        }
        auto* o = reinterpret_cast<std::uint16_t*>(dst[k]);
        const std::uint8_t* q = stg.data();
        for (std::size_t i = 0; i < elems[k]; ++i) {
          float f;
          if (ti->dtype == "F32") {
            std::memcpy(&f, q + i * 4, 4);
          } else if (ti->dtype == "BF16") {
            std::uint16_t u;
            std::memcpy(&u, q + i * 2, 2);
            f = bf16_to_f32_(u);
          } else {
            _Float16 h;
            std::memcpy(&h, q + i * 2, 2);
            f = (float)h;
          }
          if (bf16) {
            o[i] = f32_to_bf16_(f);
          } else {
            const _Float16 h = (_Float16)f;
            std::memcpy(&o[i], &h, 2);
          }
        }
      }
      return true;
    };
  } else if (_fp8_experts) {
    parts = LayerLoad::fp8_expert_parts(I, H);
    what = "block-FP8";
    fill = [ld, rr, prefix, I, H](int L, int e, std::uint8_t* const* dst,
                                  std::string* er) {
      if (ld->fp8_expert(prefix(L), e, I, H, dst, rr)) { return true; }
      if (er != nullptr) {
        *er = fmt("layer {} expert {}: its FP8 tensors did not read", L,
                  e)();
      }
      return false;
    };
  } else if (_gptq_experts) {
    parts = LayerLoad::affine_expert_parts(I, H, 4, 4);
    what = "GPTQ int4";
    fill = [ld, rr, prefix, I, H](int L, int e, std::uint8_t* const* dst,
                                  std::string* er) {
      if (ld->gptq_expert(prefix(L), e, I, H, dst, rr)) { return true; }
      if (er != nullptr) {
        *er = fmt("layer {} expert {}: its GPTQ tensors did not read", L,
                  e)();
      }
      return false;
    };
  } else {
    parts = LayerLoad::affine_expert_parts(I, H, _x_gb, _x_db, _x_group);
    what = _x_gb == 8 ? "affine 8-bit"
         : _x_gb == 6 ? "affine 6-bit"
         : (_x_gb == 5 ? "affine 5-bit" : "affine 4-bit");
    const int gb = _x_gb, db = _x_db, xg = _x_group;
    fill = [ld, rr, prefix, I, H, gb, db, xg](
               int L, int e, std::uint8_t* const* dst, std::string* er) {
      if (ld->affine_expert(*rr, prefix(L), e, I, H, gb, db, dst, xg)) {
        return true;
      }
      if (er != nullptr) {
        *er = fmt("layer {} expert {}: its rows did not read", L,
                  e)();
      }
      return false;
    };
  }
  std::size_t slot = 0, widest = 0;
  for (std::size_t b : parts) { slot += b; widest = std::max(widest, b); }
  // What the bytes buy, a layer's worth of it transient (a prefill step
  // may route to every expert of a layer at once). Capped so each pool is
  // one buffer the kernels can address: the affine gathers and grouped
  // GEMMs take 32-bit expert offsets, so no part past 2^33 bytes there
  // (the FP8 kernels offset in 64 bits, and only the device's buffer
  // limit binds them -- at 3 MB an expert the 2^33 cap would hold Drama
  // 3's release to 12 GB of cache).
  const std::size_t want = c.expert_cache_bytes / slot;
  std::size_t lim = (std::size_t)1 << 33;
  // The 5-bit expert kernels offset a slot in 64-bit bytes too, as do
  // the 6-bit and group-32 ones (VPIPE_GATHER_*_ANY and the grouped
  // impls) and every fused decode launch.
  // (The unquantized experts' kernels too.)
  if (_fp8_experts || _x_native || _x_dense ||
      (!_gptq_experts && (_x_gb == 5 || _x_gb == 6 || _x_group != 64))) {
    lim = _mc->max_buffer_length();
    if (lim == 0) { lim = (std::size_t)1 << 33; }
  }
  const std::size_t cap = lim / widest;
  // (at most every expert resident beside a layer's transient)
  int total = (int)std::clamp<std::size_t>(
      std::min(want, (std::size_t)(nl + 1) * (std::size_t)E), (std::size_t)E,
      cap);
  // Every expert resident: nothing is read for a step alone (a miss is
  // admitted while there is room, and once all are in none is missed or
  // read ahead), so a few spares, not a layer's worth -- 512 slots of a
  // GGUF's Q5_K_M experts were 2.1 GB held, and unbooked, for nothing
  // (DeepSeek-V4.1's rule).
  int transient = E;
  if ((std::size_t)total >= (std::size_t)(nl + 1) * (std::size_t)E) {
    transient = std::max(1, c.top_k);
    total = nl * E + transient;
  }
  MoeExpertCache::Options o;
  o.layers = nl;
  o.experts = E;
  o.part_bytes = parts;
  o.transient = transient;
  o.resident = total - transient;
  o.threads =
      (int)std::clamp(std::thread::hardware_concurrency() / 2, 2u, 8u);
  // a GGUF's own blocks: a slab a part, a null part not read
  o.fill_skips_null = _x_native;
  if (_x_native) {
    // the native kernels and the grids they read
    _lib_xn = _mc->load_library(std::string("qwen_moe_native") +
                                (c.use_bf16 ? "_bf16" : ""));
    const metal_compute::ComputeLibrary& lib = _lib_xn;
    _fn_xn_sw = lib.function("qwen_native_gather_swiglu");
    _fn_xn_dn = lib.function("qwen_native_gather_down");
    _fn_xn_gs = lib.function("qwen_native_grouped_swiglu");
    _fn_xn_gd = lib.function("qwen_native_grouped_down");
    // The fused decode pair, a pipeline a layer's type triple (built here:
    // not in the middle of a forward). One that does not build leaves its
    // layers on the gathers.
    if (_moe_nax) {
      _lib_xn_nax = _mc->load_library(std::string("qwen_moe_native_nax") +
                                      (c.use_bf16 ? "_bf16" : ""));
    }
    for (const auto& t : _x_types) {
      const std::uint32_t key = t[0] | (t[1] << 8) | (t[2] << 16);
      if (_xn_fused.count(key) != 0) { continue; }
      metal_compute::FunctionConstants fu, fd;
      fu.set_uint(0, t[0]).set_uint(1, t[1]);
      fd.set_uint(2, t[2]);
      XnFused f;
      f.up = _mc->function(lib, "qwen_native_moe_up_fused", fu);
      f.down = _mc->function(lib, "qwen_native_moe_down_fused", fd);
      if (_lib_xn_nax.valid()) {
        const std::string bm = std::to_string(xn_nax_rows_());
        f.nax_up = _mc->function(
            _lib_xn_nax, "qwen_native_grouped_swiglu_nax" + bm, fu);
        f.nax_down = _mc->function(
            _lib_xn_nax, "qwen_native_grouped_down_nax" + bm, fd);
      }
      if (f.up.valid() && f.down.valid()) {
        _xn_fused.emplace(key, std::move(f));
      }
    }
    const std::vector<std::uint64_t> t = ggml::gpu_iq_tables_native();
    _x_native_tab = _mc->make_shared_buffer(t.size() * 8);
    if (!_fn_xn_sw.valid() || !_fn_xn_dn.valid() || !_fn_xn_gs.valid() ||
        !_fn_xn_gd.valid() || _x_native_tab.empty()) {
      if (err != nullptr) { *err = "the native expert kernels did not load"; }
      return false;
    }
    std::memcpy(_x_native_tab.contents(), t.data(), t.size() * 8);
    if (const SessionContextIntf* ss = _mc->session()) {
      ss->info(fmt("[qwen] routed experts run in the GGUF's own blocks "
                   "({} MB a slot)", (slot + (1 << 20) - 1) >> 20));
    }
  }
  // READING AHEAD, a decode step at a time: the next layer's router over
  // this layer's input ranks that layer's experts, and the cache reads the
  // likeliest it does not hold while this layer runs -- as many as it
  // measures to pay (MoeExpertCache: HOW MANY TO READ AHEAD), from none to
  // top_k. VPIPE_MOE_EXPERT_AHEAD=<n> pins the width (0 off): an A/B.
  o.ahead_widths = {0, std::max(1, c.top_k / 2), c.top_k};
  if (const char* v = std::getenv("VPIPE_MOE_EXPERT_AHEAD")) {
    o.ahead_widths = {std::clamp(std::atoi(v), 0, E)};
  }
  // A hyper-connection model's verify reads ahead for its few rows too.
  o.ahead_rows = c.hc() ? x_ahead_rows_() : 1;
  _x_ahead = *std::max_element(o.ahead_widths.begin(), o.ahead_widths.end());
  // A far tier (load_spec::kFarMemory) where the experts do not all fit.
  if (o.resident < nl * E) { o.far = LmFarMemory::current(); }
  xp("plan + kernels");
  // THE POOLS WIRED BESIDE THE FILL: inside a WireOnAlloc scope (a wired
  // load: text-chat's default) a pool was wired as it was made -- a
  // zero-fill and an mlock of every page, serial (mlock does not scale
  // across threads), ~1 s for a GGUF's 23 GB on an M5 Ultra -- and only
  // then filled. Made unwired here, and wired by one thread in the
  // scope (as wired as loaded, charged the same) while the fill's
  // readers fill them. VPIPE_QWEN_XC_WIRE_BESIDE=0 is the A/B.
  static const bool kWireBeside = [] {
    const char* e = std::getenv("VPIPE_QWEN_XC_WIRE_BESIDE");
    return e == nullptr || std::atoi(e) != 0;
  }();
  const bool wire_beside =
      kWireBeside && metal_compute::WireOnAlloc::active();
  {
    std::optional<metal_compute::WireOnAlloc::Pause> unwired;
    if (wire_beside) { unwired.emplace(); }
    _xc = MoeExpertCache::create(_mc, o, std::move(fill), err);
  }
  if (!_xc) { return false; }
  struct PoolWire {
    std::thread t;
    void join() { if (t.joinable()) { t.join(); } }
    ~PoolWire() { join(); }
  } pool_wire;
  if (wire_beside) {
    const metal_compute::WireOnAlloc::Share share =
        metal_compute::WireOnAlloc::share();
    const MemoryOwnerId owner = memory_owner_now();
    const MemoryUse use = memory_use_now();
    MoeExpertCache* xc = _xc.get();
    pool_wire.t = std::thread([xc, share, owner, use] {
      metal_compute::WireOnAlloc::Join join(share);
      MemoryOwnerScope own(owner);
      MemoryUseScope as(use);
      using metal_compute::WireOnAlloc;
      for (int k = 0; k < xc->parts(); ++k) {
        SharedBuffer& b = xc->pool_mut(k);
        const std::size_t n = b.empty() ? 0 : b.byte_size();
        if (n < WireOnAlloc::kMinBytes || b.is_wired() ||
            !WireOnAlloc::may_wire(n)) {
          continue;
        }
        if (b.set_wired(true)) {
          WireOnAlloc::note_wired(b.contents(), n);
        } else {
          WireOnAlloc::unreserve(n);
        }
      }
    });
  }
  xp("pools");
  if (_x_ahead > 0) {
    _x_pred_logits =
        _mc->make_shared_buffer((std::size_t)E * 2 * o.ahead_rows);
    _x_rank.resize((std::size_t)E);
    if (_x_pred_logits.empty()) {
      if (err != nullptr) { *err = "out of memory"; }
      return false;
    }
  }
  // EVERY EXPERT RESIDENT: read them all now, each into the slot of its
  // key (layer L's at slot L * E), so a step needs nothing of the cache --
  // no turn a layer, no read-ahead, and no first tokens waiting on disk
  // reads. A step binds each pool at its layer's slots (_x_views) and the
  // kernels read the routes' ids as slots: the resident arithmetic.
  // MEASURED M5 Ultra, Qwen4 UD-Q4_K_M: see docs/QWEN4.md "How fast".
  // VPIPE_MOE_IN_PLACE=0 keeps the per-step cache (an A/B).
  static const bool kInPlace = [] {
    const char* e = std::getenv("VPIPE_MOE_IN_PLACE");
    return e == nullptr || std::atoi(e) != 0;
  }();
  if (kInPlace && o.resident >= nl * E) {
    const auto t0 = std::chrono::steady_clock::now();
    std::string why;
    const bool filled = _xc->fill_in_place(&why);
    pool_wire.join();   // the pools whole again before any view of them
    if (filled) {
      const int P = _xc->parts();
      _x_views.clear();
      _x_views.reserve((std::size_t)nl * (std::size_t)P);
      for (int L = 0; L < nl; ++L) {
        for (int k = 0; k < P; ++k) {
          const std::size_t pb = parts[(std::size_t)k];
          _x_views.push_back(_xc->pool(k).subview(
              (std::size_t)L * (std::size_t)E * pb, (std::size_t)E * pb));
        }
      }
      _x_ident = true;
      _xhs_ok = false;
      _x_ahead = 0;
      if (const SessionContextIntf* s = _mc->session()) {
        s->info(fmt("[qwen] routed experts ALL IN PLACE ({}): {} MB read "
                    "in {:.1f} s ({} MB held with the spares); a step asks "
                    "the cache nothing",
                    what, (std::size_t)nl * E * slot >> 20,
                    std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - t0).count(),
                    _xc->bytes() >> 20));
      }
      return true;
    }
    if (!why.empty()) {
      if (err != nullptr) { *err = why; }
      return false;
    }
  }
  // The turns a layer through the running GPU work: only a cache that
  // resolves takes them (every expert in place asks nothing), so set up
  // after the fill -- its probe no longer waits in front of the reads.
  (void)setup_handshake_(err);
  xp("handshake");
  if (const SessionContextIntf* s = _mc->session()) {
    const double all = (double)nl * E;
    s->info(fmt("[qwen] routed experts CACHED ({}): {} MB -- {} resident "
                "slots ({:.1f}% of {} experts), {} spare, {:.2f} MB an "
                "expert; read from disk on a miss, kept by how often they "
                "are selected{}; a step's layers hand the cache their picks "
                "{}", what, _xc->bytes() >> 20, o.resident,
                100.0 * o.resident / all, (int)all, o.transient,
                slot / 1048576.0,
                _x_ahead > 0 ? fmt("; a decode step reads ahead up to "
                                   "the next layer's {} likeliest",
                                   _x_ahead)()
                             : std::string(),
                _xhs_ok ? "inside the running GPU work (the handshake)"
                        : "at a commit and wait each"));
  }
  return true;
}

void
MetalQwenModel::each_expert_wire_(
    const std::function<void(SharedBuffer&)>& fn)
{
  for (Layer& y : _layers) { each_layer_buffer_(y, fn); }
  for (SharedBuffer* b : {&_embed_w, &_embed_s, &_embed_b, &_lm_w, &_lm_s,
                          &_lm_b, &_final_ln}) {
    fn(*b);
  }
  if (_ws) { _ws->for_each_weight([&](SharedBuffer& b) { fn(b); }); }
  for (int k = 0; _xc && k < _xc->parts(); ++k) { fn(_xc->pool_mut(k)); }
}

void
MetalQwenModel::wire_for_experts_()
{
  // The model resident beside the cache is read every token: wire it, then
  // the cache's pools (its resident slots are the experts selected most).
  _xwire = std::make_unique<WiredPool>();
  _xwire->open(_mc);
  if (!_xwire->on()) { return; }
  std::size_t got = 0, want = 0, already = 0;
  bool refused = false;
  auto one = [&](SharedBuffer& b) {
    if (b.empty()) { return; }
    // The model manager wires what a load allocates as it goes, when its
    // pool is on: those are charged already.
    if (b.is_wired()) {
      already += b.byte_size();
      return;
    }
    if (refused) { return; }
    want += b.byte_size();
    const std::size_t n = _xwire->wire_one(_mc, b, true);
    if (n == 0 && _xwire->refused(_mc, b)) { refused = true; return; }
    if (n > 0) { _x_wired.insert(b.contents()); }
    got += n;
  };
  each_expert_wire_(one);
  _xwire->note_wired(_mc, got, want);
  if (const SessionContextIntf* s = _mc->session()) {
    s->info(fmt("[qwen] the model beside its experts, then the expert "
                "cache: {} MB wired here of {} asked, {} MB wired as it "
                "loaded{}", got >> 20, want >> 20, already >> 20,
                refused ? " -- the pool refused the rest" : ""));
  }
}

std::vector<std::uint64_t>
MetalQwenModel::weight_digests() const
{
  std::vector<const SharedBuffer*> bufs;
  // (A hyper-connection layer's blocks and indexer, which the layer walk
  // leaves out; the model's final mixer, n-gram PLE and MTP head.)
  auto block = [&](const HcBlock& k) {
    for (const SharedBuffer* b :
         {&k.norm, &k.dw, &k.ds, &k.db, &k.uw, &k.us, &k.ub}) {
      bufs.push_back(b);
    }
  };
  auto hc_layer = [&](const Layer& y) {
    block(y.hc_attn);
    block(y.hc_mlp);
    for (const SharedBuffer* b :
         {&y.ixw, &y.ixs, &y.ixb, &y.ix_qn, &y.ix_kn}) {
      bufs.push_back(b);
    }
  };
  for (const Layer& y : _layers) {
    each_layer_buffer_(y, [&](const SharedBuffer& b) { bufs.push_back(&b); });
    hc_layer(y);
  }
  for (const SharedBuffer* b : {&_embed_w, &_embed_s, &_embed_b, &_lm_w,
                                &_lm_s, &_lm_b, &_final_ln}) {
    bufs.push_back(b);
  }
  block(_hc_mix);
  if (_ple) {
    for (const SharedBuffer* b : {&_ple->kvw, &_ple->kvs, &_ple->kvb,
                                  &_ple->nk, &_ple->nq, &_ple->nc,
                                  &_ple->conv}) {
      bufs.push_back(b);
    }
  }
  if (_hc_mtp) {
    each_layer_buffer_(_hc_mtp->ly,
                       [&](const SharedBuffer& b) { bufs.push_back(&b); });
    hc_layer(_hc_mtp->ly);
    block(_hc_mtp->mix);
    for (const SharedBuffer* b :
         {&_hc_mtp->few, &_hc_mtp->fes, &_hc_mtp->feb, &_hc_mtp->fhw,
          &_hc_mtp->fhs, &_hc_mtp->fhb, &_hc_mtp->ne, &_hc_mtp->nh}) {
      bufs.push_back(b);
    }
  }
  // Each buffer in 64 MB pieces over the threads, a piece's digest mixed
  // in by its index so the order of the threads does not matter.
  constexpr std::size_t kPiece = (std::size_t)64 << 20;
  struct Piece { std::size_t buf, off, n; };
  std::vector<Piece> pieces;
  for (std::size_t i = 0; i < bufs.size(); ++i) {
    const std::size_t n = bufs[i]->empty() ? 0 : bufs[i]->byte_size();
    for (std::size_t o = 0; o < n; o += kPiece) {
      pieces.push_back({i, o, std::min(kPiece, n - o)});
    }
  }
  std::vector<std::uint64_t> piece_d(pieces.size(), 0);
  std::atomic<std::size_t> next{0};
  auto work = [&] {
    for (;;) {
      const std::size_t k = next.fetch_add(1);
      if (k >= pieces.size()) { return; }
      const Piece& p = pieces[k];
      const auto* s = static_cast<const std::uint8_t*>(
                          bufs[p.buf]->contents()) + p.off;
      std::uint64_t h = 0x9e3779b97f4a7c15ull ^ p.off;
      std::size_t j = 0;
      for (; j + 8 <= p.n; j += 8) {
        std::uint64_t v;
        std::memcpy(&v, s + j, 8);
        h = (h ^ v) * 0x100000001b3ull;
        h ^= h >> 29;
      }
      for (; j < p.n; ++j) { h = (h ^ s[j]) * 0x100000001b3ull; }
      piece_d[k] = h;
    }
  };
  const int nt = (int)std::clamp(std::thread::hardware_concurrency(), 1u,
                                 8u);
  std::vector<std::thread> pool;
  for (int t = 1; t < nt; ++t) { pool.emplace_back(work); }
  work();
  for (auto& th : pool) { th.join(); }
  std::vector<std::uint64_t> out(bufs.size(), 0);
  for (std::size_t k = 0; k < pieces.size(); ++k) {
    std::uint64_t& d = out[pieces[k].buf];
    d = (d ^ piece_d[k]) * 0x9e3779b97f4a7c15ull + k;
  }
  return out;
}

std::size_t
MetalQwenModel::routed_expert_bytes(const MetalLlamaWeights& wts,
                                    const Config& c)
{
  if (!c.is_moe()) { return 0; }
  std::size_t n = 0;
  for (const std::string& nm : wts.tensor_names()) {
    // (A hyper-connection model's MTP head carries experts of its own: the
    // cache holds them beside the model's, as its last layer.)
    const bool stacked = nm.find(".mlp.switch_mlp.") != std::string::npos;
    const bool per_e = nm.find(".mlp.experts.") != std::string::npos;
    if (!stacked && !per_e) { continue; }
    const auto* ti = wts.info(nm);
    if (ti == nullptr) { continue; }
    // As held: GPTQ codes gain a scale and bias per 64 (9/8 of them), and
    // their own scales are consumed; everything else as stored.
    if (nm.size() > 8 && nm.compare(nm.size() - 8, 8, ".qweight") == 0) {
      n += (std::size_t)ti->nbytes * 9 / 8;
    } else if (per_e && nm.size() > 7 &&
               nm.compare(nm.size() - 7, 7, ".scales") == 0 &&
               wts.info(nm.substr(0, nm.size() - 7) + ".qweight")) {
      continue;
    } else {
      n += (std::size_t)ti->nbytes;
    }
  }
  return n;
}

std::size_t
MetalQwenModel::gguf_native_expert_bytes(const std::string& dir,
                                         const Config& c)
{
  if (!c.is_moe()) { return 0; }
  std::vector<std::array<std::uint32_t, 3>> types;
  if (!gguf_native_experts_(dir, c.n_layers, c.hidden, c.moe_inner,
                            &types, c.gguf_head)) {
    return 0;
  }
  // the slots' parts (the cache's): each slab as wide as the widest
  // layer's -- gate and up I rows of `hidden`, down `hidden` rows of I
  std::size_t w[3] = {0, 0, 0};
  for (const auto& ts : types) {
    for (int r = 0; r < 3; ++r) {
      const ggml::Geom g = ggml::geom(ts[(std::size_t)r]);
      const std::int64_t K = r < 2 ? c.hidden : c.moe_inner;
      const std::int64_t N = r < 2 ? c.moe_inner : c.hidden;
      w[r] = std::max(w[r], (std::size_t)(N * (K / g.elems) * g.bytes));
    }
  }
  return (w[0] + w[1] + w[2]) * (std::size_t)c.n_experts * types.size();
}

std::size_t
MetalQwenModel::unheld_bytes(const MetalLlamaWeights& wts, const Config& c)
{
  if (!c.hc()) { return 0; }
  std::size_t n = 0;
  for (const std::string& nm : wts.tensor_names()) {
    // (MLX's packs name a shard "shards.<i>" -- Qwen4's "<i>" --, Hugging
    // Face's "shard_<i>"; the table's weight_scale is not one.)
    constexpr std::string_view kTab = ".ple_embedding.ngram_embedding.";
    const std::size_t at = nm.find(kTab);
    if (at == std::string::npos) { continue; }
    const char ch = at + kTab.size() < nm.size() ? nm[at + kTab.size()] : 0;
    if (nm.compare(at + kTab.size(), 5, "shard") == 0 ||
        (ch >= '0' && ch <= '9')) {
      if (const auto* ti = wts.info(nm)) { n += (std::size_t)ti->nbytes; }
    }
  }
  return n;
}

std::size_t
MetalQwenModel::gguf_ngram_table_bytes(const std::string& dir)
{
  const std::string first = find_gguf_in_dir(dir);
  if (first.empty()) { return 0; }
  const auto g = GgufFile::open(first);
  if (!g) { return 0; }
  const GgufFile::Tensor* t = g->tensor("per_layer_token_embd.weight");
  return t != nullptr ? (std::size_t)t->nbytes : 0;
}

std::size_t
MetalQwenModel::held_growth_bytes(const MetalLlamaWeights& wts,
                                  const Config& c)
{
  // A GGUF's converter presents every projection as it is held (w8 at the
  // model's group, gguf-qwen4exp.h); its shapes are not to be read as a
  // pack's -- w8 at 32 over 320 inputs is also w4 at 64 over 640.
  if (!c.hc() || wts.is_gguf()) { return 0; }
  // A projection's input width is one of the model's own: which one the
  // stored codes and scales mean (4-bit at 32 and 2-bit at 64 fill the
  // same shapes) is the candidate among these.
  const std::int64_t dims[] = {c.hidden,
                               (std::int64_t)c.hc_count * c.hidden,
                               c.hc_lowrank, c.qd(), c.value_dim(),
                               c.moe_shared_inner, c.ple_dim};
  // The projections a 4-bit pack keeps as stored (hc_w4_set_, the
  // loader's own question): the set each belongs to, at its input width.
  auto kept4 = [&](const std::string& base) {
    auto ends = [&](std::string_view t) {
      return base.size() >= t.size() &&
             base.compare(base.size() - t.size(), t.size(), t) == 0;
    };
    auto set_of = [&](std::string_view t,
                      std::initializer_list<const char*> parts, int K) {
      const std::string pre = base.substr(0, base.size() - t.size());
      std::vector<std::string> v;
      for (const char* q : parts) { v.push_back(pre + q); }
      return hc_w4_set_(wts, v, K, c.hc_group);
    };
    for (const char* t : {"self_attn.q_proj", "self_attn.k_proj",
                          "self_attn.v_proj"}) {
      if (ends(t)) {
        return set_of(t, {"self_attn.q_proj", "self_attn.k_proj",
                          "self_attn.v_proj"}, c.hidden);
      }
    }
    for (const char* t : {"linear_attn.in_proj_qkv", "linear_attn.in_proj_z",
                          "linear_attn.in_proj_a", "linear_attn.in_proj_b"}) {
      if (ends(t)) {
        return set_of(t, {"linear_attn.in_proj_qkv", "linear_attn.in_proj_z",
                          "linear_attn.in_proj_a", "linear_attn.in_proj_b"},
                      c.hidden);
      }
    }
    if (ends("self_attn.o_proj")) {
      return hc_w4_set_(wts, {base}, c.qd(), c.hc_group);
    }
    if (ends("self_attn.indexer.index_qk_proj") || ends("lm_head")) {
      return hc_w4_set_(wts, {base}, c.hidden, c.hc_group);
    }
    if (ends("linear_attn.out_proj")) {
      return hc_w4_set_(wts, {base}, c.value_dim(), c.hc_group);
    }
    return false;
  };
  std::size_t grown = 0;
  for (const std::string& nm : wts.tensor_names()) {
    constexpr std::string_view kSc = ".scales";
    if (nm.size() <= kSc.size() ||
        nm.compare(nm.size() - kSc.size(), kSc.size(), kSc) != 0 ||
        nm.find("switch_mlp") != std::string::npos ||
        nm.find("ngram_embedding") != std::string::npos) {
      continue;
    }
    const std::string base = nm.substr(0, nm.size() - kSc.size());
    if (kept4(base)) { continue; }
    const auto* wi = wts.info(base + ".weight");
    const auto* si = wts.info(nm);
    const auto* bi = wts.info(base + ".biases");
    if (wi == nullptr || si == nullptr || bi == nullptr ||
        wi->shape.size() != 2 || si->shape.size() != 2) {
      continue;
    }
    const std::int64_t N = wi->shape[0], cols = wi->shape[1];
    const std::int64_t sc = si->shape[1];
    // Several readings may fit (w8 at 64 over 2048 inputs is w4 at 128
    // over 4096, and Qwen4 has both widths): the model's own group first
    // -- a uniform pack's -- else the last that fits.
    std::int64_t K = 0, K_own = 0;
    for (const std::int64_t g : {32, 64, 128}) {
      const std::int64_t k = sc * g;
      if ((cols * 32) % k != 0) { continue; }
      const std::int64_t bits = cols * 32 / k;
      if (bits < 2 || bits > 8) { continue; }
      if (std::find(std::begin(dims), std::end(dims), k) != std::end(dims)) {
        K = k;
        if (g == c.hc_group) { K_own = k; }
      }
    }
    if (K_own != 0) { K = K_own; }
    if (K == 0) { continue; }
    const std::size_t held =
        (std::size_t)N * K + (std::size_t)4 * N * (K / c.hc_group);
    const std::size_t stored =
        (std::size_t)wi->nbytes + si->nbytes + bi->nbytes;
    if (held > stored) { grown += held - stored; }
  }
  return grown;
}

namespace {

// What lm_expert_cache_bytes and lm_ngram_resident size a MoE in: the
// budget the box, the plan beside it and the host's limit leave the model,
// its parts as held (the experts, the n-gram table, the rest), and the
// cache the host asks for (0 none).
struct LmHold {
  bool ok = false;
  std::size_t budget = 0, rest = 0, experts = 0, unheld = 0;
  // what a cache ASKED FOR may be sized in: the GPU's working set beside
  // the plan and the run, past Auto's headroom (`budget` without a GPU)
  std::size_t asked_budget = 0;
  // the n-gram table held in memory: `unheld` (among the view's tensors),
  // or a GGUF's table file, which the view leaves out
  std::size_t table = 0;
};

LmHold
lm_hold_(const SessionContextIntf* session, const std::string& dir,
         const MetalQwenModel::Config& c, std::size_t scratch,
         std::size_t limit,
         const metal_compute::MetalCompute* mc = nullptr)
{
  LmHold h;
  if (!c.is_moe()) { return h; }
  const std::size_t ram = stream_physical_ram();
  if (ram == 0) { return h; }
  auto w = MetalLlamaWeights::open_model(dir);
  if (!w.has_value()) { return h; }
  std::size_t disk = 0;
  for (const std::string& nm : w->tensor_names()) {
    if (const auto* ti = w->info(nm)) { disk += (std::size_t)ti->nbytes; }
  }
  // the view's experts (what its whole is taken down by), and the experts
  // as held -- a GGUF's in their own blocks, smaller
  const std::size_t viewed = MetalQwenModel::routed_expert_bytes(*w, c);
  if (viewed == 0) { return h; }
  const std::size_t native =
      w->is_gguf() ? MetalQwenModel::gguf_native_expert_bytes(dir, c) : 0;
  h.experts = native > 0 ? native : viewed;
  // Beside it: whatever the manager holds or was told is coming, without
  // this checkpoint -- what the plan counts for it, which a host's limit
  // books under its size on disk.
  std::size_t others = 0;
  auto* mgr = session != nullptr && session->services() != nullptr
                  ? session->services()->generative_model_manager()
                  : nullptr;
  if (mgr != nullptr) {
    others = mgr->phase_footprint(std::string());
    others -= std::min(others, mgr->planned_weight_bytes(dir));
    // And the activation scratch the plan holds -- the stages' own (a
    // vision tower's largest picture, a speculative verify's pools) and
    // their peers' -- but this model's own run (`scratch`, which a stage's
    // plan books under lm_run_label).
    const std::size_t sc = mgr->scratch_bytes(std::string());
    others += sc - std::min(sc, mgr->declared_scratch(lm_run_label(dir)));
  }
  // The irreversible headroom (model_memory::kStreamHeadroom): a cache
  // sized now is not resized while the model lives.
  constexpr std::size_t kHeadroom = (std::size_t)8 << 30;
  h.budget =
      ram > others + scratch + kHeadroom ? ram - others - scratch - kHeadroom
                                         : 0;
  // A cache asked for is the asker's trade, so Auto's headroom -- room
  // kept for what may come -- is not held back from it: the larger of
  // Auto's budget and what the GPU keeps resident (recommendedMaxWorking
  // SetSize, scaled to a simulated box) beside the plan and the run --
  // past Auto's only on a small box (from 64 GB Auto's is the larger).
  // A Qwen MoE pages nowhere there (Flash-Next: 46 GB of a 53 GB working
  // set); DeepSeek keeps its 85%, its measured cliff. On a 24 GB M6,
  // Qwen4-35B-A3B's Q4_K_M: 4.3 GB at Auto, 5.8 GB asked for (its
  // picture's 5.3 GB of scratch kept) -- decode 17.3 -> ~20 tok/s.
  h.asked_budget = h.budget;
  if (mc != nullptr) {
    if (const std::size_t rec =
            stream_gpu_working_set(mc->memory_budget().recommended);
        rec > 0) {
      const std::size_t used = others + scratch;
      h.asked_budget = std::max(h.budget, rec > used ? rec - used : 0);
    }
  }
  // The most the host lets it hold, its scratch in it.
  if (limit > 0) {
    const std::size_t held = limit > scratch ? limit - scratch : 0;
    h.budget = std::min(h.budget, held);
    h.asked_budget = std::min(h.asked_budget, held);
  }
  h.unheld = MetalQwenModel::unheld_bytes(*w, c);
  h.table = h.unheld + (w->is_gguf() && c.hc()
                            ? MetalQwenModel::gguf_ngram_table_bytes(dir)
                            : 0);
  // A GGUF's vision tower is its projector beside it, which its tensors
  // leave out (a safetensors pack's tower is among them): the tower it
  // loads held in the rest, so the cache is sized beside it -- under
  // `limit` it went over by the tower's 0.9 GB (Flash-Next).
  h.rest = (disk > viewed + h.unheld ? disk - viewed - h.unheld : 0) +
           MetalQwenModel::held_growth_bytes(*w, c) +
           (w->is_gguf() ? mmproj_served_bytes(dir) : 0);
  h.ok = true;
  return h;
}

}  // namespace

std::size_t
MetalQwenModel::lm_expert_cache_bytes(const SessionContextIntf* session,
                                      const std::string& dir,
                                      const Config& c, std::size_t scratch,
                                      std::size_t limit, std::size_t cache,
                                      const metal_compute::MetalCompute* mc)
{
  LmHold h = lm_hold_(session, dir, c, scratch, limit, mc);
  if (!h.ok) { return 0; }
  // A table held in memory is held beside the experts (lm_ngram_resident
  // takes it only where every one of them is resident too).
  if (c.ple_resident) { h.rest += h.table; }
  // The cache the host asks for: the rest and that, at most -- within
  // what a cache asked for may be sized in.
  if (cache > 0) { h.budget = std::min(h.asked_budget, h.rest + cache); }
  return expert_cache_plan(h.budget, h.rest, h.experts,
                           h.experts / (std::size_t)std::max(1, c.n_layers));
}

bool
MetalQwenModel::lm_ngram_resident(const SessionContextIntf* session,
                                  const std::string& dir, const Config& c,
                                  std::size_t scratch, std::size_t limit,
                                  std::size_t cache)
{
  const LmHold h = lm_hold_(session, dir, c, scratch, limit);
  if (!h.ok || h.table == 0) { return false; }
  // Every expert resident first (a cache asked for must hold them all),
  // then the table beside them.
  if (cache > 0 && cache < h.experts) { return false; }
  return h.rest + h.experts + h.table <= h.budget;
}

std::size_t
MetalQwenModel::expert_cache_plan(std::size_t budget, std::size_t rest,
                                  std::size_t experts,
                                  std::size_t layer_expert_bytes)
{
  if (experts == 0 || rest + experts <= budget) { return 0; }
  // A layer's experts transient (a prefill step may route to all of them)
  // and whatever room remains resident. Below a layer's worth the cache
  // still runs -- a step at a time from disk -- so that is the floor.
  const std::size_t left = budget > rest ? budget - rest : 0;
  return std::max(left, layer_expert_bytes);
}

// A raw checkpoint tensor in the compute dtype, read uncached -- the
// RawStream's one way in, through the same converter LayerLoad uses.
SharedBuffer
MetalQwenModel::raw_read_(const std::string& name)
{
  if (!_lload) { return {}; }
  return _lload->to_elt(name);
}

SharedBuffer
MetalQwenModel::raw_read_f32_(const std::string& name)
{
  if (!_lload) { return {}; }
  return _lload->to_f32(name);
}

void
MetalQwenModel::raw_fold_one_(SharedBuffer& b)
{
  if (_lload) { _lload->add_one_f16(b); }
}

bool
MetalQwenModel::build_layer_(int L)
{
  if (L < 0 || L >= (int)_layers.size()) { return false; }
  // A raw-source model has exactly one builder, whoever asks.
  if (_rs) { return _rs->build_resident(L); }
  if (!_lload) { return false; }
  return _lload->build_layer(L);
}

bool
MetalQwenModel::stream_decode_ok_()
{
  if (!_stream_decode_warned) {
    _stream_decode_warned = true;
    if (const SessionContextIntf* s = _mc->session()) {
      s->error(fmt("[qwen] decode on a layer-streamed model: only the "
                   "pinned layer prefix is resident, so the stack cannot "
                   "be run a token at a time -- stream_layers is "
                   "prefill-only"));
    }
  }
  return false;
}

void
MetalQwenModel::free_layer_(int L)
{
  if (L < 0 || L >= (int)_layers.size()) { return; }
  Layer& ly = _layers[(std::size_t)L];
  // is_full is topology, not weights: the forward reads it to pick the
  // attention branch, and _ctx sized its pools from it at load. Everything
  // else is rebuilt by build_layer_, so drop it.
  const bool full = ly.is_full;
  ly = Layer{};
  ly.is_full = full;
}

void
MetalQwenModel::set_i8_gemm(bool on)
{
  // Dynamic-int8 accelerated prefill GEMMs (LOSSY, opt-in; see
  // shared/i8-gemm.h). The context self-gates on matrix cores + kernels;
  // VPIPE_I8_GEMM overrides the flag either way. The i8 kernels must match the
  // model's element type (bf16 backbones -- QIE / MOSS -- feed bf16 buffers).
  // Asked again for the same state (every stage a shared model is handed
  // to asks): the context, its scratch and its settled shapes stay.
  if (_i8_want == (on ? 1 : 0)) { return; }
  _i8_want = on ? 1 : 0;
  auto i8 = std::make_unique<I8GemmContext>(_mc, on, _cfg.use_bf16);
  i8->set_autotune(_cfg.autotune);
  _i8 = i8->enabled() ? std::move(i8) : nullptr;
  set_i8_tier(_i8_tier);
}

void
MetalQwenModel::set_i8_tier(int tier)
{
  _i8_tier = tier >= 0 && tier <= 3 ? tier : 0;
  if (!_i8) { return; }
  using T = I8GemmContext::Tier;
  _i8->set_tier(_i8_tier == 0 ? T::kAccurate
                : _i8_tier == 1 ? T::kFast : T::kToken);
  _i8->set_token_rotation(_i8_tier == 2);
  // the 27B's 17408-deep down projection on the token tier too
  _i8->set_token_k32(true);
}

void
MetalQwenModel::dense_gemm_(ComputeEncoder& enc, const SharedBuffer& w,
                            const SharedBuffer& x, const SharedBuffer& y,
                            int K, int N, int M)
{
  // Dynamic-int8 accelerated mode (opt-in, LOSSY): quantize activations +
  // the f16 weight on the fly, run the int8 matmul. Prefill-only by
  // construction (the M gate); decode M=1 never qualifies.
  if (_i8 && (i8_fast_dense_(enc, w, x, y, K, N, M) ||
              _i8->gemm(enc, x, 0, w, y, 0, M, N, K))) {
    ++_i8_count;
    return;
  }
  // y[M,N] = x[M,K] @ w[N,K]^T, all f16, no bias. The caller (kqmm_ / the
  // fused-dequant QKV+GDN paths) has already dequantized the k-quant weight
  // into the f16 scratch, so this is the same plain f16 GEMM the affine
  // prefill runs post-dequant -- and on M5 it should ride the same matrix
  // units. Matrix-core (M5+) matmul2d when the units are present AND the
  // prompt is tall enough for the tiled kernel to amortize (M >= _mma_min_m):
  // tile-adaptive per mma_use_wide_tile (deep K OR wide N -> 128x256), the
  // same rule the affine dense_mma path uses. The steel dense_gemm_t_f16
  // (BM/BN/BK=32 tiles, tails clamped) stays the M4 / small-M fallback.
  // _use_mma already honours VPIPE_QWEN_NO_MMA, so that A/B toggle covers
  // k-quant too. Both kernels take the identical buffer/constant binding;
  // only the selected function + dispatch grid differ.
  const bool mma = _use_mma && M >= _mma_min_m;
  // Very deep K (the 27B's down_proj) splits the contraction; see mma-splitk.h.
  if (mma && _splitk.encode(_mc, enc, x, w, y, K, N, M)) { return; }
  const bool deep = mma && mma_use_wide_tile(N, K);
  if (mma && mma_band_rows_(M) > 0) {
    // in row bands, as forward_chunk_'s own (mma_band_rows_)
    const int step = mma_band_rows_(M), BN = deep ? 256 : 128;
    for (int r0 = 0; r0 < M; r0 += step) {
      const int rows = std::min(step, M - r0);
      enc.set_function(deep ? _fn_dense_mma_deep : _fn_dense_mma);
      enc.set_buffer(0, x, (std::size_t)r0 * K * 2);
      enc.set_buffer(1, w);
      enc.set_buffer(2, w);
      enc.set_buffer(3, y, (std::size_t)r0 * N * 2);
      enc.set_constant(4, K);
      enc.set_constant(5, N);
      enc.set_constant(6, rows);
      enc.set_constant(7, 0);
      enc.dispatch({(unsigned)(((N + BN - 1) / BN) * 256),
                    (unsigned)((rows + 127) / 128), 1}, {256, 1, 1});
    }
    return;
  }
  enc.set_function(mma ? (deep ? _fn_dense_mma_deep : _fn_dense_mma)
                       : _fn_dense_gemm);
  enc.set_buffer(0, x);
  enc.set_buffer(1, w);
  enc.set_buffer(2, w);          // bias slot unused (has_bias=0)
  enc.set_buffer(3, y);
  enc.set_constant(4, K);
  enc.set_constant(5, N);
  enc.set_constant(6, M);
  enc.set_constant(7, 0);
  if (mma) {
    const int BN = deep ? 256 : 128;
    enc.dispatch({(unsigned)(((N + BN - 1) / BN) * 256),
                  (unsigned)((M + 127) / 128), 1}, {256, 1, 1});
    return;
  }
  // BM=BN=32 tiles, WM=WN=2 -> 128 threads/tg ({32,2,2}); tid.x/tid.y index
  // the N/M tiles (grid.y carries M-tiles via tg.y=2, z=2 is the 4th dim).
  enc.dispatch({(unsigned)(((N + 31) / 32) * 32),
                (unsigned)(((M + 31) / 32) * 2), 2}, {32, 2, 2});
}

namespace {

// A GEMM the TOKEN tier refuses -- its quantizers hold a row in one
// threadgroup, so K <= 16384: the 27B's 17408-deep down projection --
// runs the FAST tier (rotated, groups of 512: ~1.4x against token's
// ~1.8x, as close to 16 bits) rather than falling to the accurate one:
// the context's tier for this call, put back after it.
struct FastTierFor {
  I8GemmContext& i8;
  bool moved = false;
  FastTierFor(I8GemmContext& c, int K) : i8(c)
  {
    if (i8.tier() == I8GemmContext::Tier::kToken && i8.fast_group(K) <= 0) {
      i8.set_tier(I8GemmContext::Tier::kFast);
      moved = i8.tier() == I8GemmContext::Tier::kFast;
    }
  }
  ~FastTierFor()
  {
    if (moved) { i8.set_tier(I8GemmContext::Tier::kToken); }
  }
};

}  // namespace

bool
MetalQwenModel::i8_fast_scratch_(int N, int K, int gc)
{
  const std::size_t cb = (std::size_t)N * (std::size_t)K;
  const std::size_t sb = I8GemmContext::fast_scale_bytes(N, K, gc);
  if (_i8f_codes.empty() || _i8f_codes.byte_size() < cb) {
    _i8f_codes = _mc->make_shared_buffer(cb);
  }
  if (_i8f_scales.empty() || _i8f_scales.byte_size() < sb) {
    _i8f_scales = _mc->make_shared_buffer(sb);
  }
  return !_i8f_codes.empty() && !_i8f_scales.empty();
}

bool
MetalQwenModel::i8_fast_dense_(ComputeEncoder& enc, const SharedBuffer& w,
                               const SharedBuffer& x, const SharedBuffer& y,
                               int K, int N, int M)
{
  if (!_i8 || _i8->tier() == I8GemmContext::Tier::kAccurate) {
    return false;
  }
  const FastTierFor tf(*_i8, K);
  const int gc = _i8->fast_group(K);
  if (gc <= 0 || !_i8->fast_accepts(M, N, K) ||
      !i8_fast_scratch_(N, K, gc) ||
      !_i8->encode_quant_fast(enc, w, _i8f_codes, _i8f_scales, gc, N, K)) {
    return false;
  }
  const SharedBuffer none;
  return _i8->gemm_fast(enc, x, 0, _i8f_codes, _i8f_scales, gc, none, y, 0,
                        M, N, K);
}

bool
MetalQwenModel::i8_fast_affine_(ComputeEncoder& enc, const SharedBuffer& w,
                                const SharedBuffer& s, const SharedBuffer& b,
                                int bits, const SharedBuffer& x,
                                const SharedBuffer& y, int K, int N, int M)
{
  if (!_i8 || _i8->tier() == I8GemmContext::Tier::kAccurate) {
    return false;
  }
  const FastTierFor tf(*_i8, K);
  const int gc = _i8->fast_group(K);
  if (gc <= 0 || !_i8->fast_accepts(M, N, K) ||
      !_i8->fast_converts(bits, gc) || !i8_fast_scratch_(N, K, gc) ||
      !_i8->encode_to_fast(enc, w, s, b, _i8f_codes, _i8f_scales, gc, N, K,
                           bits)) {
    return false;
  }
  const SharedBuffer none;
  return _i8->gemm_fast(enc, x, 0, _i8f_codes, _i8f_scales, gc, none, y, 0,
                        M, N, K);
}

void
MetalQwenModel::kqmm_(ComputeEncoder& enc, KQ type, const SharedBuffer& w,
                      const SharedBuffer& x, const SharedBuffer& y,
                      int K, int N, int M)
{
  assert(type != KQ::kNone && "k-quant prefill GEMM received kNone");
  // Prefill (M rows): dequant the k-quant weight into the reusable f16
  // scratch (sized to the largest N*K seen), then a dense f16 GEMM. The
  // M-independent dequant amortizes across the M prompt rows.
  const std::size_t need = (std::size_t)N * K * 2;
  if (_w_deq.empty() || _w_deq.byte_size() < need) {
    _w_deq = _mc->make_shared_buffer(need);
  }
  enc.set_function(type == KQ::kNVFP4 ? _fn_dequant_nvfp4
                  : type == KQ::kQ6K ? _fn_dequant_q6k
                  : (type == KQ::kQ5K ? _fn_dequant_q5k : _fn_dequant_q4k));
  enc.set_buffer(0, w);
  enc.set_buffer(1, _w_deq);
  enc.set_constant(2, N * K);
  enc.dispatch({(unsigned)(N * K), 1, 1}, {256, 1, 1});
  dense_gemm_(enc, _w_deq, x, y, K, N, M);
}

void
MetalQwenModel::kdequant_(ComputeEncoder& enc, KQ type, const SharedBuffer& w,
                          std::size_t dst_off, int count)
{
  assert(type != KQ::kNone && "k-quant dequant received kNone");
  // Dequant `count` k-quant elements of `w` into _w_deq[dst_off:], for a
  // fused prefill GEMM (heterogeneous parts share one f16 scratch).
  enc.set_function(type == KQ::kNVFP4 ? _fn_dequant_nvfp4
                  : type == KQ::kQ6K ? _fn_dequant_q6k
                  : (type == KQ::kQ5K ? _fn_dequant_q5k : _fn_dequant_q4k));
  enc.set_buffer(0, w);
  enc.set_buffer(1, _w_deq, dst_off * 2);
  enc.set_constant(2, count);
  enc.dispatch({(unsigned)count, 1, 1}, {256, 1, 1});
}

void
MetalQwenModel::kcopy_(ComputeEncoder& enc, const SharedBuffer& src,
                       std::size_t dst_off, int count)
{
  // copy_f16(src, _w_deq, off, count): fold an f16 sub-tensor (a/b) into the
  // fused dequant scratch alongside the k-quant parts.
  const int off = (int)dst_off;
  enc.set_function(_fn_copy);
  enc.set_buffer(0, src);
  enc.set_buffer(1, _w_deq);
  enc.set_constant(2, off);
  enc.set_constant(3, count);
  enc.dispatch({(unsigned)count, 1, 1}, {256, 1, 1});
}

void
MetalQwenModel::adequant_(ComputeEncoder& enc, const SharedBuffer& w,
                          const SharedBuffer& s, const SharedBuffer& b,
                          int bits, std::size_t dst_off, int N, int K)
{
  // Dequant an affine weight [N,K] (bits 4 or 8, group 64) into _w_deq at
  // element offset dst_off. 4-bit: K/8 u32 words/row; 8-bit: K/4. Grid is
  // one thread per word: {K*bits/32, N}. Byte/nibble order matches the
  // steel/qmv loaders, so the post-dequant dense GEMM equals the qmm.
  enc.set_function(bits == 8 ? _fn_dequant8 : _fn_dequant);
  enc.set_buffer(0, w);
  enc.set_buffer(1, s);
  enc.set_buffer(2, b);
  enc.set_buffer(3, _w_deq, dst_off * 2);
  enc.set_constant(4, K);
  enc.set_constant(5, N);
  enc.dispatch({(unsigned)((std::size_t)K * bits / 32), (unsigned)N, 1},
               {64, 1, 1});
}

void
MetalQwenModel::aqmm_(ComputeEncoder& enc, const SharedBuffer& w,
                      const SharedBuffer& s, const SharedBuffer& b, int bits,
                      const SharedBuffer& x, const SharedBuffer& y, int K,
                      int N, int M)
{
  // Single affine projection prefill: dequant the whole weight into the
  // reusable f16 scratch, then a dense f16 GEMM (matrix-core on M5). The
  // affine twin of kqmm_; the M-independent dequant amortizes over M rows.
  const std::size_t need = (std::size_t)N * K * 2;
  if (_w_deq.empty() || _w_deq.byte_size() < need) {
    _w_deq = _mc->make_shared_buffer(need);
  }
  adequant_(enc, w, s, b, bits, 0, N, K);
  dense_gemm_(enc, _w_deq, x, y, K, N, M);
}

void
MetalQwenModel::adequant_g32_(ComputeEncoder& enc, const SharedBuffer& w,
                              const SharedBuffer& s, const SharedBuffer& b,
                              std::size_t dst_off, int N, int K)
{
  // affine_dequant_w4g32(w, scales, biases, _w_deq+off, K, N): one thread per
  // u32 word ({K/8, N}). Twin of adequant_ for the repacked Q4_K (group 32).
  enc.set_function(_fn_dequant_w4g32);
  enc.set_buffer(0, w);
  enc.set_buffer(1, s);
  enc.set_buffer(2, b);
  enc.set_buffer(3, _w_deq, dst_off * 2);
  enc.set_constant(4, K);
  enc.set_constant(5, N);
  enc.dispatch({(unsigned)(K / 8), (unsigned)N, 1}, {64, 1, 1});
}

void
MetalQwenModel::aqmm_g32_(ComputeEncoder& enc, const SharedBuffer& w,
                          const SharedBuffer& s, const SharedBuffer& b,
                          const SharedBuffer& x, const SharedBuffer& y,
                          int K, int N, int M)
{
  const std::size_t need = (std::size_t)N * K * 2;
  if (_w_deq.empty() || _w_deq.byte_size() < need) {
    _w_deq = _mc->make_shared_buffer(need);
  }
  adequant_g32_(enc, w, s, b, 0, N, K);
  dense_gemm_(enc, _w_deq, x, y, K, N, M);
}

void
MetalQwenModel::amv_g32_batch_(ComputeEncoder& enc, const SharedBuffer& w,
                               const SharedBuffer& s, const SharedBuffer& b,
                               const SharedBuffer& x, const SharedBuffer& y,
                               int K, int N, int M, int ystride, int yoff)
{
  // One affine g32 qmv per branch row (M small: the decode-batch / draft
  // window). The weight is re-read per row vs the k-quant batched tile, but
  // the affine kernel is ~1.9x faster per read, so it still wins at these M.
  for (int m = 0; m < M; ++m) {
    enc.set_function(_fn_qmv_w4g32);
    enc.set_buffer(0, w);
    enc.set_buffer(1, s);
    enc.set_buffer(2, b);
    enc.set_buffer(3, x, (std::size_t)m * K * 2);
    enc.set_buffer(4, y, ((std::size_t)m * ystride + yoff) * 2);
    enc.set_constant(5, K);
    enc.set_constant(6, N);
    enc.dispatch({32, (unsigned)(N / 4), 1}, {32, 2, 1});
  }
}

void
MetalQwenModel::embed_q6k_(ComputeEncoder& enc, const SharedBuffer& ids,
                           std::size_t ioff, const SharedBuffer& out, int n)
{
  if (_kq_embed_dense) {
    // NVFP4's bf16 table (as f16): embed_gather_f16(ids, table, out, H).
    enc.set_function(_fn_embed_dense);
    enc.set_buffer(0, ids, ioff * 4);
    enc.set_buffer(1, _embed_w);
    enc.set_buffer(2, out);
    enc.set_constant(3, _cfg.hidden);
    enc.dispatch({(unsigned)_cfg.hidden, (unsigned)n, 1}, {256, 1, 1});
    return;
  }
  enc.set_function(_embed_kqt == KQ::kQ4K ? _fn_embed_q4k : _fn_embed_q6k);
  enc.set_buffer(0, ids, ioff * 4);
  enc.set_buffer(1, _embed_q6k);
  enc.set_buffer(2, out);
  enc.set_constant(3, _cfg.hidden);
  enc.dispatch({(unsigned)_cfg.hidden, (unsigned)n, 1}, {256, 1, 1});
}

namespace {
// VPIPE_QWEN_MMA_BAND=<rows> pins the band (0: one dispatch); -1 unset.
int
mma_band_env_()
{
  static const int env = [] {
    const char* e = std::getenv("VPIPE_QWEN_MMA_BAND");
    return e != nullptr ? std::max(0, std::atoi(e)) : -1;
  }();
  return env;
}
}  // namespace

int
MetalQwenModel::mma_band_rows_(int n) const
{
  const int env = mma_band_env_();
  if (env >= 0) { return env > 0 && n > env ? env : 0; }
  if (n <= kMmaBand) { return 0; }
  const int a = _mma_band[n <= 6144 ? 0 : 1];
  return a > 0 && n > a ? a : 0;
}

void
MetalQwenModel::tune_mma_band_(int n)
{
  // A prefill GEMM of more than kMmaBand rows in ONE matmul2d dispatch, or
  // in bands of kMmaBand over the same buffers (bit-identical: a tile is a
  // tile wherever its band starts). MEASURED on the M5 Ultra (80 cores),
  // Qwen3.8-27B's projections at 8192 rows ran 8-20% under their 4096-row
  // rate in one dispatch (gate|up 104 against 128 TFLOP/s, q|k|v 115
  // against 126) and at it banded: the prefill 9% faster at 8k-32k. On the
  // base M5 (10 cores) the same shapes ran flat and LOST 4-10% banded,
  // while its Qwen3.5-4B prefill gained 3% banded -- so the box answers,
  // per model: its q|k|v GEMM at the piece's row bucket, whole against
  // banded, once a session (eight such GEMMs: ~0.1 s on the Ultra, ~0.8 s
  // on a base M5, at the first piece past the band). Not the weight's
  // re-reads: a grouped tile order (Triton's GROUP_SIZE_M, 4 / 8 / 16 row
  // tiles under a weight tile) made the 8192-row dispatch SLOWER on the
  // Ultra (gate|up 88-99 TFLOP/s).
  if (!_use_mma || n <= kMmaBand || mma_band_env_() >= 0) { return; }
  const int b = n <= 6144 ? 0 : 1;
  if (_mma_band[b] >= 0) { return; }
  // Untuned (Config::autotune): one dispatch, nothing timed or read --
  // banded and whole are bit-identical, so the choice moves the time
  // alone.
  if (!_cfg.autotune) {
    _mma_band[b] = 0;
    return;
  }
  const Config& c = _cfg;
  const int M = b == 0 ? 6144 : 8192;
  const int K = c.hidden;
  const int N = (c.attn_output_gate ? 2 : 1) * c.qd() + 2 * c.kd();
  KernelTuningCache* cache = tuning_cache(_mc);
  const TuneKey key = TuneKey("qwen-mma-band/1")
      ("bf16", c.use_bf16)("N", N)("K", K)("M", M)("band", kMmaBand);
  int ans = 0;
  if (find_tuned(cache, key, ans)) {
    _mma_band[b] = ans;
    return;
  }
  const auto t0 = std::chrono::steady_clock::now();
  // The probe's weight is the dequant scratch the forward's matrix-core
  // GEMMs widen into (run_bytes books it at the widest projection); its
  // rows and output are the tuner's own, booked beside the forward
  // (mma_band_probe_bytes).
  const std::size_t wneed = (std::size_t)N * K * 2;
  if (_w_deq.empty() || _w_deq.byte_size() < wneed) {
    _w_deq = _mc->make_shared_buffer(wneed);
  }
  SharedBuffer& w = _w_deq;
  SharedBuffer x = _mc->make_shared_buffer((std::size_t)M * K * 2);
  SharedBuffer y = _mc->make_shared_buffer((std::size_t)M * N * 2);
  if (x.empty() || w.empty() || y.empty()) {
    _mma_band[b] = 0;
    return;
  }
  // small values in both operands (the timing, not the sums, is wanted)
  for (SharedBuffer* buf : {&x, &w}) {
    auto* h = static_cast<std::uint16_t*>(buf->contents());
    const std::size_t e = (buf == &w ? wneed : buf->byte_size()) / 2;
    for (std::size_t i = 0; i < e; ++i) {
      h[i] = (std::uint16_t)(0x2000u | (i * 2654435761u >> 22 & 0x3ffu));
    }
  }
  const bool deep = mma_use_wide_tile(N, K);
  const int BN = deep ? 256 : 128;
  metal_compute::CommandStream st = _mc->make_command_stream();
  auto arm = [&](int band) {
    return autotune_time_on(st, 1, [&](ComputeEncoder& enc) {
      const int step = band > 0 ? band : M;
      for (int r0 = 0; r0 < M; r0 += step) {
        const int rows = std::min(step, M - r0);
        enc.set_function(deep ? _fn_dense_mma_deep : _fn_dense_mma);
        enc.set_buffer(0, x, (std::size_t)r0 * K * 2);
        enc.set_buffer(1, w);
        enc.set_buffer(2, w);
        enc.set_buffer(3, y, (std::size_t)r0 * N * 2);
        enc.set_constant(4, K);
        enc.set_constant(5, N);
        enc.set_constant(6, rows);
        enc.set_constant(7, 0);
        enc.dispatch({(unsigned)(((N + BN - 1) / BN) * 256),
                      (unsigned)((rows + 127) / 128), 1}, {256, 1, 1});
      }
    });
  };
  std::vector<double> us;
  const int pick = autotune_vote(
      2, 3, 1, [&](int i) { return arm(i == 0 ? 0 : kMmaBand); }, &us);
  ans = pick == 0 ? 0 : kMmaBand;
  _mma_band[b] = ans;
  store_tuned(cache, key, ans);
  const SessionContextIntf* s = _mc ? _mc->session() : nullptr;
  if (s != nullptr) {
    s->log_debug(fmt("[qwen] prefill GEMM rows at {}: one dispatch {} us, "
                     "bands of {} {} us -> {} ({} ms)", M, (int)us[0],
                     kMmaBand, (int)us[1], ans > 0 ? "banded" : "whole",
                     (int)std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - t0).count()));
  }
}

void
MetalQwenModel::tune_gdn_ndv_(int n)
{
  if (_gdn_ndv_tuned || n < 512) { return; }
  const Config& c = _cfg;
  const int Hv = c.gdn_v_heads, Hk = c.gdn_k_heads;
  const int Dk = c.gdn_k_dim, Dv = c.gdn_v_dim;
  if (Hv <= 0 || Dk != 128 || Dv != 128 || !_fn_gdn_step_ndv4.valid()) {
    _gdn_ndv_tuned = true;
    return;
  }
  _gdn_ndv_tuned = true;
  if (const char* e = std::getenv("VPIPE_QWEN_GDN_NDV")) {
    _gdn_ndv = std::atoi(e) == 2 && _fn_gdn_step_ndv2.valid() ? 2 : 4;
    return;
  }
  if (!c.autotune || !_fn_gdn_step_ndv2.valid()) {
    _gdn_ndv = 4;
    return;
  }
  // Rows enough to time the step, not the launch (a 1024-row layer runs
  // 0.5-1.5 ms); the answer is the box's, so one key a head geometry.
  const int T = 1024;
  KernelTuningCache* cache = tuning_cache(_mc);
  const TuneKey key = TuneKey("qwen-gdn-ndv/1")
      ("bf16", c.use_bf16)("Hk", Hk)("Hv", Hv)("T", T);
  int ans = 0;
  if (find_tuned(cache, key, ans)) {
    _gdn_ndv = ans == 2 ? 2 : 4;
    return;
  }
  const auto t0 = std::chrono::steady_clock::now();
  const std::size_t qk = (std::size_t)T * Hk * Dk;
  const std::size_t vv = (std::size_t)T * Hv * Dv;
  SharedBuffer q = _mc->make_shared_buffer(qk * 2);
  SharedBuffer k = _mc->make_shared_buffer(qk * 2);
  SharedBuffer v = _mc->make_shared_buffer(vv * 2);
  SharedBuffer y = _mc->make_shared_buffer(vv * 2);
  SharedBuffer g = _mc->make_shared_buffer((std::size_t)T * Hv * 4);
  SharedBuffer be = _mc->make_shared_buffer((std::size_t)T * Hv * 4);
  const std::size_t sb = (std::size_t)Hv * Dv * Dk * 4;
  SharedBuffer s0 = _mc->make_shared_buffer(sb);
  SharedBuffer s1 = _mc->make_shared_buffer(sb);
  if (q.empty() || k.empty() || v.empty() || y.empty() || g.empty() ||
      be.empty() || s0.empty() || s1.empty()) {
    _gdn_ndv = 4;
    return;
  }
  // small values (the timing, not the sums, is wanted); decay < 1
  for (SharedBuffer* b : {&q, &k, &v}) {
    auto* h = static_cast<std::uint16_t*>(b->contents());
    for (std::size_t i = 0; i < b->byte_size() / 2; ++i) {
      h[i] = (std::uint16_t)(0x2000u | (i * 2654435761u >> 22 & 0x3ffu));
    }
  }
  for (SharedBuffer* b : {&g, &be}) {
    auto* f = static_cast<float*>(b->contents());
    for (std::size_t i = 0; i < b->byte_size() / 4; ++i) { f[i] = 0.9f; }
  }
  std::memset(s0.contents(), 0, sb);
  metal_compute::CommandStream st = _mc->make_command_stream();
  auto arm = [&](int ndv) {
    return autotune_time_on(st, 1, [&](ComputeEncoder& enc) {
      enc.set_function(ndv == 2 ? _fn_gdn_step_ndv2 : _fn_gdn_step_ndv4);
      enc.set_buffer(0, q); enc.set_buffer(1, k); enc.set_buffer(2, v);
      enc.set_buffer(3, g); enc.set_buffer(4, be); enc.set_buffer(5, s0);
      enc.set_buffer(6, y); enc.set_buffer(7, s1);
      enc.set_constant(8, T); enc.set_constant(9, Hk);
      enc.set_constant(10, Hv);
      enc.dispatch({32, (unsigned)(Dv / ndv), (unsigned)Hv}, {32, 4, 1});
    });
  };
  std::vector<double> us;
  const int pick = autotune_vote(
      2, 3, 1, [&](int i) { return arm(i == 0 ? 4 : 2); }, &us);
  _gdn_ndv = pick == 1 ? 2 : 4;
  store_tuned(cache, key, _gdn_ndv);
  const SessionContextIntf* sc = _mc ? _mc->session() : nullptr;
  if (sc != nullptr) {
    sc->log_debug(fmt("[qwen] DeltaNet step at {} rows: 4 dv a simdgroup {} "
                      "us, 2 {} us -> {} ({} ms)", T, (int)us[0], (int)us[1],
                      _gdn_ndv, (int)std::chrono::duration<double,
                          std::milli>(std::chrono::steady_clock::now() - t0)
                          .count()));
  }
}

bool
MetalQwenModel::embed_in_stream_ok_() const
{
  // A hyper-connection model's table is the muxer's own (its group the
  // model's hc_group: 32 for a GGUF, which _fn_embed's g64 misreads).
  if (_cfg.hc()) { return _muxer != nullptr && _muxer->valid(); }
  if (_kquant) {
    if (_kq_embed_dense) { return _fn_embed_dense.valid(); }
    return _embed_is_q6k && (_embed_kqt == KQ::kQ4K ? _fn_embed_q4k.valid()
                                                    : _fn_embed_q6k.valid());
  }
  if (_dense || _dense_embed) { return _fn_embed_dense.valid(); }
  return _fn_embed.valid();
}

bool
MetalQwenModel::encode_embed_ids_(ComputeEncoder& enc, const SharedBuffer& ids,
                                  std::size_t ids_off, const SharedBuffer& out,
                                  int n)
{
  if (n <= 0 || !embed_in_stream_ok_()) { return false; }
  if (_cfg.hc()) { return _muxer->encode_text(enc, ids, ids_off, out, n); }
  const int H = _cfg.hidden;
  if (_kquant) {
    embed_q6k_(enc, ids, ids_off / 4, out, n);
    return true;
  }
  if (_dense || _dense_embed) {
    // embed_gather_f16(ids, table, out, H)
    enc.set_function(_fn_embed_dense);
    enc.set_buffer(0, ids, ids_off);
    enc.set_buffer(1, _embed_w);
    enc.set_buffer(2, out);
    enc.set_constant(3, H);
    enc.dispatch({(unsigned)H, (unsigned)n, 1}, {256, 1, 1});
    return true;
  }
  enc.set_function(_fn_embed);
  enc.set_buffer(0, ids, ids_off);
  enc.set_buffer(1, _embed_w);
  enc.set_buffer(2, _embed_s);
  enc.set_buffer(3, _embed_b);
  enc.set_buffer(4, out);
  enc.set_constant(5, H);
  enc.dispatch({(unsigned)H, (unsigned)n, 1}, {256, 1, 1});
  if (_prism) { prism_rows_(enc, out, 0, out, 0, n, H, true); }
  return true;
}

void
MetalQwenModel::encode_decode_step_(
    ComputeEncoder& enc, ContextId cid, int pos, int rpos,
    std::size_t page_off, int n_pages,
    const ContextManager::AppendSlot& slot,
    const SharedBuffer& pgtab, std::size_t pgtab_off, bool return_hidden,
    metal_compute::CommandStream* stream)
{
  // A cached MoE's step takes the handshake (XhsRun): its linear layers'
  // state out of place (the ring) and its input row saved, so a step the
  // GPU gave up a wait in is redone from what it found. Not under a
  // raw-source stream (a streamed layer commits and waits of its own) or
  // the category profiler (its duplicated dispatches advance the state).
  auto body = [&] {
    encode_decode_step_body_(enc, cid, pos, rpos, page_off, n_pages, slot,
                             pgtab, pgtab_off, return_hidden, stream);
  };
  const bool raw = _rs != nullptr && _rs->streaming && stream != nullptr;
  XhsRun r;
  int ring = 0;
  if (raw || _catprof || !_xhs_ok || _xc == nullptr || _xhs_redo ||
      (ring = xhs_ring_(*_ctx, cid)) < 0 || !xhs_begin_(r, 1)) {
    if (ring > 0) { xhs_ring_off_(*_ctx, cid, false); }
    body();
    return;
  }
  xhs_rows_(enc, _d_x, 1, false);
  body();
  if (!xhs_end_(r)) {
    // every buffer of the step run out, then the step again with commits
    ++_xhs_redos;
    std::string why;
    (void)metal_compute::CommandStream::sync_and_reopen(enc, &why);
    xhs_rows_(enc, _d_x, 1, true);
    _xhs_redo = true;
    body();
    _xhs_redo = false;
  }
  if (ring > 0) { xhs_ring_off_(*_ctx, cid, true); }
}

void
MetalQwenModel::encode_decode_step_body_(
    ComputeEncoder& enc, ContextId cid, int pos, int rpos,
    std::size_t page_off, int n_pages,
    const ContextManager::AppendSlot& slot,
    const SharedBuffer& pgtab, std::size_t pgtab_off, bool return_hidden,
    metal_compute::CommandStream* stream)
{
  // A raw-source streaming model serves decode -- given the stream, since
  // a streamed layer needs commits of its own. Anything else that streams
  // only prefills.
  const bool raw_stream = _rs != nullptr && _rs->streaming && stream != nullptr;
  if (_stream_layers && !raw_stream && !stream_decode_ok_()) { return; }
  const Config& c = _cfg;
  const int H = c.hidden, D = c.head_dim;
  const int Hq = c.n_heads, Hkv = c.n_kv_heads;
  const int qd = c.qd(), kd = c.kd();
  const int Cd = c.gdn_conv_dim, keyd = c.key_dim(), vald = c.value_dim();
  const int Hv = c.gdn_v_heads, Dv = c.gdn_v_dim, Dk = c.gdn_k_dim;
  const int Hk = c.gdn_k_heads, K = c.gdn_conv_kernel;
  const float eps = c.rms_eps;
  const float scale = 1.0f / std::sqrt((float)D);
  const int page_tokens = _ctx->page_tokens();

  auto rms = [&](const SharedBuffer& xin, std::size_t xoff,
                 const SharedBuffer& w, const SharedBuffer& y,
                 std::size_t yoff, int R, int Hd) {
    enc.set_function(rms_fn_(Hd, xoff, yoff));
    enc.set_buffer(0, xin, xoff);
    enc.set_buffer(1, w);
    enc.set_buffer(2, y, yoff);
    enc.set_constant(3, Hd);
    enc.set_constant(4, eps);
    enc.dispatch({256, (unsigned)R, 1}, {256, 1, 1});
  };
  // y[yoff_e:] (+)= W @ x on the one-row split-K tile (_decode_ks): an
  // affine tensor of 4 or 8 bits; `res` the residual folded in (y may be
  // it); `swiglu` the interleaved gate|up writing silu(g) * u. False when
  // the tile does not take it (the caller's kernel then runs).
  auto ks1_can = [&](const SharedBuffer& s, int bits, int Kk, int N,
                     bool swiglu) {
    return _decode_ks && !s.empty() && (bits == 4 || bits == 8)
        && (N % 4) == 0 && (Kk % 64) == 0 && (!swiglu || bits == 4);
  };
  auto ks1 = [&](const SharedBuffer& w, const SharedBuffer& s,
                 const SharedBuffer& b, int bits, const SharedBuffer& xin,
                 std::size_t xoff, const SharedBuffer& y, std::size_t yoff_e,
                 int Kk, int N, const SharedBuffer* res, bool swiglu) {
    if (!ks1_can(s, bits, Kk, N, swiglu)) { return false; }
    enc.set_function(swiglu ? _fn_ks1_swiglu
                            : _fn_ks1[res != nullptr][bits == 8 ? 1 : 0]);
    enc.set_buffer(0, w); enc.set_buffer(1, s); enc.set_buffer(2, b);
    enc.set_buffer(3, xin, xoff); enc.set_buffer(4, y, yoff_e * 2);
    enc.set_constant(5, Kk); enc.set_constant(6, N);
    const int one = 1;
    enc.set_constant(7, one);
    if (res != nullptr) { enc.set_buffer(8, *res); }
    enc.dispatch({64u, (unsigned)(N / 4), 1u}, {64u, 1u, 1u});
    return true;
  };
  auto qmv = [&](const SharedBuffer& w, const SharedBuffer& s,
                 const SharedBuffer& b, const SharedBuffer& xin,
                 std::size_t xoff, const SharedBuffer& y, int Kk, int N,
                 unsigned ln = 0) {
    // (a looped stack's rows on the matrix units, as its verify runs them)
    if (ln != 0 && xoff == 0 &&
        loop_nax_(enc, ln, w, s, b, xin, y, Kk, N, 1)) {
      return;
    }
    if (s.empty()) {   // dense f16: plain GEMV, no scales/biases
      dense_gemv_(enc, w, xin, xoff, y, 0, Kk, N);
      return;
    }
    if (ks1(w, s, b, c.quant_bits, xin, xoff, y, 0, Kk, N, nullptr, false)) {
      return;
    }
    enc.set_function(_fn_qmv);
    enc.set_buffer(0, w);
    enc.set_buffer(1, s);
    enc.set_buffer(2, b);
    enc.set_buffer(3, xin, xoff);
    enc.set_buffer(4, y);
    enc.set_constant(5, Kk);
    enc.set_constant(6, N);
    enc.dispatch({32, (unsigned)(N / 4), 1}, {32, 2, 1});
  };
  auto qmv_add = [&](const SharedBuffer& w, const SharedBuffer& s,
                     const SharedBuffer& b, const SharedBuffer& xin,
                     const SharedBuffer& y, const SharedBuffer& res, int Kk,
                     int N, unsigned ln = 0) {
    // (a looped stack's rows on the matrix units: into _d_radd, then the
    // add, as its verify runs them)
    const bool nax = ln != 0 &&
        loop_nax_(enc, ln, w, s, b, xin, _d_radd, Kk, N, 1);
    if (nax || s.empty()) {   // dense f16: GEMV into _d_radd + add
      if (!nax) { dense_gemv_(enc, w, xin, 0, _d_radd, 0, Kk, N); }
      enc.set_function(_fn_residual);
      enc.set_buffer(0, res);
      enc.set_buffer(1, _d_radd);
      enc.set_buffer(2, y);
      enc.set_constant(3, N);
      enc.dispatch({(unsigned)N, 1, 1}, {256, 1, 1});
      return;
    }
    if (ks1(w, s, b, c.quant_bits, xin, 0, y, 0, Kk, N, &res, false)) {
      return;
    }
    enc.set_function(_fn_qmv_add);
    enc.set_buffer(0, w);
    enc.set_buffer(1, s);
    enc.set_buffer(2, b);
    enc.set_buffer(3, xin);
    enc.set_buffer(4, y);
    enc.set_constant(5, Kk);
    enc.set_constant(6, N);
    enc.set_buffer(7, res);
    enc.dispatch({32, (unsigned)(N / 4), 1}, {32, 2, 1});
  };
  // Mixed-precision affine (OptiQ) per-tensor matvec: dequant(w at `bits`) @
  // x -> y[yoff_e : yoff_e+N]. Writes a sub-range of a wider de-fused buffer
  // (the q|k|v or qkv|z|a|b layout the fused qmv produces in one shot), so the
  // downstream hslices are unchanged. Same dispatch as qmv (w4 and w8 share
  // the qmv_fast grid). `bits` 4 -> _fn_qmv, 8 -> _fn_qmv8.
  auto amv = [&](const SharedBuffer& w, const SharedBuffer& s,
                 const SharedBuffer& b, int bits, const SharedBuffer& xin,
                 const SharedBuffer& y, std::size_t yoff_e, int Kk, int N) {
    if (ks1(w, s, b, bits, xin, 0, y, yoff_e, Kk, N, nullptr, false)) {
      return;
    }
    enc.set_function(bits == 8 ? _fn_qmv8 : _fn_qmv);
    enc.set_buffer(0, w);
    enc.set_buffer(1, s);
    enc.set_buffer(2, b);
    enc.set_buffer(3, xin, 0);
    enc.set_buffer(4, y, yoff_e * 2);
    enc.set_constant(5, Kk);
    enc.set_constant(6, N);
    enc.dispatch({32, (unsigned)(N / 4), 1}, {32, 2, 1});
  };
  // Affine 4-bit g32 matvec (the Q4_K->affine decode repack path).
  auto amv_g32 = [&](const SharedBuffer& w, const SharedBuffer& s,
                     const SharedBuffer& b, const SharedBuffer& xin,
                     const SharedBuffer& y, int Kk, int N) {
    enc.set_function(_fn_qmv_w4g32);
    enc.set_buffer(0, w);
    enc.set_buffer(1, s);
    enc.set_buffer(2, b);
    enc.set_buffer(3, xin);
    enc.set_buffer(4, y);
    enc.set_constant(5, Kk);
    enc.set_constant(6, N);
    enc.dispatch({32, (unsigned)(N / 4), 1}, {32, 2, 1});
  };
  auto amv_add = [&](const SharedBuffer& w, const SharedBuffer& s,
                     const SharedBuffer& b, int bits, const SharedBuffer& xin,
                     const SharedBuffer& y, const SharedBuffer& res, int Kk,
                     int N) {
    if (ks1(w, s, b, bits, xin, 0, y, 0, Kk, N, &res, false)) { return; }
    enc.set_function(bits == 8 ? _fn_qmv8_add : _fn_qmv_add);
    enc.set_buffer(0, w);
    enc.set_buffer(1, s);
    enc.set_buffer(2, b);
    enc.set_buffer(3, xin);
    enc.set_buffer(4, y);
    enc.set_constant(5, Kk);
    enc.set_constant(6, N);
    enc.set_buffer(7, res);     // read (residual); y==res is in-place
    enc.dispatch({32, (unsigned)(N / 4), 1}, {32, 2, 1});
  };
  auto hslice = [&](const SharedBuffer& in, std::size_t ioff,
                    const SharedBuffer& out, std::size_t ooff, int Hh,
                    int S, int W, int off, int block = 0, int gstride = 0) {
    enc.set_function(_fn_head_slice);
    enc.set_buffer(0, in, ioff);
    enc.set_buffer(1, out, ooff);
    enc.set_constant(2, Hh);
    enc.set_constant(3, S);
    enc.set_constant(4, W);
    enc.set_constant(5, off);
    enc.set_constant(6, block);
    enc.set_constant(7, gstride);
    enc.dispatch({(unsigned)(Hh * W), 1, 1}, {256, 1, 1});
  };
  // `q`: these are queries, which take the attention temperature too.
  const bool qtemp = c.attn_temp_beta != 0.0f;
  auto rope = [&](const SharedBuffer& xb, int heads, std::size_t xoff = 0,
                  bool q = false) {
    enc.set_function(q && qtemp ? _fn_rope_qscale : _fn_rope_partial);
    enc.set_buffer(0, xb, xoff);  // in-place rotate
    enc.set_buffer(1, _inv_freq);
    enc.set_constant(2, heads);
    const int one = 1;
    enc.set_constant(3, one);
    enc.set_constant(4, D);
    enc.set_constant(5, c.rotary_dim);
    enc.set_constant(6, rpos);
    if (q && qtemp) {
      enc.set_constant(7, c.attn_temp_beta);
      enc.set_constant(8, c.attn_temp_orig);
    }
    enc.dispatch({(unsigned)(c.rotary_dim / 2), 1, (unsigned)heads},
                 {(unsigned)(c.rotary_dim / 2), 1, 1});
  };
  // Fused per-head RMSNorm + partial RoPE (one dispatch vs rms + rope).
  auto rms_rope = [&](const SharedBuffer& xb, const SharedBuffer& w,
                      int heads, std::size_t xoff = 0) {
    enc.set_function(_fn_rms_rope);
    enc.set_buffer(0, xb, xoff);  // in-place norm+rotate
    enc.set_buffer(1, w);
    enc.set_buffer(2, _inv_freq);
    enc.set_constant(3, D);
    enc.set_constant(4, c.rotary_dim);
    enc.set_constant(5, rpos);
    enc.set_constant(6, eps);
    enc.dispatch({256, (unsigned)heads, 1}, {256, 1, 1});
  };
  auto kv_write = [&](const SharedBuffer& src, const SharedBuffer& pool,
                      std::size_t soff = 0) {
    enc.set_function(_fn_kv_write_paged);
    enc.set_buffer(0, src, soff);
    enc.set_buffer(1, pool, page_off);
    enc.set_constant(2, page_tokens);
    enc.set_constant(3, D);
    const int one = 1;
    enc.set_constant(4, one);
    const int zero = 0;
    enc.set_constant(5, zero);
    enc.set_constant(6, slot.slot_offset);
    enc.dispatch({(unsigned)D, 1, (unsigned)Hkv}, {(unsigned)D, 1, 1});
  };
  // Category profiler: D(cat, fn) runs fn() once, and AGAIN if profiling
  // that category (re-issues the dispatch(es) in the same command buffer).
  // The bench diffs decode time vs the `none` baseline -> delta == that
  // category's GPU cost (compute + its hazard-barrier drains). Off in
  // production (dup<0): fn() runs exactly once. Idempotent on the dense
  // ASR path (no accumulating state). Profiling forces the unfused
  // norm+rope so norm vs rope separate.
  enum { DC_PROJ = 1, DC_FFN = 2, DC_LMHEAD = 3, DC_ATTN = 4, DC_NORM = 5,
         DC_ROPE = 6, DC_MISC = 7, DC_GDN = 8, DC_GDN_REC = 9 };
  // Production: dup<0 -> DUP(cat,fn) runs fn() exactly once (zero cost, no
  // getenv). Only a profiling session (VPIPE_QWEN_CATPROF set at load)
  // reads VPIPE_QWEN_DUP_CAT per step, so a within-process profiler can
  // toggle the duplicated category between passes -- the only reliable way
  // to compare categories at a STEADY GPU clock (cross-process runs start
  // at a low clock and ramp, corrupting cross-run deltas).
  auto parse_cat = [](const char* s) -> int {
    const std::string v = s;
    return (v == "proj") ? 1 : (v == "ffn") ? 2 : (v == "lmhead") ? 3
         : (v == "attn") ? 4 : (v == "norm") ? 5 : (v == "rope") ? 6
         : (v == "misc") ? 7 : (v == "gdn") ? 8 : (v == "gdn_rec") ? 9 : 0;
  };
  int dup = -1, skip = -1;
  if (_catprof) {
    if (const char* e = std::getenv("VPIPE_QWEN_DUP_CAT")) { dup = parse_cat(e); }
    // Ablation: VPIPE_QWEN_SKIP_CAT short-circuits a category (fn() not run) ->
    // the tok/s delta vs baseline = that category's REAL cost, with no
    // cache-reuse inflation (unlike DUP doubling a BW-bound matmul). Output is
    // garbage but the timing is valid.
    if (const char* e = std::getenv("VPIPE_QWEN_SKIP_CAT")) { skip = parse_cat(e); }
  }
  auto DUP = [&](int cat, auto&& fn) {
    if (skip == cat) { return; }
    fn();
    if (dup == cat) { fn(); }
  };
  // Fine GDN-recurrence sub-op AMPLIFICATION: re-dispatch one sub-op N extra
  // times so the measured delta is N x its per-invocation GPU cost (small ops
  // are below the tok/s noise floor at 1x). VPIPE_QWEN_GDN_REP_OP in
  // {conv,qknorm,gbeta,ssm,gatedrms}, VPIPE_QWEN_GDN_REP_N = extra count.
  int grep_op = -1, grep_n = 0;
  if (_catprof) {
    if (const char* e = std::getenv("VPIPE_QWEN_GDN_REP_OP")) {
      const std::string v = e;
      grep_op = (v == "conv") ? 1 : (v == "qknorm") ? 2 : (v == "gbeta") ? 3
              : (v == "ssm") ? 4 : (v == "gatedrms") ? 5 : -1;
    }
    if (const char* e = std::getenv("VPIPE_QWEN_GDN_REP_N")) {
      grep_n = std::atoi(e);
    }
  }
  auto GREP = [&](int op, metal_compute::LaunchDims g,
                  metal_compute::LaunchDims tg) {
    enc.dispatch(g, tg);
    if (op == grep_op) {
      for (int i = 0; i < grep_n; ++i) { enc.dispatch(g, tg); }
    }
  };
  // k-quant residual add: _d_x[0:n] += _d_radd[0:n] (the qmv-then-add the
  // affine qmv_*_add fuses; native k-quant has no fused-add qmv variant).
  auto radd = [&](int n) {
    enc.set_function(_fn_residual);
    enc.set_buffer(0, _d_x);
    enc.set_buffer(1, _d_radd);
    enc.set_buffer(2, _d_x);
    enc.set_constant(3, n);
    enc.dispatch({(unsigned)n, 1, 1}, {256, 1, 1});
  };

  if (raw_stream) { _rs->begin_forward(); }
  // A looped stack (Config::visits) runs its visits in order: visit V
  // runs physical layer L with a state of its own.
  const int n_vis = c.n_visits();
  for (int V = 0; V < n_vis; ++V) {
    const int L = c.visit_layer(V);
    if (raw_stream) {
      // Finish the streamed layer before this one, then open this one if
      // it streams. A failed read leaves the stack unrunnable: stop, and
      // let the caller see RawStream::failed.
      if (!_rs->finish(*stream, enc)) { return; }
      if (_rs->streamed(L) && !_rs->enter(L, *stream, enc)) { return; }
    }
    Layer& ly = _layers[L];
    if (_visit_hook) { _visit_hook(enc, V, _d_x, 0, 1, pos); }
    DUP(DC_NORM, [&] { rms(_d_x, 0, ly.in_ln, _d_hn, 0, 1, H); });
    // Either layer's in_proj is the normed row's only reader (a GDN
    // layer's dense a|b were rotated at load).
    if (_prism) { prism_rows_(enc, _d_hn, 0, _d_hn, 0, 1, H); }
    if (ly.is_full) {
      const SharedBuffer& kp = *_ctx->kpool(V);
      const SharedBuffer& vp = *_ctx->vpool(V);
      const bool gate = c.attn_output_gate;
      const int qdo = gate ? 2 * qd : qd;
      const int Nfqkv = qdo + 2 * kd;
      DUP(DC_PROJ, [&] {
        if (_kquant) {
          // q+k fused (q4_K) -> _d_qfull[0:kqk_n]; v (q6_K) -> the kd tail
          // [kqk_n : kqk_n+kd], reproducing the [q|k|v] fused layout. The qk and
          // v matvecs are independent (shared _d_hn, disjoint _d_qfull writes) ->
          // overlap them under hybrid (GGUF mixed-quant can't fuse qk with v).
          auto _cg = enc.concurrent_scope(decode_hybrid_());
          if (ly.qk_q4k_aff) {
            amv_g32(ly.qk_aw, ly.qk_as, ly.qk_ab, _d_hn, _d_qfull, H,
                    ly.kqk_n);
          } else {
            kqmv_(enc, ly.kqk_t, ly.kqk, _d_hn, 0, _d_qfull, 0, H, ly.kqk_n);
          }
          kqmv_(enc, ly.kqv_t, ly.kqv, _d_hn, 0, _d_qfull,
                (std::size_t)ly.kqk_n, H, kd);
        } else if (_mixed && !ly.qkv_fused) {
          // q|k|v each its own bit width into the [q(qdo)|k(kd)|v(kd)] layout.
          // Independent (shared _d_hn read, disjoint _d_qfull writes) -> run
          // them concurrently so k/v overlap under q's DRAM read (no-op on a
          // Serial encoder). (A uniform-base-width layer is fused -> the plain
          // qmv else below; gated on !ly.qkv_fused.)
          auto _cg = enc.concurrent_scope(decode_hybrid_());
          amv(ly.qw, ly.qs, ly.qb, ly.q_bits, _d_hn, _d_qfull, 0, H, qdo);
          amv(ly.kw, ly.ks, ly.kb, ly.k_bits, _d_hn, _d_qfull,
              (std::size_t)qdo, H, kd);
          amv(ly.vw, ly.vs, ly.vb, ly.v_bits, _d_hn, _d_qfull,
              (std::size_t)(qdo + kd), H, kd);
        } else {
          qmv(ly.qw, ly.qs, ly.qb, _d_hn, 0, _d_qfull, H, Nfqkv, kLnQkv);
        }
      });
      // No-hslice K/V: k and v are the contiguous [q..|k(kd)|v(kd)] tail of
      // _d_qfull -> bind it at the k/v byte offsets to the k-path + kv-write
      // instead of copying them out. q/gate always stay copied (the gated case
      // interleaves them). kb/vb are the (buffer, byte-offset) of k/v.
      const bool attn_nohs = decode_attn_nohs_();
      const SharedBuffer& kb = attn_nohs ? _d_qfull : _d_kbuf;
      const SharedBuffer& vb = attn_nohs ? _d_qfull : _d_vbuf;
      const std::size_t kb_o = attn_nohs ? (std::size_t)qdo * 2 : 0;
      const std::size_t vb_o = attn_nohs ? (std::size_t)(qdo + kd) * 2 : 0;
      DUP(DC_MISC, [&] {
        if (gate) {
          hslice(_d_qfull, 0, _d_q3, 0, Hq, 2 * D, D, 0);
          hslice(_d_qfull, 0, _d_gate3, 0, Hq, 2 * D, D, D);
        } else {
          hslice(_d_qfull, 0, _d_q3, 0, 1, Nfqkv, qd, 0);
        }
        if (!attn_nohs) {
          hslice(_d_qfull, 0, _d_kbuf, 0, 1, Nfqkv, kd, qdo);
          hslice(_d_qfull, 0, _d_vbuf, 0, 1, Nfqkv, kd, qdo + kd);
        }
      });
      if (!c.qk_norm) {
        // No per-head q/k norm (Ministral-3): RoPE alone.
        DUP(DC_ROPE, [&] { rope(_d_q3, Hq, 0, true); rope(kb, Hkv, kb_o); });
      } else if (_fn_rms_rope.valid() && dup < 0 && !qtemp) {
        // Fused: q_norm+rope_q and k_norm+rope_k -> one dispatch each. (These
        // two are independent, but overlapping them under hybrid measured ~0 --
        // latency-bound tiny ops, encoder-switch cost cancels the gain.)
        rms_rope(_d_q3, ly.q_norm, Hq);
        rms_rope(kb, ly.k_norm, Hkv, kb_o);
      } else {
        DUP(DC_NORM, [&] {
          rms(_d_q3, 0, ly.q_norm, _d_q3, 0, Hq, D);
          rms(kb, kb_o, ly.k_norm, kb, kb_o, Hkv, D);
        });
        DUP(DC_ROPE, [&] { rope(_d_q3, Hq, 0, true); rope(kb, Hkv, kb_o); });
      }
      DUP(DC_MISC, [&] { kv_write(kb, kp, kb_o); kv_write(vb, vp, vb_o); });
      // Multi-simdgroup paged attention past the long-context threshold
      // (the scalar kernel scans KV with only 32 lanes -> dominates the
      // per-layer critical path at high pos). D==256 (Qwen3.5) -> mb256
      // (BN=16); D<=128 (Qwen3-ASR) -> mb (BN=32, shared with Llama);
      // else scalar.
      const bool long_ctx = (pos + 1) >= _sdpa_mb_min;
      // Flash-decode-GQA (head_dim 256): read each KV head ONCE for all G
      // query heads (scan) + position-split merge -> G x less KV bandwidth
      // than mb256's per-q-head re-scan. Writes the same _d_attn [Hq*D].
      const bool use_gqa = _gqa_attn && long_ctx && (D <= 256)
          && (D % 32 == 0) && !_d_gqa_oacc.empty();
      if (use_gqa) {
        static const int kVec1 = []() {
          const char* e = std::getenv("VPIPE_QWEN_GQA_VEC1");
          return (e && std::atoi(e) != 0) ? 1 : 0;   // default OFF (legacy A/B)
        }();
        const bool use_vec1 = kVec1 && (D == 256) && _fn_sdpa_gqa_vec1.valid();
        // PRIMARY: the decode GQA attention SET picks vec2/kbl + split for this
        // position's regime (tuned at load) and runs it via its unified
        // entrance. The legacy split kernels below handle D!=256, a not-ready
        // set, or a forced vec1 (the superseded intra-TG-merge variant).
        if (D == 256 && _decode_set.ready() && !use_vec1) {
          DUP(DC_ATTN, [&] {
            DecodeGqaAttnSet::Attn a;
            a.q = &_d_q3; a.kpool = &kp; a.vpool = &vp; a.out = &_d_attn;
            a.page_table = &pgtab; a.pgt_off = pgtab_off;
            a.pos = pos; a.page_tokens = page_tokens; a.n_pages = n_pages;
            a.scale = scale;
            _decode_set.dispatch(enc, a);
          });
        } else {
          const int sp = use_vec1
              ? std::max(4, std::min(64, (pos + 511) / 512))
              : gqa_decode_split(D, pos);
          const int G = Hq / Hkv;
          const bool use_vec =
              _gqa_vec && (D % 128 == 0) && _fn_sdpa_gqa_vec.valid();
          const bool use_kbl = use_vec && _gqa_blk && (D == 256 || D == 128);
          const metal_compute::ComputeFunction& vec_fn =
              use_vec1 ? _fn_sdpa_gqa_vec1
              : (!use_kbl ? _fn_sdpa_gqa_vec
                          : (D == 256 ? _fn_sdpa_gqa_kbl
                                      : _fn_sdpa_gqa_kbl128));
          DUP(DC_ATTN, [&] {
            enc.set_function((use_vec || use_vec1) ? vec_fn : _fn_sdpa_gqa);
            enc.set_buffer(0, _d_q3);
            enc.set_buffer(1, kp);
            enc.set_buffer(2, vp);
            enc.set_buffer(3, _d_gqa_oacc);
            enc.set_buffer(4, _d_gqa_m);
            enc.set_buffer(5, _d_gqa_l);
            enc.set_constant(6, scale);
            enc.set_constant(7, D);
            enc.set_constant(8, Hq);
            enc.set_constant(9, Hkv);
            enc.set_constant(10, pos);
            enc.set_constant(11, page_tokens);
            enc.set_constant(12, n_pages);
            enc.set_buffer(13, pgtab, pgtab_off);
            enc.set_constant(14, sp);
            if (use_vec1) {
              enc.dispatch({1024, (unsigned)Hq, (unsigned)sp}, {1024, 1, 1});
            } else if (use_vec) {
              enc.dispatch({32, (unsigned)Hq, (unsigned)sp},
                           {32, (unsigned)G, 1});
            } else {
              enc.dispatch({32, (unsigned)Hkv, (unsigned)sp}, {32, 1, 1});
            }
            enc.set_function(_fn_sdpa_gqa_merge);
            enc.set_buffer(0, _d_gqa_oacc);
            enc.set_buffer(1, _d_gqa_m);
            enc.set_buffer(2, _d_gqa_l);
            enc.set_buffer(3, _d_attn);
            enc.set_constant(4, D);
            enc.set_constant(5, sp);
            enc.set_constant(6, Hq);
            enc.dispatch({(unsigned)(Hq * D), 1, 1}, {256, 1, 1});
          });
        }
      } else {
      const bool use_mb256 = long_ctx && (D == 256);
      const bool use_mb128 =
          long_ctx && (D <= 128) && _fn_sdpa_paged_mb.valid();
      enc.set_function(use_mb256 ? _fn_sdpa_paged_mb256
                                 : (use_mb128 ? _fn_sdpa_paged_mb
                                              : _fn_sdpa_paged));
      enc.set_buffer(0, _d_q3);
      enc.set_buffer(1, kp);
      enc.set_buffer(2, vp);
      enc.set_buffer(3, _d_attn);
      enc.set_constant(4, scale);
      enc.set_constant(5, D);
      enc.set_constant(6, Hq);
      enc.set_constant(7, Hkv);
      const int one = 1;
      enc.set_constant(8, one);
      enc.set_constant(9, pos);
      enc.set_constant(10, page_tokens);
      enc.set_constant(11, n_pages);
      enc.set_buffer(12, pgtab, pgtab_off);
      const unsigned w =
          use_mb256 ? 32u * 16u : (use_mb128 ? 32u * 32u : 32u);
      DUP(DC_ATTN, [&] { enc.dispatch({w, (unsigned)Hq, 1}, {w, 1, 1}); });
      }
      if (gate) {
        enc.set_function(_fn_mul_sigmoid);
        enc.set_buffer(0, _d_attn);
        enc.set_buffer(1, _d_gate3);
        enc.set_buffer(2, _d_attn);
        enc.set_constant(3, qd);
        enc.dispatch({(unsigned)qd, 1, 1}, {256, 1, 1});
      }
      if (_prism) { prism_rows_(enc, _d_attn, 0, _d_attn, 0, 1, qd); }
      DUP(DC_PROJ, [&] {
        if (_kquant) {
          if (ly.o_q4k_aff) {
            amv_g32(ly.o_aw, ly.o_as, ly.o_ab, _d_attn, _d_radd, qd, H);
          } else {
            if (!ly.o_pq.empty()) {
              scale_cols_(enc, _d_attn, 0, ly.o_pq, qd, 1);
            }
            kqmv_(enc, ly.kqo_t, ly.kqo, _d_attn, 0, _d_radd, 0, qd, H);
          }
          radd(H);
        } else if (_mixed) {
          amv_add(ly.ow, ly.os, ly.ob, ly.o_bits, _d_attn, _d_x, _d_x, qd, H);
        } else {
          qmv_add(ly.ow, ly.os, ly.ob, _d_attn, _d_x, _d_x, qd, H, kLnO);
        }
      });
    } else {
      // Whole GDN (linear-attn) layer as one profiler category (DC_GDN). The
      // ops carry SSM/conv state, so the duplicate-for-timing only advances it
      // an extra step -- valid for the throwaway profiling runs (CATPROF), a
      // no-op in production (dup<0 -> runs once).
      // GDN recurrent state via the run-ahead ring: read the current slot,
      // write the next. The ring is OFF in the sync/decode path (read ==
      // write == canonical -> in-place, identical to before); pdecode depth>1
      // ping-pongs the slots so a speculative advance can be rolled back.
      const SharedBuffer* cs_r = _ctx->conv_read(cid, V);
      const SharedBuffer* cs_w = _ctx->conv_write(cid, V);
      const SharedBuffer* ss_r = _ctx->ssm_read(cid, V);
      const SharedBuffer* ss_w = _ctx->ssm_write(cid, V);
      const int one = 1;
      const int Nf = Cd + vald + 2 * Hv;
      DUP(DC_GDN, [&] {     // GDN in_proj matvecs
      if (_kquant) {
        // in_proj is heterogeneous: qkv (q5_K) + z (q4_K) + a|b (f16) each
        // run their own matmul into the [qkv|z|a|b] mixqkv layout. Independent
        // (shared _d_hn read, disjoint _d_mixqkv writes) -> overlap under hybrid.
        auto _cg = enc.concurrent_scope(decode_hybrid_());
        kqmv_(enc, ly.kqkv_t, ly.kqkv, _d_hn, 0, _d_mixqkv, 0, H, Cd);
        kqmv_(enc, ly.kqz_t, ly.kqz, _d_hn, 0, _d_mixqkv, (std::size_t)Cd,
              H, vald);
        dense_gemv_(enc, ly.kqab, _d_hn, 0, _d_mixqkv,
                    (std::size_t)(Cd + vald), H, 2 * Hv);
      } else if (_mixed) {
        // qkv|z|a|b each its own bit width into the [qkv(Cd)|z(vald)|a(Hv)|
        // b(Hv)] fused layout the hslices below carve up. Independent (shared
        // _d_hn read, disjoint _d_mixqkv writes) -> concurrent so z/a/b overlap
        // under qkv's read (no-op on a Serial encoder).
        auto _cg = enc.concurrent_scope(decode_hybrid_());
        amv(ly.iqw, ly.iqs, ly.iqb, ly.qkv_bits, _d_hn, _d_mixqkv, 0, H, Cd);
        amv(ly.izw, ly.izs, ly.izb, ly.z_bits, _d_hn, _d_mixqkv,
            (std::size_t)Cd, H, vald);
        amv(ly.iaw, ly.ias, ly.iab, ly.a_bits, _d_hn, _d_mixqkv,
            (std::size_t)(Cd + vald), H, Hv);
        amv(ly.ibw, ly.ibs, ly.ibb, ly.b_bits, _d_hn, _d_mixqkv,
            (std::size_t)(Cd + vald + Hv), H, Hv);
      } else if (_ab_dense) {
        // Affine q|k|v|z, then the dense a|b into the [qkv|z|a|b] tail.
        qmv(ly.iqw, ly.iqs, ly.iqb, _d_hn, 0, _d_mixqkv, H, Cd + vald);
        dense_gemv_(enc, ly.kqab, _d_hn, 0, _d_mixqkv,
                    (std::size_t)(Cd + vald), H, 2 * Hv);
      } else {
        qmv(ly.iqw, ly.iqs, ly.iqb, _d_hn, 0, _d_mixqkv, H, Nf, kLnGdnIn);
      }
      });
      DUP(DC_GDN_REC, [&] {   // conv1d + qk_norm + g_beta + ssm step + gated_rms
      // z/a/b are contiguous in _d_mixqkv [qkv|z|a|b]; materialize them as
      // separate buffers OR (no-hslice) bind _d_mixqkv directly by offset below.
      const bool noslice = decode_no_hslice_();
      if (!noslice) {
        hslice(_d_mixqkv, 0, _d_zbuf, 0, 1, Nf, vald, Cd);
        hslice(_d_mixqkv, 0, _d_abuf, 0, 1, Nf, Hv, Cd + vald);
        hslice(_d_mixqkv, 0, _d_bbuf, 0, 1, Nf, Hv, Cd + vald + Hv);
      }
      // _d_mixqkv is 2-byte elements (f16/bf16); z/a/b byte offsets:
      const std::size_t z_off = (std::size_t)Cd * 2;
      const std::size_t a_off = (std::size_t)(Cd + vald) * 2;
      const std::size_t b_off = (std::size_t)(Cd + vald + Hv) * 2;
      const float inv_scale = 1.0f / std::sqrt((float)Dk);
      const float s_q = inv_scale * inv_scale, s_k = inv_scale;
      // conv1d and g_beta are independent (conv1d reads the qkv slice of the
      // in_proj output, g_beta reads the a|b slices); issue them into one short
      // CONCURRENT sub-encoder so g_beta overlaps conv1d and leaves the critical
      // path. The scope-end boundary syncs both into the serial qk_norm tail.
      {
        auto _cg = enc.concurrent_scope(decode_gdn_overlap_());
        enc.set_function(_fn_gdn_conv1d);
        enc.set_buffer(0, *cs_r);
        enc.set_buffer(1, _d_mixqkv);
        enc.set_buffer(2, ly.conv_w);
        enc.set_buffer(3, _d_convout);
        enc.set_constant(4, one);
        enc.set_constant(5, Cd);
        enc.set_constant(6, K);
        enc.set_constant(7, Nf);
        enc.set_constant(8, keyd);
        enc.set_buffer(9, *cs_w);
        GREP(1, {(unsigned)Cd, 1, 1}, {256, 1, 1});
        enc.set_function(_fn_gdn_g_beta);
        if (noslice) {
          enc.set_buffer(0, _d_mixqkv, a_off);
          enc.set_buffer(1, _d_mixqkv, b_off);
        } else {
          enc.set_buffer(0, _d_abuf);
          enc.set_buffer(1, _d_bbuf);
        }
        enc.set_buffer(2, ly.A_log);
        enc.set_buffer(3, ly.dt_bias);
        enc.set_buffer(4, _d_gbuf);
        enc.set_buffer(5, _d_betabuf);
        enc.set_constant(6, Hv);
        enc.set_constant(7, one);
        GREP(3, {(unsigned)Hv, 1, 1}, {256, 1, 1});
      }
      enc.set_function(_fn_gdn_qk_norm);
      enc.set_buffer(0, _d_convout);
      enc.set_constant(1, Hk);
      enc.set_constant(2, Dk);
      enc.set_constant(3, s_q);
      enc.set_constant(4, s_k);
      enc.set_constant(5, _gdn_qk_eps);
      GREP(2, {128, (unsigned)(2 * Hk), 1}, {128, 1, 1});
      enc.set_function(_fn_gdn_step);
      enc.set_buffer(0, _d_convout, 0);
      enc.set_buffer(1, _d_convout, (std::size_t)keyd * 2);
      enc.set_buffer(2, _d_convout, (std::size_t)2 * keyd * 2);
      enc.set_buffer(3, _d_gbuf);
      enc.set_buffer(4, _d_betabuf);
      enc.set_buffer(5, *ss_r);
      enc.set_buffer(6, _d_ygdn);
      enc.set_buffer(7, *ss_w);
      enc.set_constant(8, one);
      // Negative Hk selects strided GQA (hk = hv % Hk): a GGUF stores its
      // GDN v-heads strided over the key heads, where HF/safetensors
      // groups them contiguously (hk = hv / (Hv/Hk)), which is what the
      // positive form assumes. No-op when Hv == Hk (2B). Keyed on the
      // FILE FORMAT, not the quantization -- see _gdn_strided_v.
      enc.set_constant(9, _gdn_strided_v ? -Hk : Hk);
      enc.set_constant(10, Hv);
      GREP(4, {32, (unsigned)Dv, (unsigned)Hv}, {32, 4, 1});
      enc.set_function(_fn_gdn_gated_rms);
      enc.set_buffer(0, _d_ygdn);
      enc.set_buffer(1, ly.gdn_norm);
      if (noslice) { enc.set_buffer(2, _d_mixqkv, z_off); }
      else { enc.set_buffer(2, _d_zbuf); }
      enc.set_buffer(3, _d_normout);
      enc.set_constant(4, Dv);
      enc.set_constant(5, eps);
      GREP(5, {128, (unsigned)Hv, 1}, {128, 1, 1});
      });   // DUP(DC_GDN_REC)
      // The step's output (_d_ygdn) is spent: the rotated out_proj input
      // lands there (permuted to grouped order where the file says so).
      if (_prism) {
        prism_rows_(enc, _d_normout, 0, _d_ygdn, 0, 1, vald, false,
                    _prism_grouped);
      }
      const SharedBuffer& gin = _prism ? _d_ygdn : _d_normout;
      DUP(DC_GDN, [&] {     // GDN out_proj
      if (_kquant) {
        kqmv_(enc, ly.kqout_t, ly.kqout, _d_normout, 0, _d_radd, 0, vald, H);
        radd(H);
      } else if (_mixed) {
        amv_add(ly.gow, ly.gos, ly.gob, ly.gout_bits, _d_normout, _d_x, _d_x,
                vald, H);
      } else {
        qmv_add(ly.gow, ly.gos, ly.gob, gin, _d_x, _d_x, vald, H,
                _prism ? 0u : kLnGdnOut);
      }
      });   // DUP(DC_GDN out_proj)
    }
    DUP(DC_NORM, [&] { rms(_d_x, 0, ly.post_ln, _d_hn, 0, 1, H); });
    if (_prism) { prism_rows_(enc, _d_hn, 0, _d_hn, 0, 1, H); }
    if (c.is_moe()) {
      // Mixture-of-Experts MLP (decode, M=1). _d_hn = post-attention normed
      // hidden; the helper routes on-GPU and adds the expert mixture + the
      // sigmoid-gated shared expert into the residual _d_x.
      DUP(DC_FFN, [&] {
        encode_moe_mlp_(enc, ly, 1, _d_x, _d_hn, _d_moe_logits, _d_moe_ids,
                        _d_moe_w, _d_moe_act, _d_moe_part, _d_moe_out,
                        _d_moe_ssg, _d_moe_sout, _d_moe_gate);
      });
    } else if (_kquant) {
      // gate + up as two q4_K qmv into _d_sg / _d_up, then SwiGLU + down.
      DUP(DC_FFN, [&] {
        {
          // gate + up independent (shared _d_hn, disjoint _d_sg/_d_up) -> overlap
          // under hybrid; the swiglu below reads both -> barriers at scope end.
          auto _cg = enc.concurrent_scope(decode_hybrid_());
          if (ly.ffn_q4k_aff) {
            amv_g32(ly.gate_aw, ly.gate_as, ly.gate_ab, _d_hn, _d_sg, H,
                    c.ffn_inner);
            amv_g32(ly.up_aw, ly.up_as, ly.up_ab, _d_hn, _d_up, H, c.ffn_inner);
          } else {
            kqmv_(enc, ly.kqgate_t, ly.kqgate, _d_hn, 0, _d_sg, 0, H, c.ffn_inner);
            kqmv_(enc, ly.kqup_t, ly.kqup, _d_hn, 0, _d_up, 0, H, c.ffn_inner);
          }
        }
        enc.set_function(_fn_swiglu);
        enc.set_buffer(0, _d_sg);
        enc.set_buffer(1, _d_up);
        enc.set_buffer(2, _d_sg);
        enc.set_constant(3, c.ffn_inner);
        enc.dispatch({(unsigned)c.ffn_inner, 1, 1}, {256, 1, 1});
      });
      DUP(DC_FFN, [&] {
        kqmv_(enc, ly.kqdown_t, ly.kqdown, _d_sg, 0, _d_radd, 0,
              c.ffn_inner, H);
        radd(H);
      });
    } else if (_mixed) {
      if (ly.mlp_fused) {
        // gate|up fused (both w4) -> ONE swiglu qmv (weights read once, no
        // _d_up round-trip, no standalone swiglu bubble). down keeps its bits.
        if (ks1_can(ly.gus, 4, H, 2 * c.ffn_inner, true)) {
          DUP(DC_FFN, [&] {
            ks1(ly.guw, ly.gus, ly.gub, 4, _d_hn, 0, _d_sg, 0, H,
                2 * c.ffn_inner, nullptr, true);
          });
        } else {
        enc.set_function(_fn_qmv_swiglu);
        enc.set_buffer(0, ly.guw);
        enc.set_buffer(1, ly.gus);
        enc.set_buffer(2, ly.gub);
        enc.set_buffer(3, _d_hn);
        enc.set_buffer(4, _d_sg);
        enc.set_constant(5, H);
        enc.set_constant(6, 2 * c.ffn_inner);
        DUP(DC_FFN, [&] {
          enc.dispatch({32, (unsigned)(c.ffn_inner / 2), 1}, {32, 2, 1});
        });
        }
      } else {
        // De-fused: gate + up as two affine qmv (own bits) into _d_sg / _d_up,
        // then a standalone SwiGLU (the 4 genuinely mixed-bit layers).
        DUP(DC_FFN, [&] {
          {
            // gate/up independent (shared _d_hn read, distinct _d_sg/_d_up
            // writes) -> concurrent. The swiglu below reads both -> barriers
            // after the group. (no-op on a Serial encoder.)
            auto _cg = enc.concurrent_scope(decode_hybrid_());
            amv(ly.guw, ly.gus, ly.gub, ly.gate_bits, _d_hn, _d_sg, 0, H,
                c.ffn_inner);
            amv(ly.uw, ly.us, ly.ub, ly.up_bits, _d_hn, _d_up, 0, H,
                c.ffn_inner);
          }
          enc.set_function(_fn_swiglu);
          enc.set_buffer(0, _d_sg);
          enc.set_buffer(1, _d_up);
          enc.set_buffer(2, _d_sg);
          enc.set_constant(3, c.ffn_inner);
          enc.dispatch({(unsigned)c.ffn_inner, 1, 1}, {256, 1, 1});
        });
      }
      DUP(DC_FFN, [&] {
        amv_add(ly.dw, ly.ds, ly.db, ly.down_bits, _d_sg, _d_x, _d_x,
                c.ffn_inner, H);
      });
    } else if (_dense) {
      // Dense f16: gate + up as two GEMVs into _d_sg / _d_up, SwiGLU, then
      // down GEMV into _d_radd + residual add.
      DUP(DC_FFN, [&] {
        qmv(ly.guw, _vnone, _vnone, _d_hn, 0, _d_sg, H, c.ffn_inner, kLnUp);
        qmv(ly.uw, _vnone, _vnone, _d_hn, 0, _d_up, H, c.ffn_inner, kLnUp);
        enc.set_function(_fn_swiglu);
        enc.set_buffer(0, _d_sg);
        enc.set_buffer(1, _d_up);
        enc.set_buffer(2, _d_sg);
        enc.set_constant(3, c.ffn_inner);
        enc.dispatch({(unsigned)c.ffn_inner, 1, 1}, {256, 1, 1});
      });
      DUP(DC_FFN, [&] {
        qmv(ly.dw, _vnone, _vnone, _d_sg, 0, _d_radd, c.ffn_inner, H,
            kLnDown);
        radd(H);
      });
    } else if (!_prism &&
               loop_nax_(enc, kLnUp, ly.guw, ly.gus, ly.gub, _d_hn, _loop_gu,
                         H, 2 * c.ffn_inner, 1)) {
      // gate|up's interleaved rows on the matrix units, then the SwiGLU,
      // and down (a looped stack, as its verify runs them)
      enc.set_function(_fn_swiglu_inter);
      enc.set_buffer(0, _loop_gu); enc.set_buffer(1, _d_sg);
      const int one = 1;
      enc.set_constant(2, one); enc.set_constant(3, c.ffn_inner);
      enc.dispatch({(unsigned)c.ffn_inner, 1, 1}, {256, 1, 1});
      qmv_add(ly.dw, ly.ds, ly.db, _d_sg, _d_x, _d_x, c.ffn_inner, H,
              kLnDown);
    } else {
      if (ks1_can(ly.gus, c.quant_bits, H, 2 * c.ffn_inner, true)) {
        DUP(DC_FFN, [&] {
          ks1(ly.guw, ly.gus, ly.gub, c.quant_bits, _d_hn, 0, _d_sg, 0, H,
              2 * c.ffn_inner, nullptr, true);
        });
      } else {
      enc.set_function(_fn_qmv_swiglu);
      enc.set_buffer(0, ly.guw);
      enc.set_buffer(1, ly.gus);
      enc.set_buffer(2, ly.gub);
      enc.set_buffer(3, _d_hn);
      enc.set_buffer(4, _d_sg);
      enc.set_constant(5, H);
      enc.set_constant(6, 2 * c.ffn_inner);
      DUP(DC_FFN, [&] {
        enc.dispatch({32, (unsigned)(c.ffn_inner / 2), 1}, {32, 2, 1});
      });
      }
      if (_prism) {
        prism_rows_(enc, _d_sg, 0, _d_sg, 0, 1, c.ffn_inner);
      }
      DUP(DC_FFN, [&] {
        qmv_add(ly.dw, ly.ds, ly.db, _d_sg, _d_x, _d_x, c.ffn_inner, H,
                kLnDown);
      });
    }
  }

  if (raw_stream && !_rs->finish(*stream, enc)) { return; }
  DUP(DC_NORM, [&] { rms(_d_x, 0, _final_ln, _d_hn, 0, 1, H); });
  // MOSS-TTS: the caller (decode_embedding_hidden) consumes _d_hn directly;
  // skip the lm_head (backbone_only models never loaded one).
  if (return_hidden) { return; }
  if (_prism) { prism_rows_(enc, _d_hn, 0, _d_hn, 0, 1, H); }
  if (_kquant) {
    DUP(DC_LMHEAD, [&] {
      kqmv_(enc, lm_head_kqt_(), lm_head_kq_(), _d_hn, 0, _d_logits, 0, H,
            c.vocab);
    });
  } else if (_dense || _dense_embed) {
    DUP(DC_LMHEAD, [&] {
      dense_gemv_(enc, _tied ? _embed_w : _lm_w, _d_hn, 0, _d_logits, 0, H,
                  c.vocab);
    });
  } else {
    // Mixed: lm_head is the (tied) 8-bit embed in OptiQ -> pick the w8 qmv.
    const int lb = _tied ? _embed_bits : _lm_bits;
    const int hb = _mixed ? lb : c.quant_bits;
    if (ks1_can(_tied ? _embed_s : _lm_s, hb, H, c.vocab, false)) {
      DUP(DC_LMHEAD, [&] {
        ks1(_tied ? _embed_w : _lm_w, _tied ? _embed_s : _lm_s,
            _tied ? _embed_b : _lm_b, hb, _d_hn, 0, _d_logits, 0, H, c.vocab,
            nullptr, false);
      });
      return;
    }
    enc.set_function((_mixed && lb == 8) ? _fn_qmv8 : _fn_qmv);
    enc.set_buffer(0, _tied ? _embed_w : _lm_w);
    enc.set_buffer(1, _tied ? _embed_s : _lm_s);
    enc.set_buffer(2, _tied ? _embed_b : _lm_b);
    enc.set_buffer(3, _d_hn);
    enc.set_buffer(4, _d_logits);
    enc.set_constant(5, H);
    enc.set_constant(6, c.vocab);
    DUP(DC_LMHEAD, [&] {
      enc.dispatch({32, (unsigned)(c.vocab / 4), 1}, {32, 2, 1});
    });
  }
}

// ---------------------------------------------------------------------
// Batched (N-branch parallel) decode.
// ---------------------------------------------------------------------
bool
MetalQwenModel::ensure_bscratch_(BScratch& bs, int n)
{
  // One-shot per-machine GEMV ladder probe (no-op after the first call);
  // batched decode is the main _qmv_plan consumer.
  autotune_qmv_ladder_();
  if (bs.n == n && !bs.logits.empty()) { return true; }
  const Config& c = _cfg;
  const int H = c.hidden, qd = c.qd(), kd = c.kd();
  const int Cd = c.gdn_conv_dim, vald = c.value_dim(), Hv = c.gdn_v_heads;
  const int ffn = c.ffn_inner;
  auto f16 = [&](std::size_t e) { return _mc->make_shared_buffer(e * 2); };
  auto i32 = [&](std::size_t e) {
    return _mc->make_shared_buffer(e * sizeof(std::int32_t));
  };
  bs.x      = f16((std::size_t)n * H);
  bs.hn     = f16((std::size_t)n * H);
  bs.qfull  = f16((std::size_t)n * (2 * qd + 2 * kd));
  bs.q3     = f16((std::size_t)n * qd);
  bs.gate3  = f16((std::size_t)n * qd);
  bs.kbuf   = f16((std::size_t)n * kd);
  bs.vbuf   = f16((std::size_t)n * kd);
  bs.at     = f16((std::size_t)n * qd);
  bs.ao     = f16((std::size_t)n * H);
  bs.mixqkv = f16((std::size_t)n * (Cd + vald + 2 * Hv));
  bs.zbuf   = f16((std::size_t)n * vald);
  bs.abuf   = f16((std::size_t)n * Hv);
  bs.bbuf   = f16((std::size_t)n * Hv);
  bs.convout = f16((std::size_t)n * Cd);
  bs.gbuf   = _mc->make_shared_buffer((std::size_t)n * Hv * 4);
  bs.betabuf = _mc->make_shared_buffer((std::size_t)n * Hv * 4);
  bs.ygdn   = f16((std::size_t)n * vald);
  bs.normout = f16((std::size_t)n * vald);
  bs.sg     = f16((std::size_t)n * ffn);
  bs.upb    = f16((std::size_t)n * ffn);   // mixed MLP: de-fused up_proj
  bs.logits = f16((std::size_t)n * c.vocab);
  bs.pgt    = i32((std::size_t)n * _ctx->max_pages() * 3);
  bs.tok_in = i32((std::size_t)n);
  bs.argmax_id = i32((std::size_t)n);
  // Shared-prefix attention partials (f32): O_acc [n, Hq, D]=[n*qd], m/l
  // [n, Hq]=[n*n_heads]. Only used by the head_dim-256 shared-attn path.
  auto f32 = [&](std::size_t e) {
    return _mc->make_shared_buffer(e * sizeof(float));
  };
  bs.shacc = f32((std::size_t)n * qd);
  bs.shm   = f32((std::size_t)n * c.n_heads);
  bs.shl   = f32((std::size_t)n * c.n_heads);
  if (c.is_moe()) {
    // MoE batched scratch (npair = n*top_k). ffn is 0 for MoE so bs.sg/upb
    // above are empty (unused); the helper uses these instead.
    const int E = c.n_experts, K = c.top_k, I = c.moe_inner;
    const std::size_t np = (std::size_t)n * K;
    bs.moe_logits = f16((std::size_t)n * E);
    bs.moe_eid    = i32(np);
    bs.moe_w      = f16(np);
    bs.moe_act    = f16(np * I);
    bs.moe_part   = f16(np * H);
    bs.moe_out    = f16((std::size_t)n * H);
    bs.moe_ssg    = f16((std::size_t)n * c.moe_shared_inner);
    bs.moe_sout   = f16((std::size_t)n * H);
    bs.moe_gate   = f16((std::size_t)n);
  }
  // Zero the whole batched scratch once per (re)size. The GDN decode
  // temporaries are read before they are written -- poisoning zbuf / abuf /
  // convout / gbuf / normout with 0xFF (f16 NaN) changes the decoded tokens,
  // while 0x00 and 0xAA do not -- and metal-compute SUB-ALLOCATES buffers
  // <= 64 KB from a shared heap, so those come back holding whatever the
  // previous tenant left rather than zeros. The big buffers (logits) are
  // direct device allocations and DO arrive zeroed, which is why this never
  // bit: the code silently depends on zero-initialized scratch and only the
  // small buffers can violate it. Off the hot path (only on an N change).
  {
    metal_compute::SharedBuffer* all[] = {
      &bs.x, &bs.hn, &bs.qfull, &bs.q3, &bs.gate3, &bs.kbuf, &bs.vbuf,
      &bs.at, &bs.ao, &bs.mixqkv, &bs.zbuf, &bs.abuf, &bs.bbuf, &bs.convout,
      &bs.gbuf, &bs.betabuf, &bs.ygdn, &bs.normout, &bs.sg, &bs.upb,
      &bs.logits, &bs.pgt, &bs.tok_in, &bs.argmax_id,
      &bs.shacc, &bs.shm, &bs.shl,
      &bs.moe_logits, &bs.moe_eid, &bs.moe_w, &bs.moe_act, &bs.moe_part,
      &bs.moe_out, &bs.moe_ssg, &bs.moe_sout, &bs.moe_gate,
    };
    for (auto* b : all) {
      if (!b->empty()) { std::memset(b->contents(), 0, b->byte_size()); }
    }
  }
  bs.n = n;
  return !bs.logits.empty() && !bs.pgt.empty();
}

// Bench/experiment knob: VPIPE_QMV_BATCH_MAX_ROWS caps the batched-GEMV row
// range (1..kQmvBatchMaxRows=dflt); rows above the cap fall to the steel GEMM.
// Lets qwen_batched_decode_bench measure the GEMV vs GEMM cost at the SAME m
// (the crossover). Unset -> dflt (no behavior change).
static int
qmv_batch_cap_(int dflt)
{
  static const int v = [dflt] {
    if (const char* e = std::getenv("VPIPE_QMV_BATCH_MAX_ROWS")) {
      const int n = std::atoi(e);
      if (n >= 1 && n <= dflt) { return n; }
    }
    return dflt;
  }();
  return v;
}

void
MetalQwenModel::qmv_ladder_defaults_()
{
  // Static per-m plans = the M5-measured ladder, honoring the env gates.
  // The probe below refines them per machine.
  for (int m = 0; m <= kQmvBatchMaxRows; ++m) {
    _qmv_plan[m] = QmvPlan::kTile2;
  }
  if (_qmv4_enabled) {
    _qmv_plan[3] = _qmv_plan[4] = QmvPlan::kXp4;
  }
  if (_qmv_mix56) {
    _qmv_plan[5] = _qmv_plan[6] = QmvPlan::kMix4R;
  }
  if (_qmv8_enabled) {
    _qmv_plan[7] = _qmv_plan[8] = QmvPlan::kXp8;
  }
}

void
MetalQwenModel::autotune_qmv_ladder_()
{
  if (_qmv_plan_probed) { return; }
  _qmv_plan_probed = true;
  // Untuned (Config::autotune): the static ladder, bit-identical per row
  // to any the probe would pick -- the probe moves the time alone.
  if (!_cfg.autotune) { return; }
  // The probe covers the uniform affine-4bit path only (mixed / k-quant /
  // MoE keep the static defaults); VPIPE_QMV_AUTOTUNE=0 opts out.
  if (const char* e = std::getenv("VPIPE_QMV_AUTOTUNE");
      e != nullptr && std::atoi(e) == 0) {
    return;
  }
  if (_mixed || _kquant || _cfg.is_moe() || !_qmv4_enabled
      || !_fn_qmv_batch.valid() || !_fn_qmv_batch4.valid()) {
    return;
  }
  // Time the THREE single-tile per-pass costs -- T2 (MAXM=2), T4 (xp4),
  // T8 (the tall xp tile) -- on REAL gate|up weights cycled across
  // layers, so every dispatch streams a distinct multi-MB slab and stays
  // DRAM-cold whatever this machine's SLC size (the production regime;
  // a single reused matrix would let a big-SLC chip flatter the
  // re-read-heavy plans). Plan costs are additive in tile times (the
  // encoder serializes dispatches; verified within 1% on M5), so these
  // three numbers resolve the whole m=2..8 ladder.
  const int Kk = _cfg.hidden, Nout = 2 * _cfg.ffn_inner;
  if (Kk <= 0 || Nout <= 0) { return; }
  std::vector<const Layer*> pl;
  for (const auto& ly : _layers) {
    if (!ly.guw.empty() && !ly.gus.empty() && !ly.gub.empty()) {
      pl.push_back(&ly);
      if ((int)pl.size() >= 8) { break; }
    }
  }
  if ((int)pl.size() < 2) { return; }
  const bool have8 = _qmv8_enabled && _fn_qmv_batch8_xp.valid();

  // What this session measured for this model's shape before
  // (tuned-answers.h): the helper is unloaded whenever another model
  // needs its memory, and each load probed again. The tiles are named by
  // their pipeline states -- MetalCompute keeps every one it builds for
  // the session, so the address IS the kernel there, env-chosen twins
  // (VPIPE_QMV_XP4) included.
  auto pso_ = [](const metal_compute::ComputeFunction& f) {
    return std::to_string((std::uintptr_t)f.mtl_pso());
  };
  KernelTuningCache* const answers = tuning_cache(_mc);
  const TuneKey key = TuneKey("qwen-qmv-ladder/1")("K", Kk)("N", Nout)
      ("layers", (int)pl.size())("t2", pso_(_fn_qmv_batch))
      ("t4", pso_(_fn_qmv_batch4))
      ("t8", have8 ? pso_(_fn_qmv_batch8_xp) : std::string("-"))
      ("mix56", _qmv_mix56);
  std::vector<int> kept;
  if (find_tuned(answers, key, kept) &&
      kept.size() == (std::size_t)(kQmvBatchMaxRows - 1)) {
    for (int m = 2; m <= kQmvBatchMaxRows; ++m) {
      _qmv_plan[m] = (QmvPlan)kept[(std::size_t)(m - 2)];
    }
    return;
  }
  SharedBuffer px = _mc->make_shared_buffer((std::size_t)8 * Kk * 2);
  SharedBuffer py = _mc->make_shared_buffer((std::size_t)8 * Nout * 2);
  if (px.empty() || py.empty()) { return; }
  std::memset(px.contents(), 0, px.byte_size());

  struct Cand { const metal_compute::ComputeFunction* fn; int m; };
  std::vector<Cand> cands = {{&_fn_qmv_batch, 2}, {&_fn_qmv_batch4, 4}};
  if (have8) { cands.push_back({&_fn_qmv_batch8_xp, 8}); }

  // 3 passes over the layer cycle per bench call: the one-off command-
  // stream commit+wait latency then costs only a few us per dispatch, so
  // it no longer inflates the SHORT tiles (T2) relative to the tall ones
  // (a ~20% bias that mis-ranked multi-tile plans on the first cut).
  const int reps = (int)pl.size() * 3;
  const auto t0 = std::chrono::steady_clock::now();
  auto bench = [&](int i) -> double {
    int li = 0;
    return autotune_time(_mc, reps,
        [&](metal_compute::ComputeEncoder& enc) {
          const Layer& ly = *pl[(std::size_t)(li++) % pl.size()];
          enc.set_function(*cands[(std::size_t)i].fn);
          enc.set_buffer(0, ly.guw); enc.set_buffer(1, ly.gus);
          enc.set_buffer(2, ly.gub);
          enc.set_buffer(3, px); enc.set_buffer(4, py);
          enc.set_constant(5, Kk); enc.set_constant(6, Nout);
          enc.set_constant(7, cands[(std::size_t)i].m);
          enc.dispatch({32, (unsigned)(Nout / 4), 1}, {32, 2, 1});
        });
  };
  std::vector<double> us;
  autotune_vote((int)cands.size(), 3, reps, bench, &us);
  if (us.size() < 2 || us[0] <= 0.0 || us[1] <= 0.0) { return; }
  const double t2 = us[0], t4 = us[1];
  const double t8 = (have8 && us.size() > 2 && us[2] > 0.0) ? us[2] : 1e30;

  // Resolve each m's cheapest plan from the additive tile costs.
  for (int m = 2; m <= kQmvBatchMaxRows; ++m) {
    double best = ((m + 1) / 2) * t2;
    QmvPlan p = QmvPlan::kTile2;
    const double c4 = ((m + 3) / 4) * t4;
    if (c4 < best) { best = c4; p = QmvPlan::kXp4; }
    if (m > 4) {
      const double cmix = t4 + ((m - 3) / 2) * t2;
      if (_qmv_mix56 && cmix < best) { best = cmix; p = QmvPlan::kMix4R; }
    }
    if (m > 2 && have8 && t8 < best) { best = t8; p = QmvPlan::kXp8; }
    _qmv_plan[m] = p;
  }
  {
    std::vector<int> answer;
    for (int m = 2; m <= kQmvBatchMaxRows; ++m) {
      answer.push_back((int)_qmv_plan[m]);
    }
    store_tuned(answers, key, answer);
  }
  const double ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - t0).count();

  static const char* kPlanCh = "24" "8M";   // kTile2,kXp4,kXp8,kMix4R
  char plans[kQmvBatchMaxRows + 2] = {};
  for (int m = 2; m <= kQmvBatchMaxRows; ++m) {
    plans[m - 2] = kPlanCh[(int)_qmv_plan[m]];
  }
  const SessionContextIntf* sess = _mc ? _mc->session() : nullptr;
  if (sess != nullptr) {
    sess->log_debug(fmt(
        "[qwen] qmv-ladder probe {}ms: T2/T4/T8 = {:.0f}/{:.0f}/{} us"
        " -> plans m2..8 [{}] (2=MAXM2 4=xp4 8=xp8 M=mix)",
        (int)(ms + 0.5), t2, t4,
        t8 < 1e29 ? fmt("{:.0f}", us[2])() : std::string("-"), plans));
  }
  if (const char* e = std::getenv("VPIPE_QMV_AUTOTUNE");
      e != nullptr && std::atoi(e) == 2) {
    std::printf("[qmv-ladder] probe %.0fms T2=%.0fus T4=%.0fus T8=%s"
                " -> m2..8 [%s]\n", ms, t2, t4,
                t8 < 1e29 ? fmt("{:.0f}us", us[2])().c_str() : "-", plans);
  }
}

// Profiling only, VPIPE_VERIFY_SKIP=w4,w8,head,gdn,attn,sample,draft,
// ingest,replay: a speculative round with that kind of work left out, so
// what it costs is the round's time with it less the round's without. The
// tokens are garbage then (the ids are clamped so they stay in the vocab).
enum : unsigned {
  kVsW4 = 1, kVsW8 = 2, kVsHead = 4, kVsGdn = 8, kVsAttn = 16,
  kVsSample = 32, kVsDraft = 64, kVsIngest = 128, kVsReplay = 256
};
static unsigned
verify_skip_mask_()
{
  static const unsigned mask = [] {
    const char* e = std::getenv("VPIPE_VERIFY_SKIP");
    if (e == nullptr) { return 0u; }
    const std::string v = std::string(",") + e + ",";
    unsigned m = 0;
    const std::pair<const char*, unsigned> names[] = {
        {",w4,", kVsW4}, {",w8,", kVsW8}, {",head,", kVsHead},
        {",gdn,", kVsGdn}, {",attn,", kVsAttn}, {",sample,", kVsSample},
        {",draft,", kVsDraft}, {",ingest,", kVsIngest},
        {",replay,", kVsReplay}};
    for (const auto& [n, bit] : names) {
      if (v.find(n) != std::string::npos) { m |= bit; }
    }
    return m;
  }();
  return mask;
}
static bool vskip_(unsigned k) { return (verify_skip_mask_() & k) != 0; }
// The multi-row GDN norms fused as decode runs them (qk_norm, gated RMS);
// VPIPE_VERIFY_GDN_FUSE=0 the separate RMS norms and SwiGLU, for an A/B.
static bool
gdn_fuse_()
{
  static const bool on = [] {
    const char* e = std::getenv("VPIPE_VERIFY_GDN_FUSE");
    return e == nullptr || std::atoi(e) != 0;
  }();
  return on;
}

bool
MetalQwenModel::ks_dispatch_(
    ComputeEncoder& enc, int m, const SharedBuffer& w, const SharedBuffer& s,
    const SharedBuffer& b, const SharedBuffer& xin, const SharedBuffer& y,
    int Kk, int Nout, bool swiglu, int bits,
    const SharedBuffer* radd) const
{
  // One tile up to 6 rows, then 4-row tiles: a single 8-row tile holds
  // 32 accumulators a thread and loses the occupancy it was meant to buy.
  const bool on = (_ks_scope == KsScope::kVerify && _ks_verify)
                  || (_ks_scope == KsScope::kBatched && _ks_batched);
  if (!on || m < 1 || (Nout % 4) != 0 || (Kk % 64) != 0) {
    return false;
  }
  if (bits != 4 && bits != 8) { return false; }
  if (bits == 8 && swiglu) { return false; }
  // One row (a round of the anchor alone: MTP's first): decode's own
  // one-row tile, the residual folded as decode folds it, so the row is
  // decode's byte for byte. Its GDN state carries into every later round.
  // Not here when decode runs qmv_fast (VPIPE_QWEN_DECODE_KS=0).
  if (m == 1) {
    if (!_decode_ks) { return false; }
    enc.set_function(swiglu ? _fn_ks1_swiglu
                            : _fn_ks1[radd != nullptr][bits == 8 ? 1 : 0]);
  } else {
    if (bits == 8 && !_ks8_loaded) { return false; }
    if (radd != nullptr && (swiglu || !_ks_add_loaded)) { return false; }
  }
  const int tr = m <= 4 ? m : (m <= 6 ? 6 : (_ks_tall ? 8 : 4));
  if (m > 1) {
    enc.set_function(
        radd != nullptr ? (bits == 8 ? _fn_qmv8_ks_add[tr]
                                     : _fn_qmv_ks_add[tr])
        : bits == 8 ? _fn_qmv8_ks[tr]
        : (swiglu ? _fn_qmv_ks_swiglu[tr] : _fn_qmv_ks[tr]));
  }
  enc.set_buffer(0, w); enc.set_buffer(1, s); enc.set_buffer(2, b);
  enc.set_buffer(3, xin); enc.set_buffer(4, y);
  enc.set_constant(5, Kk); enc.set_constant(6, Nout);
  enc.set_constant(7, m);
  if (radd != nullptr) { enc.set_buffer(8, *radd); }
  enc.dispatch({64u, (unsigned)(Nout / 4), (unsigned)((m + tr - 1) / tr)},
               {64u, 1u, 1u});
  ++_ks_dispatches;
  return true;
}

void
MetalQwenModel::qmm_auto_(
    ComputeEncoder& enc, int m, const SharedBuffer& w, const SharedBuffer& s,
    const SharedBuffer& b, const SharedBuffer& xin, const SharedBuffer& y,
    int Kk, int Nout)
{
  if (_ks_scope == KsScope::kVerify && verify_skip_mask_() != 0
      && vskip_(_vs_head ? kVsHead : kVsW4)) {
    return;
  }
  // 2..kQmvBatchMaxRows: batched GEMV (weights read once per tile row set;
  // MAXM=2 -> grid.z tiles ceil(m/2)). Decode is DRAM-bound on the weight
  // read, so this beats the steel GEMM (compute-tiled for prefill) until m
  // is large enough that the steel matrix cores win. The per-m PLAN
  // (which tile kernels, homogeneous or mixed) comes from _qmv_plan --
  // static defaults = the M5-measured ladder, refined per machine by the
  // load-time probe (autotune_qmv_ladder_). Every tile kernel is
  // bit-identical per row, so the plan is a pure perf choice
  // (token-exact regardless). The split-K tiles are the exception and
  // go first where the caller allows them (ks_dispatch_, _ks_verify) --
  // a single row too, on decode's one-row tile.
  const int cap = qmv_batch_cap_(kQmvBatchMaxRows);
  if (m <= cap && ks_dispatch_(enc, m, w, s, b, xin, y, Kk, Nout, false)) {
    return;
  }
  if (m > 1 && m <= cap && _fn_qmv_batch.valid()) {
    auto tile = [&](const metal_compute::ComputeFunction& fn,
                    std::size_t row0, int rows,
                    unsigned tiles) {
      enc.set_function(fn);
      enc.set_buffer(0, w); enc.set_buffer(1, s); enc.set_buffer(2, b);
      enc.set_buffer(3, xin, row0 * (std::size_t)Kk * 2);
      enc.set_buffer(4, y, row0 * (std::size_t)Nout * 2);
      enc.set_constant(5, Kk); enc.set_constant(6, Nout);
      enc.set_constant(7, rows);
      enc.dispatch({32, (unsigned)(Nout / 4), tiles}, {32, 2, 1});
    };
    switch (_qmv_plan[m]) {
      case QmvPlan::kXp8:
        if (_qmv8_enabled && _fn_qmv_batch8_xp.valid()) {
          tile(_fn_qmv_batch8_xp, 0, m, (unsigned)((m + 7) / 8));
          return;
        }
        break;
      case QmvPlan::kMix4R:
        if (_qmv4_enabled && _fn_qmv_batch4.valid() && m > 4) {
          tile(_fn_qmv_batch4, 0, 4, 1);
          tile(_fn_qmv_batch, 4, m - 4, (unsigned)((m - 3) / 2));
          return;
        }
        break;
      case QmvPlan::kXp4:
        if (_qmv4_enabled && _fn_qmv_batch4.valid()) {
          tile(_fn_qmv_batch4, 0, m, (unsigned)((m + 3) / 4));
          return;
        }
        break;
      case QmvPlan::kTile2:
        break;
    }
    tile(_fn_qmv_batch, 0, m, (unsigned)((m + 1) / 2));
    return;
  }
  if (m == 1) {
    enc.set_function(_fn_qmv);
    enc.set_buffer(0, w); enc.set_buffer(1, s); enc.set_buffer(2, b);
    enc.set_buffer(3, xin); enc.set_buffer(4, y);
    enc.set_constant(5, Kk); enc.set_constant(6, Nout);
    enc.dispatch({32, (unsigned)(Nout / 4), 1}, {32, 2, 1});
    return;
  }
  // m == 0 shouldn't happen; large m (or 8-bit, no batched-GEMV) -> steel.
  enc.set_function(_fn_qmm);
  enc.set_buffer(0, w); enc.set_buffer(1, s); enc.set_buffer(2, b);
  enc.set_buffer(3, xin); enc.set_buffer(4, y);
  enc.set_constant(5, Kk); enc.set_constant(6, Nout); enc.set_constant(7, m);
  enc.dispatch({(unsigned)(((Nout + 31) / 32) * 32),
               (unsigned)(((m + 31) / 32) * 2), 2}, {32, 2, 2});
}

void
MetalQwenModel::qmm_auto_swiglu_(
    ComputeEncoder& enc, int m, const SharedBuffer& w, const SharedBuffer& s,
    const SharedBuffer& b, const SharedBuffer& xin, const SharedBuffer& y,
    int Kk, int Nout)
{
  if (_ks_scope == KsScope::kVerify && verify_skip_mask_() != 0
      && vskip_(kVsW4)) {
    return;
  }
  const unsigned gy = (unsigned)(Nout / 4);   // == ffn/2 (fused width 2*ffn)
  const int cap = qmv_batch_cap_(kQmvBatchMaxRows);
  if (m <= cap && ks_dispatch_(enc, m, w, s, b, xin, y, Kk, Nout, true)) {
    return;
  }
  if (m > 1 && m <= cap && _fn_qmv_batch_swiglu.valid()) {
    // Same probed per-m plan as qmm_auto_ (identical weight stream +
    // tile costs; the silu epilogue is noise), on the swiglu twins.
    // y rows stride Nout/2 (the halved fused output).
    auto tile = [&](const metal_compute::ComputeFunction& fn,
                    std::size_t row0, int rows, unsigned tiles) {
      enc.set_function(fn);
      enc.set_buffer(0, w); enc.set_buffer(1, s); enc.set_buffer(2, b);
      enc.set_buffer(3, xin, row0 * (std::size_t)Kk * 2);
      enc.set_buffer(4, y, row0 * (std::size_t)(Nout / 2) * 2);
      enc.set_constant(5, Kk); enc.set_constant(6, Nout);
      enc.set_constant(7, rows);
      enc.dispatch({32, gy, tiles}, {32, 2, 1});
    };
    switch (_qmv_plan[m]) {
      case QmvPlan::kXp8:
        if (_qmv8_enabled && _fn_qmv_batch8_xp_swiglu.valid()) {
          tile(_fn_qmv_batch8_xp_swiglu, 0, m, (unsigned)((m + 7) / 8));
          return;
        }
        break;
      case QmvPlan::kMix4R:
        if (_qmv4_enabled && _fn_qmv_batch4_swiglu.valid() && m > 4) {
          tile(_fn_qmv_batch4_swiglu, 0, 4, 1);
          tile(_fn_qmv_batch_swiglu, 4, m - 4, (unsigned)((m - 3) / 2));
          return;
        }
        break;
      case QmvPlan::kXp4:
        if (_qmv4_enabled && _fn_qmv_batch4_swiglu.valid()) {
          tile(_fn_qmv_batch4_swiglu, 0, m, (unsigned)((m + 3) / 4));
          return;
        }
        break;
      case QmvPlan::kTile2:
        break;
    }
    tile(_fn_qmv_batch_swiglu, 0, m, (unsigned)((m + 1) / 2));
    return;
  }
  if (m == 1) {
    enc.set_function(_fn_qmv_swiglu);
    enc.set_buffer(0, w); enc.set_buffer(1, s); enc.set_buffer(2, b);
    enc.set_buffer(3, xin); enc.set_buffer(4, y);
    enc.set_constant(5, Kk); enc.set_constant(6, Nout);
    enc.dispatch({32, gy, 1}, {32, 2, 1});
    return;
  }
  enc.set_function(_fn_qmm_swiglu);
  enc.set_buffer(0, w); enc.set_buffer(1, s); enc.set_buffer(2, b);
  enc.set_buffer(3, xin); enc.set_buffer(4, y);
  enc.set_constant(5, Kk); enc.set_constant(6, Nout); enc.set_constant(7, m);
  enc.dispatch({(unsigned)(((Nout + 31) / 32) * 32),
               (unsigned)(((m + 31) / 32) * 2), 2}, {32, 2, 2});
}

bool
MetalQwenModel::setup_handshake_(std::string* /*err*/)
{
  // VPIPE_QWEN_HANDSHAKE=0: a commit and wait a layer (an A/B)
  const char* e = std::getenv("VPIPE_QWEN_HANDSHAKE");
  if (e != nullptr && std::atoi(e) == 0) { return false; }
  const std::uint32_t sp = host_handshake::probe(_mc);
  if (sp == 0 || !_fn_copy.valid()) { return false; }
  _fn_xhs = _mc->load_library(host_handshake::kLibrary)
                .function(host_handshake::kIo);
  const Config& c = _cfg;
  // out: the picks and the next layer's router logits (two a word); in:
  // the slots; each with its checksum
  const std::size_t np = (std::size_t)kXhsRows * c.top_k;
  const std::size_t na = ((std::size_t)kXhsRows * c.n_experts + 1) / 2;
  _xhs_f = _mc->make_shared_buffer(host_handshake::kControlBytes);
  _xhs_bo = _mc->make_shared_buffer((np + na + 1) * 4);
  _xhs_bi = _mc->make_shared_buffer((np + 1) * 4);
  _xhs_x0 = _mc->make_shared_buffer((std::size_t)kXhsRows * c.hidden * 2);
  if (!_fn_xhs.valid() || _xhs_f.empty() || _xhs_bo.empty() ||
      _xhs_bi.empty() || _xhs_x0.empty()) {
    return false;
  }
  std::memset(_xhs_f.contents(), 0, host_handshake::kControlBytes);
  _xhs_beat = std::make_unique<host_handshake::Heartbeat>(
      static_cast<std::uint32_t*>(_xhs_f.contents()));
  _xhs_spins = sp;
  _xhs_ok = true;
  return true;
}

MetalQwenModel::XhsRun::~XhsRun()
{
  if (open && m != nullptr) { m->xhs_abandon_(*this); }
}

bool
MetalQwenModel::xhs_begin_(XhsRun& r, int rows)
{
  if (!_xhs_ok || _xc == nullptr || _xhs_redo || _xhs_run != nullptr ||
      rows < 1 || rows > kXhsRows) {
    return false;
  }
  // the GPU reads them from the next commit on
  auto* hw = static_cast<std::uint32_t*>(_xhs_f.contents());
  for (int k : {host_handshake::kPosted, host_handshake::kAnswered,
                host_handshake::kGaveUp, host_handshake::kAcked}) {
    std::atomic_ref<std::uint32_t>(hw[k]).store(0, std::memory_order_relaxed);
  }
  r.m = this;
  r.open = true;
  _xhs_run = &r;
  _xhs_beat->set(true);
  return true;
}

void
MetalQwenModel::xhs_turn_(ComputeEncoder& enc, int Lx, int M, int aw,
                          const SharedBuffer& eid)
{
  const Config& c = _cfg;
  XhsRun& r = *_xhs_run;
  const std::uint32_t np = (std::uint32_t)(M * c.top_k);
  const std::uint32_t na =
      aw > 0 ? (std::uint32_t)((M * c.n_experts + 1) / 2) : 0u;
  const std::uint32_t seq = (std::uint32_t)r.turns.size() + 1;
  // the picks (and the next layer's logits) out, the slots back over the
  // picks: only the expert kernels read the ids after this
  enc.set_function(_fn_xhs);
  enc.set_buffer(0, _xhs_f);
  enc.set_buffer(1, eid);
  enc.set_buffer(2, na > 0 ? _x_pred_logits : eid);
  enc.set_buffer(3, eid);
  enc.set_buffer(4, _xhs_bo);
  enc.set_buffer(5, _xhs_bi);
  enc.set_buffer(6, eid);
  enc.set_buffer(7, eid);
  enc.set_buffer(8, eid);
  const std::uint32_t nv[4] = {np, na, 0u, seq};
  const std::uint32_t mv[4] = {np, 0u, 0u, _xhs_spins};
  enc.set_constant_bytes(9, nv, sizeof nv);
  enc.set_constant_bytes(10, mv, sizeof mv);
  enc.dispatch({256, 1, 1}, {256, 1, 1});
  r.turns.push_back({Lx, M, aw, seq});
  // the layer's buffer goes now; the host answers at most kXhsAhead turns
  // behind what it has encoded
  if (!metal_compute::CommandStream::commit_and_reopen(enc)) {
    // not committed: nothing may wait for it (every wait passes), and the
    // forward is redone
    r.lost = true;
    std::atomic_ref<std::uint32_t>(
        static_cast<std::uint32_t*>(_xhs_f.contents())
            [host_handshake::kAnswered])
        .store(~0u, std::memory_order_release);
    return;
  }
  if (r.turns.size() > kXhsAhead) {
    xhs_serve_(r, r.turns.size() - kXhsAhead);
  }
}

void
MetalQwenModel::xhs_serve_(XhsRun& r, std::size_t upto)
{
  using Clk = std::chrono::steady_clock;
  const Config& c = _cfg;
  auto* hw = static_cast<std::uint32_t*>(_xhs_f.contents());
  auto word = [hw](int k) { return std::atomic_ref<std::uint32_t>(hw[k]); };
  auto lose = [&] {
    r.lost = true;
    word(host_handshake::kAnswered).store(~0u, std::memory_order_release);
  };
  while (r.served < upto && !r.lost) {
    const XhsTurn& t = r.turns[r.served];
    const auto t0 = Clk::now();
    while (word(host_handshake::kPosted).load(std::memory_order_acquire) <
           t.seq) {
      if (word(host_handshake::kGaveUp).load(std::memory_order_relaxed) !=
              0 ||
          Clk::now() - t0 > std::chrono::seconds(30)) {
        lose();
        return;
      }
    }
    const bool drop =
        (int)r.served == _xhs_drop ||
        (_xhs_drop_every > 0 &&
         ++_xhs_turns % (std::uint64_t)_xhs_drop_every == 0);
    if (drop) {
      // debug: this turn abandoned, as by a host that is gone
      _xhs_drop = -1;
      word(host_handshake::kGaveUp).store(1, std::memory_order_relaxed);
      lose();
      return;
    }
    // the GPU's words, once their checksum holds (they may land after the
    // post that announces them)
    const std::uint32_t np = (std::uint32_t)(t.M * c.top_k);
    const std::uint32_t na =
        t.aw > 0 ? (std::uint32_t)((t.M * c.n_experts + 1) / 2) : 0u;
    const auto* bw = static_cast<const std::uint32_t*>(_xhs_bo.contents());
    const auto t1 = Clk::now();
    while (host_handshake::sum(bw, np + na, t.seq) !=
           host_handshake::load_now(bw[np + na])) {
      if (word(host_handshake::kGaveUp).load(std::memory_order_relaxed) !=
              0 ||
          Clk::now() - t1 > std::chrono::seconds(1)) {
        lose();
        return;
      }
    }
    auto* bi = static_cast<std::uint32_t*>(_xhs_bi.contents());
    x_resolve_(t.L, t.M, t.aw, reinterpret_cast<const std::int32_t*>(bw),
               na > 0 ? reinterpret_cast<const std::uint16_t*>(bw + np)
                      : nullptr,
               reinterpret_cast<std::int32_t*>(bi), std::string());
    bi[np] = host_handshake::sum(bi, np, t.seq);
    word(host_handshake::kAnswered).store(t.seq, std::memory_order_release);
    ++r.served;
  }
}

bool
MetalQwenModel::xhs_end_(XhsRun& r)
{
  if (!r.open) { return true; }
  using Clk = std::chrono::steady_clock;
  auto* hw = static_cast<std::uint32_t*>(_xhs_f.contents());
  auto word = [hw](int k) { return std::atomic_ref<std::uint32_t>(hw[k]); };
  xhs_serve_(r, r.turns.size());
  bool ok = !r.lost;
  if (ok && !r.turns.empty()) {
    // the GPU's word that it took the last answer: a give-up before it is
    // in word kGaveUp by then
    const std::uint32_t last = r.turns.back().seq;
    const auto t0 = Clk::now();
    while (word(host_handshake::kAcked).load(std::memory_order_acquire) <
           last) {
      if (word(host_handshake::kGaveUp).load(std::memory_order_relaxed) !=
              0 ||
          Clk::now() - t0 > std::chrono::seconds(30)) {
        ok = false;
        break;
      }
    }
  }
  ok = ok &&
       word(host_handshake::kGaveUp).load(std::memory_order_acquire) == 0;
  if (!ok) {
    word(host_handshake::kAnswered).store(~0u, std::memory_order_release);
  }
  _xhs_beat->set(false);
  _xhs_run = nullptr;
  r.open = false;
  return ok;
}

void
MetalQwenModel::xhs_abandon_(XhsRun& r)
{
  std::atomic_ref<std::uint32_t>(
      static_cast<std::uint32_t*>(_xhs_f.contents())
          [host_handshake::kAnswered])
      .store(~0u, std::memory_order_release);
  _xhs_beat->set(false);
  if (_xhs_run == &r) { _xhs_run = nullptr; }
  r.open = false;
}

int
MetalQwenModel::xhs_ring_(ContextManager& cx, ContextId cid)
{
  for (int L = 0; L < cx.spec().n_layers; ++L) {
    const SharedBuffer* rd = cx.ssm_read(cid, L);
    if (rd == nullptr) { continue; }
    // the first linear layer says it for every one
    if (rd != cx.ssm_write(cid, L)) { return 0; }
    if (!cx.gdn_ring_begin(cid, 2)) { return -1; }
    return cx.ssm_read(cid, L) != cx.ssm_write(cid, L) ? 1 : -1;
  }
  return 0;
}

void
MetalQwenModel::xhs_ring_off_(ContextManager& cx, ContextId cid, bool keep)
{
  if (keep) { cx.gdn_ring_advance(cid); }
  cx.gdn_ring_end(cid);
}

void
MetalQwenModel::xhs_rows_(ComputeEncoder& enc, const SharedBuffer& x,
                          int rows, bool restore)
{
  const int N = rows * _cfg.hidden;
  enc.set_function(_fn_copy);
  enc.set_buffer(0, restore ? _xhs_x0 : x);
  enc.set_buffer(1, restore ? x : _xhs_x0);
  enc.set_constant(2, 0);
  enc.set_constant(3, N);
  enc.dispatch({(unsigned)N, 1, 1}, {256, 1, 1});
}

void
MetalQwenModel::x_resolve_(int Lx, int M, int aw, const std::int32_t* ids,
                           const std::uint16_t* pred, std::int32_t* slots,
                           std::string why)
{
  const Config& c = _cfg;
  const int E = c.n_experts, np = M * c.top_k;
  MoeExpertCache::Ahead ah;
  if (why.empty() && pred != nullptr && aw > 0) {
    // Rank by logit (the softmax keeps the order): each row's first `aw`,
    // interleaved, each expert once.
    std::vector<float> v((std::size_t)E);
    _x_ord.resize((std::size_t)E);
    int na = 0;
    std::vector<std::int32_t> top((std::size_t)M * aw);
    for (int t = 0; t < M; ++t) {
      for (int e = 0; e < E; ++e) {
        const std::uint16_t u = pred[(std::size_t)t * E + (std::size_t)e];
        if (c.use_bf16) {
          v[(std::size_t)e] = bf16_to_f32_(u);
        } else {
          _Float16 h;
          std::memcpy(&h, &u, 2);
          v[(std::size_t)e] = (float)h;
        }
      }
      for (int e = 0; e < E; ++e) { _x_ord[(std::size_t)e] = e; }
      std::partial_sort(_x_ord.begin(), _x_ord.begin() + aw, _x_ord.end(),
                        [&](std::int32_t a, std::int32_t b) {
        return v[(std::size_t)a] > v[(std::size_t)b];
      });
      for (int k = 0; k < aw; ++k) {
        top[(std::size_t)k * M + (std::size_t)t] = _x_ord[(std::size_t)k];
      }
    }
    for (const std::int32_t e : top) {
      if (std::find(_x_rank.begin(), _x_rank.begin() + na, e) ==
          _x_rank.begin() + na) {
        _x_rank[(std::size_t)na++] = e;
      }
    }
    ah = {Lx + 1, _x_rank.data(), na};
  }
  if (!why.empty() ||
      !_xc->resolve(Lx, ids, np, M, slots, &why,
                    ah.layer >= 0 ? &ah : nullptr)) {
    if (!_xc_failed) {
      _xc_failed = true;
      if (const SessionContextIntf* s = _mc->session()) {
        s->error(fmt("[qwen] the routed-expert cache failed at layer {}: "
                     "{} -- this output is wrong", Lx, why));
      }
    }
    std::fill(slots, slots + np, 0);     // in bounds, at least
  }
}

// Mixture-of-Experts MLP for M rows (Qwen3.5-MoE). Shared by serial decode
// (M=1), prefill / multimodal (M=n), and batched multi-branch decode (M=N).
// The most rows one encode_moe_mlp_ call runs as decode rows (each row's
// values those of the row alone): 16 where a GGUF layer's experts take the
// fused launches (each pair, each shared row a threadgroup column of its
// own, so the rows beside it change nothing), else 8. DECODE ROWS ONLY
// (_moe_drows, set by forward_hc_ around a batched forward's runs): a
// prefill piece of 9..16 rows keeps the prefill's kernels.
// VPIPE_QWEN_MOE_ROWS16=0 keeps 8 (an A/B).
int
MetalQwenModel::moe_rows_at_once_(const Layer& ly) const
{
  static const bool kRows16 = [] {
    const char* e = std::getenv("VPIPE_QWEN_MOE_ROWS16");
    return e == nullptr || std::atoi(e) != 0;
  }();
  static const bool kMoeFused = [] {
    const char* e = std::getenv("VPIPE_QWEN_MOE_FUSED");
    return e == nullptr || std::atoi(e) != 0;
  }();
  if (!_moe_drows || !kRows16 || !kMoeFused || !_cfg.hc() || !_x_native ||
      ly.se_bits != 8 || ly.sd_bits != 8 || ly.segs.empty() ||
      _cfg.top_k > 15 || _cfg.hidden % 32 != 0 || _cfg.moe_inner % 32 != 0 ||
      _cfg.moe_shared_inner % 32 != 0) {
    return 8;
  }
  const int Lx = _hc_mtp != nullptr && &ly == &_hc_mtp->ly
                     ? _cfg.n_layers
                     : (int)(&ly - _layers.data());
  if ((std::size_t)Lx >= _x_types.size()) { return 8; }
  const auto& xt = _x_types[(std::size_t)Lx];
  return _xn_fused.count(xt[0] | (xt[1] << 8) | (xt[2] << 16)) > 0 ? 16 : 8;
}

// hn = post-attention normed hidden [M,H]; x = residual stream [M,H] updated
// in place. Pairs are [row*top_k + slot]; routing runs on-GPU (no readback).
void
MetalQwenModel::encode_moe_mlp_(
    ComputeEncoder& enc, const Layer& ly, int M, const SharedBuffer& x,
    const SharedBuffer& hn, const SharedBuffer& logits, const SharedBuffer& eid,
    const SharedBuffer& w, const SharedBuffer& act, const SharedBuffer& part,
    const SharedBuffer& moe_out, const SharedBuffer& ssg,
    const SharedBuffer& sout, const SharedBuffer& gate, const MoeGrouped* grp)
{
  const Config& c = _cfg;
  const int H = c.hidden, E = c.n_experts, K = c.top_k, I = c.moe_inner;
  const int Sh = c.moe_shared_inner, np = M * K;
  // The grouped (sorted-segment) expert kernels come in single-width flavors
  // only, so a mixed-width layer takes the pair-batched form -- which serves
  // prefill as well as decode, just without the grouped weight-reuse win.
  if (ly.moe_split) { grp = nullptr; }
  // A GGUF's own blocks: the pairs one by one, or a prefill's 32-row
  // sorted tiles (the steel grouping); the small-tile grouping by pair.
  if (_x_native && grp != nullptr && (!grp->steel || grp->maxm != 32)) {
    grp = nullptr;
  }
  auto ifill = [&](const SharedBuffer& b, int val, int nb) {
    enc.set_function(_fn_moe_ifill);
    enc.set_buffer(0, b); enc.set_constant(1, val); enc.set_constant(2, nb);
    enc.dispatch({(unsigned)nb, 1, 1}, {256, 1, 1});
  };
  // Bind a weight/scales/biases affine triple to buffers 0/1/2.
  auto sb012 = [&](const SharedBuffer& wb, const SharedBuffer& sb,
                   const SharedBuffer& bb) {
    enc.set_buffer(0, wb); enc.set_buffer(1, sb); enc.set_buffer(2, bb);
  };
  // router logits[M, E] = hn @ rgw^T  (qmv for M=1, steel GEMM for M>1; dense
  // f16 raw-HF MoE uses dense_gemv/gemm -- the rest of the routing/combine
  // pipeline below is weight-free and identical to the affine path). A
  // router stored unquantized beside affine experts (Qwen3.8-Flash-Next's
  // bf16 mlp.gate) takes the dense route too: requantizing it would move
  // routing decisions.
  // A hyper-connection model's few rows (a speculative verify) are each
  // computed as a decode step computes its one -- the router, the shared
  // expert -- so the verify keeps the plain decode's tokens exactly: in
  // ONE dispatch, a row a threadgroup column (grid.x = 32 * M), not one
  // dispatch a row (each a GEMV's latency: ~17 us the router's).
  const bool rowwise = _cfg.hc() && M > 1 && M <= moe_rows_at_once_(ly);
  // ROUTED EXPERTS IN A CACHE: the layer's index there (the MTP head's is
  // the cache's layer past the model's own). With every expert in place
  // (_x_ident) the pools are bound at the layer's slots and nothing is
  // resolved: `xs` is the cache that resolves, `xp` the pools in use.
  const bool xp = _xc != nullptr;
  const bool xs = xp && !_x_ident;
  const int Lx = _hc_mtp != nullptr && &ly == &_hc_mtp->ly
                     ? c.n_layers
                     : (int)(&ly - _layers.data());
  // READ AHEAD (a decode step, and a hyper-connection model's verify of a
  // few rows): the NEXT layer's router over this layer's input -- the
  // residual stream moves little between layers -- ranks what that layer
  // will pick, and the cache reads the likeliest it does not hold while
  // the GPU runs this one; a verify's rows as many for each, the rows'
  // firsts, then their seconds, ... (DeepSeek-V4.1's rule).
  // VPIPE_QWEN_AHEAD_ROWS=1 reads ahead for a decode step alone (an A/B).
  const int arows = c.hc() ? x_ahead_rows_() : 1;
  const int aw = xs && M <= arows ? std::min(_xc->ahead_width(), _x_ahead)
                                  : 0;
  const Layer* nx = aw > 0 && Lx + 1 < c.n_layers
                        ? &_layers[(std::size_t)Lx + 1]
                        : nullptr;
  if (nx != nullptr && nx->rgw.empty()) { nx = nullptr; }
  if (nx != nullptr) {
    if ((_dense || nx->rgs.empty()) && M == 1) {
      dense_gemv_(enc, nx->rgw, hn, 0, _x_pred_logits, 0, H, E);
    } else if (_dense || nx->rgs.empty()) {
      enc.set_function(_fn_hc_dense_gemv_rows);
      enc.set_buffer(0, hn); enc.set_buffer(1, nx->rgw);
      enc.set_buffer(2, _x_pred_logits);
      enc.set_constant(3, H); enc.set_constant(4, E);
      enc.dispatch({32u * (unsigned)M, (unsigned)(((E + 7) / 8) * 2), 1},
                   {32, 2, 1});
    } else {
      enc.set_function(nx->r_bits == 8 ? _fn_qmv8 : _fn_qmv);
      sb012(nx->rgw, nx->rgs, nx->rgb);
      enc.set_buffer(3, hn); enc.set_buffer(4, _x_pred_logits);
      enc.set_constant(5, H); enc.set_constant(6, E);
      enc.dispatch({32u * (unsigned)M, (unsigned)(E / 4), 1}, {32, 2, 1});
    }
  }
  if (_dense || ly.rgs.empty()) {
    if (M == 1) {
      dense_gemv_(enc, ly.rgw, hn, 0, logits, 0, H, E);
    } else if (rowwise) {
      enc.set_function(_fn_hc_dense_gemv_rows);
      enc.set_buffer(0, hn); enc.set_buffer(1, ly.rgw);
      enc.set_buffer(2, logits);
      enc.set_constant(3, H); enc.set_constant(4, E);
      enc.dispatch({32u * (unsigned)M, (unsigned)(((E + 7) / 8) * 2), 1},
                   {32, 2, 1});
    } else {
      dense_gemm_(enc, ly.rgw, hn, logits, H, E, M);
    }
  } else if (M == 1 || rowwise) {
    // Router width from the tensor, not assumed: every pack so far keeps it
    // w8, but a w4 router would otherwise be read at the wrong stride. A
    // verify's rows are the one-row GEMV's, a row from tid.x (MLX's 4-bit
    // packs of Qwen3.8-Flash-Next store the router w8).
    enc.set_function(ly.r_bits == 8 ? _fn_qmv8 : _fn_qmv);
    sb012(ly.rgw, ly.rgs, ly.rgb);
    enc.set_buffer(3, hn); enc.set_buffer(4, logits);
    enc.set_constant(5, H); enc.set_constant(6, E);
    enc.dispatch({32u * (unsigned)M, (unsigned)(E / 4), 1}, {32, 2, 1});
  } else {
    enc.set_function(ly.r_bits == 8 ? _fn_qmm8 : _fn_qmm);
    sb012(ly.rgw, ly.rgs, ly.rgb);
    enc.set_buffer(3, hn); enc.set_buffer(4, logits);
    enc.set_constant(5, H); enc.set_constant(6, E); enc.set_constant(7, M);
    enc.dispatch({(unsigned)(((E + 31) / 32) * 32),
                 (unsigned)(((M + 31) / 32) * 2), 2}, {32, 2, 2});
  }
  // per-row route -> pair_eid[np], pair_w[np]
  enc.set_function(_fn_moe_route);
  enc.set_buffer(0, logits); enc.set_buffer(1, eid); enc.set_buffer(2, w);
  enc.set_constant(3, E); enc.set_constant(4, K);
  enc.set_constant(5, c.moe_norm_topk ? 1 : 0);
  enc.dispatch({32, 1, (unsigned)M}, {32, 1, 1});
  // ROUTED EXPERTS IN A CACHE (Config::expert_cache_bytes): the routes
  // just computed are read back, the experts they name that are not cached
  // are read from disk, and every pair's id becomes the SLOT holding its
  // expert -- in place, since only the expert kernels read the ids. The
  // dispatches below bind the cache's pools where a resident model binds
  // the layer's slabs (the same layout, slot for expert), and the grouped
  // sort counts slots.
  // The turn: inside the running command buffers where the forward took
  // the handshake (xhs_turn_; a turn carries at most kXhsRows rows, and a
  // section profile's marks wait anyway), else a commit and wait here.
  if (xs) {
    const int awn = nx != nullptr ? aw : 0;
    if (_xhs_run != nullptr && M <= kXhsRows && _moe_prof == nullptr) {
      xhs_turn_(enc, Lx, M, awn, eid);
    } else {
      std::string why;
      auto* ids = static_cast<std::int32_t*>(eid.contents());
      const bool synced =
          metal_compute::CommandStream::sync_and_reopen(enc, &why);
      if (!synced && why.empty()) { why = "the encoder cannot sync"; }
      x_resolve_(Lx, M, awn, ids,
                 awn > 0 ? static_cast<const std::uint16_t*>(
                               _x_pred_logits.contents())
                         : nullptr,
                 ids, synced ? std::string() : why);
    }
  }
  // The matrix-core routes (the routed experts' NAX twins, the shared
  // expert's matmul2d) unless VPIPE_QWEN_MOE_NAX=0 asks for steel.
  const bool nax_on = _moe_nax && [] {
    const char* e = std::getenv("VPIPE_QWEN_MOE_NAX");
    return e == nullptr || std::atoi(e) != 0;
  }();
  // (Unquantized experts: two parts a slot, the split gate|up and down,
  // and no scales or biases -- the empty buffers bind nothing.)
  const SharedBuffer kNone;
  auto xpool = [&](int k) -> const SharedBuffer& {
    return _x_ident ? _x_views[(std::size_t)Lx * _xc->parts() + k]
                    : _xc->pool(k);
  };
  const bool xd = xp && _x_dense;
  const SharedBuffer& XGW = xp ? xpool(0) : ly.eguw;
  const SharedBuffer& XGS = xd ? kNone : xp ? xpool(1) : ly.egus;
  const SharedBuffer& XGB =
      xd ? kNone : xp && !_fp8_experts ? xpool(2) : ly.egub;
  const SharedBuffer& XDW =
      xd ? xpool(1) : xp ? xpool(_fp8_experts ? 2 : 3) : ly.edw;
  const SharedBuffer& XDS =
      xd ? kNone : xp ? xpool(_fp8_experts ? 3 : 4) : ly.eds;
  const SharedBuffer& XDB =
      xd ? kNone : xp && !_fp8_experts ? xpool(5) : ly.edb;
  const int Ex = xs ? _xc->slots() : E;
  // The routed experts' kernels at their format (width, group). Every
  // layer's was added to the table as it was built; a width the table has
  // no entry for read as 4-bit, as it always did.
  const ExpertFns* xf_up = expert_fns_(ly.eg_bits, ly.e_group);
  const ExpertFns* xf_dn = expert_fns_(ly.ed_bits, ly.e_group);
  if (xf_up == nullptr) { xf_up = expert_fns_(4, 64); }
  if (xf_dn == nullptr) { xf_dn = expert_fns_(4, 64); }
  // A format with no grouped-GEMV tier (unquantized experts) runs a GEMV
  // grouping's rows as pairs.
  if (grp != nullptr && !grp->steel &&
      (xf_up->grouped_swiglu == nullptr || xf_dn->grouped_down == nullptr)) {
    grp = nullptr;
  }
  // A hyper-connection model's decode step and verify rows: the experts,
  // the shared expert and gate, and the combine in two launches (it was
  // six), each value computed as those kernels compute it.
  // VPIPE_QWEN_MOE_FUSED=0 keeps the six (an A/B).
  static const bool kMoeFused = [] {
    const char* e = std::getenv("VPIPE_QWEN_MOE_FUSED");
    return e == nullptr || std::atoi(e) != 0;
  }();
  // The launch at the layer's expert format and the model's group (the
  // shared expert's): null where none was instantiated.
  const FusedMoeFns* fz =
      _cfg.hc() && ly.eg_bits == ly.ed_bits
          ? fused_moe_fns_(ly.eg_bits, ly.e_group, _cfg.hc_group)
          : nullptr;
  if (kMoeFused && _cfg.hc() && M <= 8 && grp == nullptr && !_fp8_experts &&
      !_x_native &&
      !_dense && !_gptq_experts && !ly.moe_split && fz != nullptr &&
      ly.se_bits == 8 && ly.sd_bits == 8 && !ly.segs.empty() && K <= 15 &&
      H % 8 == 0) {
    const int Y = std::max({2 * I / 8, 2 * Sh / 8, M});
    // A section profile (VPIPE_QWEN_HC_PROFILE=4): the router and route,
    // then this launch, then the down launch (a mark reopens the encoder).
    if (_moe_prof != nullptr) { (*_moe_prof)(0); }
    enc.set_function(*fz->up);
    sb012(XGW, XGS, XGB);
    enc.set_buffer(3, hn); enc.set_buffer(4, act);
    enc.set_constant(5, H); enc.set_constant(6, 2 * I);
    enc.set_buffer(7, eid); enc.set_constant(8, K);
    enc.set_buffer(9, ly.sguw); enc.set_buffer(10, ly.sgus);
    enc.set_buffer(11, ly.sgub); enc.set_buffer(12, ssg);
    enc.set_constant(13, 2 * Sh);
    enc.set_buffer(14, ly.segw); enc.set_buffer(15, ly.segs);
    enc.set_buffer(16, ly.segb); enc.set_buffer(17, gate);
    enc.set_constant(18, M);
    // The pairs (and the rows, below) along the grid's x: one output
    // block's threadgroups launch together, and an expert two of a
    // verify's rows picked is read once from DRAM, the other's rows
    // hitting the cache (15.5 distinct experts in a two-row verify's 20
    // picks, 20.3 in three rows' 30). Along z they were thousands of
    // threadgroups apart. A decode gains too: 86.0 -> 89.2 tok/s, a
    // verify of two 14.2 -> 13.7 ms a round (M5 Ultra).
    // VPIPE_QWEN_MOE_PAIRS_X=0 keeps z (an A/B).
    static const bool px = [] {
      const char* e = std::getenv("VPIPE_QWEN_MOE_PAIRS_X");
      return e == nullptr || std::atoi(e) != 0;
    }();
    const unsigned zu = (unsigned)(np + M + 1);
    using metal_compute::LaunchDims;
    enc.dispatch(px ? LaunchDims{32u * zu, (unsigned)(2 * Y), 1u}
                    : LaunchDims{32u, (unsigned)(2 * Y), zu},
                 {32, 2, 1});
    if (_moe_prof != nullptr) { (*_moe_prof)(1); }
    // The down launch by 32-code units: an expert a simdgroup of eight
    // rows, every lane busy at the 640-wide rows (the qmv loop left a
    // quarter-busy second block). M5 Ultra, cold experts: 1 / 4 / 8 rows
    // 16.6 / 53.5 / 103 us -> 16.6 / 44.3 / 75.6. VPIPE_QWEN_MOE_UNITS=0
    // keeps the qmv loop (an A/B: other bits).
    static const bool kUnits = [] {
      const char* e = std::getenv("VPIPE_QWEN_MOE_UNITS");
      return e == nullptr || std::atoi(e) != 0;
    }();
    const bool units = kUnits && fz->down_units != nullptr &&
                       I % 32 == 0 && Sh % 32 == 0;
    enc.set_function(units ? *fz->down_units : *fz->down);
    sb012(XDW, XDS, XDB);
    enc.set_buffer(3, act); enc.set_buffer(4, eid); enc.set_buffer(5, w);
    enc.set_buffer(6, ly.sdw); enc.set_buffer(7, ly.sds);
    enc.set_buffer(8, ly.sdb); enc.set_buffer(9, ssg);
    enc.set_buffer(10, gate); enc.set_buffer(11, x);
    enc.set_constant(12, I); enc.set_constant(13, H);
    enc.set_constant(14, Sh); enc.set_constant(15, K);
    const unsigned sg = (units ? 1u : 2u) * (unsigned)(K + 1);
    enc.dispatch(px ? LaunchDims{32u * (unsigned)M, sg * (unsigned)(H / 8), 1u}
                    : LaunchDims{32u, sg * (unsigned)(H / 8), (unsigned)M},
                 {32, sg, 1});
    if (_moe_prof != nullptr) { (*_moe_prof)(2); }
    return;
  }
  // ...and over UNQUANTIZED experts with a dense shared expert and gate
  // (Qwen4's release): dense_moe_up_fused / _down_fused, the dense
  // gathers' arithmetic, a row's values the same whatever the rows. M5
  // Ultra, a decode step: the routed experts, the shared expert (four
  // launches) and the combine 4.3 -> ? ms. VPIPE_QWEN_MOE_FUSED=0 keeps
  // them apart.
  if (kMoeFused && _cfg.hc() && M <= 8 && grp == nullptr && ly.e_dense &&
      xf_up->fused_up != nullptr && xf_up->fused_down != nullptr &&
      ly.se_bits == 0 && ly.sd_bits == 0 && ly.segs.empty() &&
      !ly.segw.empty() && K <= 15 && H % 8 == 0 && (2 * I) % 8 == 0 &&
      (2 * Sh) % 8 == 0) {
    const int Y = std::max({2 * I / 8, 2 * Sh / 8, M});
    if (_moe_prof != nullptr) { (*_moe_prof)(0); }
    enc.set_function(*xf_up->fused_up);
    enc.set_buffer(0, XGW);
    enc.set_buffer(3, hn); enc.set_buffer(4, act);
    enc.set_constant(5, H); enc.set_constant(6, 2 * I);
    enc.set_buffer(7, eid); enc.set_constant(8, K);
    enc.set_buffer(9, ly.sguw); enc.set_buffer(12, ssg);
    enc.set_constant(13, 2 * Sh);
    enc.set_buffer(14, ly.segw); enc.set_buffer(17, gate);
    enc.set_constant(18, M);
    const unsigned zu = (unsigned)(np + M + 1);
    enc.dispatch({32u * zu, (unsigned)(2 * Y), 1u}, {32, 2, 1});
    if (_moe_prof != nullptr) { (*_moe_prof)(1); }
    enc.set_function(*xf_up->fused_down);
    enc.set_buffer(0, XDW);
    enc.set_buffer(3, act); enc.set_buffer(4, eid); enc.set_buffer(5, w);
    enc.set_buffer(6, ly.sdw); enc.set_buffer(9, ssg);
    enc.set_buffer(10, gate); enc.set_buffer(11, x);
    enc.set_constant(12, I); enc.set_constant(13, H);
    enc.set_constant(14, Sh); enc.set_constant(15, K);
    const unsigned sg = 2u * (unsigned)(K + 1);
    enc.dispatch({32u * (unsigned)M, sg * (unsigned)(H / 8), 1u},
                 {32, sg, 1});
    if (_moe_prof != nullptr) { (*_moe_prof)(2); }
    return;
  }
  const std::array<std::uint32_t, 3> xt =
      _x_native && (std::size_t)Lx < _x_types.size()
          ? _x_types[(std::size_t)Lx]
          : std::array<std::uint32_t, 3>{};
  // A GGUF's decode step and a verify's few rows in two launches: the
  // routed pairs from their own blocks (their types pinned), the w8 shared
  // expert and gate, the combine as moe_finalize_set_f16's.
  // VPIPE_QWEN_MOE_FUSED=0 keeps the gathers.
  if (kMoeFused && grp == nullptr && _x_native && _cfg.hc() &&
      M <= moe_rows_at_once_(ly) &&
      ly.se_bits == 8 && ly.sd_bits == 8 && !ly.segs.empty() && K <= 15 &&
      H % 32 == 0 && I % 32 == 0 && Sh % 32 == 0) {
    const auto it = _xn_fused.find(xt[0] | (xt[1] << 8) | (xt[2] << 16));
    if (it != _xn_fused.end()) {
      const int G = _cfg.hc_group;
      const int Y = std::max({(I + 7) / 8, (Sh + 7) / 8, M});
      if (_moe_prof != nullptr) {
        (*_moe_prof)(0);
        // (the mark waited: the picks are in)
        const auto* ep = static_cast<const std::int32_t*>(eid.contents());
        std::vector<std::int32_t> ids(ep, ep + (std::size_t)M * K);
        std::sort(ids.begin(), ids.end());
        _moe_prof_pairs[M] += (double)ids.size();
        _moe_prof_distinct[M] += (double)(
            std::unique(ids.begin(), ids.end()) - ids.begin());
      }
      enc.set_function(it->second.up);
      enc.set_buffer(0, xpool(0)); enc.set_buffer(1, xpool(1));
      enc.set_buffer(2, _x_native_tab);
      enc.set_buffer(3, hn); enc.set_buffer(4, act); enc.set_buffer(5, eid);
      enc.set_constant(6, H); enc.set_constant(7, I); enc.set_constant(8, K);
      enc.set_constant(9, xt[0]); enc.set_constant(10, xt[1]);
      enc.set_constant(11, _x_cw[0]); enc.set_constant(12, _x_cw[1]);
      enc.set_buffer(13, ly.sguw); enc.set_buffer(14, ly.sgus);
      enc.set_buffer(15, ly.sgub); enc.set_buffer(16, ssg);
      enc.set_constant(17, Sh);
      enc.set_buffer(18, ly.segw); enc.set_buffer(19, ly.segs);
      enc.set_buffer(20, ly.segb); enc.set_buffer(21, gate);
      enc.set_constant(22, M); enc.set_constant(23, G);
      // By expert from VPIPE_QWEN_MOE_GROUP_ROWS rows (off by default:
      // the same bits, but 24 rows on an M5 Ultra took the up launch
      // 11.1 -> 13.6 ms -- the later pairs' reads already hit the cache,
      // and an expert's pairs in turn leave cores idle).
      static const int kGroupRows = [] {
        const char* e = std::getenv("VPIPE_QWEN_MOE_GROUP_ROWS");
        return e != nullptr ? std::atoi(e) : 0;
      }();
      const int by_e = kGroupRows > 0 && M >= kGroupRows ? 1 : 0;
      enc.set_constant(24, by_e);
      enc.dispatch({32u * (unsigned)(np + M + 1), 4u * (unsigned)Y, 1u},
                   {32, 4, 1});
      if (_moe_prof != nullptr) { (*_moe_prof)(1); }
      enc.set_function(it->second.down);
      enc.set_buffer(0, xpool(2)); enc.set_buffer(1, _x_native_tab);
      enc.set_buffer(2, act); enc.set_buffer(3, eid); enc.set_buffer(4, w);
      enc.set_buffer(5, ly.sdw); enc.set_buffer(6, ly.sds);
      enc.set_buffer(7, ly.sdb); enc.set_buffer(8, ssg);
      enc.set_buffer(9, gate); enc.set_buffer(10, x);
      enc.set_constant(11, I); enc.set_constant(12, H);
      enc.set_constant(13, Sh); enc.set_constant(14, K);
      enc.set_constant(15, xt[2]); enc.set_constant(16, _x_cw[2]);
      enc.set_constant(17, G);
      const unsigned sgn = 2u * (unsigned)(K + 1);
      enc.dispatch({32u * (unsigned)M, sgn * (unsigned)(H / 8), 1u},
                   {32, sgn, 1});
      if (_moe_prof != nullptr) { (*_moe_prof)(2); }
      return;
    }
  }
  if (grp == nullptr && _x_native) {
    // the pairs from their own blocks: gate | up + SwiGLU, then down
    enc.set_function(_fn_xn_sw);
    enc.set_buffer(0, xpool(0)); enc.set_buffer(1, xpool(1));
    enc.set_buffer(2, _x_native_tab);
    enc.set_buffer(3, hn); enc.set_buffer(4, act); enc.set_buffer(5, eid);
    enc.set_constant(6, H); enc.set_constant(7, I); enc.set_constant(8, K);
    enc.set_constant(9, xt[0]); enc.set_constant(10, xt[1]);
    enc.set_constant(11, _x_cw[0]); enc.set_constant(12, _x_cw[1]);
    enc.dispatch({32, (unsigned)(((I + 7) / 8) * 4), (unsigned)np},
                 {32, 4, 1});
    enc.set_function(_fn_xn_dn);
    enc.set_buffer(0, xpool(2)); enc.set_buffer(1, _x_native_tab);
    enc.set_buffer(2, act); enc.set_buffer(3, part); enc.set_buffer(4, eid);
    enc.set_constant(5, I); enc.set_constant(6, H); enc.set_constant(7, xt[2]);
    enc.set_constant(8, _x_cw[2]);
    enc.dispatch({32, (unsigned)(((H + 7) / 8) * 4), (unsigned)np},
                 {32, 4, 1});
  } else if (grp == nullptr && _fp8_experts) {
    // Block-FP8 routed experts: the same pair-batched gather, reading codes
    // + block scales (same grids as the dense twins below).
    enc.set_function(_fn_moe_gather_swiglu_fp8);
    enc.set_buffer(0, XGW); enc.set_buffer(1, XGS);
    enc.set_buffer(2, hn); enc.set_buffer(3, act);
    enc.set_constant(4, H); enc.set_constant(5, 2 * I);
    enc.set_buffer(6, eid); enc.set_constant(7, K);
    enc.dispatch({32, (unsigned)(I / 2), (unsigned)np}, {32, 2, 1});
    enc.set_function(_fn_moe_gather_down_fp8);
    enc.set_buffer(0, XDW); enc.set_buffer(1, XDS);
    enc.set_buffer(2, act); enc.set_buffer(3, part);
    enc.set_constant(4, I); enc.set_constant(5, H); enc.set_buffer(6, eid);
    enc.dispatch({32, (unsigned)(H / 4), (unsigned)np}, {32, 2, 1});
  } else if (grp == nullptr && _dense && !_gptq_experts) {
    // Dense f16 pair-batched gather: gate|up+SwiGLU -> act[np, I], then down
    // -> partials[np, H] (un-weighted). Grids match the f16 RPS=4/NSG=2 gather
    // kernels: 2*I out rows / 8 per tg for swiglu (I/2 features), H/8 for down.
    enc.set_function(_fn_moe_gather_swiglu_dense);
    enc.set_buffer(0, XGW); enc.set_buffer(1, hn); enc.set_buffer(2, act);
    enc.set_constant(3, H); enc.set_constant(4, 2 * I);
    enc.set_buffer(5, eid); enc.set_constant(6, K);
    // grid.y in THREADS: #tg_y(=I/4) * tg.y(=2) = I/2 (8 out rows / 4 feats
    // per tg over the 2*I interleaved gate|up rows).
    enc.dispatch({32, (unsigned)(I / 2), (unsigned)np}, {32, 2, 1});
    enc.set_function(_fn_moe_gather_down_dense);
    enc.set_buffer(0, XDW); enc.set_buffer(1, act); enc.set_buffer(2, part);
    enc.set_constant(3, I); enc.set_constant(4, H); enc.set_buffer(5, eid);
    // grid.y THREADS: #tg_y(=H/8) * 2 = H/4 (8 H rows per tg).
    enc.dispatch({32, (unsigned)(H / 4), (unsigned)np}, {32, 2, 1});
  } else if (grp == nullptr) {
    // Pair-batched: one gathered GEMV per (token,expert) pair.
    if (ly.moe_split) {
      // gate and up are at DIFFERENT widths, so they are not interleaved:
      // one fused dispatch reads each at its native width (gate triple 0/1/2,
      // up triple 3/4/5) and widens in registers. out_vec_size is the feature
      // count I (not 2*I), so grid.y in threads is I/4, not I/2.
      enc.set_function(ly.eg_bits == 8 ? _fn_moe_gather_swiglu_g8u4
                                       : _fn_moe_gather_swiglu_g4u8);
      enc.set_buffer(0, XGW); enc.set_buffer(1, XGS);
      enc.set_buffer(2, XGB);
      enc.set_buffer(3, ly.euw); enc.set_buffer(4, ly.eus);
      enc.set_buffer(5, ly.eub);
      enc.set_buffer(6, hn); enc.set_buffer(7, act);
      enc.set_constant(8, H); enc.set_constant(9, I);
      enc.set_buffer(10, eid); enc.set_constant(11, K);
      enc.dispatch({32, (unsigned)(I / 4), (unsigned)np}, {32, 2, 1});
    } else {
    // gathered gate|up + SwiGLU -> act[np, I]
    enc.set_function(*xf_up->gather_swiglu);
    sb012(XGW, XGS, XGB);
    enc.set_buffer(3, hn); enc.set_buffer(4, act);
    enc.set_constant(5, H); enc.set_constant(6, 2 * I);
    enc.set_buffer(7, eid); enc.set_constant(8, K);
    enc.dispatch({32, (unsigned)(I / 2), (unsigned)np}, {32, 2, 1});
    }
    // gathered down -> partials[np, H]
    enc.set_function(*xf_dn->gather_down);
    sb012(XDW, XDS, XDB);
    enc.set_buffer(3, act); enc.set_buffer(4, part);
    enc.set_constant(5, I); enc.set_constant(6, H); enc.set_buffer(7, eid);
    enc.dispatch({32, (unsigned)(H / 4), (unsigned)np}, {32, 2, 1});
  } else {
    // Grouped: counting-sort pairs by expert -> segmented MAXM-batched GEMV
    // (each expert's weight read once per tile). part[np,H] is filled by
    // scatter-back in pair order (so combine below is unchanged).
    const int mt = grp->maxtiles, npad = grp->npad;
    const bool skip_gs = grp->abl_gs || grp->abl_gemm;   // gather/scatter cost
    if (!grp->abl_sort) {
      ifill(*grp->hist, 0, Ex);
      ifill(*grp->srow, -1, npad);
      ifill(*grp->sdst, -1, npad);
      ifill(*grp->t2e, -1, mt);
      enc.set_function(_fn_moe_hist);            // hist[e] = #pairs to e
      enc.set_buffer(0, eid); enc.set_buffer(1, *grp->hist);
      enc.set_constant(2, np);
      enc.dispatch({(unsigned)np, 1, 1}, {256, 1, 1});
      enc.set_function(_fn_moe_sort_setup);      // boff/t2e/cursor from hist
      enc.set_buffer(0, *grp->hist); enc.set_buffer(1, *grp->boff);
      enc.set_buffer(2, *grp->t2e); enc.set_buffer(3, *grp->curs);
      enc.set_buffer(4, *grp->ntile);
      enc.set_constant(5, Ex); enc.set_constant(6, grp->maxm);
      enc.set_constant(7, mt);
      enc.dispatch({1, 1, 1}, {1, 1, 1});
      enc.set_function(_fn_moe_scatter);         // pairs -> sorted slots
      enc.set_buffer(0, eid); enc.set_buffer(1, *grp->boff);
      enc.set_buffer(2, *grp->curs); enc.set_buffer(3, *grp->srow);
      enc.set_buffer(4, *grp->sdst);
      enc.set_constant(5, np); enc.set_constant(6, K);
      enc.dispatch({(unsigned)np, 1, 1}, {256, 1, 1});
    }
    if (_moe_prof != nullptr) { (*_moe_prof)(0); }
    if (_x_native) {
      // the sorted 32-row tiles from their own blocks (grp->steel, maxm 32)
      // -- on the matrix cores, 64-row items of one expert (the layer's
      // types pinned; VPIPE_QWEN_MOE_NAX=0 the steel tiles)
      const auto nx = _xn_fused.find(xt[0] | (xt[1] << 8) | (xt[2] << 16));
      const bool xnax = !grp->abl_gemm && nax_on && nx != _xn_fused.end() &&
                        nx->second.nax_up.valid() &&
                        nx->second.nax_down.valid() &&
                        grp->items != nullptr &&
                        _fn_moe_tile_items.valid() && grp->maxm == 32 &&
                        H % 64 == 0 && I % 64 == 0;
      if (xnax) {
        // an expert's tiles `per` at a time: at most (tiles + (per - 1)
        // experts used) / per items
        const int per = xn_nax_rows_() / 32;
        const int ni = std::min(
            mt, (mt + (per - 1) * std::min(E, np) + per - 1) / per);
        enc.set_function(_fn_moe_tile_items);
        enc.set_buffer(0, *grp->hist); enc.set_buffer(1, *grp->boff);
        enc.set_buffer(2, *grp->items);
        enc.set_constant(3, Ex); enc.set_constant(4, grp->maxm);
        enc.set_constant(5, ni); enc.set_constant(6, per);
        enc.dispatch({1, 1, 1}, {1, 1, 1});
        enc.set_function(nx->second.nax_up);
        enc.set_buffer(0, xpool(0)); enc.set_buffer(1, xpool(1));
        enc.set_buffer(2, _x_native_tab);
        enc.set_buffer(3, hn); enc.set_buffer(4, *grp->gact);
        enc.set_buffer(5, *grp->srow); enc.set_buffer(6, *grp->t2e);
        enc.set_buffer(7, *grp->items);
        enc.set_constant(8, H); enc.set_constant(9, I);
        enc.set_constant(10, xt[0]); enc.set_constant(11, xt[1]);
        enc.set_constant(12, _x_cw[0]); enc.set_constant(13, _x_cw[1]);
        enc.dispatch({(unsigned)((2 * I / 64) * 32), 8u * (unsigned)ni, 1},
                     {32, 8, 1});
        enc.set_function(nx->second.nax_down);
        enc.set_buffer(0, xpool(2)); enc.set_buffer(1, _x_native_tab);
        enc.set_buffer(2, *grp->gact); enc.set_buffer(3, part);
        enc.set_buffer(4, *grp->sdst); enc.set_buffer(5, *grp->t2e);
        enc.set_buffer(6, *grp->items);
        enc.set_constant(7, I); enc.set_constant(8, H);
        enc.set_constant(9, xt[2]); enc.set_constant(10, _x_cw[2]);
        enc.dispatch({(unsigned)((H / 64) * 32), 8u * (unsigned)ni, 1},
                     {32, 8, 1});
        _moe_nax_gemms += 2;
        _moe_nax64_gemms += 2;
      } else if (!grp->abl_gemm) {
        const unsigned tiles = (unsigned)(npad / 32);
        enc.set_function(_fn_xn_gs);
        enc.set_buffer(0, xpool(0)); enc.set_buffer(1, xpool(1));
        enc.set_buffer(2, _x_native_tab);
        enc.set_buffer(3, hn); enc.set_buffer(4, *grp->gact);
        enc.set_buffer(5, *grp->srow); enc.set_buffer(6, *grp->t2e);
        enc.set_constant(7, H); enc.set_constant(8, I);
        enc.set_constant(9, xt[0]); enc.set_constant(10, xt[1]);
        enc.set_constant(11, _x_cw[0]); enc.set_constant(12, _x_cw[1]);
        enc.dispatch({(unsigned)I, tiles * 2, 2}, {32, 2, 2});
        enc.set_function(_fn_xn_gd);
        enc.set_buffer(0, xpool(2)); enc.set_buffer(1, _x_native_tab);
        enc.set_buffer(2, *grp->gact); enc.set_buffer(3, part);
        enc.set_buffer(4, *grp->sdst); enc.set_buffer(5, *grp->t2e);
        enc.set_constant(6, I); enc.set_constant(7, H);
        enc.set_constant(8, xt[2]); enc.set_constant(9, _x_cw[2]);
        enc.dispatch({(unsigned)H, tiles * 2, 2}, {32, 2, 2});
      }
    } else if (grp->steel && _fp8_experts) {
      // The block-FP8 twins: the same sorted tiles, row gather and scatter
      // store, the weight read as codes + block scales.
      if (!grp->abl_gemm) {
        enc.set_function(_fn_moe_qmm_grouped_swiglu_fp8);
        enc.set_buffer(0, XGW); enc.set_buffer(1, XGS);
        enc.set_buffer(2, hn); enc.set_buffer(3, *grp->gact);
        enc.set_constant(4, H); enc.set_constant(5, 2 * I);
        enc.set_constant(6, npad); enc.set_buffer(7, *grp->t2e);
        enc.set_buffer(8, *grp->srow);
        enc.dispatch({(unsigned)(((2 * I + 31) / 32) * 32),
                     (unsigned)(((npad + 31) / 32) * 2), 2}, {32, 2, 2});
        enc.set_function(_fn_moe_qmm_grouped_fp8);
        enc.set_buffer(0, XDW); enc.set_buffer(1, XDS);
        enc.set_buffer(2, *grp->gact); enc.set_buffer(3, part);
        enc.set_constant(4, I); enc.set_constant(5, H);
        enc.set_constant(6, npad); enc.set_buffer(7, *grp->t2e);
        enc.set_buffer(8, *grp->sdst);
        enc.dispatch({(unsigned)(((H + 31) / 32) * 32),
                     (unsigned)(((npad + 31) / 32) * 2), 2}, {32, 2, 2});
      }
    } else if (grp->steel) {
      // Matrix-tiled grouped steel GEMM (BM=32 tiles, one expert per tile).
      // The row-gather (hn via srow) is fused into the gate|up GEMM loader and
      // the scatter (to partials via sdst) into the down GEMM store -- no
      // explicit gather/scatter copies (the ablation's #1 prefill overhead).
      // On an M5 both run their NAX twins (the same buffers and tiles; 64
      // outputs x 64 deep a step) wherever the widths tile whole.
      if (!grp->abl_gemm) {
        using metal_compute::ComputeFunction;
        const ComputeFunction* nsw = xf_up->nax_swiglu;
        const ComputeFunction* ndn = xf_dn->nax_down;
        const bool nax = nax_on && nsw != nullptr && ndn != nullptr &&
                         nsw->valid() && ndn->valid() && grp->maxm == 32 &&
                         (2 * I) % 64 == 0 && H % 64 == 0 && I % 64 == 0;
        // ...over 64-row work items, two tiles of one expert a threadgroup
        // (the same bits; its weight tile dequantized once for 64 rows).
        // VPIPE_QWEN_MOE_NAX64=0 is the A/B.
        static const bool kNax64 = [] {
          const char* e = std::getenv("VPIPE_QWEN_MOE_NAX64");
          return e == nullptr || std::atoi(e) != 0;
        }();
        const ComputeFunction* n64s = xf_up->nax64_swiglu;
        const ComputeFunction* n64d = xf_dn->nax64_down;
        const bool nax64 = nax && kNax64 && grp->items != nullptr &&
                           n64s != nullptr && n64d != nullptr &&
                           n64s->valid() && n64d->valid() &&
                           _fn_moe_tile_items.valid();
        if (nax64) {
          // At most (tiles + experts used) / 2 items: an expert's tiles
          // two at a time.
          const int ni = std::min(mt, (mt + std::min(E, np) + 1) / 2);
          enc.set_function(_fn_moe_tile_items);
          enc.set_buffer(0, *grp->hist); enc.set_buffer(1, *grp->boff);
          enc.set_buffer(2, *grp->items);
          const int per = 2;
          enc.set_constant(3, Ex); enc.set_constant(4, grp->maxm);
          enc.set_constant(5, ni); enc.set_constant(6, per);
          enc.dispatch({1, 1, 1}, {1, 1, 1});
          enc.set_function(*n64s);
          sb012(XGW, XGS, XGB);
          enc.set_buffer(3, hn); enc.set_buffer(4, *grp->gact);
          enc.set_constant(5, H); enc.set_constant(6, 2 * I);
          enc.set_constant(7, npad); enc.set_buffer(8, *grp->t2e);
          enc.set_buffer(9, *grp->srow); enc.set_buffer(10, *grp->items);
          enc.dispatch({(unsigned)((2 * I / 64) * 32), 8u * (unsigned)ni, 1},
                       {32, 8, 1});
          enc.set_function(*n64d);
          sb012(XDW, XDS, XDB);
          enc.set_buffer(3, *grp->gact); enc.set_buffer(4, part);
          enc.set_constant(5, I); enc.set_constant(6, H);
          enc.set_constant(7, npad); enc.set_buffer(8, *grp->t2e);
          enc.set_buffer(9, *grp->sdst); enc.set_buffer(10, *grp->items);
          enc.dispatch({(unsigned)((H / 64) * 32), 8u * (unsigned)ni, 1},
                       {32, 8, 1});
          _moe_nax_gemms += 2;
          _moe_nax64_gemms += 2;
        } else {
        // gate|up+SwiGLU steel: gact[npad, I] = gather(hn,srow) @ eguw_e^T
        enc.set_function(nax ? *nsw : *xf_up->qmm_swiglu);
        sb012(XGW, XGS, XGB);
        enc.set_buffer(3, hn); enc.set_buffer(4, *grp->gact);
        enc.set_constant(5, H); enc.set_constant(6, 2 * I);
        enc.set_constant(7, npad); enc.set_buffer(8, *grp->t2e);
        enc.set_buffer(9, *grp->srow);
        const unsigned my = (unsigned)(((npad + 31) / 32) * 2);
        enc.dispatch({nax ? (unsigned)((2 * I / 64) * 32)
                          : (unsigned)(((2 * I + 31) / 32) * 32), my, 2},
                     {32, 2, 2});
        // down steel: partials[np, H] = gact @ edw_e^T, scattered via sdst
        enc.set_function(nax ? *ndn : *xf_dn->qmm_down);
        sb012(XDW, XDS, XDB);
        enc.set_buffer(3, *grp->gact); enc.set_buffer(4, part);
        enc.set_constant(5, I); enc.set_constant(6, H);
        enc.set_constant(7, npad); enc.set_buffer(8, *grp->t2e);
        enc.set_buffer(9, *grp->sdst);
        enc.dispatch({nax ? (unsigned)((H / 64) * 32)
                          : (unsigned)(((H + 31) / 32) * 32), my, 2},
                     {32, 2, 2});
        if (nax) { _moe_nax_gemms += 2; }
        }
      }
    } else {
      // Bandwidth GEMV grouping (MAXM=2 tiles; medium prefill).
      enc.set_function(*xf_up->grouped_swiglu);
      sb012(XGW, XGS, XGB);
      enc.set_buffer(3, hn); enc.set_buffer(4, *grp->gact);
      enc.set_constant(5, H); enc.set_constant(6, 2 * I);
      enc.set_buffer(7, *grp->srow); enc.set_buffer(8, *grp->t2e);
      enc.dispatch({32, (unsigned)(I / 2), (unsigned)mt}, {32, 2, 1});
      enc.set_function(*xf_dn->grouped_down);
      sb012(XDW, XDS, XDB);
      enc.set_buffer(3, *grp->gact); enc.set_buffer(4, *grp->gdout);
      enc.set_constant(5, I); enc.set_constant(6, H);
      enc.set_buffer(7, *grp->srow); enc.set_buffer(8, *grp->t2e);
      enc.dispatch({32, (unsigned)(H / 4), (unsigned)mt}, {32, 2, 1});
    }
    // GEMV path writes sorted gdout -> scatter back to pair order (the steel
    // path scatters inside the down GEMM's store, so it skips this).
    if (!grp->steel && !skip_gs) {
      enc.set_function(_fn_moe_scatter_back);
      enc.set_buffer(0, *grp->gdout); enc.set_buffer(1, *grp->sdst);
      enc.set_buffer(2, part); enc.set_constant(3, H);
      enc.dispatch({(unsigned)(npad * H), 1, 1}, {256, 1, 1});
    }
  }
  if (_moe_prof != nullptr) { (*_moe_prof)(1); }
  // combine -> moe_out[M, H]. Fused into finalize below (one dispatch + barrier
  // less per layer) unless VPIPE_QWEN_MOE_FUSE_FINAL=0.
  static const int kFuseFinal = []() {
    const char* e = std::getenv("VPIPE_QWEN_MOE_FUSE_FINAL");
    return (e && std::atoi(e) == 0) ? 0 : 1;
  }();
  const bool fuse_final = kFuseFinal && _fn_moe_finalize_combined.valid();
  if (!fuse_final) {
    enc.set_function(_fn_moe_combine);
    enc.set_buffer(0, part); enc.set_buffer(1, w); enc.set_buffer(2, moe_out);
    enc.set_constant(3, H); enc.set_constant(4, K);
    enc.dispatch({(unsigned)(M * H), 1, 1}, {256, 1, 1});
  }
  // shared expert: gate|up SwiGLU -> ssg[M, Sh] (ablation: skip for timing)
  const bool abl_shared = grp && grp->abl_shared;
  if (!abl_shared) {
  if (_dense) {
    // Dense f16 shared expert. gate|up are interleaved [2Sh, H] -> the dense
    // gather-swiglu kernel with a single "expert 0" (eid all-zero is implicit:
    // we pass the slab directly, top_k=1, one pair per row). Simplest correct
    // route: reuse the gather-swiglu kernel over M rows treating each row as
    // its own pair into the single shared slab.
    if (M == 1 || !_fn_swiglu_il.valid() || K * I < 2 * Sh) {
      for (int mrow = 0; mrow < M; ++mrow) {
        enc.set_function(_fn_moe_gather_swiglu_dense);
        enc.set_buffer(0, ly.sguw);
        enc.set_buffer(1, hn, (std::size_t)mrow * H * 2);
        enc.set_buffer(2, ssg, (std::size_t)mrow * Sh * 2);
        enc.set_constant(3, H); enc.set_constant(4, 2 * Sh);
        enc.set_buffer(5, _moe_zero_eid); enc.set_constant(6, 1);
        enc.dispatch({32, (unsigned)(Sh / 2), 1}, {32, 2, 1});
      }
    } else {
      // Many rows: ONE GEMM over the interleaved gate|up weight into the
      // routed experts' act scratch (consumed by the down gather above;
      // np*I >= M*2Sh because top_k*I >= 2Sh), then the interleaved
      // SwiGLU -- a row a dispatch read the shared weight once per row.
      dense_gemm_(enc, ly.sguw, hn, act, H, 2 * Sh, M);
      enc.set_function(_fn_swiglu_il);
      enc.set_buffer(0, act); enc.set_buffer(1, ssg);
      enc.set_constant(2, M); enc.set_constant(3, Sh);
      enc.dispatch({(unsigned)(M * Sh), 1, 1}, {256, 1, 1});
    }
    // shared down -> sout[M, H] (dense GEMV per row / GEMM).
    if (M == 1) {
      dense_gemv_(enc, ly.sdw, ssg, 0, sout, 0, Sh, H);
    } else {
      dense_gemm_(enc, ly.sdw, ssg, sout, Sh, H, M);
    }
    // shared-expert sigmoid gate g[M].
    enc.set_function(_fn_moe_gate_dense);
    enc.set_buffer(0, ly.segw); enc.set_buffer(1, hn); enc.set_buffer(2, gate);
    enc.set_constant(3, H);
    enc.dispatch({32, (unsigned)M, 1}, {32, 1, 1});
  } else if (ly.se_bits == 0) {
    // A shared expert the pack left unquantized (MLX's 4-bit pack's MTP
    // head; build_hc_layer_ takes its gate | up, down and gate all dense):
    // a verify's rows each computed as a decode step computes its one, as
    // the dense router's are. gate | up into the routed experts' act
    // scratch (np * I >= M * 2Sh: top_k * I >= 2Sh), the interleaved
    // SwiGLU, down, the sigmoid gate a row.
    auto dmm = [&](const SharedBuffer& wt, const SharedBuffer& xin,
                   const SharedBuffer& yo, int Kk, int Nn) {
      if (M == 1) {
        dense_gemv_(enc, wt, xin, 0, yo, 0, Kk, Nn);
      } else if (rowwise) {
        enc.set_function(_fn_hc_dense_gemv_rows);
        enc.set_buffer(0, xin); enc.set_buffer(1, wt);
        enc.set_buffer(2, yo);
        enc.set_constant(3, Kk); enc.set_constant(4, Nn);
        enc.dispatch({32u * (unsigned)M, (unsigned)(((Nn + 7) / 8) * 2), 1},
                     {32, 2, 1});
      } else {
        dense_gemm_(enc, wt, xin, yo, Kk, Nn, M);
      }
    };
    dmm(ly.sguw, hn, act, H, 2 * Sh);
    enc.set_function(_fn_swiglu_il);
    enc.set_buffer(0, act); enc.set_buffer(1, ssg);
    enc.set_constant(2, M); enc.set_constant(3, Sh);
    enc.dispatch({(unsigned)(M * Sh), 1, 1}, {256, 1, 1});
    dmm(ly.sdw, ssg, sout, Sh, H);
    enc.set_function(_fn_moe_gate_dense);
    enc.set_buffer(0, ly.segw); enc.set_buffer(1, hn); enc.set_buffer(2, gate);
    enc.set_constant(3, H);
    enc.dispatch({32, (unsigned)M, 1}, {32, 1, 1});
  } else {
  // On an M5, the grouped prefill's shared expert runs on the matrix units
  // as a dense MLP does: dequantize the interleaved gate|up and matmul2d it
  // into the routed experts' act scratch -- unused by the grouped kernels
  // (they work in grp->gact), np * I >= M * 2Sh since top_k * I >= 2Sh --
  // then the interleaved SwiGLU, then down the same way. The pair path
  // keeps the steel GEMMs (calibration reads its act back).
  auto mma_bits = [&](int bits) {
    return bits == 4 || (bits == 8 && _fn_dequant8.valid());
  };
  const bool sh_mma = nax_on && grp != nullptr && !rowwise &&
                      M >= _mma_min_m && K * I >= 2 * Sh &&
                      mma_bits(ly.se_bits) && mma_bits(ly.sd_bits);
  if (sh_mma) {
    aqmm_(enc, ly.sguw, ly.sgus, ly.sgub, ly.se_bits, hn, act, H, 2 * Sh,
          M);
    enc.set_function(_fn_swiglu_inter);
    enc.set_buffer(0, act); enc.set_buffer(1, ssg);
    enc.set_constant(2, M); enc.set_constant(3, Sh);
    enc.dispatch({(unsigned)(M * Sh), 1, 1}, {256, 1, 1});
    aqmm_(enc, ly.sdw, ly.sds, ly.sdb, ly.sd_bits, ssg, sout, Sh, H, M);
    _moe_shared_mma_gemms += 2;
  } else {
  if (M == 1 || rowwise) {
    // The shared expert has its OWN width (OptiQ keeps it w8 on a w4-global
    // checkpoint), so pick the twin by ly.se_bits, not the model-global one.
    // A verify's rows in one dispatch: qmv_swiglu_impl takes its row from
    // tid.x.
    enc.set_function(ly.se_bits == 8 ? _fn_qmv_swiglu8 : _fn_qmv_swiglu);
    sb012(ly.sguw, ly.sgus, ly.sgub);
    enc.set_buffer(3, hn);
    enc.set_buffer(4, ssg);
    enc.set_constant(5, H); enc.set_constant(6, 2 * Sh);
    enc.dispatch({32u * (unsigned)M, (unsigned)(Sh / 2), 1}, {32, 2, 1});
  } else {
    enc.set_function(ly.se_bits == 8 ? _fn_qmm_swiglu8 : _fn_qmm_swiglu);
    sb012(ly.sguw, ly.sgus, ly.sgub);
    enc.set_buffer(3, hn); enc.set_buffer(4, ssg);
    enc.set_constant(5, H); enc.set_constant(6, 2 * Sh); enc.set_constant(7, M);
    enc.dispatch({(unsigned)(((2 * Sh + 31) / 32) * 32),
                 (unsigned)(((M + 31) / 32) * 2), 2}, {32, 2, 2});
  }
  // shared down -> sout[M, H]. qmm_auto_'s tuned ladder is global-width, so
  // it only applies when the shared down matches the model width; otherwise
  // dispatch the per-tensor w8 qmv/qmm twins directly.
  if (rowwise) {
    // (qmm_auto_'s one-row route on an 8-bit model: the plain qmv, its
    // row from tid.x -- all of a verify's in one dispatch.)
    enc.set_function(_fn_qmv);
    sb012(ly.sdw, ly.sds, ly.sdb);
    enc.set_buffer(3, ssg);
    enc.set_buffer(4, sout);
    enc.set_constant(5, Sh); enc.set_constant(6, H);
    enc.dispatch({32u * (unsigned)M, (unsigned)(H / 4), 1}, {32, 2, 1});
  } else if (ly.sd_bits == (_cfg.quant_bits == 8 ? 8 : 4)) {
    qmm_auto_(enc, M, ly.sdw, ly.sds, ly.sdb, ssg, sout, Sh, H);
  } else {
    enc.set_function(M == 1 ? (ly.sd_bits == 8 ? _fn_qmv8 : _fn_qmv)
                            : (ly.sd_bits == 8 ? _fn_qmm8 : _fn_qmm));
    sb012(ly.sdw, ly.sds, ly.sdb);
    enc.set_buffer(3, ssg); enc.set_buffer(4, sout);
    enc.set_constant(5, Sh); enc.set_constant(6, H);
    if (M == 1) {
      enc.dispatch({32, (unsigned)(H / 4), 1}, {32, 2, 1});
    } else {
      enc.set_constant(7, M);
      enc.dispatch({(unsigned)(((H + 31) / 32) * 32),
                   (unsigned)(((M + 31) / 32) * 2), 2}, {32, 2, 2});
    }
  }
  }
  // shared-expert sigmoid gate g[M]
  enc.set_function(_fn_moe_gate);
  sb012(ly.segw, ly.segs, ly.segb);
  enc.set_buffer(3, hn); enc.set_buffer(4, gate); enc.set_constant(5, H);
  enc.dispatch({32, (unsigned)M, 1}, {32, 1, 1});
  }
  }
  // finalize: x += combine(part,w) + sigmoid(g) * sout. Fused does the combine
  // inline (no separate moe_combine dispatch/barrier/moe_out buffer). Under
  // hyper-connections there is no residual to add to: x is the sublayer's
  // OUTPUT, written (the streams take it through the injection).
  if (_cfg.hc()) {
    enc.set_function(_fn_moe_finalize_set);
    enc.set_buffer(0, x); enc.set_buffer(1, part); enc.set_buffer(2, w);
    enc.set_buffer(3, sout); enc.set_buffer(4, gate);
    enc.set_constant(5, H); enc.set_constant(6, K);
    enc.dispatch({(unsigned)(M * H), 1, 1}, {256, 1, 1});
  } else if (fuse_final) {
    enc.set_function(_fn_moe_finalize_combined);
    enc.set_buffer(0, x); enc.set_buffer(1, part); enc.set_buffer(2, w);
    enc.set_buffer(3, sout); enc.set_buffer(4, gate);
    enc.set_constant(5, H); enc.set_constant(6, K);
    enc.dispatch({(unsigned)(M * H), 1, 1}, {256, 1, 1});
  } else {
    enc.set_function(_fn_moe_finalize);
    enc.set_buffer(0, x); enc.set_buffer(1, moe_out); enc.set_buffer(2, sout);
    enc.set_buffer(3, gate); enc.set_constant(4, H);
    enc.dispatch({(unsigned)(M * H), 1, 1}, {256, 1, 1});
  }
  if (_moe_prof != nullptr) { (*_moe_prof)(2); }
}

void
MetalQwenModel::encode_batched_step_(
    ComputeEncoder& enc, BScratch& bs,
    std::span<const ContextId> cids,
    const std::vector<ContextManager::AppendSlot>& slots,
    const std::vector<std::size_t>& page_offs,
    const std::vector<int>& n_pages_v,
    const std::vector<int>& rope_pos_v,
    int shared_pages, bool head)
{
  // A cached MoE's batched step takes the handshake as a decode step does
  // (encode_decode_step_), every branch's linear-layer state out of place.
  auto body = [&] {
    encode_batched_step_body_(enc, bs, cids, slots, page_offs, n_pages_v,
                              rope_pos_v, shared_pages, head);
  };
  const int N = bs.n;
  XhsRun r;
  std::vector<int> rings;
  bool hs = !_catprof && _xhs_ok && _xc != nullptr && !_xhs_redo &&
            N <= kXhsRows && (int)cids.size() == N;
  for (std::size_t i = 0; hs && i < cids.size(); ++i) {
    rings.push_back(xhs_ring_(*_ctx, cids[i]));
    hs = rings.back() >= 0;
  }
  hs = hs && xhs_begin_(r, N);
  auto rings_off = [&](bool keep) {
    for (std::size_t i = 0; i < rings.size(); ++i) {
      if (rings[i] > 0) { xhs_ring_off_(*_ctx, cids[i], keep); }
    }
  };
  if (!hs) {
    rings_off(false);
    body();
    return;
  }
  xhs_rows_(enc, bs.x, N, false);
  body();
  if (!xhs_end_(r)) {
    ++_xhs_redos;
    std::string why;
    (void)metal_compute::CommandStream::sync_and_reopen(enc, &why);
    xhs_rows_(enc, bs.x, N, true);
    _xhs_redo = true;
    body();
    _xhs_redo = false;
  }
  rings_off(true);
}

void
MetalQwenModel::encode_batched_step_body_(
    ComputeEncoder& enc, BScratch& bs,
    std::span<const ContextId> cids,
    const std::vector<ContextManager::AppendSlot>& slots,
    const std::vector<std::size_t>& page_offs,
    const std::vector<int>& n_pages_v,
    const std::vector<int>& rope_pos_v,
    int shared_pages, bool head)
{
  KsScopeGuard ks_scope(*this, KsScope::kBatched);
  if (_cfg.looped()) { return; }   // a visit's state: one row a call
  if (_stream_layers && !stream_decode_ok_()) { return; }
  const Config& c = _cfg;
  const int H = c.hidden, D = c.head_dim;
  const int Hq = c.n_heads, Hkv = c.n_kv_heads;
  const int qd = c.qd(), kd = c.kd();
  const int Cd = c.gdn_conv_dim, keyd = c.key_dim(), vald = c.value_dim();
  const int Hv = c.gdn_v_heads, Dv = c.gdn_v_dim, Dk = c.gdn_k_dim;
  const int Hk = c.gdn_k_heads, K = c.gdn_conv_kernel;
  const int ffn = c.ffn_inner;
  const float eps = c.rms_eps;
  const float scale = 1.0f / std::sqrt((float)D);
  const int N = bs.n;
  const int page_tokens = _ctx->page_tokens();
  const std::size_t pt_stride = (std::size_t)_ctx->max_pages() * 3;

  // --- batched helpers (M=N steel GEMM / N-row elementwise) -----------
  auto rms = [&](const SharedBuffer& xin, std::size_t xoff,
                 const SharedBuffer& w, const SharedBuffer& y,
                 std::size_t yoff, int R, int Hd) {
    enc.set_function(rms_fn_(Hd, xoff, yoff));
    enc.set_buffer(0, xin, xoff); enc.set_buffer(1, w);
    enc.set_buffer(2, y, yoff);
    enc.set_constant(3, Hd); enc.set_constant(4, eps);
    enc.dispatch({256, (unsigned)R, 1}, {256, 1, 1});
  };
  // Weight-bound projection (q/k/v/o, gdn in/out, lm_head). Prefer the
  // size-based kernel via the shared qmm_auto_ entrance (qmv / batched
  // GEMV / steel by the active row count N) -- same selector the single
  // decode + prefill conceptually use, so the batched path adapts to the
  // CURRENT (possibly shrunk) branch count exactly like MLX's
  // quantized_matmul.
  auto qmm = [&](const SharedBuffer& w, const SharedBuffer& s,
                 const SharedBuffer& b, const SharedBuffer& xin,
                 const SharedBuffer& y, int Kk, int Nout) {
    qmm_auto_(enc, N, w, s, b, xin, y, Kk, Nout);
  };
  auto hslice = [&](const SharedBuffer& in, std::size_t ioff,
                    const SharedBuffer& out, std::size_t ooff, int Hh,
                    int S, int W, int off, int block = 0, int gstride = 0) {
    enc.set_function(_fn_head_slice);
    enc.set_buffer(0, in, ioff); enc.set_buffer(1, out, ooff);
    enc.set_constant(2, Hh); enc.set_constant(3, S); enc.set_constant(4, W);
    enc.set_constant(5, off); enc.set_constant(6, block);
    enc.set_constant(7, gstride);
    enc.dispatch({(unsigned)(Hh * W), 1, 1}, {256, 1, 1});
  };
  // Partial RoPE on one branch's q or k block (offset `xoff` bytes, `heads`
  // head-rows of D), at that branch's own position `rp` -- so branches need
  // NOT share a seq_len. The norm is done batched beforehand (rms).
  // `q`: queries also take the attention temperature at their position.
  const bool qtemp = c.attn_temp_beta != 0.0f;
  auto rope = [&](const SharedBuffer& xb, std::size_t xoff, int heads,
                  int rp, bool q = false) {
    enc.set_function(q && qtemp ? _fn_rope_qscale : _fn_rope_partial);
    enc.set_buffer(0, xb, xoff); enc.set_buffer(1, _inv_freq);
    enc.set_constant(2, heads); const int one = 1; enc.set_constant(3, one);
    enc.set_constant(4, D); enc.set_constant(5, c.rotary_dim);
    enc.set_constant(6, rp);
    if (q && qtemp) {
      enc.set_constant(7, c.attn_temp_beta);
      enc.set_constant(8, c.attn_temp_orig);
    }
    enc.dispatch({(unsigned)(c.rotary_dim / 2), 1, (unsigned)heads},
                 {(unsigned)(c.rotary_dim / 2), 1, 1});
  };
  auto residual = [&](const SharedBuffer& a, const SharedBuffer& bb,
                      const SharedBuffer& out, int nn) {
    enc.set_function(_fn_residual);
    enc.set_buffer(0, a); enc.set_buffer(1, bb); enc.set_buffer(2, out);
    enc.set_constant(3, nn);
    enc.dispatch({(unsigned)nn, 1, 1}, {256, 1, 1});
  };

  for (int L = 0; L < c.n_layers; ++L) {
    Layer& ly = _layers[L];
    rms(bs.x, 0, ly.in_ln, bs.hn, 0, N, H);
    if (_prism) { prism_rows_(enc, bs.hn, 0, bs.hn, 0, N, H); }
    if (ly.is_full) {
      const SharedBuffer& kp = *_ctx->kpool(L);
      const SharedBuffer& vp = *_ctx->vpool(L);
      const bool gate = c.attn_output_gate;
      const int qdo = gate ? 2 * qd : qd;
      const int Nfqkv = qdo + 2 * kd;
      if (_mixed && !ly.qkv_fused) {
        // Mixed-precision de-fuses q|k|v into per-tensor-bit projections (a
        // batched-GEMV can't write a column slice of a fused buffer). q (+gate)
        // -> qfull[N,qdo], k/v -> their own buffers; slice q|gate at stride qdo.
        // (A uniform-base-width layer is fused -> the qmm else below.)
        vqmm_(enc, N, ly.qw, ly.qs, ly.qb, ly.q_bits, bs.hn, bs.qfull, H, qdo);
        vqmm_(enc, N, ly.kw, ly.ks, ly.kb, ly.k_bits, bs.hn, bs.kbuf, H, kd);
        vqmm_(enc, N, ly.vw, ly.vs, ly.vb, ly.v_bits, bs.hn, bs.vbuf, H, kd);
        if (gate) {
          hslice(bs.qfull, 0, bs.q3, 0, N * Hq, 2 * D, D, 0, Hq, qdo);
          hslice(bs.qfull, 0, bs.gate3, 0, N * Hq, 2 * D, D, D, Hq, qdo);
        } else {
          hslice(bs.qfull, 0, bs.q3, 0, N, qdo, qd, 0);
        }
      } else {
        qmm(ly.qw, ly.qs, ly.qb, bs.hn, bs.qfull, H, Nfqkv);
        if (gate) {
          hslice(bs.qfull, 0, bs.q3, 0, N * Hq, 2 * D, D, 0, Hq, Nfqkv);
          hslice(bs.qfull, 0, bs.gate3, 0, N * Hq, 2 * D, D, D, Hq, Nfqkv);
        } else {
          hslice(bs.qfull, 0, bs.q3, 0, N, Nfqkv, qd, 0);
        }
        hslice(bs.qfull, 0, bs.kbuf, 0, N, Nfqkv, kd, qdo);
        hslice(bs.qfull, 0, bs.vbuf, 0, N, Nfqkv, kd, qdo + kd);
      }
      // Batched per-head q/k RMSNorm (position-independent). RoPE is applied
      // per branch below at its own position (no transpose: the decode SDPA
      // reads q/k head-major [Hq|Hkv, D]).
      if (c.qk_norm) {
        rms(bs.q3, 0, ly.q_norm, bs.q3, 0, N * Hq, D);
        rms(bs.kbuf, 0, ly.k_norm, bs.kbuf, 0, N * Hkv, D);
      }
      // Per-branch RoPE at this branch's position + write K/V to its slot
      // (cheap, not weight-bound). Branches need NOT share a seq_len.
      //
      // Attention: when the N branches share a prefix (shared_pages>0) and
      // head_dim is 256, read that shared K/V ONCE for all branches (phase A,
      // sdpa_shared_mb256) then merge each branch's private pages (phase B,
      // sdpa_merge_mb256) -- avoids the per-branch re-read of the (large)
      // shared prefix. Otherwise each branch runs its own paged SDPA over its
      // whole page table. SDPA_SHARED_MAXN (=4) caps the batched query rows.
      const bool use_shared =
          _shared_attn && N > 1 && D == 256 && shared_pages > 0 && N <= 4;
      for (int i = 0; i < N; ++i) {
        const std::size_t qoff = (std::size_t)i * qd * 2;
        const std::size_t koff = (std::size_t)i * kd * 2;
        const int pos_i = slots[(std::size_t)i].position;
        rope(bs.q3, qoff, Hq, rope_pos_v[(std::size_t)i], /*q=*/true);
        rope(bs.kbuf, koff, Hkv, rope_pos_v[(std::size_t)i]);
        // kv_write k_i, v_i.
        auto kvw = [&](const SharedBuffer& src, std::size_t soff,
                       const SharedBuffer& pool) {
          enc.set_function(_fn_kv_write_paged);
          enc.set_buffer(0, src, soff);
          enc.set_buffer(1, pool, page_offs[(std::size_t)i]);
          enc.set_constant(2, page_tokens); enc.set_constant(3, D);
          const int one = 1; enc.set_constant(4, one);
          const int zero = 0; enc.set_constant(5, zero);
          enc.set_constant(6, slots[(std::size_t)i].slot_offset);
          enc.dispatch({(unsigned)D, 1, (unsigned)Hkv}, {(unsigned)D, 1, 1});
        };
        kvw(bs.kbuf, koff, kp);
        kvw(bs.vbuf, koff, vp);
        if (use_shared) { continue; }   // attention runs in phase A/B below
        const bool long_ctx = (pos_i + 1) >= _sdpa_mb_min;
        // Long-context per-branch decode: the MLX 2-pass (vec2) beats the all-G
        // mb256 kernel. Uses the shared _d_gqa_oacc scratch, so the N branches'
        // attention serializes -- fine since the common realtime-vqa path is
        // the shared-prefix kernels above, not this fallback.
        if (long_ctx && gqa_vec2_on(D, pos_i) && !_d_gqa_oacc.empty()) {
          encode_gqa_vec2_(enc, bs.q3, qoff, kp, vp, bs.at, qoff, pos_i,
              scale, D, Hq, Hkv, page_tokens, n_pages_v[(std::size_t)i],
              bs.pgt, (std::size_t)i * pt_stride * 4);
          continue;
        }
        const bool use_mb256 = long_ctx && (D == 256);
        const bool use_mb128 =
            long_ctx && (D <= 128) && _fn_sdpa_paged_mb.valid();
        enc.set_function(use_mb256 ? _fn_sdpa_paged_mb256
                                   : (use_mb128 ? _fn_sdpa_paged_mb
                                                : _fn_sdpa_paged));
        enc.set_buffer(0, bs.q3, qoff);
        enc.set_buffer(1, kp); enc.set_buffer(2, vp);
        enc.set_buffer(3, bs.at, qoff);
        enc.set_constant(4, scale); enc.set_constant(5, D);
        enc.set_constant(6, Hq); enc.set_constant(7, Hkv);
        const int one = 1; enc.set_constant(8, one);
        enc.set_constant(9, pos_i); enc.set_constant(10, page_tokens);
        enc.set_constant(11, n_pages_v[(std::size_t)i]);
        enc.set_buffer(12, bs.pgt, (std::size_t)i * pt_stride * 4);
        const unsigned w =
            use_mb256 ? 32u * 16u : (use_mb128 ? 32u * 32u : 32u);
        enc.dispatch({w, (unsigned)Hq, 1}, {w, 1, 1});
      }
      if (use_shared) {
        // PHASE A: shared prefix over all N branches, read once. Branch 0's
        // page table (offset 0) is the shared prefix (identical across
        // branches). No causal mask -- the whole prefix precedes every
        // branch's decode position. Writes un-normalized O/m/l to shacc/shm/shl.
        enc.set_function(_fn_sdpa_shared_mb256);
        enc.set_buffer(0, bs.q3);
        enc.set_buffer(1, kp); enc.set_buffer(2, vp);
        enc.set_buffer(3, bs.shacc); enc.set_buffer(4, bs.shm);
        enc.set_buffer(5, bs.shl);
        enc.set_constant(6, scale); enc.set_constant(7, D);
        enc.set_constant(8, Hq); enc.set_constant(9, Hkv);
        enc.set_constant(10, N); enc.set_constant(11, page_tokens);
        enc.set_constant(12, shared_pages);
        enc.set_buffer(13, bs.pgt, 0);
        enc.dispatch({32u * 16u, (unsigned)Hq, 1}, {32u * 16u, 1, 1});
        // PHASE B: per branch -- scan its PRIVATE pages (offset past the
        // shared prefix) and merge with its phase-A shared partial. Each branch
        // writes its own bs.at slice -> the N merges are independent, so run
        // them in one concurrent sub-encoder to overlap.
        auto _bcg = enc.concurrent_scope(decode_batch_concurrent_() && N > 1);
        for (int i = 0; i < N; ++i) {
          const std::size_t qoff = (std::size_t)i * qd * 2;
          const int pos_i = slots[(std::size_t)i].position;
          const int n_priv = n_pages_v[(std::size_t)i] - shared_pages;
          enc.set_function(_fn_sdpa_merge_mb256);
          enc.set_buffer(0, bs.q3, qoff);
          enc.set_buffer(1, kp); enc.set_buffer(2, vp);
          enc.set_buffer(3, bs.at, qoff);
          enc.set_constant(4, scale); enc.set_constant(5, D);
          enc.set_constant(6, Hq); enc.set_constant(7, Hkv);
          const int one = 1; enc.set_constant(8, one);
          enc.set_constant(9, pos_i); enc.set_constant(10, page_tokens);
          enc.set_constant(11, n_priv);
          enc.set_buffer(12, bs.pgt,
              ((std::size_t)i * pt_stride + (std::size_t)shared_pages * 3) * 4);
          enc.set_buffer(13, bs.shacc, (std::size_t)i * qd * sizeof(float));
          enc.set_buffer(14, bs.shm, (std::size_t)i * Hq * sizeof(float));
          enc.set_buffer(15, bs.shl, (std::size_t)i * Hq * sizeof(float));
          enc.dispatch({32u * 16u, (unsigned)Hq, 1}, {32u * 16u, 1, 1});
        }
      }
      if (gate) {
        enc.set_function(_fn_mul_sigmoid);
        enc.set_buffer(0, bs.at); enc.set_buffer(1, bs.gate3);
        enc.set_buffer(2, bs.at); enc.set_constant(3, N * qd);
        enc.dispatch({(unsigned)(N * qd), 1, 1}, {256, 1, 1});
      }
      if (_prism) { prism_rows_(enc, bs.at, 0, bs.at, 0, N, qd); }
      if (_mixed) {
        vqmm_(enc, N, ly.ow, ly.os, ly.ob, ly.o_bits, bs.at, bs.ao, qd, H);
      } else {
        qmm(ly.ow, ly.os, ly.ob, bs.at, bs.ao, qd, H);
      }
      residual(bs.x, bs.ao, bs.x, N * H);
    } else {
      const int Nf = Cd + vald + 2 * Hv;
      // GDN-input layout / conv x-stride: fused (uniform) packs qkv|z|a|b in one
      // [N,Nf] row (conv reads the qkv part at stride Nf); mixed de-fuses qkv ->
      // its own [N,Cd] buffer (conv stride Cd), z/a/b to their own buffers;
      // dense a|b beside an affine q|k|v|z rows of Cd + vald.
      const int gdn_in_stride = _mixed ? Cd : _ab_dense ? Cd + vald : Nf;
      if (_ab_dense) {
        const std::size_t ab = (std::size_t)Hv * H * 2;
        qmm(ly.iqw, ly.iqs, ly.iqb, bs.hn, bs.mixqkv, H, Cd + vald);
        hslice(bs.mixqkv, 0, bs.zbuf, 0, N, Cd + vald, vald, Cd);
        dense_gemm_(enc, ly.kqab.subview(0, ab), bs.hn, bs.abuf, H, Hv, N);
        dense_gemm_(enc, ly.kqab.subview(ab, ab), bs.hn, bs.bbuf, H, Hv, N);
      } else if (_mixed) {
        vqmm_(enc, N, ly.iqw, ly.iqs, ly.iqb, ly.qkv_bits, bs.hn, bs.mixqkv,
              H, Cd);
        vqmm_(enc, N, ly.izw, ly.izs, ly.izb, ly.z_bits, bs.hn, bs.zbuf,
              H, vald);
        vqmm_(enc, N, ly.iaw, ly.ias, ly.iab, ly.a_bits, bs.hn, bs.abuf, H, Hv);
        vqmm_(enc, N, ly.ibw, ly.ibs, ly.ibb, ly.b_bits, bs.hn, bs.bbuf, H, Hv);
      } else {
        qmm(ly.iqw, ly.iqs, ly.iqb, bs.hn, bs.mixqkv, H, Nf);
        hslice(bs.mixqkv, 0, bs.zbuf, 0, N, Nf, vald, Cd);
        hslice(bs.mixqkv, 0, bs.abuf, 0, N, Nf, Hv, Cd + vald);
        hslice(bs.mixqkv, 0, bs.bbuf, 0, N, Nf, Hv, Cd + vald + Hv);
      }
      // Per-branch GDN over each branch's OWN conv/ssm state + disjoint output
      // slices -> the N branches are independent. Phase-interleave the chain
      // (all conv1d+g_beta, then all qk_norm, then all ssm, then all gated_rms),
      // each phase a concurrent sub-encoder, so the branches overlap. Off ->
      // the scopes are no-ops and the phases run serially (same result; deps
      // preserved by the phase order conv1d -> qk_norm -> ssm -> gated_rms).
      const bool bconc = decode_batch_concurrent_() && N > 1;
      const int one = 1;
      const float inv_scale = 1.0f / std::sqrt((float)Dk);
      const float s_q = inv_scale * inv_scale, s_k = inv_scale;
      {   // phase A: conv1d + g_beta (mutually independent, per branch)
        auto _g = enc.concurrent_scope(bconc);
        for (int i = 0; i < N; ++i) {
          // the state through the GDN ring's read / write slots: the
          // canonical buffer both when the ring is off (in place), apart
          // under a handshake (encode_batched_step_)
          const SharedBuffer* cs = _ctx->conv_read(cids[(std::size_t)i], L);
          const SharedBuffer* cw = _ctx->conv_write(cids[(std::size_t)i], L);
          const std::size_t coff = (std::size_t)i * Cd * 2;
          const std::size_t moff = (std::size_t)i * gdn_in_stride * 2;
          enc.set_function(_fn_gdn_conv1d);
          enc.set_buffer(0, *cs); enc.set_buffer(1, bs.mixqkv, moff);
          enc.set_buffer(2, ly.conv_w); enc.set_buffer(3, bs.convout, coff);
          enc.set_constant(4, one); enc.set_constant(5, Cd);
          enc.set_constant(6, K); enc.set_constant(7, gdn_in_stride);
          enc.set_constant(8, keyd);
          enc.set_buffer(9, *cw);
          enc.dispatch({(unsigned)Cd, 1, 1}, {256, 1, 1});
          enc.set_function(_fn_gdn_g_beta);
          enc.set_buffer(0, bs.abuf, (std::size_t)i * Hv * 2);
          enc.set_buffer(1, bs.bbuf, (std::size_t)i * Hv * 2);
          enc.set_buffer(2, ly.A_log); enc.set_buffer(3, ly.dt_bias);
          enc.set_buffer(4, bs.gbuf, (std::size_t)i * Hv * 4);
          enc.set_buffer(5, bs.betabuf, (std::size_t)i * Hv * 4);
          enc.set_constant(6, Hv); enc.set_constant(7, one);
          enc.dispatch({(unsigned)Hv, 1, 1}, {256, 1, 1});
        }
      }
      {   // phase B: qk_norm (reads conv output)
        auto _g = enc.concurrent_scope(bconc);
        for (int i = 0; i < N; ++i) {
          const std::size_t coff = (std::size_t)i * Cd * 2;
          enc.set_function(_fn_gdn_qk_norm);
          enc.set_buffer(0, bs.convout, coff);
          enc.set_constant(1, Hk); enc.set_constant(2, Dk);
          enc.set_constant(3, s_q); enc.set_constant(4, s_k);
          enc.set_constant(5, _gdn_qk_eps);
          enc.dispatch({128, (unsigned)(2 * Hk), 1}, {128, 1, 1});
        }
      }
      {   // phase C: ssm step (reads qk-normed conv output + g/beta + ssm state)
        auto _g = enc.concurrent_scope(bconc);
        for (int i = 0; i < N; ++i) {
          const SharedBuffer* ss = _ctx->ssm_read(cids[(std::size_t)i], L);
          const SharedBuffer* sw = _ctx->ssm_write(cids[(std::size_t)i], L);
          const std::size_t coff = (std::size_t)i * Cd * 2;
          enc.set_function(_fn_gdn_step);
          enc.set_buffer(0, bs.convout, coff);
          enc.set_buffer(1, bs.convout, coff + (std::size_t)keyd * 2);
          enc.set_buffer(2, bs.convout, coff + (std::size_t)2 * keyd * 2);
          enc.set_buffer(3, bs.gbuf, (std::size_t)i * Hv * 4);
          enc.set_buffer(4, bs.betabuf, (std::size_t)i * Hv * 4);
          enc.set_buffer(5, *ss);
          enc.set_buffer(6, bs.ygdn, (std::size_t)i * vald * 2);
          enc.set_buffer(7, *sw);
          enc.set_constant(8, one);
          // strided GQA for a GGUF -- see _gdn_strided_v
          enc.set_constant(9, _gdn_strided_v ? -Hk : Hk);
          enc.set_constant(10, Hv);
          enc.dispatch({32, (unsigned)Dv, (unsigned)Hv}, {32, 4, 1});
        }
      }
      {   // phase D: gated RMSNorm
        auto _g = enc.concurrent_scope(bconc);
        for (int i = 0; i < N; ++i) {
          enc.set_function(_fn_gdn_gated_rms);
          enc.set_buffer(0, bs.ygdn, (std::size_t)i * vald * 2);
          enc.set_buffer(1, ly.gdn_norm);
          enc.set_buffer(2, bs.zbuf, (std::size_t)i * vald * 2);
          enc.set_buffer(3, bs.normout, (std::size_t)i * vald * 2);
          enc.set_constant(4, Dv); enc.set_constant(5, eps);
          enc.dispatch({128, (unsigned)Hv, 1}, {128, 1, 1});
        }
      }
      if (_prism) {
        // The step's output is spent; the rotated rows land there.
        prism_rows_(enc, bs.normout, 0, bs.ygdn, 0, N, vald, false,
                    _prism_grouped);
      }
      if (_mixed) {
        vqmm_(enc, N, ly.gow, ly.gos, ly.gob, ly.gout_bits, bs.normout, bs.ao,
              vald, H);
      } else {
        qmm(ly.gow, ly.gos, ly.gob, _prism ? bs.ygdn : bs.normout, bs.ao,
            vald, H);
      }
      residual(bs.x, bs.ao, bs.x, N * H);
    }
    // MLP (batched over ALL N rows -- every branch needs its logits). MoE
    // routes each branch independently (shared helper, M=N); uniform fuses
    // gate|up (one swiglu GEMV); mixed de-fuses gate/up/down per-tensor.
    rms(bs.x, 0, ly.post_ln, bs.hn, 0, N, H);
    if (_prism) { prism_rows_(enc, bs.hn, 0, bs.hn, 0, N, H); }
    if (c.is_moe()) {
      encode_moe_mlp_(enc, ly, N, bs.x, bs.hn, bs.moe_logits, bs.moe_eid,
                      bs.moe_w, bs.moe_act, bs.moe_part, bs.moe_out,
                      bs.moe_ssg, bs.moe_sout, bs.moe_gate);
    } else {
      if (_mixed) {
        if (ly.mlp_fused) {
          qmm_auto_swiglu_(enc, N, ly.guw, ly.gus, ly.gub, bs.hn, bs.sg, H,
                           2 * ffn);
        } else {
          vqmm_(enc, N, ly.guw, ly.gus, ly.gub, ly.gate_bits, bs.hn, bs.sg, H,
                ffn);
          vqmm_(enc, N, ly.uw, ly.us, ly.ub, ly.up_bits, bs.hn, bs.upb, H, ffn);
          enc.set_function(_fn_swiglu);
          enc.set_buffer(0, bs.sg); enc.set_buffer(1, bs.upb);
          enc.set_buffer(2, bs.sg); enc.set_constant(3, N * ffn);
          enc.dispatch({(unsigned)(N * ffn), 1, 1}, {256, 1, 1});
        }
        vqmm_(enc, N, ly.dw, ly.ds, ly.db, ly.down_bits, bs.sg, bs.ao, ffn, H);
      } else {
        qmm_auto_swiglu_(enc, N, ly.guw, ly.gus, ly.gub, bs.hn, bs.sg, H,
                         2 * ffn);
        if (_prism) { prism_rows_(enc, bs.sg, 0, bs.sg, 0, N, ffn); }
        qmm(ly.dw, ly.ds, ly.db, bs.sg, bs.ao, ffn, H);
      }
      residual(bs.x, bs.ao, bs.x, N * H);
    }
  }
  // Final norm + lm_head over ALL N rows.
  rms(bs.x, 0, _final_ln, bs.hn, 0, N, H);
  if (!head) { return; }
  if (_prism) { prism_rows_(enc, bs.hn, 0, bs.hn, 0, N, H); }
  if (_dense_embed) {
    dense_gemm_(enc, _tied ? _embed_w : _lm_w, bs.hn, bs.logits, H, c.vocab, N);
  } else if (_mixed) {
    const int lb = _tied ? _embed_bits : _lm_bits;
    vqmm_(enc, N, _tied ? _embed_w : _lm_w, _tied ? _embed_s : _lm_s,
          _tied ? _embed_b : _lm_b, lb, bs.hn, bs.logits, H, c.vocab);
  } else {
    qmm(_tied ? _embed_w : _lm_w, _tied ? _embed_s : _lm_s,
        _tied ? _embed_b : _lm_b, bs.hn, bs.logits, H, c.vocab);
  }
}

bool
MetalQwenModel::decode_batched_step(
    std::span<const ContextId>    cids,
    std::span<const std::int32_t> in_tokens,
    std::span<const std::int32_t> rope_pos,
    std::vector<float>&           out_logits)
{
  const int N = (int)cids.size();
  if (N <= 0 || (int)in_tokens.size() != N) { return false; }
  if (!rope_pos.empty() && (int)rope_pos.size() != N) { return false; }
  // A hyper-connection model: forward_hc_'s batched step, a context a
  // row (kHcBatchRows at a time) -- the weights read once for its rows,
  // each context's own state, page table and keys apart.
  if (_cfg.hc()) {
    out_logits.clear();
    for (int i0 = 0; i0 < N; i0 += kHcBatchRows) {
      const int m = std::min(kHcBatchRows, N - i0);
      HcRun run;
      run.seg_cids = cids.subspan((std::size_t)i0, (std::size_t)m);
      if (!rope_pos.empty()) {
        run.seg_rope = rope_pos.subspan((std::size_t)i0, (std::size_t)m);
      }
      std::vector<float> rows;
      const std::vector<float> last = forward_hc_(
          cids[(std::size_t)i0],
          in_tokens.subspan((std::size_t)i0, (std::size_t)m), nullptr,
          nullptr, nullptr, -1, &rows, &run);
      if (last.empty() ||
          rows.size() != (std::size_t)m * (std::size_t)_cfg.vocab) {
        return false;
      }
      out_logits.insert(out_logits.end(), rows.begin(), rows.end());
    }
    return true;
  }
  if (!_fn_embed.valid()) { return false; }
  // Mixed-precision (OptiQ) is supported: encode_batched_step_ de-fuses the
  // projections per-tensor (vqmm_), like the verify/single decode. The affine
  // embed (_embed_w) is built for mixed too. (k-quant batched is a separate
  // path -- its q6_K embed gather isn't wired into this affine-embed step.)
  if (!ensure_bscratch_(_bdec, N)) { return false; }
  BScratch& bs = _bdec;
  const Config& c = _cfg;
  const int H = c.hidden;
  const std::size_t pt_stride = (std::size_t)_ctx->max_pages() * 3;

  std::vector<ContextManager::AppendSlot> slots((std::size_t)N);
  std::vector<std::size_t> page_offs((std::size_t)N);
  std::vector<int> n_pages_v((std::size_t)N);
  std::vector<int> rope_pos_v((std::size_t)N);
  auto* tok = static_cast<std::int32_t*>(bs.tok_in.contents());
  auto* pgt = static_cast<std::int32_t*>(bs.pgt.contents());
  for (int i = 0; i < N; ++i) {
    slots[(std::size_t)i] = _ctx->append(cids[(std::size_t)i], 1);
    if (!slots[(std::size_t)i].valid()) { return false; }
    page_offs[(std::size_t)i] =
        (std::size_t)slots[(std::size_t)i].page_id.v * _ctx->page_stride_bytes();
    n_pages_v[(std::size_t)i] = _ctx->fill_page_table(
        cids[(std::size_t)i], pgt + (std::size_t)i * pt_stride);
    // rope_pos[i] < 0 (or an empty span) => sequential text decode at the KV
    // slot position; >= 0 => the mROPE-advanced position (post-image).
    rope_pos_v[(std::size_t)i] =
        (rope_pos.empty() || rope_pos[(std::size_t)i] < 0)
            ? slots[(std::size_t)i].position
            : rope_pos[(std::size_t)i];
    tok[i] = in_tokens[(std::size_t)i];
  }
  metal_compute::CommandStream& stream = spec_stream_();
  {
    ComputeEncoder enc = stream.begin_compute();
    // In-stream embed gather: N tokens -> bs.x[N, H].
    enc.set_function(_fn_embed);
    enc.set_buffer(0, bs.tok_in); enc.set_buffer(1, _embed_w);
    enc.set_buffer(2, _embed_s); enc.set_buffer(3, _embed_b);
    enc.set_buffer(4, bs.x); enc.set_constant(5, H);
    enc.dispatch({(unsigned)H, (unsigned)N, 1}, {256, 1, 1});
    if (_prism) { prism_rows_(enc, bs.x, 0, bs.x, 0, N, H, true); }
    encode_batched_step_(enc, bs, cids, slots, page_offs, n_pages_v,
                         rope_pos_v,
                         shared_prefix_pages_(pgt, n_pages_v, N, pt_stride));
  }
  stream.commit().wait();
  // [N, vocab] f16 -> host f32 (the caller samples each row).
  out_logits.resize((std::size_t)N * c.vocab);
  read_elt_(bs.logits.contents(), out_logits.data(),
            (std::size_t)N * c.vocab, c.use_bf16);
  return true;
}

const SharedBuffer*
MetalQwenModel::decode_batched_embedding_hidden(
    std::span<const ContextId> cids, const SharedBuffer& emb,
    const std::function<void(ComputeEncoder&, const SharedBuffer&)>*
        post_hidden)
{
  const int N = (int)cids.size();
  const int H = _cfg.hidden;
  if (N <= 0 || emb.byte_size() < (std::size_t)N * H * 2) { return nullptr; }
  // The batched forward runs the affine projections only: a stack held
  // dense (bf16 as published) has none, so it steps one context at a time.
  // A looped stack's state is a visit's, which that forward does not walk.
  if (_dense || _cfg.hc() || _cfg.looped()) { return nullptr; }
  if (!ensure_bscratch_(_bdec, N)) { return nullptr; }
  BScratch& bs = _bdec;
  const std::size_t pt_stride = (std::size_t)_ctx->max_pages() * 3;
  std::vector<ContextManager::AppendSlot> slots((std::size_t)N);
  std::vector<std::size_t> page_offs((std::size_t)N);
  std::vector<int> n_pages_v((std::size_t)N);
  std::vector<int> rope_pos_v((std::size_t)N);
  auto* pgt = static_cast<std::int32_t*>(bs.pgt.contents());
  for (int i = 0; i < N; ++i) {
    slots[(std::size_t)i] = _ctx->append(cids[(std::size_t)i], 1);
    if (!slots[(std::size_t)i].valid()) { return nullptr; }
    page_offs[(std::size_t)i] =
        (std::size_t)slots[(std::size_t)i].page_id.v *
        _ctx->page_stride_bytes();
    n_pages_v[(std::size_t)i] = _ctx->fill_page_table(
        cids[(std::size_t)i], pgt + (std::size_t)i * pt_stride);
    rope_pos_v[(std::size_t)i] = slots[(std::size_t)i].position;
  }
  // The caller's rows ARE the residual stream's input.
  std::memcpy(bs.x.contents(), emb.contents(), (std::size_t)N * H * 2);
  // One step a call, every call on the model's kept stream: a fresh queue's
  // first commit costs ~1-2 ms a step (VPIPE_SPEC_STREAM=0 the A/B).
  metal_compute::CommandStream& stream = spec_stream_();
  {
    ComputeEncoder enc = stream.begin_compute();
    encode_batched_step_(enc, bs, cids, slots, page_offs, n_pages_v,
                         rope_pos_v,
                         shared_prefix_pages_(pgt, n_pages_v, N, pt_stride),
                         /*head=*/false);
    if (post_hidden != nullptr) { (*post_hidden)(enc, bs.hn); }
  }
  if (!stream.commit().wait_ok()) { return nullptr; }
  return &bs.hn;
}

std::vector<std::vector<std::int32_t>>
MetalQwenModel::decode_batched_argmax(
    std::span<const ContextId> cids,
    std::span<const std::int32_t> first_tokens, int n_steps)
{
  const int N = (int)cids.size();
  std::vector<std::vector<std::int32_t>> out((std::size_t)N);
  if (N == 0 || (int)first_tokens.size() != N || n_steps <= 0) { return out; }
  const Config& c = _cfg;
  std::vector<std::int32_t> cur(first_tokens.begin(), first_tokens.end());
  std::vector<float> logits;
  for (int s = 0; s < n_steps; ++s) {
    if (!decode_batched_step(
            cids, std::span<const std::int32_t>(cur.data(), cur.size()),
            std::span<const std::int32_t>(), logits)) {
      break;
    }
    for (int i = 0; i < N; ++i) {
      const float* row = logits.data() + (std::size_t)i * c.vocab;
      std::int32_t best = 0; float bv = row[0];
      for (int v = 1; v < c.vocab; ++v) {
        if (row[v] > bv) { bv = row[v]; best = v; }   // ties -> lowest index
      }
      out[(std::size_t)i].push_back(best);
      cur[(std::size_t)i] = best;
    }
  }
  return out;
}

// ---- Batched pipelined decode (bdecode_*) ----------------------------

void
MetalQwenModel::encode_sample_batched_(
    metal_compute::ComputeEncoder& enc,
    const metal_compute::SharedBuffer& gen_ids, int out_idx, int n,
    const GpuSamplerParams& sp, std::uint32_t step_seed)
{
  const int V = _cfg.vocab;
  for (int b = 0; b < n; ++b) {
    // gen_ids is [cap][N] step-major: row out_idx, column b.
    const std::size_t out_off =
        (std::size_t)(out_idx * n + b) * sizeof(std::int32_t);
    // Shared partial/histogram scratch is reused across branches: the serial
    // encoder serialises the WAR hazard, so no per-branch scratch is needed.
    if (sp.greedy) {
      encode_argmax_(enc, _bdec.logits, (std::size_t)b * V * 2,   // 2B / elt
                     gen_ids, out_off, V);
    } else {
      // Per-branch seed so branches don't sample in lock-step.
      const std::uint32_t seed_b =
          step_seed ^ (std::uint32_t)(0x9e3779b9u * (std::uint32_t)(b + 1));
      encode_sample_core_(enc, _bdec.logits, (std::size_t)b * V * 2,
                          gen_ids, out_off, _bdec_sess.sample_ws,
                          (std::size_t)b * V * 2, _bdec_sess.seen,
                          (std::size_t)b * V, sp, seed_b, V);
    }
  }
}

bool
MetalQwenModel::bdecode_begin(std::span<const ContextId> cids,
                              std::span<const std::int32_t> first_tokens,
                              const GpuSamplerParams& sp, int max_tokens,
                              std::span<const std::int32_t> rope_pos)
{
  const int N = (int)cids.size();
  if (N <= 0 || (int)first_tokens.size() != N) { return false; }
  if (!rope_pos.empty() && (int)rope_pos.size() != N) { return false; }
  if (_cfg.hc()) { return false; }  // one context a forward (above)
  if (!_fn_embed.valid() || !_fn_argmax.valid()
      || (!sp.greedy && !_fn_sample.valid())) {
    return false;
  }
  // Mixed-precision (OptiQ) supported: encode_batched_step_ de-fuses the
  // projections per-tensor (vqmm_). Shares the encoder with the sync path.
  if (!ensure_bscratch_(_bdec, N)) { return false; }
  if (max_tokens < 1) { max_tokens = 1; }

  BDecode& bd = _bdec_sess;
  bd = BDecode{};
  bd.cids.assign(cids.begin(), cids.end());
  bd.sp = sp;
  bd.n = N;
  // Run-ahead depth (default 2): the batched step's CPU encode (per-branch
  // attention/GDN dispatches x N) plus the driver's emit/stop-check gap are
  // hidden under the in-flight GPU step. Depth-1 restores the old lockstep.
  // No rollback cost: see the BDecode comment (constant-N never rolls back).
  bd.depth = 2;
  if (const char* e = std::getenv("VPIPE_QWEN_BDECODE_DEPTH")) {
    bd.depth = std::max(1, std::min(4, std::atoi(e)));
  }
  bd.cap = max_tokens + 1 + bd.depth;
  bd.produced = 1;                 // row 0 = first_tokens
  bd.committed = 1;                // next commit writes row 1
  bd.rope_base.resize((std::size_t)N);
  bd.kv_base.resize((std::size_t)N);
  for (int i = 0; i < N; ++i) {
    bd.rope_base[(std::size_t)i] =
        (rope_pos.empty() || rope_pos[(std::size_t)i] < 0)
            ? -1 : rope_pos[(std::size_t)i];
    bd.kv_base[(std::size_t)i] = _ctx->seq_len_of(cids[(std::size_t)i]);
  }
  bd.gen_ids = _mc->make_shared_buffer(
      (std::size_t)bd.cap * N * sizeof(std::int32_t));
  if (bd.gen_ids.empty()) { bd = BDecode{}; return false; }
  auto* g = static_cast<std::int32_t*>(bd.gen_ids.contents());
  for (int i = 0; i < N; ++i) { g[i] = first_tokens[(std::size_t)i]; }

  if (!sp.greedy) {
    bd.sample_ws = _mc->make_shared_buffer((std::size_t)N * _cfg.vocab * 2);
    bd.seen = _mc->make_shared_buffer((std::size_t)N * _cfg.vocab);   // uint8
    if (bd.sample_ws.empty() || bd.seen.empty()) { bd = BDecode{}; return false; }
    std::memset(bd.seen.contents(), 0, (std::size_t)N * _cfg.vocab);
    auto* sb = static_cast<std::uint8_t*>(bd.seen.contents());
    for (int i = 0; i < N; ++i) {
      const std::int32_t t = first_tokens[(std::size_t)i];
      if (t >= 0 && t < _cfg.vocab) { sb[(std::size_t)i * _cfg.vocab + t] = 1; }
    }
  }
  bd.stream = _mc->make_command_stream();
  bd.ev = _mc->make_event();
  bd.active = true;
  return true;
}

bool
MetalQwenModel::bdecode_commit()
{
  BDecode& bd = _bdec_sess;
  if (!bd.active || (int)bd.ring.size() >= bd.depth) { return false; }
  const int N = bd.n;
  const int in_idx = bd.committed - 1;
  const int out_idx = bd.committed;
  if (out_idx >= bd.cap) { return false; }
  BScratch& bs = _bdec;
  const int H = _cfg.hidden;
  const std::size_t pt_stride = (std::size_t)_ctx->max_pages() * 3;

  std::vector<ContextManager::AppendSlot> slots((std::size_t)N);
  std::vector<std::size_t> page_offs((std::size_t)N);
  std::vector<int> n_pages_v((std::size_t)N), rope_pos_v((std::size_t)N);
  auto* pgt = static_cast<std::int32_t*>(bs.pgt.contents());
  for (int i = 0; i < N; ++i) {
    slots[(std::size_t)i] = _ctx->append(bd.cids[(std::size_t)i], 1);
    if (!slots[(std::size_t)i].valid()) { return false; }
    page_offs[(std::size_t)i] =
        (std::size_t)slots[(std::size_t)i].page_id.v * _ctx->page_stride_bytes();
    n_pages_v[(std::size_t)i] = _ctx->fill_page_table(
        bd.cids[(std::size_t)i], pgt + (std::size_t)i * pt_stride);
    const int pos = slots[(std::size_t)i].position;
    rope_pos_v[(std::size_t)i] =
        (bd.rope_base[(std::size_t)i] < 0)
            ? pos
            : bd.rope_base[(std::size_t)i] + (pos - bd.kv_base[(std::size_t)i]);
  }

  const std::uint64_t s = bd.gpu_step;
  bd.stream.encode_wait(bd.ev, s);
  {
    ComputeEncoder enc = bd.stream.begin_compute();
    // In-stream batched embed gather: gen_ids row in_idx [N] -> bs.x [N,H].
    enc.set_function(_fn_embed);
    enc.set_buffer(0, bd.gen_ids,
                   (std::size_t)in_idx * N * sizeof(std::int32_t));
    enc.set_buffer(1, _embed_w); enc.set_buffer(2, _embed_s);
    enc.set_buffer(3, _embed_b); enc.set_buffer(4, bs.x);
    enc.set_constant(5, H);
    enc.dispatch({(unsigned)H, (unsigned)N, 1}, {256, 1, 1});
    if (_prism) { prism_rows_(enc, bs.x, 0, bs.x, 0, N, H, true); }

    encode_batched_step_(enc, bs,
                         std::span<const ContextId>(bd.cids.data(),
                                                    bd.cids.size()),
                         slots, page_offs, n_pages_v, rope_pos_v,
                         shared_prefix_pages_(pgt, n_pages_v, N, pt_stride));

    const std::uint32_t step_seed = (std::uint32_t)(
        bd.sp.seed + 0x9e3779b9ull * (std::uint64_t)(s + 1));
    encode_sample_batched_(enc, bd.gen_ids, out_idx, N, bd.sp, step_seed);
  }
  bd.stream.encode_signal(bd.ev, s + 1);
  BDecode::InFlight f;
  f.fence = bd.stream.commit();
  f.idx = out_idx;
  bd.ring.push_back(std::move(f));
  bd.gpu_step = s + 1;
  bd.committed = out_idx + 1;
  return true;
}

bool
MetalQwenModel::bdecode_next(std::vector<std::int32_t>& out_tokens)
{
  BDecode& bd = _bdec_sess;
  if (bd.ring.empty()) { return false; }
  BDecode::InFlight f = std::move(bd.ring.front());
  bd.ring.pop_front();
  f.fence.wait();
  const int N = bd.n;
  out_tokens.resize((std::size_t)N);
  const auto* g = static_cast<const std::int32_t*>(bd.gen_ids.contents());
  for (int i = 0; i < N; ++i) {
    out_tokens[(std::size_t)i] = g[(std::size_t)f.idx * N + i];
  }
  bd.produced = f.idx + 1;
  return true;
}

void
MetalQwenModel::bdecode_end()
{
  // Drain any run-ahead tail. No rollback: the speculative steps' KV/GDN
  // advances are discarded with the branch contexts, exactly like the
  // over-advanced KV/GDN of a branch that stopped before the others.
  BDecode& bd = _bdec_sess;
  for (auto& f : bd.ring) { f.fence.wait(); }
  bd = BDecode{};
}


std::vector<float>
MetalQwenModel::forward(ContextId cid, std::int32_t token_id, int rope_pos)
{
  if (_cfg.hc()) {
    return forward_hc_(cid, std::span<const std::int32_t>(&token_id, 1),
                       nullptr, nullptr, nullptr, rope_pos, nullptr);
  }
  const Config& c = _cfg;
  const int H = c.hidden;
  if (!ensure_decode_scratch_()) {
    return {};
  }

  ContextManager::AppendSlot slot = _ctx->append(cid, 1);
  if (!slot.valid()) {
    return {};
  }
  const int pos = slot.position;
  // RoPE position for the full-attn layers: the KV slot position for text,
  // or an explicit override for post-image decode (where mROPE positions
  // diverge from KV slots).
  const int rpos = (rope_pos < 0) ? pos : rope_pos;
  const std::size_t page_off =
      (std::size_t)slot.page_id.v * _ctx->page_stride_bytes();
  const int n_pages =
      _ctx->fill_page_table(cid, static_cast<std::int32_t*>(_pgtab.contents()));

  // The embedding into the shared residual stream _d_x the encode helper
  // consumes: gathered in the decode's own command buffer where the
  // kernel loaded (the same rows), else the muxer's (a buffer of its own)
  // copied in.
  const bool fold_embed = embed_in_stream_ok_() && !_d_tok_in.empty();
  if (fold_embed) {
    *static_cast<std::int32_t*>(_d_tok_in.contents()) = token_id;
  } else {
    std::int32_t id1 = token_id;
    SharedBuffer emb =
        _muxer->fetch_text(std::span<const std::int32_t>(&id1, 1));
    if (emb.empty()) {
      return {};
    }
    std::memcpy(_d_x.contents(), emb.contents(), (std::size_t)H * 2);
  }

  // Decode profiler (VPIPE_QWEN_DECODE_PROFILE): split CPU encode time
  // from commit+GPU time (decode issues ~500 serial dispatches/token).
  static const bool kProf =
      std::getenv("VPIPE_QWEN_DECODE_PROFILE") != nullptr;
  const auto t_enc0 = std::chrono::steady_clock::now();
  metal_compute::CommandStream& stream = spec_stream_();
  long n_disp = 0;
  {
    ComputeEncoder enc = stream.begin_compute();
    if (fold_embed) { encode_embed_ids_(enc, _d_tok_in, 0, _d_x, 1); }
    encode_decode_step_(enc, cid, pos, rpos, page_off, n_pages, slot,
                        _pgtab, 0);
    n_disp = enc.dispatch_count();
  }
  const auto t_enc1 = std::chrono::steady_clock::now();
  stream.commit().wait();
  if (kProf) {
    const auto t_done = std::chrono::steady_clock::now();
    static double enc_ms = 0.0, gpu_ms = 0.0;
    static int cnt = 0;
    enc_ms += std::chrono::duration<double, std::milli>(t_enc1 - t_enc0).count();
    gpu_ms += std::chrono::duration<double, std::milli>(t_done - t_enc1).count();
    if (++cnt % 16 == 0) {
      std::printf("[qwen-decode-prof] encode %.3f ms | commit+gpu %.3f ms "
                  "| dispatches/token %ld (%d steps avg)\n",
                  enc_ms / cnt, gpu_ms / cnt, n_disp, cnt);
    }
  }

  std::vector<float> out((std::size_t)c.vocab);
  read_elt_(_d_logits.contents(), out.data(), (std::size_t)c.vocab,
            _cfg.use_bf16);
  return out;
}

std::vector<float>
MetalQwenModel::prefill(ContextId cid, const std::vector<std::int32_t>& ids)
{
  const int n = (int)ids.size();
  if (n <= 0) { return {}; }
  if (_cfg.hc()) {
    // In pieces (hc_piece_): a piece's activations scale with its rows
    // (the PLE and hyper-connection buffers are hc_count * hidden wide),
    // and each piece reads the routed experts it picks that the cache
    // lacks -- 512 of them top-10, so a few thousand rows pick most of
    // every layer's. MEASURED on the M4 Pro (64 GB, a 36 GB expert cache),
    // an 8192-token prompt: 2048-row pieces 43.1-43.7 s reading 55 GB,
    // one of 8192 34.1-36.1 s reading 46. With the MTP
    // head and the prefix seed on, each piece's (residual, next token)
    // pairs prime the head's KV as it goes (omlx's prompt priming).
    // A DFlash drafter attached decodes instead of the head, which is then
    // not primed; the rows its window sees are tapped for it instead.
    static const bool no_seed = std::getenv("VPIPE_MTP_NO_SEED") != nullptr;
    const bool prime = _hc_mtp != nullptr && _mtp_seed_enabled && !no_seed &&
                       _dflash == nullptr;
    std::vector<float> r;
    SharedBuffer resid;
    HcRun run;
    if (prime) { run.resid = &resid; }
    const int piece = hc_piece_(n);
    const HcTaps taps = hc_taps_begin_(cid, n, piece);
    // Each piece's n-gram rows read under the one before it
    // (VPIPE_QWEN_PLE_AHEAD=0: each at its own forward, an A/B).
    HcPleAhead ple_ahead;
    run.ple_ahead = hc_ple_ahead_() ? &ple_ahead : nullptr;
    for (int i = 0; i < n; i += piece) {
      const int m = std::min(piece, n - i);
      const std::span<const std::int32_t> part(ids.data() + i, (std::size_t)m);
      run.ple_next = i + m < n
                         ? std::span<const std::int32_t>(
                               ids.data() + i + m,
                               (std::size_t)std::min(piece, n - i - m))
                         : std::span<const std::int32_t>();
      hc_taps_piece_(taps, i, m, run);
      r = forward_hc_(cid, part, nullptr, nullptr, nullptr, -1, nullptr, &run);
      if (r.empty() || !hc_taps_ingest_(taps, i, m, run)) { return {}; }
      if (_prefill_progress) { _prefill_progress(i + m, n); }
      if (prime &&
          !hc_mtp_prime_(cid, resid, part, _ctx->seq_len_of(cid), nullptr)) {
        if (const SessionContextIntf* s = _mc->session()) {
          s->warn(fmt("[qwen] the MTP head's prompt priming failed; it "
                      "drafts from what it holds"));
        }
      }
    }
    return r;
  }
  if (n == 1) { return forward(cid, ids[0]); }   // decode path handles n=1
  SharedBuffer emb =
      _muxer->fetch_text(std::span<const std::int32_t>(ids.data(), ids.size()));
  if (emb.empty()) { return {}; }
  SharedBuffer x = _mc->make_shared_buffer((std::size_t)n * _cfg.hidden * 2);
  std::memcpy(x.contents(), emb.contents(), (std::size_t)n * _cfg.hidden * 2);
  // MTP prefix seed (opt-in: set_mtp_prefix_seed; VPIPE_MTP_NO_SEED hard-off):
  // ask forward_chunk_ for the per-position post-norm hiddens and remember the
  // prefix ids so mtp_decode can populate the drafter's KV with the prompt.
  static const bool seed_off = std::getenv("VPIPE_MTP_NO_SEED") != nullptr;
  const bool seed = _mtp.ok && _mtp_seed_enabled && !seed_off;
  SharedBuffer allh;
  // DFlash drafter attached: tap its layers over the rows its window can
  // see and feed them to its context cache, so the first draft of the
  // decode that follows already conditions on the prompt.
  const bool dtap = _dflash != nullptr;
  const int pos0 = dtap ? _ctx->seq_len_of(cid) : 0;
  const int trows = dtap ? dflash_tap_rows_(n) : 0;
  std::vector<int> tl;
  SharedBuffer taps;
  if (dtap && trows > 0) {
    tl = _dflash->config().target_layer_ids;
    taps = _mc->make_shared_buffer(tl.size() * (std::size_t)trows *
                                   _cfg.hidden * 2);
  }
  const bool tapping = !taps.empty();
  // A long prompt goes in pieces -- unless the MTP seed or the DFlash taps
  // need the whole of it in one forward.
  if (!seed && !tapping && n > prefill_piece_()) {
    return forward_pieces_(cid, x, n);
  }
  std::vector<float> r =
      forward_chunk_(cid, x, n, nullptr, nullptr, false, nullptr, false,
                     nullptr, seed ? &allh : nullptr,
                     tapping ? &tl : nullptr, tapping ? &taps : nullptr, 0,
                     -1, nullptr, nullptr, tapping ? n - trows : 0);
  if (seed && !allh.empty()) {
    _mtp_prefix_h = std::move(allh);
    _mtp_prefix_ids = ids;
    _mtp_prefix_len = n;
    _mtp_prefix_valid = true;
  }
  if (tapping && !r.empty()) {
    // A prefill at position 0 is a fresh context, whatever its id: ids are
    // recycled, and a recycled one must not see the last conversation.
    dflash_bind_ctx_(cid, pos0 == 0);
    metal_compute::CommandStream st = _mc->make_command_stream();
    {
      ComputeEncoder enc = st.begin_compute();
      _dflash->encode_ingest(enc, taps, trows, 0, trows, pos0 + n - trows);
    }
    st.commit().wait();
  }
  return r;
}

std::vector<float>
MetalQwenModel::prefill_multimodal(ContextId cid,
                                   const std::vector<float>& embeddings,
                                   const std::vector<std::int32_t>& position_ids)
{
  dflash_untapped_(cid);
  const int H = _cfg.hidden;
  const int n = (int)(embeddings.size() / (std::size_t)H);
  if (n <= 0) { return {}; }
  const bool bf16 = _cfg.use_bf16;
  auto store_elt = [&](float f) -> std::uint16_t {
    if (bf16) { return f32_to_bf16_(f); }
    _Float16 h = (_Float16)f; std::uint16_t b; std::memcpy(&b, &h, 2); return b;
  };
  SharedBuffer x = _mc->make_shared_buffer((std::size_t)n * H * 2);
  auto* xp = static_cast<std::uint16_t*>(x.contents());
  for (std::size_t i = 0; i < (std::size_t)n * H; ++i) {
    xp[i] = store_elt(embeddings[i]);
  }
  return prefill_multimodal_buf(cid, std::move(x), position_ids, n);
}

std::vector<float>
MetalQwenModel::prefill_multimodal_buf(
    ContextId cid, SharedBuffer&& x,
    const std::vector<std::int32_t>& position_ids, int n,
    const DeepstackInject* deepstack)
{
  dflash_untapped_(cid);
  const int H = _cfg.hidden;
  if (n <= 0 || x.byte_size() < (std::size_t)n * H * 2) { return {}; }
  if (_cfg.hc() && !hc_refuse_embeddings_()) { return {}; }
  const bool bf16 = _cfg.use_bf16;
  auto store_elt = [&](float f) -> std::uint16_t {
    if (bf16) { return f32_to_bf16_(f); }
    _Float16 h = (_Float16)f; std::uint16_t b; std::memcpy(&b, &h, 2); return b;
  };
  // mROPE cos/sin tables [n, rotary_dim] from the 3-axis position_ids +
  // per-pair axis lookup + inv_freq (cat([f,f]) layout: [d]==[d+half]).
  const int rd = _cfg.rotary_dim, half = rd / 2;
  const auto* invf = static_cast<const float*>(_inv_freq.contents());
  SharedBuffer cosb = _mc->make_shared_buffer((std::size_t)n * rd * 2);
  SharedBuffer sinb = _mc->make_shared_buffer((std::size_t)n * rd * 2);
  auto* cp = static_cast<std::uint16_t*>(cosb.contents());
  auto* sp = static_cast<std::uint16_t*>(sinb.contents());
  for (int t = 0; t < n; ++t) {
    for (int d = 0; d < half; ++d) {
      const int axis = (d < (int)_mrope_axis.size()) ? _mrope_axis[d] : 0;
      const float pos = (float)position_ids[(std::size_t)axis * n + t];
      const float ang = pos * invf[d];
      const std::uint16_t cc = store_elt(std::cos(ang));
      const std::uint16_t ss = store_elt(std::sin(ang));
      cp[(std::size_t)t * rd + d] = cc;
      cp[(std::size_t)t * rd + half + d] = cc;
      sp[(std::size_t)t * rd + d] = ss;
      sp[(std::size_t)t * rd + half + d] = ss;
    }
  }
  return forward_chunk_(cid, x, n, &cosb, &sinb);
}

std::vector<float>
MetalQwenModel::prefill_embeddings(ContextId cid,
                                   const std::vector<float>& embeddings, int n)
{
  dflash_untapped_(cid);
  const int H = _cfg.hidden;
  if (n <= 0 || embeddings.size() < (std::size_t)n * H) { return {}; }
  const bool bf16 = _cfg.use_bf16;
  auto store_elt = [&](float f) -> std::uint16_t {
    if (bf16) { return f32_to_bf16_(f); }
    _Float16 h = (_Float16)f; std::uint16_t b; std::memcpy(&b, &h, 2); return b;
  };
  SharedBuffer x = _mc->make_shared_buffer((std::size_t)n * H * 2);
  auto* xp = static_cast<std::uint16_t*>(x.contents());
  for (std::size_t i = 0; i < (std::size_t)n * H; ++i) {
    xp[i] = store_elt(embeddings[i]);
  }
  return prefill_embeddings_buf(cid, std::move(x), n);
}

std::vector<float>
MetalQwenModel::prefill_embeddings_buf(ContextId cid, SharedBuffer&& x, int n)
{
  dflash_untapped_(cid);
  const int H = _cfg.hidden;
  if (n <= 0 || x.byte_size() < (std::size_t)n * H * 2) { return {}; }
  if (_cfg.hc() && !hc_refuse_embeddings_()) { return {}; }
  // Plain 1-D RoPE over sequential positions (nullptr mrope tables).
  if (n > prefill_piece_()) { return forward_pieces_(cid, x, n); }
  return forward_chunk_(cid, x, n, nullptr, nullptr);
}

bool
MetalQwenModel::prefill_set_serves_(int n) const
{
  // The D=128 flash member needs 64-aligned pages, as the legacy one does.
  return _prefill_set.ready() && n >= _prefill_set.min_n()
      && (_cfg.head_dim == 256 || _ctx->page_tokens() % 64 == 0);
}

void
MetalQwenModel::tune_prefill_set_(int n)
{
  // Head dim 128's probe (~0.3 s on an M4 Pro) is paid by the first chunk
  // the set would serve, not at load: ASR, the conditioning encoders and
  // most chat turns never reach one. Runs its own command streams, so the
  // caller must have no encoder open.
  if (_cfg.head_dim != 128 || n < _prefill_set.min_n()
      || _prefill_set.ready()) {
    return;
  }
  TuningReport tuning;
  _prefill_set.prepare(_mc, {_cfg.head_dim, _cfg.n_heads, _cfg.n_kv_heads},
                       tuning, _cfg.autotune);
  const SessionContextIntf* s = _mc ? _mc->session() : nullptr;
  if (s != nullptr && !tuning.empty()) {
    s->log_debug(fmt("[qwen] prefill attention tuning {}ms: {}",
        (int)(tuning.total_ms() + 0.5), tuning.summary()));
  }
}

const char*
MetalQwenModel::prefill_attention_kernel(int n) const
{
  return prefill_set_serves_(n) ? _prefill_set.kernel_name(n) : "legacy";
}

int
MetalQwenModel::hc_piece_(int n) const
{
  // Balanced pieces of at most hc_piece_rows (VPIPE_QWEN_PREFILL_CHUNK's
  // fewer, if set), so the last is never a sliver.
  const int most =
      std::max(1, std::min(prefill_piece_(), hc_piece_rows(_cfg)));
  const int pieces = (std::max(n, 1) + most - 1) / most;
  return (std::max(n, 1) + pieces - 1) / pieces;
}

int
MetalQwenModel::prefill_piece_()
{
  // 8192 rows keep a piece's activations near 1.5 GB on Ministral-3 and
  // far above every attention kernel's crossover (2048).
  // VPIPE_QWEN_PREFILL_CHUNK sets it; 0 disables the split. Read at EACH
  // call, not latched: latched, the process's first prefill decided for
  // every later one, so a test setting it after another had prefilled
  // ran on the default (text_chat_stage.metal_chat_stream_speed).
  const char* e = std::getenv("VPIPE_QWEN_PREFILL_CHUNK");
  if (e == nullptr) { return 8192; }
  const int v = std::atoi(e);
  return v <= 0 ? std::numeric_limits<int>::max() : std::max(v, 512);
}

std::vector<float>
MetalQwenModel::forward_pieces_(ContextId cid, const SharedBuffer& x, int n)
{
  // Balanced pieces, so the last is never a sliver (a 1-row piece would
  // be a decode step's shape).
  const int pieces = (n + prefill_piece_() - 1) / prefill_piece_();
  const int size = (n + pieces - 1) / pieces;
  const std::size_t rowb = (std::size_t)_cfg.hidden * 2;
  std::vector<float> r;
  for (int r0 = 0; r0 < n; r0 += size) {
    const int m = std::min(size, n - r0);
    SharedBuffer part = _mc->make_shared_buffer((std::size_t)m * rowb);
    std::memcpy(part.contents(),
                static_cast<const std::uint8_t*>(x.contents())
                    + (std::size_t)r0 * rowb,
                (std::size_t)m * rowb);
    r = forward_chunk_(cid, part, m, nullptr, nullptr);
    if (r.empty()) { return r; }
    if (_prefill_progress) { _prefill_progress(r0 + m, n); }
  }
  return r;
}

metal_compute::SharedBuffer
MetalQwenModel::forward_embeddings_hidden(ContextId cid, const SharedBuffer& x,
                                          int n)
{
  const int H = _cfg.hidden;
  if (n <= 0 || x.byte_size() < (std::size_t)n * H * 2) { return {}; }
  SharedBuffer hidden;
  // return_hidden mode: appends to cid's paged KV, runs the layer stack +
  // final norm, and moves the last position's normed hidden into `hidden`.
  // While calibrating, force the full MLP on every layer (verify_all) so the
  // deepest layer's gate-up/down taps cover all positions, not just the last.
  forward_chunk_(cid, x, n, nullptr, nullptr,
                 /*verify_all=*/_calib_on, /*preds_out=*/nullptr,
                 /*return_hidden=*/true, &hidden);
  return hidden;
}

metal_compute::SharedBuffer
MetalQwenModel::forward_embeddings_hidden_all(ContextId cid,
                                              const SharedBuffer& x, int n)
{
  const int H = _cfg.hidden;
  if (n <= 0 || x.byte_size() < (std::size_t)n * H * 2) { return {}; }
  SharedBuffer last, all;
  // verify_all keeps the last layer's MLP on every row (a dense model
  // prunes it to the last row otherwise; a MoE never does).
  forward_chunk_(cid, x, n, nullptr, nullptr, /*verify_all=*/!_cfg.is_moe(),
                 /*preds_out=*/nullptr, /*return_hidden=*/true, &last, &all);
  return all;
}

metal_compute::SharedBuffer
MetalQwenModel::forward_embeddings_taps(ContextId cid, const SharedBuffer& x,
                                        int n,
                                        const std::vector<int>& tap_layers,
                                        int key_valid_len,
                                        const DeepstackInject* deepstack)
{
  const int H = _cfg.hidden;
  if (n <= 0 || tap_layers.empty()
      || x.byte_size() < (std::size_t)n * H * 2) {
    return {};
  }
  SharedBuffer taps =
      _mc->make_shared_buffer((std::size_t)tap_layers.size() * n * H * 2);
  if (taps.empty()) { return {}; }
  SharedBuffer hidden;   // discarded; return_hidden just skips the lm_head
  // Only layers up to the deepest tap are needed -- stop there (the trailing
  // layers' hidden states + KV are never read by the taps-only consumer). A
  // deepstack injection layer must also be reached, though its indexes (0..N-1)
  // are always below the tap layers.
  int stop = 0;
  for (int t : tap_layers) { stop = std::max(stop, t); }
  if (deepstack != nullptr) {
    for (int l : deepstack->layers) { stop = std::max(stop, l); }
  }
  forward_chunk_(cid, x, n, nullptr, nullptr,
                 /*verify_all=*/false, /*preds_out=*/nullptr,
                 /*return_hidden=*/true, &hidden, /*allhidden_out=*/nullptr,
                 &tap_layers, &taps, key_valid_len, stop, deepstack);
  return taps;
}

std::vector<SharedBuffer>
MetalQwenModel::forward_embeddings_taps_batch(
    const std::vector<SharedBuffer*>& xs, const std::vector<int>& ns,
    const std::vector<int>& tap_layers, int key_valid_len)
{
  const int H = _cfg.hidden;
  const std::size_t B = xs.size();
  if (B == 0 || ns.size() != B || tap_layers.empty()) { return {}; }
  if (_cfg.looped()) { return {}; }
  for (std::size_t b = 0; b < B; ++b) {
    if (xs[b] == nullptr || ns[b] <= 0 ||
        xs[b]->byte_size() < (std::size_t)ns[b] * H * 2) {
      return {};
    }
  }
  int stop = 0;
  for (int t : tap_layers) { stop = std::max(stop, t); }
  const int last = std::min(stop, _cfg.n_layers - 1);
  // Streamed layers per group: each group is read once and run over the
  // whole batch, so a wider group costs memory and saves nothing on the
  // read -- it only means fewer windows per sequence.
  int group = 2;
  if (const char* e = std::getenv("VPIPE_QWEN_BATCH_LAYERS")) {
    group = std::max(1, std::atoi(e));
  }
  std::vector<ContextId> cids(B);
  std::vector<SharedBuffer> taps(B);
  std::vector<PrefillWindow> wins(B);
  for (std::size_t b = 0; b < B; ++b) {
    cids[b] = _ctx->acquire_root();
    taps[b] = _mc->make_shared_buffer((std::size_t)tap_layers.size() *
                                      ns[b] * H * 2);
  }
  auto release = [&]() {
    for (std::size_t b = 0; b < B; ++b) {
      if (cids[b].valid()) { _ctx->release(cids[b]); }
    }
  };
  for (std::size_t b = 0; b < B; ++b) {
    if (!cids[b].valid() || taps[b].empty()) { release(); return {}; }
  }
  for (int L0 = 0; L0 <= last; ) {
    const bool streamed = _stream_layers && L0 >= _pinned_layers;
    int L1 = last + 1;
    if (streamed) {
      L1 = std::min(L0 + group, last + 1);
      // A layer residency is holding is already built -- and rebuilding
      // it here, then freeing it below, would drop it from under the
      // residency ledger.
      auto ours = [&](int L) { return !_rs || _rs->streamed(L); };
      for (int L = L0; L < L1; ++L) {
        if (!ours(L)) { continue; }
        if (!build_layer_(L)) {
          for (int k = L0; k < L; ++k) { if (ours(k)) { free_layer_(k); } }
          release();
          return {};
        }
      }
    } else if (_stream_layers) {
      L1 = std::min(_pinned_layers, last + 1);   // the resident prefix
    }
    for (std::size_t b = 0; b < B; ++b) {
      wins[b].begin = L0;
      wins[b].end = L1;
      SharedBuffer hidden;   // discarded, as in forward_embeddings_taps
      forward_chunk_(cids[b], *xs[b], ns[b], nullptr, nullptr,
                     /*verify_all=*/false, /*preds_out=*/nullptr,
                     /*return_hidden=*/true, &hidden,
                     /*allhidden_out=*/nullptr, &tap_layers, &taps[b],
                     key_valid_len, stop, /*deepstack=*/nullptr, &wins[b]);
    }
    // forward_chunk_ waited for its command buffer, so the GPU is done
    // with the group.
    if (streamed) {
      for (int L = L0; L < L1; ++L) {
        if (!_rs || _rs->streamed(L)) { free_layer_(L); }
      }
    }
    L0 = L1;
  }
  release();
  return taps;
}

// Like forward_embeddings_taps but with 3-axis mROPE (position_ids [3*n],
// row 0=T,1=H,2=W) -- for the image-aware multimodal prefill (Qwen-Image-Edit
// conditioning): the DiT reads the LAST-layer hidden of a text+vision-spliced
// sequence, which must use mROPE (image tokens get 2-D grid positions).
metal_compute::SharedBuffer
MetalQwenModel::forward_embeddings_taps_mrope(
    ContextId cid, const SharedBuffer& x, int n,
    const std::vector<std::int32_t>& position_ids,
    const std::vector<int>& tap_layers,
    int key_valid_len,
    const DeepstackInject* deepstack)
{
  const int H = _cfg.hidden;
  if (n <= 0 || tap_layers.empty() ||
      x.byte_size() < (std::size_t)n * H * 2 ||
      position_ids.size() < (std::size_t)3 * n) {
    return {};
  }
  const bool bf16 = _cfg.use_bf16;
  auto store_elt = [&](float f) -> std::uint16_t {
    if (bf16) { return f32_to_bf16_(f); }
    _Float16 h = (_Float16)f; std::uint16_t b; std::memcpy(&b, &h, 2); return b;
  };
  // mROPE cos/sin [n, rotary_dim] (cat([f,f]) layout: [d]==[d+half]).
  const int rd = _cfg.rotary_dim, half = rd / 2;
  const auto* invf = static_cast<const float*>(_inv_freq.contents());
  SharedBuffer cosb = _mc->make_shared_buffer((std::size_t)n * rd * 2);
  SharedBuffer sinb = _mc->make_shared_buffer((std::size_t)n * rd * 2);
  auto* cp = static_cast<std::uint16_t*>(cosb.contents());
  auto* sp = static_cast<std::uint16_t*>(sinb.contents());
  for (int t = 0; t < n; ++t) {
    for (int d = 0; d < half; ++d) {
      const int axis = (d < (int)_mrope_axis.size()) ? _mrope_axis[d] : 0;
      const float pos = (float)position_ids[(std::size_t)axis * n + t];
      const float ang = pos * invf[d];
      const std::uint16_t cc = store_elt(std::cos(ang));
      const std::uint16_t ss = store_elt(std::sin(ang));
      cp[(std::size_t)t * rd + d] = cc;
      cp[(std::size_t)t * rd + half + d] = cc;
      sp[(std::size_t)t * rd + d] = ss;
      sp[(std::size_t)t * rd + half + d] = ss;
    }
  }
  SharedBuffer taps =
      _mc->make_shared_buffer((std::size_t)tap_layers.size() * n * H * 2);
  if (taps.empty()) { return {}; }
  SharedBuffer hidden;
  // Only run up to the deepest tap (and any deepstack injection layer).
  int stop = 0;
  for (int t : tap_layers) { stop = std::max(stop, t); }
  if (deepstack != nullptr) {
    for (int l : deepstack->layers) { stop = std::max(stop, l); }
  }
  forward_chunk_(cid, x, n, &cosb, &sinb,
                 /*verify_all=*/false, /*preds_out=*/nullptr,
                 /*return_hidden=*/true, &hidden, /*allhidden_out=*/nullptr,
                 &tap_layers, &taps, key_valid_len, stop, deepstack);
  return taps;
}

void
MetalQwenModel::calib_begin()
{
  const int nL = _cfg.n_layers, H = _cfg.hidden, F = _cfg.ffn_inner;
  _calib_qkv.assign((std::size_t)nL, std::vector<float>((std::size_t)H, 0.0f));
  _calib_gu.assign((std::size_t)nL, std::vector<float>((std::size_t)H, 0.0f));
  _calib_dn.assign((std::size_t)nL, std::vector<float>((std::size_t)F, 0.0f));
  _calib_on = true;
}

// ---- Streaming per-layer MoE calibration --------------------------------
void
MetalQwenModel::calib_begin_streaming()
{
  const int nL = _cfg.n_layers, H = _cfg.hidden;
  const int E = _cfg.n_experts, I = _cfg.moe_inner;
  _calib_qkv.assign((std::size_t)nL, std::vector<float>((std::size_t)H, 0.0f));
  _calib_gu.assign((std::size_t)nL, std::vector<float>((std::size_t)H, 0.0f));
  _calib_dn.clear();   // MoE: ffn_inner is 0; the down stats are PER-EXPERT
  _calib_eg.assign((std::size_t)nL,
                   std::vector<float>((std::size_t)E * H, 0.0f));
  _calib_ed.assign((std::size_t)nL,
                   std::vector<float>((std::size_t)E * I, 0.0f));
  _calib_on = true;
}

bool
MetalQwenModel::calib_build_layer(const MetalLlamaWeights& wts, int L,
                                  std::uint64_t* bytes_out, std::string* err)
{
  auto fail = [&](const std::string& m) { if (err) { *err = m; }
                                          return false; };
  if (L < 0 || L >= (int)_layers.size()) { return fail("calib-layer: range"); }
  if (!(_dense && _cfg.is_moe())) {
    return fail("calib-layer: streaming forward supports raw-HF dense MoE only");
  }
  const Config& c = _cfg;
  const bool bf16 = c.use_bf16;
  metal_compute::MetalCompute* mc = _mc;
  std::uint64_t bytes = 0;
  // Narrow a raw bf16/f16/f32 `.weight` to the compute element (2 bytes).
  auto to_elt = [&](const std::string& name) -> SharedBuffer {
    const auto* info = wts.info(name);
    if (info == nullptr) { return {}; }
    const std::string want = bf16 ? "BF16" : "F16";
    if (info->dtype == want) { return wts.load(name, mc); }
    SharedBuffer raw = wts.load(name, mc);
    if (raw.empty()) { return {}; }
    const std::size_t n = numel_(info->shape);
    SharedBuffer out = mc->make_shared_buffer(n * 2);
    auto* o = static_cast<std::uint16_t*>(out.contents());
    auto to16 = [&](float f) -> std::uint16_t {
      if (bf16) { return f32_to_bf16_(f); }
      _Float16 h = (_Float16)f; std::uint16_t b; std::memcpy(&b, &h, 2);
      return b;
    };
    if (info->dtype == "BF16") {
      const auto* s = static_cast<const std::uint16_t*>(raw.contents());
      for (std::size_t i = 0; i < n; ++i) { o[i] = to16(bf16_to_f32_(s[i])); }
    } else if (info->dtype == "F16") {
      const auto* s = static_cast<const _Float16*>(raw.contents());
      for (std::size_t i = 0; i < n; ++i) { o[i] = to16((float)s[i]); }
    } else if (info->dtype == "F32") {
      const auto* s = static_cast<const float*>(raw.contents());
      for (std::size_t i = 0; i < n; ++i) { o[i] = to16(s[i]); }
    } else { return {}; }
    return out;
  };
  auto to_f32 = [&](const std::string& name) -> SharedBuffer {
    const auto* info = wts.info(name);
    if (info == nullptr) { return {}; }
    if (info->dtype == "F32") { return wts.load(name, mc); }
    SharedBuffer raw = wts.load(name, mc);
    if (raw.empty()) { return {}; }
    const std::size_t n = numel_(info->shape);
    SharedBuffer out = mc->make_shared_buffer(n * 4);
    auto* o = static_cast<float*>(out.contents());
    if (info->dtype == "BF16") {
      const auto* s = static_cast<const std::uint16_t*>(raw.contents());
      for (std::size_t i = 0; i < n; ++i) { o[i] = bf16_to_f32_(s[i]); }
    } else { return {}; }
    return out;
  };
  auto add_one = [&](SharedBuffer& buf) {
    if (buf.empty()) { return; }
    auto* p = static_cast<std::uint16_t*>(buf.contents());
    const std::size_t n = buf.byte_size() / 2;
    for (std::size_t i = 0; i < n; ++i) {
      if (bf16) { p[i] = f32_to_bf16_(bf16_to_f32_(p[i]) + 1.0f); }
      else {
        _Float16 h; std::memcpy(&h, &p[i], 2);
        h = (_Float16)((float)h + 1.0f); std::memcpy(&p[i], &h, 2);
      }
    }
  };
  auto fuse_f16 = [&](const std::vector<std::string>& names,
                      SharedBuffer& out) -> bool {
    std::vector<SharedBuffer> ws;
    std::size_t total = 0;
    for (const auto& nm : names) {
      SharedBuffer w = to_elt(nm + ".weight");
      if (w.empty()) { return false; }
      total += w.byte_size();
      ws.push_back(std::move(w));
    }
    out = mc->make_shared_buffer(total);
    if (out.empty()) { return false; }
    std::size_t off = 0;
    for (auto& w : ws) {
      std::memcpy((char*)out.contents() + off, w.contents(), w.byte_size());
      off += w.byte_size();
    }
    return true;
  };
  const std::size_t wrowHf = (std::size_t)c.hidden;   // f16 elts per row
  auto interleave_w4_f16 = [&](const SharedBuffer& gw, const SharedBuffer& uw,
                               int rows, SharedBuffer& ow) -> bool {
    ow = mc->make_shared_buffer((std::size_t)2 * rows * wrowHf * 2);
    if (ow.empty() || gw.empty() || uw.empty()) { return false; }
    const auto* gp = static_cast<const std::uint16_t*>(gw.contents());
    const auto* up = static_cast<const std::uint16_t*>(uw.contents());
    auto* op = static_cast<std::uint16_t*>(ow.contents());
    for (std::size_t g = 0; g < (std::size_t)rows; ++g) {
      std::memcpy(op + (2 * g) * wrowHf, gp + g * wrowHf, wrowHf * 2);
      std::memcpy(op + (2 * g + 1) * wrowHf, up + g * wrowHf, wrowHf * 2);
    }
    return true;
  };
  // Interleave a fused [E, 2*rows, H] gate_up slab (gate = rows [0:rows], up =
  // rows [rows:2*rows], the HF concatenated layout) into the [E, 2*rows, H]
  // interleaved layout (row 2g = gate g, 2g+1 = up g) the dense MoE gather
  // kernel reads -- mirroring interleave_moe_f16 but from one fused source.
  auto interleave_gateup_fused = [&](const SharedBuffer& gu, int E, int rows,
                                     SharedBuffer& ow) -> bool {
    ow = mc->make_shared_buffer((std::size_t)E * 2 * rows * wrowHf * 2);
    if (ow.empty() || gu.empty()) { return false; }
    const auto* sp = static_cast<const std::uint16_t*>(gu.contents());
    auto* op = static_cast<std::uint16_t*>(ow.contents());
    const std::size_t slab = (std::size_t)2 * rows * wrowHf;
    for (std::size_t e = 0; e < (std::size_t)E; ++e) {
      const std::size_t gb = e * slab;                  // gate rows [0:rows]
      const std::size_t ub = e * slab + (std::size_t)rows * wrowHf;  // up
      for (std::size_t g = 0; g < (std::size_t)rows; ++g) {
        std::memcpy(op + e * slab + (2 * g) * wrowHf, sp + gb + g * wrowHf,
                    wrowHf * 2);
        std::memcpy(op + e * slab + (2 * g + 1) * wrowHf, sp + ub + g * wrowHf,
                    wrowHf * 2);
      }
    }
    return true;
  };

  const std::string p =
      c.weight_prefix + c.model_seg + "layers." + std::to_string(L) + ".";
  Layer& ly = _layers[(std::size_t)L];
  ly = Layer{};
  ly.is_full = c.layer_is_full(L);
  ly.in_ln = to_elt(p + "input_layernorm.weight");
  ly.post_ln = to_elt(p + "post_attention_layernorm.weight");
  bool ok = !ly.in_ln.empty() && !ly.post_ln.empty();
  add_one(ly.in_ln); add_one(ly.post_ln);
  if (ly.is_full) {
    ok = ok && fuse_f16({p + "self_attn.q_proj", p + "self_attn.k_proj",
                         p + "self_attn.v_proj"}, ly.qw);
    ok = ok && !(ly.ow = to_elt(p + "self_attn.o_proj.weight")).empty();
    if (_cfg.qk_norm) {
      ly.q_norm = to_elt(p + "self_attn.q_norm.weight");
      ly.k_norm = to_elt(p + "self_attn.k_norm.weight");
      ok = ok && !ly.q_norm.empty() && !ly.k_norm.empty();
      add_one(ly.q_norm); add_one(ly.k_norm);
    }
  } else {
    ok = ok && fuse_f16({p + "linear_attn.in_proj_qkv",
                         p + "linear_attn.in_proj_z",
                         p + "linear_attn.in_proj_a",
                         p + "linear_attn.in_proj_b"}, ly.iqw);
    ok = ok && !(ly.gow = to_elt(p + "linear_attn.out_proj.weight")).empty();
    ly.conv_w = to_elt(p + "linear_attn.conv1d.weight");
    ly.A_log = to_f32(p + "linear_attn.A_log");
    ly.dt_bias = to_f32(p + "linear_attn.dt_bias");
    ly.gdn_norm = to_elt(p + "linear_attn.norm.weight");   // gated: no +1
    ok = ok && !ly.conv_w.empty() && !ly.A_log.empty() &&
         !ly.dt_bias.empty() && !ly.gdn_norm.empty();
  }
  // Dense f16 MoE MLP.
  const int E = c.n_experts, I = c.moe_inner, S = c.moe_shared_inner;
  ok = ok && !(ly.rgw = to_elt(p + "mlp.gate.weight")).empty();
  {
    // Raw-HF fused experts: gate_up_proj [E,2I,H] (concat gate|up) -> interleave;
    // down_proj [E,H,I] -> read straight (the dense gather kernel's layout).
    SharedBuffer gu = to_elt(p + "mlp.experts.gate_up_proj");
    ok = ok && interleave_gateup_fused(gu, E, I, ly.eguw);
  }
  ok = ok && !(ly.edw = to_elt(p + "mlp.experts.down_proj")).empty();
  {
    SharedBuffer gw = to_elt(p + "mlp.shared_expert.gate_proj.weight");
    SharedBuffer uw = to_elt(p + "mlp.shared_expert.up_proj.weight");
    ok = ok && interleave_w4_f16(gw, uw, S, ly.sguw);
  }
  ok = ok && !(ly.sdw = to_elt(p + "mlp.shared_expert.down_proj.weight")).empty();
  ok = ok && !(ly.segw = to_elt(p + "mlp.shared_expert_gate.weight")).empty();
  if (!ok) {
    std::string miss;
    auto chk = [&](const char* nm, const SharedBuffer& b) {
      if (b.empty()) { miss += nm; miss += " "; }
    };
    chk("in_ln", ly.in_ln); chk("post_ln", ly.post_ln);
    if (ly.is_full) { chk("qw", ly.qw); chk("ow", ly.ow);
                      chk("q_norm", ly.q_norm); chk("k_norm", ly.k_norm); }
    else { chk("iqw", ly.iqw); chk("gow", ly.gow); chk("conv_w", ly.conv_w);
           chk("A_log", ly.A_log); chk("dt_bias", ly.dt_bias);
           chk("gdn_norm", ly.gdn_norm); }
    chk("rgw", ly.rgw); chk("eguw", ly.eguw); chk("edw", ly.edw);
    chk("sguw", ly.sguw); chk("sdw", ly.sdw); chk("segw", ly.segw);
    ly = Layer{};
    return fail("calib-layer: load L=" + std::to_string(L) +
                " empty: [" + miss + "]");
  }
  // Account every resident buffer of this layer.
  auto add = [&](const SharedBuffer& b) { bytes += b.byte_size(); };
  add(ly.in_ln); add(ly.post_ln); add(ly.qw); add(ly.ow); add(ly.q_norm);
  add(ly.k_norm); add(ly.iqw); add(ly.gow); add(ly.conv_w); add(ly.A_log);
  add(ly.dt_bias); add(ly.gdn_norm); add(ly.rgw); add(ly.eguw); add(ly.edw);
  add(ly.sguw); add(ly.sdw); add(ly.segw);
  if (bytes_out) { *bytes_out = bytes; }
  return true;
}

void
MetalQwenModel::calib_free_layer(int L)
{
  if (L >= 0 && L < (int)_layers.size()) { _layers[(std::size_t)L] = Layer{}; }
}

bool
MetalQwenModel::calib_run_layer(int L, std::vector<SharedBuffer>& resid,
                                const std::vector<int>& seq_lens,
                                std::string* err)
{
  auto fail = [&](const std::string& m) { if (err) { *err = m; }
                                          return false; };
  if (L < 0 || L >= (int)_layers.size()) { return fail("calib-run: range"); }
  const Config& c = _cfg;
  const Layer& ly = _layers[(std::size_t)L];
  const int H = c.hidden, D = c.head_dim, Hq = c.n_heads, Hkv = c.n_kv_heads;
  const int qd = c.qd(), kd = c.kd();
  const int Cd = c.gdn_conv_dim, keyd = c.key_dim(), vald = c.value_dim();
  const int Hv = c.gdn_v_heads, Dv = c.gdn_v_dim, Dk = c.gdn_k_dim;
  const int Hk = c.gdn_k_heads, K = c.gdn_conv_kernel;
  const int E = c.n_experts, topk = c.top_k, I = c.moe_inner, Sh = c.moe_shared_inner;
  const float eps = c.rms_eps;
  const float scale = 1.0f / std::sqrt((float)D);
  const bool gate = c.attn_output_gate;
  const int qdo = gate ? 2 * qd : qd;
  const int Nfqkv = qdo + 2 * kd;
  const int Nf = Cd + vald + 2 * Hv;

  std::vector<float>& cqkv = _calib_qkv[(std::size_t)L];
  std::vector<float>& cgu  = _calib_gu[(std::size_t)L];
  std::vector<float>& ceg  = _calib_eg[(std::size_t)L];
  std::vector<float>& ced  = _calib_ed[(std::size_t)L];

  for (std::size_t si = 0; si < resid.size(); ++si) {
    const int n = seq_lens[si];
    if (n <= 0) { continue; }
    SharedBuffer& x = resid[si];
    auto buf = [&](std::size_t e) { return _mc->make_shared_buffer(e * 2); };
    SharedBuffer hn_attn = buf((std::size_t)n * H);
    SharedBuffer hn_moe  = buf((std::size_t)n * H);
    SharedBuffer ao = buf((std::size_t)n * H);
    // Per-layer-type projection scratch.
    SharedBuffer qfull, q3, gate3, kbuf, vbuf, qt, kt, vt, at, att;
    SharedBuffer mixqkv, zbuf, abuf, bbuf, convout, ygdn, normout;
    SharedBuffer gbuf, betabuf;
    // MoE scratch.
    const int np = n * topk;
    auto i32n = [&](std::size_t e) {
      return _mc->make_shared_buffer(e * sizeof(std::int32_t));
    };
    SharedBuffer moe_logits = buf((std::size_t)n * E);
    SharedBuffer moe_eid = i32n((std::size_t)np);
    SharedBuffer moe_w   = buf((std::size_t)np);
    SharedBuffer moe_act = buf((std::size_t)np * I);
    SharedBuffer moe_part = buf((std::size_t)np * H);
    SharedBuffer moe_out = buf((std::size_t)n * H);
    SharedBuffer moe_ssg = buf((std::size_t)n * Sh);
    SharedBuffer moe_sout = buf((std::size_t)n * H);
    SharedBuffer moe_gate = buf((std::size_t)n);

    // Reserve KV slots for the full-attn sequence (fresh context).
    ContextId cid = _ctx->acquire_root();
    if (!cid.valid()) { return fail("calib-run: acquire_root"); }
    struct Chunk { std::size_t page_off; int slot; int src_off; int cnt; };
    std::vector<Chunk> chunks;
    int q_offset = -1, page_tokens = _ctx->page_tokens(), n_pages = 0;
    if (ly.is_full) {
      for (int written = 0; written < n; ) {
        const int cap = _ctx->next_append_capacity(cid);
        const int cnt = std::min(n - written, cap);
        ContextManager::AppendSlot s = _ctx->append(cid, cnt);
        if (!s.valid()) { _ctx->release(cid); return fail("calib-run: append"); }
        if (q_offset < 0) { q_offset = s.position; }
        chunks.push_back({(std::size_t)s.page_id.v * _ctx->page_stride_bytes(),
                          s.slot_offset, written, cnt});
        written += cnt;
      }
      if (q_offset < 0) { q_offset = 0; }
      n_pages = _ctx->fill_page_table(
          cid, static_cast<std::int32_t*>(_pgtab.contents()));
      qfull = buf((std::size_t)n * Nfqkv);
      q3 = buf((std::size_t)n * qd); gate3 = buf((std::size_t)n * qd);
      kbuf = buf((std::size_t)n * kd); vbuf = buf((std::size_t)n * kd);
      qt = buf((std::size_t)n * qd); kt = buf((std::size_t)n * kd);
      vt = buf((std::size_t)n * kd);
      at = buf((std::size_t)n * qd); att = buf((std::size_t)n * qd);
    } else {
      mixqkv = buf((std::size_t)n * Nf);
      zbuf = buf((std::size_t)n * vald);
      abuf = buf((std::size_t)n * Hv); bbuf = buf((std::size_t)n * Hv);
      convout = buf((std::size_t)n * Cd);
      ygdn = buf((std::size_t)n * vald); normout = buf((std::size_t)n * vald);
      gbuf = _mc->make_shared_buffer((std::size_t)n * Hv * 4);
      betabuf = _mc->make_shared_buffer((std::size_t)n * Hv * 4);
    }

    metal_compute::CommandStream stream = _mc->make_command_stream();
    {
      ComputeEncoder enc = stream.begin_compute();
      auto rms = [&](const SharedBuffer& xin, std::size_t xoff,
                     const SharedBuffer& w, const SharedBuffer& y,
                     std::size_t yoff, int R, int Hd) {
        enc.set_function(rms_fn_(Hd, xoff, yoff));
        enc.set_buffer(0, xin, xoff); enc.set_buffer(1, w);
        enc.set_buffer(2, y, yoff);
        enc.set_constant(3, Hd); enc.set_constant(4, eps);
        enc.dispatch({256, (unsigned)R, 1}, {256, 1, 1});
      };
      auto hslice = [&](const SharedBuffer& in, const SharedBuffer& out,
                        int Hh, int Sd, int W, int off, int block = 0,
                        int gstride = 0) {
        enc.set_function(_fn_head_slice);
        enc.set_buffer(0, in, 0); enc.set_buffer(1, out, 0);
        enc.set_constant(2, Hh); enc.set_constant(3, Sd); enc.set_constant(4, W);
        enc.set_constant(5, off); enc.set_constant(6, block);
        enc.set_constant(7, gstride);
        enc.dispatch({(unsigned)(Hh * W), 1, 1}, {256, 1, 1});
      };
      auto transpose = [&](const SharedBuffer& in, const SharedBuffer& out,
                           int A, int Bd) {
        enc.set_function(_fn_transpose);
        enc.set_buffer(0, in); enc.set_buffer(1, out);
        enc.set_constant(2, A); enc.set_constant(3, Bd); enc.set_constant(4, D);
        enc.dispatch({(unsigned)D, (unsigned)Bd, (unsigned)A}, {(unsigned)D, 1, 1});
      };
      const bool qtemp = c.attn_temp_beta != 0.0f;
      auto rope = [&](const SharedBuffer& xb, int heads, bool q = false) {
        enc.set_function(q && qtemp ? _fn_rope_qscale : _fn_rope_partial);
        enc.set_buffer(0, xb); enc.set_buffer(1, _inv_freq);
        enc.set_constant(2, heads); enc.set_constant(3, n);
        enc.set_constant(4, D); enc.set_constant(5, c.rotary_dim);
        enc.set_constant(6, q_offset);
        if (q && qtemp) {
          enc.set_constant(7, c.attn_temp_beta);
          enc.set_constant(8, c.attn_temp_orig);
        }
        enc.dispatch({(unsigned)(c.rotary_dim / 2), (unsigned)n,
                      (unsigned)heads}, {(unsigned)(c.rotary_dim / 2), 1, 1});
      };
      auto residual = [&](const SharedBuffer& a, const SharedBuffer& bb,
                          const SharedBuffer& out, int nn) {
        enc.set_function(_fn_residual);
        enc.set_buffer(0, a); enc.set_buffer(1, bb); enc.set_buffer(2, out);
        enc.set_constant(3, nn);
        enc.dispatch({(unsigned)nn, 1, 1}, {256, 1, 1});
      };
      auto kv_write = [&](const SharedBuffer& src, const SharedBuffer& pool) {
        for (const Chunk& ch : chunks) {
          enc.set_function(_fn_kv_write_paged);
          enc.set_buffer(0, src); enc.set_buffer(1, pool, ch.page_off);
          enc.set_constant(2, page_tokens); enc.set_constant(3, D);
          enc.set_constant(4, n); enc.set_constant(5, ch.src_off);
          enc.set_constant(6, ch.slot);
          enc.dispatch({(unsigned)D, (unsigned)ch.cnt, (unsigned)Hkv},
                       {(unsigned)D, 1, 1});
        }
      };

      // x is the residual stream [n, H]; advance it in place.
      rms(x, 0, ly.in_ln, hn_attn, 0, n, H);          // attn input
      if (ly.is_full) {
        const SharedBuffer& kp = *_ctx->kpool(L);
        const SharedBuffer& vp = *_ctx->vpool(L);
        dense_gemm_(enc, ly.qw, hn_attn, qfull, H, Nfqkv, n);
        if (gate) {
          hslice(qfull, q3, n * Hq, 2 * D, D, 0, Hq, Nfqkv);
          hslice(qfull, gate3, n * Hq, 2 * D, D, D, Hq, Nfqkv);
        } else {
          hslice(qfull, q3, n, Nfqkv, qd, 0);
        }
        hslice(qfull, kbuf, n, Nfqkv, kd, qdo);
        hslice(qfull, vbuf, n, Nfqkv, kd, qdo + kd);
        if (c.qk_norm) {
          rms(q3, 0, ly.q_norm, q3, 0, n * Hq, D);
          rms(kbuf, 0, ly.k_norm, kbuf, 0, n * Hkv, D);
        }
        transpose(q3, qt, n, Hq);
        transpose(kbuf, kt, n, Hkv);
        transpose(vbuf, vt, n, Hkv);
        rope(qt, Hq, /*q=*/true); rope(kt, Hkv);
        kv_write(kt, kp); kv_write(vt, vp);
        enc.set_function(_fn_sdpa_paged);
        enc.set_buffer(0, qt); enc.set_buffer(1, kp); enc.set_buffer(2, vp);
        enc.set_buffer(3, at);
        enc.set_constant(4, scale); enc.set_constant(5, D);
        enc.set_constant(6, Hq); enc.set_constant(7, Hkv);
        enc.set_constant(8, n); enc.set_constant(9, q_offset);
        enc.set_constant(10, page_tokens); enc.set_constant(11, n_pages);
        enc.set_buffer(12, _pgtab);
        enc.dispatch({32, (unsigned)Hq, (unsigned)n}, {32, 1, 1});
        transpose(at, att, Hq, n);
        if (gate) {
          enc.set_function(_fn_mul_sigmoid);
          enc.set_buffer(0, att); enc.set_buffer(1, gate3); enc.set_buffer(2, att);
          enc.set_constant(3, n * qd);
          enc.dispatch({(unsigned)(n * qd), 1, 1}, {256, 1, 1});
        }
        dense_gemm_(enc, ly.ow, att, ao, qd, H, n);
        residual(x, ao, x, n * H);
      } else {
        const SharedBuffer* csb = _ctx->conv_state(cid, L);
        const SharedBuffer* ssb = _ctx->ssm_state(cid, L);
        if (csb == nullptr || ssb == nullptr) {
          _ctx->release(cid); return fail("calib-run: gdn state");
        }
        dense_gemm_(enc, ly.iqw, hn_attn, mixqkv, H, Nf, n);
        hslice(mixqkv, zbuf, n, Nf, vald, Cd);
        hslice(mixqkv, abuf, n, Nf, Hv, Cd + vald);
        hslice(mixqkv, bbuf, n, Nf, Hv, Cd + vald + Hv);
        enc.set_function(_fn_gdn_conv1d);
        enc.set_buffer(0, *csb); enc.set_buffer(1, mixqkv);
        enc.set_buffer(2, ly.conv_w); enc.set_buffer(3, convout);
        enc.set_constant(4, n); enc.set_constant(5, Cd); enc.set_constant(6, K);
        enc.set_constant(7, Nf); enc.set_constant(8, keyd);
        enc.set_buffer(9, *csb);
        enc.dispatch({(unsigned)Cd, 1, 1}, {256, 1, 1});
        const std::size_t kb_off = (std::size_t)n * keyd * 2;
        const std::size_t vb_off = 2 * kb_off;
        rms(convout, 0, _gdn_qscale, convout, 0, n * Hk, Dk);
        rms(convout, kb_off, _gdn_kscale, convout, kb_off, n * Hk, Dk);
        enc.set_function(_fn_gdn_g_beta);
        enc.set_buffer(0, abuf); enc.set_buffer(1, bbuf);
        enc.set_buffer(2, ly.A_log); enc.set_buffer(3, ly.dt_bias);
        enc.set_buffer(4, gbuf); enc.set_buffer(5, betabuf);
        enc.set_constant(6, Hv); enc.set_constant(7, n);
        enc.dispatch({(unsigned)(n * Hv), 1, 1}, {256, 1, 1});
        const bool gdn4 = _fn_gdn_step_ndv4.valid() && (Dv % 4 == 0) &&
                          !_gdn_force_v1;
        enc.set_function(gdn_step_fn_(gdn4));
        enc.set_buffer(0, convout, 0); enc.set_buffer(1, convout, kb_off);
        enc.set_buffer(2, convout, vb_off); enc.set_buffer(3, gbuf);
        enc.set_buffer(4, betabuf); enc.set_buffer(5, *ssb);
        enc.set_buffer(6, ygdn); enc.set_buffer(7, *ssb);
        enc.set_constant(8, n); enc.set_constant(9, Hk); enc.set_constant(10, Hv);
        const unsigned gdn_dvy = gdn_step_ys_(gdn4, Dv);
        enc.dispatch({32, gdn_dvy, (unsigned)Hv}, {32, 4, 1});
        rms(ygdn, 0, ly.gdn_norm, normout, 0, n * Hv, Dv);
        enc.set_function(_fn_swiglu);
        enc.set_buffer(0, zbuf); enc.set_buffer(1, normout);
        enc.set_buffer(2, normout); enc.set_constant(3, n * vald);
        enc.dispatch({(unsigned)(n * vald), 1, 1}, {256, 1, 1});
        dense_gemm_(enc, ly.gow, normout, ao, vald, H, n);
        residual(x, ao, x, n * H);
      }
      // MoE MLP: post_attn_ln -> router/expert/shared input (tapped) -> add.
      rms(x, 0, ly.post_ln, hn_moe, 0, n, H);
      encode_moe_mlp_(enc, ly, n, x, hn_moe, moe_logits, moe_eid, moe_w,
                      moe_act, moe_part, moe_out, moe_ssg, moe_sout, moe_gate,
                      nullptr);
    }
    stream.commit().wait();
    _ctx->release(cid);

    // ---- host-side accumulation ----------------------------------------
    const auto* ha = static_cast<const _Float16*>(hn_attn.contents());
    const auto* hm = static_cast<const _Float16*>(hn_moe.contents());
    const auto* eid = static_cast<const std::int32_t*>(moe_eid.contents());
    const auto* act = static_cast<const _Float16*>(moe_act.contents());
    for (int t = 0; t < n; ++t) {
      const _Float16* ra = ha + (std::size_t)t * H;
      const _Float16* rm = hm + (std::size_t)t * H;
      for (int d = 0; d < H; ++d) {
        const float va = std::fabs((float)ra[d]);
        if (va > cqkv[(std::size_t)d]) { cqkv[(std::size_t)d] = va; }
        const float vm = std::fabs((float)rm[d]);
        if (vm > cgu[(std::size_t)d]) { cgu[(std::size_t)d] = vm; }
      }
      for (int k = 0; k < topk; ++k) {
        const int e = eid[(std::size_t)t * topk + k];
        if (e < 0 || e >= E) { continue; }
        float* eg = &ceg[(std::size_t)e * H];
        for (int d = 0; d < H; ++d) {
          const float vm = std::fabs((float)rm[d]);
          if (vm > eg[(std::size_t)d]) { eg[(std::size_t)d] = vm; }
        }
        float* ed = &ced[(std::size_t)e * I];
        const _Float16* arow = act + (std::size_t)(t * topk + k) * I;
        for (int i = 0; i < I; ++i) {
          const float v = std::fabs((float)arow[i]);
          if (v > ed[(std::size_t)i]) { ed[(std::size_t)i] = v; }
        }
      }
    }
  }
  return true;
}

const metal_compute::SharedBuffer*
MetalQwenModel::decode_embedding_hidden(
    ContextId cid, const SharedBuffer& emb, int rope_pos,
    const std::function<void(ComputeEncoder&, const SharedBuffer&)>* post_hidden)
{
  const int H = _cfg.hidden;
  if (emb.byte_size() < (std::size_t)H * 2) { return nullptr; }
  if (!ensure_decode_scratch_()) { return nullptr; }
  ContextManager::AppendSlot slot = _ctx->append(cid, 1);
  if (!slot.valid()) { return nullptr; }
  const int pos = slot.position;
  const int rpos = (rope_pos < 0) ? pos : rope_pos;
  const std::size_t page_off =
      (std::size_t)slot.page_id.v * _ctx->page_stride_bytes();
  const int n_pages =
      _ctx->fill_page_table(cid, static_cast<std::int32_t*>(_pgtab.contents()));
  // Splice the caller's [H] embedding into the decode residual stream.
  std::memcpy(_d_x.contents(), emb.contents(), (std::size_t)H * 2);

  static const bool kProf =
      std::getenv("VPIPE_QWEN_DECODE_PROFILE") != nullptr;
  const auto t_enc0 = std::chrono::steady_clock::now();
  // The model's kept stream, as the batched step's (a row a call).
  metal_compute::CommandStream& stream = spec_stream_();
  {
    ComputeEncoder enc = stream.begin_compute();
    encode_decode_step_(enc, cid, pos, rpos, page_off, n_pages, slot, _pgtab,
                        0, /*return_hidden=*/true, &stream);
    // Fuse the caller's dispatches (MOSS heads) into the same command buffer,
    // reading _d_hn which the final norm above wrote (GPU-ordered).
    if (post_hidden != nullptr && !(_rs && _rs->failed)) {
      (*post_hidden)(enc, _d_hn);
    }
  }
  const auto t_enc1 = std::chrono::steady_clock::now();
  stream.commit().wait();
  if (_rs && _rs->failed) { return nullptr; }
  if (kProf) {
    static double enc_ms = 0.0, gpu_ms = 0.0;
    static int cnt = 0;
    enc_ms += std::chrono::duration<double, std::milli>(t_enc1 - t_enc0).count();
    gpu_ms += std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_enc1).count();
    if (++cnt % 16 == 0) {
      std::printf("[moss-decode-prof] encode %.2f ms | commit+gpu %.2f ms "
                  "(%d steps avg)\n", enc_ms / cnt, gpu_ms / cnt, cnt);
    }
  }
  return &_d_hn;
}

SharedBuffer&
MetalQwenModel::decode_input_buffer()
{
  ensure_decode_scratch_();
  return _d_x;
}

const SharedBuffer*
MetalQwenModel::encode_decode_prewritten(ComputeEncoder& enc, ContextId cid,
                                         int rope_pos)
{
  if (!ensure_decode_scratch_()) { return nullptr; }
  ContextManager::AppendSlot slot = _ctx->append(cid, 1);
  if (!slot.valid()) { return nullptr; }
  const int pos = slot.position;
  const int rpos = (rope_pos < 0) ? pos : rope_pos;
  const std::size_t page_off =
      (std::size_t)slot.page_id.v * _ctx->page_stride_bytes();
  const int n_pages =
      _ctx->fill_page_table(cid, static_cast<std::int32_t*>(_pgtab.contents()));
  // No host copy: the caller already populated _d_x (decode_input_buffer())
  // for this step (host memcpy or a GPU dispatch earlier in `enc`).
  encode_decode_step_(enc, cid, pos, rpos, page_off, n_pages, slot, _pgtab, 0,
                      /*return_hidden=*/true);
  return &_d_hn;
}

metal_compute::SharedBuffer
MetalQwenModel::embed_text_buf(const std::vector<std::int32_t>& ids)
{
  if (ids.empty() || _muxer == nullptr) { return {}; }
  return _muxer->fetch_text(
      std::span<const std::int32_t>(ids.data(), ids.size()));
}

std::vector<float>
MetalQwenModel::forward_chunk_(ContextId cid, const SharedBuffer& x, int n,
                               const SharedBuffer* mrope_cos,
                               const SharedBuffer* mrope_sin, bool verify_all,
                               std::vector<std::int32_t>* preds_out,
                               bool return_hidden, SharedBuffer* hidden_out,
                               SharedBuffer* allhidden_out,
                               const std::vector<int>* tap_layers,
                               SharedBuffer* taps_out, int key_valid_len,
                               int stop_after_layer,
                               const DeepstackInject* deepstack,
                               PrefillWindow* win, int tap_row0)
{
  const Config& c = _cfg;
  const int H = c.hidden, D = c.head_dim, Hq = c.n_heads, Hkv = c.n_kv_heads;
  const int qd = c.qd(), kd = c.kd();
  const int Cd = c.gdn_conv_dim, keyd = c.key_dim(), vald = c.value_dim();
  const int Hv = c.gdn_v_heads, Dv = c.gdn_v_dim, Dk = c.gdn_k_dim;
  const int Hk = c.gdn_k_heads, K = c.gdn_conv_kernel, ffn = c.ffn_inner;
  const float eps = c.rms_eps;
  const float scale = 1.0f / std::sqrt((float)D);
  ensure_decode_scratch_();   // also tunes the decode + prefill attention sets
  tune_prefill_set_(n);       // ... or, for head dim 128, here
  tune_mma_band_(n);          // and whether a tall GEMM goes in row bands
  tune_gdn_ndv_(n);           // and the DeltaNet step's dv rows a simdgroup
  // The int8 split's width, for prefill shapes an earlier chunk recorded.
  // HERE because it runs its own command streams and so needs no encoder
  // open, and because a decode step (n == 1) never reaches the i8 gate --
  // so the first prefill records and the next one measures. No-op once
  // the shapes are settled, and on a model that never turned i8 on.
  if (_i8) { _i8->tune_pending(_mc); }

  // Reserve KV slots (chunked into pages), build the page table. A
  // WINDOW after a sequence's first reuses the slots its first reserved:
  // appending again would lengthen the context by n per window.
  using Chunk = PrefillChunk;
  std::vector<Chunk> chunks;
  int q_offset = -1;
  if (win != nullptr && win->reserved) {
    chunks = win->chunks;
    q_offset = win->q_offset;
  } else {
    for (int written = 0; written < n; ) {
      const int cap = _ctx->next_append_capacity(cid);
      const int cnt = std::min(n - written, cap);
      ContextManager::AppendSlot s = _ctx->append(cid, cnt);
      if (!s.valid()) { return {}; }
      if (q_offset < 0) { q_offset = s.position; }
      chunks.push_back({(std::size_t)s.page_id.v * _ctx->page_stride_bytes(),
                        s.slot_offset, written, cnt});
      written += cnt;
    }
    if (q_offset < 0) { q_offset = 0; }
    if (win != nullptr) {
      win->chunks = chunks;
      win->q_offset = q_offset;
      win->reserved = true;
    }
  }
  // The layers this call runs, and whether it is the sequence's last
  // window -- only that one finishes the pass (final norm, head, pulls).
  const int L_begin = win != nullptr ? win->begin : 0;
  const int n_vis = c.n_visits();
  const int L_end = win != nullptr ? std::min(win->end, n_vis) : n_vis;
  const bool last_window =
      win == nullptr || L_end >= n_vis ||
      (stop_after_layer >= 0 && L_end > stop_after_layer);
  const int page_tokens = _ctx->page_tokens();
  const int n_pages =
      _ctx->fill_page_table(cid, static_cast<std::int32_t*>(_pgtab.contents()));

  static const bool kPProf =
      std::getenv("VPIPE_QWEN_PREFILL_PROFILE") != nullptr;
  const auto t_p0 = std::chrono::steady_clock::now();
  auto buf = [&](std::size_t e) { return _mc->make_shared_buffer(e * 2); };
  SharedBuffer hn = buf((std::size_t)n * H);
  // MTP prefix seed: all-position post-norm hiddens [n, H], filled in-band.
  SharedBuffer ah;
  // qfull holds the FUSED q|k|v projection [n, 2*qd+2*kd] (q gated = 2*qd).
  SharedBuffer qfull = buf((std::size_t)n * (2 * qd + 2 * kd));
  SharedBuffer kbuf = buf((std::size_t)n * kd), vbuf = buf((std::size_t)n * kd);
  SharedBuffer q3 = buf((std::size_t)n * qd), gate3 = buf((std::size_t)n * qd);
  // qt holds [Hq, n, D]. The MMA flash prefill (sdpa_paged_mma_d256) reads Q in
  // 8-row simdgroup_matrix tiles, so the last head's last (partial) 32-query
  // tile over-reads up to MMAF_BQ-1 rows past the buffer; pad by 32*head_dim
  // (rows are masked on write, so the padded contents don't matter).
  SharedBuffer qt = buf((std::size_t)n * qd + (std::size_t)32 * D);
  SharedBuffer kt = buf((std::size_t)n * kd), vt = buf((std::size_t)n * kd);
  SharedBuffer at = buf((std::size_t)n * qd), att = buf((std::size_t)n * qd),
               ao = buf((std::size_t)n * H);
  // mixqkv holds the FUSED in_proj output [n, Cd+vald+2*Hv] (qkv|z|a|b).
  SharedBuffer mixqkv = buf((std::size_t)n * (Cd + vald + 2 * Hv));
  SharedBuffer zbuf = buf((std::size_t)n * vald);
  SharedBuffer abuf = buf((std::size_t)n * Hv), bbuf = buf((std::size_t)n * Hv);
  SharedBuffer convout = buf((std::size_t)n * Cd);
  SharedBuffer gq = buf((std::size_t)n * keyd), gk = buf((std::size_t)n * keyd),
               gv = buf((std::size_t)n * vald);
  SharedBuffer gbuf = _mc->make_shared_buffer((std::size_t)n * Hv * 4);
  SharedBuffer betabuf = _mc->make_shared_buffer((std::size_t)n * Hv * 4);
  SharedBuffer ygdn = buf((std::size_t)n * vald), normout = buf((std::size_t)n * vald);
  SharedBuffer sg = buf((std::size_t)n * ffn);
  SharedBuffer logits = buf((std::size_t)c.vocab);
  // MoE prefill scratch (on-GPU routing, "pair-batched": npair = n*top_k
  // expert evaluations). ffn is 0 for MoE so sg/kqubuf/gu_full above are
  // empty (unused). Allocated only when is_moe().
  const int moe_np = c.is_moe() ? n * c.top_k : 0;
  auto i32n = [&](std::size_t e) {
    return _mc->make_shared_buffer(e * sizeof(std::int32_t));
  };
  SharedBuffer moe_logits = c.is_moe()
      ? buf((std::size_t)n * c.n_experts) : SharedBuffer{};
  SharedBuffer moe_eid = c.is_moe() ? i32n((std::size_t)moe_np)
                                    : SharedBuffer{};
  SharedBuffer moe_w = c.is_moe() ? buf((std::size_t)moe_np) : SharedBuffer{};
  SharedBuffer moe_act  = c.is_moe()
      ? buf((std::size_t)moe_np * c.moe_inner) : SharedBuffer{};
  SharedBuffer moe_part = c.is_moe()
      ? buf((std::size_t)moe_np * H) : SharedBuffer{};
  SharedBuffer moe_out  = c.is_moe() ? buf((std::size_t)n * H) : SharedBuffer{};
  SharedBuffer moe_ssg  = c.is_moe()
      ? buf((std::size_t)n * c.moe_shared_inner) : SharedBuffer{};
  SharedBuffer moe_sout = c.is_moe() ? buf((std::size_t)n * H) : SharedBuffer{};
  SharedBuffer moe_gate = c.is_moe() ? buf((std::size_t)n) : SharedBuffer{};
  // Grouped-prefill scratch (counting sort by expert -> per-expert expert
  // GEMM, weight read once per tile). Two tiers: the matrix-tiled STEEL GEMM
  // (BM=32 tiles, from ~4 routed rows an expert: moe_steel_) and the
  // bandwidth GEMV grouping (MAXM=2) from 64 rows up to it. Default-on at
  // n >= 64; VPIPE_QWEN_MOE_GROUPED=1/0 forces on/off, VPIPE_QWEN_MOE_STEEL=1/0
  // forces the steel tier. npad pads each expert's block to the tile (maxm);
  // maxtiles bounds the segmented dispatch.
  const bool moe_grouped =
      c.is_moe() && (!_dense || _fp8_experts || _gptq_experts) && [&] {
    // Dense f16 MoE has no grouped/steel kernel twins -> always the
    // pair-batched gather path (correctness-first; this is for calibration).
    // Block-FP8 experts have the steel tier only, from _fp8_grouped_min.
    const char* e = std::getenv("VPIPE_QWEN_MOE_GROUPED");
    if (e) { return std::atoi(e) != 0; }
    return n >= (_fp8_experts ? _fp8_grouped_min : 64);
  }();
  const bool moe_steel = moe_grouped && (_fp8_experts || [&] {
    const char* e = std::getenv("VPIPE_QWEN_MOE_STEEL");
    if (e) { return std::atoi(e) != 0; }
    return moe_steel_(n);                // routing density (or a pinned line)
  }());
  const int kMoeMAXM = moe_steel ? 32 : 2;   // steel BM tile vs GEMV sweet spot
  // npad is a multiple of the tile size and >= every expert block padded to
  // MAXM (= ceil(np/MAXM) real tiles + one pad tile per expert), so the
  // segmented dispatch (ceil(npad/MAXM) tiles) never indexes past tile2e.
  // With the experts in a cache the sort runs over SLOTS (the counts are
  // sized by them), but an expert sits in one slot, so a layer's step
  // fills at most n_experts of them -- an empty one takes no tile -- and
  // the tiles keep the expert count's bound (counting slots there had a
  // 16 GB box's cache, 2345 slots, pad 68 MB more at 8192 rows).
  const int moe_x = _xc && !_x_ident ? _xc->slots() : c.n_experts;
  const int moe_maxtiles = moe_grouped
      ? (moe_np + kMoeMAXM - 1) / kMoeMAXM + std::min(c.n_experts, moe_np)
      : 0;
  const int moe_npad = moe_maxtiles * kMoeMAXM;
  const std::size_t nE = (std::size_t)moe_x;
  const std::size_t npd = (std::size_t)moe_npad;
  auto gi = [&](std::size_t e) {   // grouped int buffer (or empty when off)
    return moe_grouped ? i32n(e) : SharedBuffer{};
  };
  SharedBuffer moe_hist = gi(nE), moe_boff = gi(nE), moe_curs = gi(nE);
  SharedBuffer moe_t2e = gi((std::size_t)moe_maxtiles), moe_ntile = gi(1);
  SharedBuffer moe_items = moe_steel ? gi((std::size_t)moe_maxtiles)
                                     : SharedBuffer{};
  SharedBuffer moe_srow = gi(npd), moe_sdst = gi(npd);
  SharedBuffer moe_gact  = moe_grouped
      ? buf((std::size_t)moe_npad * c.moe_inner) : SharedBuffer{};
  // gdout (sorted down output) is only needed by the GEMV tier; the steel tier
  // scatters straight to partials inside the down GEMM's store.
  SharedBuffer moe_gdout = (moe_grouped && !moe_steel)
      ? buf((std::size_t)moe_npad * H) : SharedBuffer{};
  // MTP batched-verify: per-position logits [n, vocab] + per-position
  // argmax -- only where the predictions are asked for. verify_all alone
  // (forward_embeddings_hidden_all) keeps every row's MLP and reads no
  // logits; [n, vocab] was ~300 KB a row it never touched.
  const bool want_preds = verify_all && preds_out != nullptr;
  SharedBuffer vlogits = want_preds ? buf((std::size_t)n * c.vocab)
                                    : SharedBuffer{};
  SharedBuffer vamax = want_preds
      ? _mc->make_shared_buffer((std::size_t)n * sizeof(std::int32_t))
      : SharedBuffer{};
  // Native k-quant prefill: a second [n, ffn] MLP temp (gate -> sg, up ->
  // this, then SwiGLU); the dense GEMM weight scratch _w_deq is shared.
  SharedBuffer kqubuf =
      (_kquant || _mixed || _dense) ? buf((std::size_t)n * ffn)
                                    : SharedBuffer{};
  auto ensure_wdeq = [&](std::size_t elems) {
    if (_w_deq.empty() || _w_deq.byte_size() < elems * 2) {
      _w_deq = _mc->make_shared_buffer(elems * 2);
    }
  };
  // Interleaved gate|up output [n, 2*ffn] for the matrix-core MLP path
  // (dense matmul2d then swiglu_interleaved -> sg). Only when used.
  const bool mma_mlp = _use_mma && n >= _mma_min_m;
  SharedBuffer gu_full =
      mma_mlp ? buf((std::size_t)n * 2 * ffn) : SharedBuffer{};

  // On-device calibration taps: persistent per-layer copies of the qkv /
  // gate-up / down Linear inputs (read host-side after the commit). Only
  // allocated while calibrating; the in-stream copies are guarded too.
  std::vector<SharedBuffer> ctq, ctg, ctd;
  if (_calib_on) {
    ctq.resize((std::size_t)c.n_layers); ctg.resize((std::size_t)c.n_layers);
    ctd.resize((std::size_t)c.n_layers);
    for (int L = 0; L < c.n_layers; ++L) {
      ctq[(std::size_t)L] = buf((std::size_t)n * H);
      ctg[(std::size_t)L] = buf((std::size_t)n * H);
      ctd[(std::size_t)L] = buf((std::size_t)n * ffn);
    }
  }

  // Debug-only per-layer residual dump (env VPIPE_QWEN_LAYER_DUMP=<prefix>):
  // snapshot the [n,H] residual after every layer + the final last-position
  // logits row, then write raw f32 to <prefix>_{embed,layer_L,logits}.bin
  // after the commit. Guarded -> zero impact when the env var is unset.
  static const char* const kLayerDump =
      std::getenv("VPIPE_QWEN_LAYER_DUMP");
  std::vector<SharedBuffer> dbgL;
  SharedBuffer dbgEmbed, dbgLogits;
  if (kLayerDump != nullptr) {
    dbgL.resize((std::size_t)n_vis);
    for (int L = 0; L < n_vis; ++L) {
      dbgL[(std::size_t)L] = buf((std::size_t)n * H);
    }
    dbgEmbed = buf((std::size_t)n * H);
    dbgLogits = buf((std::size_t)c.vocab);
  }

  const auto t_alloc = std::chrono::steady_clock::now();
  // Prefill streaming (Config::stream_layers): the streamed layer currently
  // resident, so the loop can free its predecessor and the tail can be
  // dropped once the GPU is done with it. -1 = none.
  int streamed_live = -1;
  metal_compute::CommandStream stream = _mc->make_command_stream();
  {
    ComputeEncoder enc = stream.begin_compute();
    auto tap = [&](const SharedBuffer& src, const SharedBuffer& dst,
                   int count) {
      enc.set_function(_fn_copy);
      enc.set_buffer(0, src); enc.set_buffer(1, dst);
      const int zero = 0;
      enc.set_constant(2, zero); enc.set_constant(3, count);
      enc.dispatch({(unsigned)count, 1, 1}, {256, 1, 1});
    };
    auto rms = [&](const SharedBuffer& xin, std::size_t xoff,
                   const SharedBuffer& w, const SharedBuffer& y,
                   std::size_t yoff, int R, int Hd) {
      enc.set_function(rms_fn_(Hd, xoff, yoff));
      enc.set_buffer(0, xin, xoff);
      enc.set_buffer(1, w);
      enc.set_buffer(2, y, yoff);
      enc.set_constant(3, Hd);
      enc.set_constant(4, eps);
      enc.dispatch({256, (unsigned)R, 1}, {256, 1, 1});
    };
    // Tile-adaptive matrix-core dense GEMM: y[n,N] = xin[n,Kk]@wdeq[N,Kk]^T
    // (no bias). 128x128 tile (8 simdgroups) by default; 128x256 for deep K
    // (down_proj) where the square tile is bandwidth-starved on weight
    // streaming, and for wide N (the fused gate|up, N = 2*ffn) -- see
    // mma_use_wide_tile. Both clamp M/N tails via the matmul2d tensor
    // extents, so n and N need not be tile multiples.
    const int mma_band = mma_band_rows_(n);
    auto dense_mma = [&](const SharedBuffer& xin, const SharedBuffer& wdeq,
                         const SharedBuffer& y, int Kk, int Nn) {
      if (_splitk.encode(_mc, enc, xin, wdeq, y, Kk, Nn, n)) { return; }
      const bool deep = mma_use_wide_tile(Nn, Kk);
      const int BN = deep ? 256 : 128;
      // In row bands where mma_band_rows_ says (each row's arithmetic the
      // whole dispatch's: a tile is a tile, wherever its band starts).
      const int step = mma_band > 0 ? mma_band : n;
      for (int r0 = 0; r0 < n; r0 += step) {
        const int rows = std::min(step, n - r0);
        enc.set_function(deep ? _fn_dense_mma_deep : _fn_dense_mma);
        enc.set_buffer(0, xin, (std::size_t)r0 * Kk * 2);
        enc.set_buffer(1, wdeq);
        enc.set_buffer(2, wdeq);      // bias slot unused (has_bias=0)
        enc.set_buffer(3, y, (std::size_t)r0 * Nn * 2);
        enc.set_constant(4, Kk);
        enc.set_constant(5, Nn);
        enc.set_constant(6, rows);
        enc.set_constant(7, 0);
        enc.dispatch({(unsigned)(((Nn + BN - 1) / BN) * 256),
                      (unsigned)((rows + 127) / 128), 1}, {256, 1, 1});
      }
    };
    auto qmm = [&](const SharedBuffer& w, const SharedBuffer& s,
                   const SharedBuffer& b, const SharedBuffer& xin,
                   const SharedBuffer& y, int Kk, int N) {
      if (s.empty()) {   // dense f16: plain GEMM (rides matrix units via mma)
        dense_gemm_(enc, w, xin, y, Kk, N, n);
        return;
      }
      // Matrix-core path (M5+): dequant the 4-bit weight into a reusable
      // dense scratch, then run the dense matmul2d GEMM on the hardware
      // matrix units. ~2-2.5x the steel quantized GEMM at prefill row
      // counts; M-independent dequant cost amortizes over the n rows.
      // Restricted to enough rows that the dequant pass pays off.
      if (_use_mma && n >= _mma_min_m) {
        // Dynamic-int8 (opt-in, LOSSY): the checkpoint's own codes straight
        // into the int8 GEMM -- no dequant scratch, the weight quantized
        // once rather than twice. Declines (nothing encoded) below its
        // M / K floors or for a width its policy excludes.
        if (_i8 && ((c.quant_group == 64 &&
                     i8_fast_affine_(enc, w, s, b, c.quant_bits, xin, y, Kk,
                                     N, n)) ||
                    _i8->gemm_affine(enc, xin, 0, w, s, b, c.quant_bits, y,
                                     0, n, N, Kk))) {
          ++_i8_count;
          return;
        }
        const std::size_t need = (std::size_t)N * Kk * 2;  // compute-elt bytes
        if (_w_deq.empty() || _w_deq.byte_size() < need) {
          _w_deq = _mc->make_shared_buffer(need);
        }
        // dequant: (w, s, b) -> _w_deq[N,Kk], one thread per u32 word (8
        // values at w4, 4 at w8).
        if (!_skip_dequant) {
          enc.set_function(c.quant_bits == 8 ? _fn_dequant8 : _fn_dequant);
          enc.set_buffer(0, w);
          enc.set_buffer(1, s);
          enc.set_buffer(2, b);
          enc.set_buffer(3, _w_deq);
          enc.set_constant(4, Kk);
          enc.set_constant(5, N);
          enc.dispatch({(unsigned)(Kk * c.quant_bits / 32), (unsigned)N, 1},
                       {64, 1, 1});
        }
        // dense matmul2d: y[n,N] = xin[n,Kk] @ _w_deq[N,Kk]^T (no bias) --
        // or the dynamic-int8 accelerated GEMM when enabled + qualifying.
        if (_i8 && (i8_fast_dense_(enc, _w_deq, xin, y, Kk, N, n) ||
                    _i8->gemm(enc, xin, 0, _w_deq, y, 0, n, N, Kk))) {
          ++_i8_count;
        } else {
          dense_mma(xin, _w_deq, y, Kk, N);
        }
        return;
      }
      enc.set_function(_fn_qmm);
      enc.set_buffer(0, w);
      enc.set_buffer(1, s);
      enc.set_buffer(2, b);
      enc.set_buffer(3, xin);
      enc.set_buffer(4, y);
      enc.set_constant(5, Kk);
      enc.set_constant(6, N);
      enc.set_constant(7, n);
      const unsigned gx = (unsigned)(((N + 31) / 32) * 32);
      const unsigned gy = (unsigned)(((n + 31) / 32) * 2);
      enc.dispatch({gx, gy, 2}, {32, 2, 2});
    };
    auto transpose = [&](const SharedBuffer& in, const SharedBuffer& out,
                         int A, int Bd) {
      enc.set_function(_fn_transpose);
      enc.set_buffer(0, in);
      enc.set_buffer(1, out);
      enc.set_constant(2, A);
      enc.set_constant(3, Bd);
      enc.set_constant(4, D);
      enc.dispatch({(unsigned)D, (unsigned)Bd, (unsigned)A}, {(unsigned)D, 1, 1});
    };
    // `q`: queries also take the attention temperature at their position.
    const bool qtemp = c.attn_temp_beta != 0.0f;
    auto rope = [&](const SharedBuffer& xb, int heads, bool q = false) {
      enc.set_function(q && qtemp ? _fn_rope_qscale : _fn_rope_partial);
      enc.set_buffer(0, xb);
      enc.set_buffer(1, _inv_freq);
      enc.set_constant(2, heads);
      enc.set_constant(3, n);
      enc.set_constant(4, D);
      enc.set_constant(5, c.rotary_dim);
      enc.set_constant(6, q_offset);
      if (q && qtemp) {
        enc.set_constant(7, c.attn_temp_beta);
        enc.set_constant(8, c.attn_temp_orig);
      }
      enc.dispatch({(unsigned)(c.rotary_dim / 2), (unsigned)n, (unsigned)heads},
                   {(unsigned)(c.rotary_dim / 2), 1, 1});
    };
    // Multimodal: table-driven mROPE (cos/sin built from 3-axis positions).
    auto mrope = [&](const SharedBuffer& xb, int heads) {
      enc.set_function(_fn_mrope);
      enc.set_buffer(0, xb);
      enc.set_buffer(1, *mrope_cos);
      enc.set_buffer(2, *mrope_sin);
      enc.set_constant(3, heads);
      enc.set_constant(4, n);
      enc.set_constant(5, D);
      enc.set_constant(6, c.rotary_dim);
      enc.dispatch({(unsigned)(c.rotary_dim / 2), (unsigned)n, (unsigned)heads},
                   {(unsigned)(c.rotary_dim / 2), 1, 1});
    };
    auto hslice = [&](const SharedBuffer& in, std::size_t ioff,
                      const SharedBuffer& out, std::size_t ooff, int Hh,
                      int S, int W, int off, int block = 0, int gstride = 0) {
      enc.set_function(_fn_head_slice);
      enc.set_buffer(0, in, ioff);
      enc.set_buffer(1, out, ooff);
      enc.set_constant(2, Hh);
      enc.set_constant(3, S);
      enc.set_constant(4, W);
      enc.set_constant(5, off);
      enc.set_constant(6, block);
      enc.set_constant(7, gstride);
      enc.dispatch({(unsigned)(Hh * W), 1, 1}, {256, 1, 1});
    };
    auto residual = [&](const SharedBuffer& a, const SharedBuffer& bb,
                        const SharedBuffer& out, int nn) {
      enc.set_function(_fn_residual);
      enc.set_buffer(0, a);
      enc.set_buffer(1, bb);
      enc.set_buffer(2, out);
      enc.set_constant(3, nn);
      enc.dispatch({(unsigned)nn, 1, 1}, {256, 1, 1});
    };
    auto kv_write = [&](const SharedBuffer& src, const SharedBuffer& pool) {
      for (const Chunk& ch : chunks) {
        enc.set_function(_fn_kv_write_paged);
        enc.set_buffer(0, src);
        enc.set_buffer(1, pool, ch.page_off);
        enc.set_constant(2, page_tokens);
        enc.set_constant(3, D);
        enc.set_constant(4, n);             // n_src (row stride of kt/vt)
        enc.set_constant(5, ch.src_off);
        enc.set_constant(6, ch.slot);
        enc.dispatch({(unsigned)D, (unsigned)ch.cnt, (unsigned)Hkv},
                     {(unsigned)D, 1, 1});
      }
    };

    // A/B probe (VPIPE_QWEN_SKIP_ATTN): skip a single GPU dispatch to measure
    // its share of prefill (logits become garbage -- timing only; every other
    // op still runs, so the with/without delta is pure kernel time). Modes:
    //   1 (or "all") -- skip the full-attention SDPA (the O(n^2) softmax attn
    //                   on the full layers; the key-split flash-port target)
    //   2 (or "gdn") -- skip the gated-delta step (the linear/GDN-layer
    //                   recurrence) to attribute GDN's prefill cost separately
    // Read per call (NOT static) so an ablation harness can flip it between
    // back-to-back prefills via setenv.
    const int kSkipMode = []() {
      const char* e = std::getenv("VPIPE_QWEN_SKIP_ATTN");
      if (e == nullptr || *e == '\0') { return 0; }
      if (std::strcmp(e, "gdn") == 0 || std::atoi(e) == 2) { return 2; }
      return 1;
    }();

    // MLX steel register-resident flash (head_dim 256), PAGED-KV variant: the
    // full-attention prefill kernel. Online softmax on the register MMATile (no
    // threadgroup score round-trip) with K/V staged straight from the paged
    // pool into tg -- so it serves BOTH fresh (q_offset==0) and mid-context
    // (q_offset>0) prefill with no de-paged kfull/vfull scratch. Closes the
    // long-ctx prefill gap vs omlx the hand-rolled key-split sdpa_paged_flash
    // (~2x roofline) left: MoE +7/+18/+26% @ 2k/4k/8k (beats omlx) and +43% on
    // 2k-on-6k mid-context. half-only kernel -> f16 models (_lib_attn invalid
    // for bf16). Crossover ~1.5k -> default min 2048 (attention too small a
    // slice below it; the lighter key-split flash wins). VPIPE_QWEN_STEEL_ATTN=0
    // forces the paged flash for A/B. Head dim 128 too (bd128): MEASURED on
    // Ministral-3 at 33.8k tokens, prefill 385 -> 197 s (mlx-vlm 198) --
    // the key-split flash had been ~1.5 TFLOP/s of attention there.
    bool steel_paged = false;
    {
      static const int kSteel = []() {
        const char* e = std::getenv("VPIPE_QWEN_STEEL_ATTN");
        return (e && std::atoi(e) == 0) ? 0 : 1;
      }();
      static const int kSteelMin = []() {
        const char* e = std::getenv("VPIPE_QWEN_STEEL_MIN");
        return (e && std::atoi(e) > 0) ? std::atoi(e) : 2048;
      }();
      const bool steel_d =
          (D == 256 && _fn_steel_paged.valid())
          || (D == 128 && _fn_steel_paged128.valid());
      steel_paged = kSteel && _lib_attn.valid() && steel_d &&
          page_tokens % PrefillGqaAttnSet::steel_block(D) == 0 &&
          n >= kSteelMin && kSkipMode != 1;
    }
    // PRIMARY: the prefill GQA attention SET picks steel/flash/qtile per the
    // chunk's n-regime (steel/flash crossover discovered at load). The legacy
    // steel/non-steel blocks below handle a chunk the set does not serve
    // (prefill_set_serves_) or a not-ready set.
    const bool use_pset = prefill_set_serves_(n);

    if (kLayerDump != nullptr) { tap(x, dbgEmbed, n * H); }
    // Raw-source streaming (metal-qwen-raw-layers.h): a streamed layer is
    // read into a slot and rebuilt in its own command buffer. A window's
    // caller builds its group itself, so windows take the old branch.
    const bool raw_stream = _rs != nullptr && _rs->streaming && win == nullptr;
    if (raw_stream) {
      // Taps-only forwards stop at their deepest tap: that is where the
      // next streamed read wraps to this prefill's successor.
      _rs->begin_forward(stop_after_layer >= 0
                             ? std::min(L_end, stop_after_layer + 1)
                             : L_end);
    }
    for (int V = L_begin; V < L_end; ++V) {
      const int L = c.visit_layer(V);
      if (raw_stream) {
        if (!_rs->finish(stream, enc)) { return {}; }
        if (_rs->streamed(L) && !_rs->enter(L, stream, enc)) { return {}; }
      } else if (_stream_layers && L >= _pinned_layers && win == nullptr) {
        // This layer's weights are not resident. Close the command buffer
        // FIRST: the dispatches already encoded still read the previous
        // layer's buffers, and freeing them under an open encoder frees
        // memory the GPU has not finished with.
        enc.end();
        stream.commit().wait();
        if (streamed_live >= 0) { free_layer_(streamed_live); }
        streamed_live = -1;
        if (!build_layer_(L)) { return {}; }
        streamed_live = L;
        enc = stream.begin_compute();
      }
      Layer& ly = _layers[L];
      if (_visit_hook) { _visit_hook(enc, V, x, 0, n, q_offset); }
      rms(x, 0, ly.in_ln, hn, 0, n, H);
      if (_calib_on) { tap(hn, ctq[(std::size_t)L], n * H); }  // qkv input
      if (_prism) { prism_rows_(enc, hn, 0, hn, 0, n, H); }
      if (ly.is_full) {
        const SharedBuffer& kp = *_ctx->kpool(V);
        const SharedBuffer& vp = *_ctx->vpool(V);
        // Single fused q|k|v GEMM. q_proj width is 2*qd (gated, Qwen3.5)
        // or qd (Qwen3-ASR); k/v tails follow at qdo, qdo+kd.
        const bool gate = c.attn_output_gate;
        const int qdo = gate ? 2 * qd : qd;
        const int Nfqkv = qdo + 2 * kd;
        if (_kquant) {
          // q+k (q4_K) + v (q6_K) dequant'd into one f16 scratch, one dense
          // -> qfull[n, Nfqkv] (the exact [q|k|v] fused layout downstream).
          ensure_wdeq((std::size_t)Nfqkv * H);
          if (ly.qk_q4k_aff) {
            adequant_g32_(enc, ly.qk_aw, ly.qk_as, ly.qk_ab, 0, ly.kqk_n, H);
          } else {
            kdequant_(enc, ly.kqk_t, ly.kqk, 0, ly.kqk_n * H);
          }
          kdequant_(enc, ly.kqv_t, ly.kqv, (std::size_t)ly.kqk_n * H, kd * H);
          dense_gemm_(enc, _w_deq, hn, qfull, H, Nfqkv, n);
        } else if (_mixed && !ly.qkv_fused) {
          // q|k|v each its own bits -> one f16 scratch [Nfqkv,H], one dense
          // -> qfull[n, Nfqkv] (the same [q|k|v] layout downstream slices).
          // (A uniform-base-width layer is fused -> the qmm else below.)
          ensure_wdeq((std::size_t)Nfqkv * H);
          adequant_(enc, ly.qw, ly.qs, ly.qb, ly.q_bits, 0, qdo, H);
          adequant_(enc, ly.kw, ly.ks, ly.kb, ly.k_bits,
                    (std::size_t)qdo * H, kd, H);
          adequant_(enc, ly.vw, ly.vs, ly.vb, ly.v_bits,
                    (std::size_t)(qdo + kd) * H, kd, H);
          dense_gemm_(enc, _w_deq, hn, qfull, H, Nfqkv, n);
        } else {
          qmm(ly.qw, ly.qs, ly.qb, hn, qfull, H, Nfqkv);
        }
        if (c.attention_bias && !ly.qkv_bias.empty()) {
          // Qwen2.5-VL: add the fused q|k|v bias over all n rows, before the
          // head split. bias_add_rows_f16: y[g] += bias[g % Nfqkv].
          enc.set_function(_fn_bias_add);
          enc.set_buffer(0, qfull);
          enc.set_buffer(1, ly.qkv_bias);
          enc.set_constant(2, Nfqkv);
          enc.set_constant(3, (unsigned)(n * Nfqkv));
          enc.dispatch({(unsigned)(n * Nfqkv), 1, 1}, {256, 1, 1});
        }
        if (gate) {
          // q is the gated [n_heads, 2*head_dim] front block; block-strided
          // read extracts q / gate straight from the fused buffer.
          hslice(qfull, 0, q3, 0, n * Hq, 2 * D, D, 0, Hq, Nfqkv);
          hslice(qfull, 0, gate3, 0, n * Hq, 2 * D, D, D, Hq, Nfqkv);
        } else {
          // q is contiguous [n, Hq*D]; plain row-strided slice (stride Nfqkv).
          hslice(qfull, 0, q3, 0, n, Nfqkv, qd, 0);
        }
        // k/v are contiguous tails -> plain row-strided slice into kbuf/vbuf.
        hslice(qfull, 0, kbuf, 0, n, Nfqkv, kd, qdo);
        hslice(qfull, 0, vbuf, 0, n, Nfqkv, kd, qdo + kd);
        // Qwen3 / Qwen3-VL: per-head q/k RMSNorm. Qwen2.5-VL has none (qk_norm
        // false) -> RoPE runs on the raw projections.
        if (c.qk_norm) {
          rms(q3, 0, ly.q_norm, q3, 0, n * Hq, D);
          rms(kbuf, 0, ly.k_norm, kbuf, 0, n * Hkv, D);
        }
        transpose(q3, qt, n, Hq);       // [n,Hq,D] -> [Hq,n,D]
        transpose(kbuf, kt, n, Hkv);
        transpose(vbuf, vt, n, Hkv);
        if (mrope_cos != nullptr) { mrope(qt, Hq); mrope(kt, Hkv); }
        else { rope(qt, Hq, /*q=*/true); rope(kt, Hkv); }
        kv_write(kt, kp);
        kv_write(vt, vp);
        if (key_valid_len > 0 && kSkipMode != 1) {
          // Prefix key-mask (diffusion text encoder, right-padded prompt): every
          // query attends only to keys with position < key_valid_len. Force the
          // scalar kvl kernel -- this path runs once per generation over a short
          // (n<=512) sequence, so its O(n^2) cost is immaterial and it keeps the
          // masking off the hot flash/steel kernels entirely.
          enc.set_function(_fn_sdpa_paged_kvl);
          enc.set_buffer(0, qt);
          enc.set_buffer(1, kp);
          enc.set_buffer(2, vp);
          enc.set_buffer(3, at);
          enc.set_constant(4, scale);
          enc.set_constant(5, D);
          enc.set_constant(6, Hq);
          enc.set_constant(7, Hkv);
          enc.set_constant(8, n);
          enc.set_constant(9, q_offset);
          enc.set_constant(10, page_tokens);
          enc.set_constant(11, n_pages);
          enc.set_buffer(12, _pgtab);
          enc.set_constant(13, key_valid_len);
          enc.dispatch({32, (unsigned)Hq, (unsigned)n}, {32, 1, 1});
        } else if (use_pset && kSkipMode != 1) {
          PrefillGqaAttnSet::Attn pa;
          pa.qt = &qt; pa.kpool = &kp; pa.vpool = &vp; pa.out = &at;
          pa.page_table = &_pgtab;
          pa.n = n; pa.q_offset = q_offset; pa.page_tokens = page_tokens;
          pa.n_pages = n_pages; pa.scale = scale;
          _prefill_set.dispatch(enc, pa);
        } else if (steel_paged) {
          // MLX steel register-softmax flash, K/V staged from the paged pool
          // (serves fresh + mid-context; O written to at [Hq,n,D]).
          enc.set_function(D == 128 ? _fn_steel_paged128 : _fn_steel_paged);
          enc.set_buffer(0, qt);
          enc.set_buffer(1, kp);
          enc.set_buffer(2, vp);
          enc.set_buffer(3, at);
          enc.set_constant(4, scale);
          enc.set_constant(5, D);
          enc.set_constant(6, Hq);
          enc.set_constant(7, Hkv);
          enc.set_constant(8, n);
          enc.set_constant(9, q_offset);
          enc.set_constant(10, page_tokens);
          enc.set_constant(11, n_pages);
          enc.set_buffer(12, _pgtab);
          const unsigned nqb = (unsigned)((n + 31) / 32);
          const unsigned wn =
              (unsigned)PrefillGqaAttnSet::steel_split(D);
          enc.dispatch({32 * nqb, 4 * (unsigned)Hq, wn}, {32, 4, wn});
        } else {
        // Query-tiled flash (head_dim 256): stages each K/V block once and
        // reuses it across a 16-query tile -> ~16x less K/V traffic than the
        // per-query scalar kernel, which is what dominates O(n^2) prefill
        // attention at long context. The tg-staging overhead isn't repaid for
        // short prompts (attention is tiny there, prefill is GEMM-bound), so
        // use it only past a crossover. Same buffer contract.
        // Matrix-core flash attention (M5+, head_dim 256): same buffer
        // contract as the scalar query-tiled kernel, QK^T/P*V on the
        // hardware matrix units -- ~1.4-2.3x the scalar qtile past the
        // crossover. Falls back to qtile (scalar, no matrix cores) / the
        // per-query scalar kernel for short prompts where attention is tiny.
        // Matrix-core (matmul2d) flash: head_dim 256 uses sdpa_mma_f16, 128 the
        // sdpa_mma_d128_f16 instantiation (Llama-3 / Qwen3-VL text encoder).
        // M5-only (gated on _use_mma == supports_matrix_cores()); on M4 this is
        // false and the key-split simdgroup flash below serves D=128 instead.
        const bool mma_attn_d =
            (D == 256 && _fn_sdpa_mma.valid())
            || (D == 128 && _fn_sdpa_mma_d128.valid());
        const bool use_mma_attn =
            _use_mma && mma_attn_d && (n >= _mma_attn_min_n);
        const metal_compute::ComputeFunction& fn_mma_attn =
            (D == 128) ? _fn_sdpa_mma_d128 : _fn_sdpa_mma;
        // Register-resident simdgroup_matrix flash (sdpa_paged_mma_d256), the
        // O-in-registers port of sdpa_causal_mma. MEASURED SLOWER than the
        // key-split sdpa_paged_flash for this shape (head_dim 256): staging BK
        // keys x 256 dims into tg forces BK=16 (4x more blocks/barriers than
        // the flash's BK=64) + 512 threads/~27KB tg (low occupancy), and the
        // key-split flash reads K straight from device (no staging) -- the
        // better fit at large head_dim. ~23% slower prefill @8k. DEFAULT OFF;
        // VPIPE_QWEN_SDPA_PMMA=1 opts in (token-exact, kept for M5/redesign
        // reference -- the lever is a no-staging register-resident hybrid).
        static const int kPmma = []() {
          const char* e = std::getenv("VPIPE_QWEN_SDPA_PMMA");
          return (e && std::atoi(e) == 1) ? 1 : 0;
        }();
        static const int kPmmaMin = []() {
          const char* e = std::getenv("VPIPE_QWEN_SDPA_PMMA_MIN");
          return (e && std::atoi(e) > 0) ? std::atoi(e) : 384;
        }();
        const bool use_pmma = !use_mma_attn && kPmma &&
            _fn_sdpa_paged_mma.valid() && (D == 256) && (n >= kPmmaMin);
        // simdgroup_matrix key-split flash (M4 fallback): preferred over the
        // scalar qtile when neither MMA path is taken. The kernel is
        // head_dim-GENERIC (tg arrays sized to FLP_DMAX=256, D-driven QK/PV
        // loops, O-frags = D/8/FL_NSG), so it also covers head_dim 128 --
        // Llama-3 and the Krea-2 Qwen3-VL text encoder, which previously fell to
        // the scalar per-query sdpa_paged (O(n^2), the long-prompt bottleneck).
        // Only the host gate was Qwen3.5-D256-specific. D=128 additionally needs
        // the page span 64-aligned (FL_C, the flash key block) so the partial-
        // block V tail read stays inside the page allocation; page_tokens=256
        // (the encoder + Llama) satisfies it. Short prompts (n<384, attention
        // tiny, staging not repaid) stay on the scalar kernel for both widths.
        const bool flash_d = (D == 256) || (D == 128 && page_tokens % 64 == 0);
        const bool use_flash = !use_mma_attn && !use_pmma && _flash_attn &&
            _fn_sdpa_paged_flash.valid() && flash_d && (n >= 384);
        const bool use_qt = !use_mma_attn && !use_pmma && !use_flash &&
            (D == 256) && (n >= 384);
        enc.set_function(
            use_mma_attn ? fn_mma_attn
            : (use_pmma ? _fn_sdpa_paged_mma
               : (use_flash ? _fn_sdpa_paged_flash
                  : (use_qt ? _fn_sdpa_paged_qtile : _fn_sdpa_paged))));
        enc.set_buffer(0, qt);
        enc.set_buffer(1, kp);
        enc.set_buffer(2, vp);
        enc.set_buffer(3, at);
        enc.set_constant(4, scale);
        enc.set_constant(5, D);
        enc.set_constant(6, Hq);
        enc.set_constant(7, Hkv);
        enc.set_constant(8, n);
        enc.set_constant(9, q_offset);
        enc.set_constant(10, page_tokens);
        enc.set_constant(11, n_pages);
        enc.set_buffer(12, _pgtab);
        if (kSkipMode != 1) {     // VPIPE_QWEN_SKIP_ATTN full-attn SDPA probe
          if (use_pmma) {
            // MMAF_WM*WD*32 = 4*1*32 = 128 threads (WD=1), MMAF_BQ=32 q/tile.
            const unsigned ntg = (unsigned)((n + 31) / 32);
            enc.dispatch({128, (unsigned)Hq, ntg}, {128, 1, 1});
          } else if (use_flash) {
            // FL_NSG*32 = 256 threads, FL_Q = 8 query rows per tile.
            const unsigned ntg = (unsigned)((n + 7) / 8);
            enc.dispatch({256, (unsigned)Hq, ntg}, {256, 1, 1});
          } else if (use_mma_attn || use_qt) {
            const unsigned n_tiles = (unsigned)((n + 15) / 16);   // BQ=16
            const unsigned tgsz = use_mma_attn ? 128u : 512u;
            enc.dispatch({tgsz, (unsigned)Hq, n_tiles}, {tgsz, 1, 1});
          } else {
            enc.dispatch({32, (unsigned)Hq, (unsigned)n}, {32, 1, 1});
          }
        }
        }  // end else (paged / non-steel attention path)
        transpose(at, att, Hq, n);      // [Hq,n,D] -> [n,Hq,D]
        if (gate) {
          enc.set_function(_fn_mul_sigmoid);
          enc.set_buffer(0, att);
          enc.set_buffer(1, gate3);
          enc.set_buffer(2, att);
          enc.set_constant(3, n * qd);
          enc.dispatch({(unsigned)(n * qd), 1, 1}, {256, 1, 1});
        }
        if (_prism) { prism_rows_(enc, att, 0, att, 0, n, qd); }
        if (_kquant && ly.o_q4k_aff) {
          aqmm_g32_(enc, ly.o_aw, ly.o_as, ly.o_ab, att, ao, qd, H, n);
        } else if (_kquant) {
          if (!ly.o_pq.empty()) { scale_cols_(enc, att, 0, ly.o_pq, qd, n); }
          kqmm_(enc, ly.kqo_t, ly.kqo, att, ao, qd, H, n);
        }
        else if (_mixed) {
          aqmm_(enc, ly.ow, ly.os, ly.ob, ly.o_bits, att, ao, qd, H, n);
        } else { qmm(ly.ow, ly.os, ly.ob, att, ao, qd, H); }
        residual(x, ao, x, n * H);
      } else {
        const SharedBuffer* csb = _ctx->conv_state(cid, V);
        const SharedBuffer* ssb = _ctx->ssm_state(cid, V);
        // Single fused in_proj GEMM -> mixqkv[n, Nf] laid out qkv|z|a|b.
        const int Nf = Cd + vald + 2 * Hv;
        if (_kquant) {
          // qkv (q5_K) + z (q4_K) dequant'd, a|b (f16) copied, into one f16
          // scratch -> one dense GEMM -> mixqkv[n, Nf] (the fused layout).
          ensure_wdeq((std::size_t)Nf * H);
          kdequant_(enc, ly.kqkv_t, ly.kqkv, 0, Cd * H);
          kdequant_(enc, ly.kqz_t, ly.kqz, (std::size_t)Cd * H, vald * H);
          kcopy_(enc, ly.kqab, (std::size_t)(Cd + vald) * H, 2 * Hv * H);
          dense_gemm_(enc, _w_deq, hn, mixqkv, H, Nf, n);
        } else if (_mixed) {
          // qkv|z|a|b each its own bits -> one f16 scratch [Nf,H], one dense
          // GEMM -> mixqkv[n, Nf] (the fused qkv|z|a|b layout).
          ensure_wdeq((std::size_t)Nf * H);
          adequant_(enc, ly.iqw, ly.iqs, ly.iqb, ly.qkv_bits, 0, Cd, H);
          adequant_(enc, ly.izw, ly.izs, ly.izb, ly.z_bits,
                    (std::size_t)Cd * H, vald, H);
          adequant_(enc, ly.iaw, ly.ias, ly.iab, ly.a_bits,
                    (std::size_t)(Cd + vald) * H, Hv, H);
          adequant_(enc, ly.ibw, ly.ibs, ly.ibb, ly.b_bits,
                    (std::size_t)(Cd + vald + Hv) * H, Hv, H);
          dense_gemm_(enc, _w_deq, hn, mixqkv, H, Nf, n);
        } else if (_ab_dense) {
          // Affine q|k|v|z rows of Cd + vald; the dense a|b straight into
          // their own buffers.
          const std::size_t ab = (std::size_t)Hv * H * 2;
          qmm(ly.iqw, ly.iqs, ly.iqb, hn, mixqkv, H, Cd + vald);
          dense_gemm_(enc, ly.kqab.subview(0, ab), hn, abuf, H, Hv, n);
          dense_gemm_(enc, ly.kqab.subview(ab, ab), hn, bbuf, H, Hv, n);
        } else {
          qmm(ly.iqw, ly.iqs, ly.iqb, hn, mixqkv, H, Nf);
        }
        // The fused row's width (the conv's x stride).
        const int xs = _ab_dense ? Cd + vald : Nf;
        hslice(mixqkv, 0, zbuf, 0, n, xs, vald, Cd);
        if (!_ab_dense) {
          hslice(mixqkv, 0, abuf, 0, n, Nf, Hv, Cd + vald);
          hslice(mixqkv, 0, bbuf, 0, n, Nf, Hv, Cd + vald + Hv);
        }
        // Conv1d reads the qkv segment (offset 0, row stride Nf) of the fused
        // buffer and writes its output DE-INTERLEAVED into three contiguous
        // blocks q|k|v inside convout (keyd arg), so q/k-norm and the
        // delta-rule step read each block directly -- no hslice copy.
        enc.set_function(_fn_gdn_conv1d);
        enc.set_buffer(0, *csb);
        enc.set_buffer(1, mixqkv);
        enc.set_buffer(2, ly.conv_w);
        enc.set_buffer(3, convout);
        enc.set_constant(4, n);
        enc.set_constant(5, Cd);
        enc.set_constant(6, K);
        enc.set_constant(7, xs);       // x_stride: qkv is first Cd cols of fused
        enc.set_constant(8, keyd);     // de-interleave q|k|v
        enc.set_buffer(9, *csb);       // in-place (prefill bumps state directly)
        enc.dispatch({(unsigned)Cd, 1, 1}, {256, 1, 1});
        const std::size_t kb_off = (std::size_t)n * keyd * 2;   // bytes
        const std::size_t vb_off = 2 * kb_off;
        for (const auto& [off, w] :
             {std::pair{std::size_t{0}, &_gdn_qscale},
              std::pair{kb_off, &_gdn_kscale}}) {
          enc.set_function(rms_fn_(Dk, off, off));
          enc.set_buffer(0, convout, off); enc.set_buffer(1, *w);
          enc.set_buffer(2, convout, off);
          enc.set_constant(3, Dk); enc.set_constant(4, _gdn_qk_eps);
          enc.dispatch({256, (unsigned)(n * Hk), 1}, {256, 1, 1});
        }
        enc.set_function(_fn_gdn_g_beta);
        enc.set_buffer(0, abuf);
        enc.set_buffer(1, bbuf);
        enc.set_buffer(2, ly.A_log);
        enc.set_buffer(3, ly.dt_bias);
        enc.set_buffer(4, gbuf);
        enc.set_buffer(5, betabuf);
        enc.set_constant(6, Hv);
        enc.set_constant(7, n);
        enc.dispatch({(unsigned)(n * Hv), 1, 1}, {256, 1, 1});
        // Prefill: prefer the ndv4 step (1.33x; 4 dv/simdgroup, k/q read
        // once/step). Token-exact with v1; falls back to v1 if Dv isn't a
        // multiple of 4 or the variant is unavailable.
        const bool gdn4 = _fn_gdn_step_ndv4.valid() && (Dv % 4 == 0) &&
                          !_gdn_force_v1;
        const bool gdnc = gdn_chunked_(n);
        enc.set_function(gdnc ? _fn_gdn_chunk16 : gdn_step_fn_(gdn4));
        enc.set_buffer(0, convout, 0);        // q block
        enc.set_buffer(1, convout, kb_off);   // k block
        enc.set_buffer(2, convout, vb_off);   // v block
        enc.set_buffer(3, gbuf);
        enc.set_buffer(4, betabuf);
        enc.set_buffer(5, *ssb);
        enc.set_buffer(6, ygdn);
        enc.set_buffer(7, *ssb);
        enc.set_constant(8, n);                       // T = n
        // strided GQA for a GGUF -- see _gdn_strided_v
        enc.set_constant(9, _gdn_strided_v ? -Hk : Hk);
        enc.set_constant(10, Hv);
        const unsigned gdn_dvy =
            gdnc ? (unsigned)(Dv / 16) : gdn_step_ys_(gdn4, Dv);
        if (kSkipMode != 2) {     // VPIPE_QWEN_SKIP_ATTN=gdn step probe
          enc.dispatch({32, gdn_dvy, (unsigned)Hv}, {32, 4, 1});
        }
        rms(ygdn, 0, ly.gdn_norm, normout, 0, n * Hv, Dv);
        enc.set_function(_fn_swiglu);
        enc.set_buffer(0, zbuf);
        enc.set_buffer(1, normout);
        enc.set_buffer(2, normout);
        enc.set_constant(3, n * vald);
        enc.dispatch({(unsigned)(n * vald), 1, 1}, {256, 1, 1});
        if (_prism) {
          // ygdn is spent: the rotated (and maybe permuted) rows land there.
          prism_rows_(enc, normout, 0, ygdn, 0, n, vald, false,
                      _prism_grouped);
        }
        if (_kquant) {
          kqmm_(enc, ly.kqout_t, ly.kqout, normout, ao, vald, H, n);
        } else if (_mixed) {
          aqmm_(enc, ly.gow, ly.gos, ly.gob, ly.gout_bits, normout, ao, vald,
                H, n);
        } else {
          qmm(ly.gow, ly.gos, ly.gob, _prism ? ygdn : normout, ao, vald, H);
        }
        residual(x, ao, x, n * H);
      }
      // MLP (every layer): fused interleaved gate/up + SwiGLU, then down.
      // The MLP and final norm are position-wise and prefill only consumes
      // the LAST token's logits, so on the final layer we run the MLP for
      // that one row (GEMV path) -- rows 0..n-2 never get the pruned
      // last-layer FFN and no one reads them. Bit-identical for row n-1.
      if (c.is_moe()) {
        // Mixture-of-Experts MLP over all n rows (on-GPU routed). Default is
        // the pair-batched path; VPIPE_QWEN_MOE_GROUPED switches to the sorted
        // grouped path (each expert's weight read once per MAXM-row tile).
        rms(x, 0, ly.post_ln, hn, 0, n, H);            // hn[n, H]
        MoeGrouped grp;
        if (moe_grouped) {
          grp.hist = &moe_hist; grp.boff = &moe_boff; grp.curs = &moe_curs;
          grp.t2e = &moe_t2e; grp.ntile = &moe_ntile; grp.srow = &moe_srow;
          grp.sdst = &moe_sdst; grp.gact = &moe_gact; grp.gdout = &moe_gdout;
          grp.npad = moe_npad; grp.maxtiles = moe_maxtiles; grp.maxm = kMoeMAXM;
          grp.steel = moe_steel;
          grp.items = moe_steel ? &moe_items : nullptr;
          if (const char* a = std::getenv("VPIPE_MOE_ABL")) {
            const std::string s(a);
            grp.abl_sort   = s.find("sort")   != std::string::npos;
            grp.abl_gs     = s.find("gs")     != std::string::npos;
            grp.abl_gemm   = s.find("gemm")   != std::string::npos;
            grp.abl_shared = s.find("shared") != std::string::npos;
          }
        }
        encode_moe_mlp_(enc, ly, n, x, hn, moe_logits, moe_eid, moe_w,
                        moe_act, moe_part, moe_out, moe_ssg, moe_sout,
                        moe_gate, moe_grouped ? &grp : nullptr);
      } else if (_kquant) {
        // Native k-quant MLP over all n rows (no last-layer prune; lm_head
        // still consumes only the last position). gate/up are two q4_K
        // dequant+dense into sg / kqubuf, SwiGLU, then down (q6_K).
        rms(x, 0, ly.post_ln, hn, 0, n, H);
        if (ly.ffn_q4k_aff) {
          aqmm_g32_(enc, ly.gate_aw, ly.gate_as, ly.gate_ab, hn, sg, H, ffn, n);
          aqmm_g32_(enc, ly.up_aw, ly.up_as, ly.up_ab, hn, kqubuf, H, ffn, n);
        } else {
          kqmm_(enc, ly.kqgate_t, ly.kqgate, hn, sg, H, ffn, n);
          kqmm_(enc, ly.kqup_t, ly.kqup, hn, kqubuf, H, ffn, n);
        }
        enc.set_function(_fn_swiglu);
        enc.set_buffer(0, sg);
        enc.set_buffer(1, kqubuf);
        enc.set_buffer(2, sg);
        enc.set_constant(3, n * ffn);
        enc.dispatch({(unsigned)(n * ffn), 1, 1}, {256, 1, 1});
        kqmm_(enc, ly.kqdown_t, ly.kqdown, sg, ao, ffn, H, n);
        residual(x, ao, x, n * H);
      } else if (_mixed) {
        // Mixed MLP over all n rows (no last-layer prune). Fused (gate|up both
        // w4): the fused swiglu qmm (interleaved guw). De-fused (mixed bits):
        // gate/up each its own bits into sg / kqubuf, then standalone SwiGLU.
        // down always per-tensor (own bits).
        rms(x, 0, ly.post_ln, hn, 0, n, H);
        if (ly.mlp_fused && mma_mlp) {
          // Fused gate|up are both 4-bit (interleaved in guw), so take the
          // SAME matrix-core MLP the uniform path uses: dequant guw -> dense
          // matmul2d -> gu_full[n, 2*ffn], then SwiGLU-combine -> sg. This is
          // what closes the OptiQ/mixed prefill gap vs uniform-4bit on M5 --
          // the FFN is the bulk of the prefill GEMM work, and the steel
          // _fn_qmm_swiglu below (the M4 / small-M fallback) leaves it off the
          // matrix units. Byte-identical weight/layout to the uniform branch,
          // so it stays token-exact (verified vs the steel path).
          const int N2 = 2 * ffn;
          if (_i8 && ((c.quant_group == 64 &&
                       i8_fast_affine_(enc, ly.guw, ly.gus, ly.gub, 4, hn,
                                       gu_full, H, N2, n)) ||
                      _i8->gemm_affine(enc, hn, 0, ly.guw, ly.gus, ly.gub,
                                       4, gu_full, 0, n, N2, H))) {
            ++_i8_count;
          } else {
            const std::size_t need = (std::size_t)N2 * H * 2;
            if (_w_deq.empty() || _w_deq.byte_size() < need) {
              _w_deq = _mc->make_shared_buffer(need);
            }
            if (!_skip_dequant) {
              enc.set_function(_fn_dequant);
              enc.set_buffer(0, ly.guw); enc.set_buffer(1, ly.gus);
              enc.set_buffer(2, ly.gub); enc.set_buffer(3, _w_deq);
              enc.set_constant(4, H); enc.set_constant(5, N2);
              enc.dispatch({(unsigned)(H / 8), (unsigned)N2, 1}, {64, 1, 1});
            }
            if (_i8 && (i8_fast_dense_(enc, _w_deq, hn, gu_full, H, N2,
                                       n) ||
                        _i8->gemm(enc, hn, 0, _w_deq, gu_full, 0, n, N2,
                                  H))) {
              ++_i8_count;
            } else {
              dense_mma(hn, _w_deq, gu_full, H, N2);   // K=H -> 128x128
            }
          }
          enc.set_function(_fn_swiglu_inter);
          enc.set_buffer(0, gu_full); enc.set_buffer(1, sg);
          enc.set_constant(2, n); enc.set_constant(3, ffn);
          enc.dispatch({(unsigned)(n * ffn), 1, 1}, {256, 1, 1});
        } else if (ly.mlp_fused) {
          enc.set_function(_fn_qmm_swiglu);
          enc.set_buffer(0, ly.guw);
          enc.set_buffer(1, ly.gus);
          enc.set_buffer(2, ly.gub);
          enc.set_buffer(3, hn);
          enc.set_buffer(4, sg);
          enc.set_constant(5, H);
          enc.set_constant(6, 2 * ffn);
          enc.set_constant(7, n);
          const unsigned gx = (unsigned)(((2 * ffn + 31) / 32) * 32);
          const unsigned gy = (unsigned)(((n + 31) / 32) * 2);
          enc.dispatch({gx, gy, 2}, {32, 2, 2});
        } else {
          aqmm_(enc, ly.guw, ly.gus, ly.gub, ly.gate_bits, hn, sg, H, ffn, n);
          aqmm_(enc, ly.uw, ly.us, ly.ub, ly.up_bits, hn, kqubuf, H, ffn, n);
          enc.set_function(_fn_swiglu);
          enc.set_buffer(0, sg);
          enc.set_buffer(1, kqubuf);
          enc.set_buffer(2, sg);
          enc.set_constant(3, n * ffn);
          enc.dispatch({(unsigned)(n * ffn), 1, 1}, {256, 1, 1});
        }
        aqmm_(enc, ly.dw, ly.ds, ly.db, ly.down_bits, sg, ao, ffn, H, n);
        residual(x, ao, x, n * H);
      } else if (_dense) {
        // Dense f16 MLP over all n rows: gate/up two dense GEMMs into
        // sg / kqubuf, SwiGLU, then down GEMM + residual. (No last-layer
        // prune -- lm_head still reads only the last row.)
        rms(x, 0, ly.post_ln, hn, 0, n, H);
        qmm(ly.guw, ly.gus, ly.gub, hn, sg, H, ffn);
        qmm(ly.uw, ly.us, ly.ub, hn, kqubuf, H, ffn);
        enc.set_function(_fn_swiglu);
        enc.set_buffer(0, sg);
        enc.set_buffer(1, kqubuf);
        enc.set_buffer(2, sg);
        enc.set_constant(3, n * ffn);
        enc.dispatch({(unsigned)(n * ffn), 1, 1}, {256, 1, 1});
        qmm(ly.dw, ly.ds, ly.db, sg, ao, ffn, H);
        residual(x, ao, x, n * H);
      } else if (V + 1 < n_vis || verify_all || taps_out != nullptr) {
        // The affine-uniform path prunes the LAST layer's MLP (decode reads
        // only the last row's logits). The tap path (encoder conditioning)
        // reads ALL rows of the tapped layers, so run the full MLP when tapping.
        rms(x, 0, ly.post_ln, hn, 0, n, H);
        if (_calib_on) { tap(hn, ctg[(std::size_t)L], n * H); }  // gate/up in
        if (_prism) { prism_rows_(enc, hn, 0, hn, 0, n, H); }
        if (mma_mlp) {
          // Matrix-core MLP: dequant interleaved gate|up weight -> dense
          // matmul2d -> gu_full[n, 2*ffn], then SwiGLU-combine -> sg[n,ffn].
          // The int8 tier, when on, takes the widest GEMM of the layer here
          // (natively from the codes, else after the dequant).
          const int N2 = 2 * ffn;
          if (_i8 && ((c.quant_group == 64 &&
                       i8_fast_affine_(enc, ly.guw, ly.gus, ly.gub,
                                       c.quant_bits, hn, gu_full, H, N2,
                                       n)) ||
                      _i8->gemm_affine(enc, hn, 0, ly.guw, ly.gus, ly.gub,
                                       c.quant_bits, gu_full, 0, n, N2,
                                       H))) {
            ++_i8_count;
          } else {
            const std::size_t need = (std::size_t)N2 * H * 2;
            if (_w_deq.empty() || _w_deq.byte_size() < need) {
              _w_deq = _mc->make_shared_buffer(need);
            }
            if (!_skip_dequant) {
              enc.set_function(c.quant_bits == 8 ? _fn_dequant8
                                                 : _fn_dequant);
              enc.set_buffer(0, ly.guw); enc.set_buffer(1, ly.gus);
              enc.set_buffer(2, ly.gub); enc.set_buffer(3, _w_deq);
              enc.set_constant(4, H); enc.set_constant(5, N2);
              enc.dispatch({(unsigned)(H * c.quant_bits / 32), (unsigned)N2,
                            1}, {64, 1, 1});
            }
            if (_i8 && (i8_fast_dense_(enc, _w_deq, hn, gu_full, H, N2,
                                       n) ||
                        _i8->gemm(enc, hn, 0, _w_deq, gu_full, 0, n, N2,
                                  H))) {
              ++_i8_count;
            } else {
              dense_mma(hn, _w_deq, gu_full, H, N2);   // K=H -> 128x128
            }
          }
          enc.set_function(_fn_swiglu_inter);
          enc.set_buffer(0, gu_full); enc.set_buffer(1, sg);
          enc.set_constant(2, n); enc.set_constant(3, ffn);
          enc.dispatch({(unsigned)(n * ffn), 1, 1}, {256, 1, 1});
        } else {
          enc.set_function(_fn_qmm_swiglu);
          enc.set_buffer(0, ly.guw);
          enc.set_buffer(1, ly.gus);
          enc.set_buffer(2, ly.gub);
          enc.set_buffer(3, hn);
          enc.set_buffer(4, sg);
          enc.set_constant(5, H);
          enc.set_constant(6, 2 * ffn);
          enc.set_constant(7, n);
          const unsigned gx = (unsigned)(((2 * ffn + 31) / 32) * 32);
          const unsigned gy = (unsigned)(((n + 31) / 32) * 2);
          enc.dispatch({gx, gy, 2}, {32, 2, 2});
        }
        if (_calib_on) { tap(sg, ctd[(std::size_t)L], n * ffn); }  // down in
        if (_prism) { prism_rows_(enc, sg, 0, sg, 0, n, ffn); }
        qmm(ly.dw, ly.ds, ly.db, sg, ao, ffn, H);
        residual(x, ao, x, n * H);
      } else {
        const std::size_t roff = (std::size_t)(n - 1) * H * 2;  // bytes
        rms(x, roff, ly.post_ln, hn, 0, 1, H);   // hn[0] = norm(x[n-1])
        if (_prism) { prism_rows_(enc, hn, 0, hn, 0, 1, H); }
        enc.set_function(_fn_qmv_swiglu);
        enc.set_buffer(0, ly.guw);
        enc.set_buffer(1, ly.gus);
        enc.set_buffer(2, ly.gub);
        enc.set_buffer(3, hn);
        enc.set_buffer(4, sg);
        enc.set_constant(5, H);
        enc.set_constant(6, 2 * ffn);
        enc.dispatch({32, (unsigned)(ffn / 2), 1}, {32, 2, 1});
        if (_prism) { prism_rows_(enc, sg, 0, sg, 0, 1, ffn); }
        enc.set_function(_fn_qmv_add);          // x[n-1] += down(sg)
        enc.set_buffer(0, ly.dw);
        enc.set_buffer(1, ly.ds);
        enc.set_buffer(2, ly.db);
        enc.set_buffer(3, sg);
        enc.set_buffer(4, x, roff);
        enc.set_constant(5, ffn);
        enc.set_constant(6, H);
        enc.set_buffer(7, x, roff);
        enc.dispatch({32, (unsigned)(H / 4), 1}, {32, 2, 1});
      }
      // Qwen3-VL deepstack: after this layer, ADD the matching deepstack feature
      // to the CONTIGUOUS image-token rows (x[row0 .. row0+rows), same dtype as
      // the residual stream). Done BEFORE the tap copy so a coinciding tap layer
      // captures the injected state (HF hidden_states[L+1] includes it) and the
      // next layer reads the injected residual.
      if (deepstack != nullptr
          && (deepstack->rows > 0 || !deepstack->segs.empty())) {
        for (std::size_t j = 0; j < deepstack->layers.size(); ++j) {
          if (deepstack->layers[j] != L
              || j >= deepstack->feats.size()
              || deepstack->feats[j] == nullptr
              || deepstack->feats[j]->empty()) {
            continue;
          }
          // One add per image-token RUN: a multi-reference prompt's blocks are
          // separated by text, so the runs are disjoint in x while the features
          // stay concatenated (feat_row indexes into them). With no segs this
          // is the single (row0, rows) span, byte-identical to before.
          if (deepstack->segs.empty()) {
            const std::size_t off = (std::size_t)deepstack->row0 * H * 2;
            const int cnt = deepstack->rows * H;
            enc.set_function(_fn_residual);
            enc.set_buffer(0, x, off);
            enc.set_buffer(1, *deepstack->feats[j]);
            enc.set_buffer(2, x, off);
            enc.set_constant(3, cnt);
            enc.dispatch({(unsigned)cnt, 1, 1}, {256, 1, 1});
          } else {
            for (const auto& sg : deepstack->segs) {
              if (sg.rows <= 0) { continue; }
              const std::size_t off = (std::size_t)sg.row0 * H * 2;
              const std::size_t foff = (std::size_t)sg.feat_row * H * 2;
              const int cnt = sg.rows * H;
              enc.set_function(_fn_residual);
              enc.set_buffer(0, x, off);
              enc.set_buffer(1, *deepstack->feats[j], foff);
              enc.set_buffer(2, x, off);
              enc.set_constant(3, cnt);
              enc.dispatch({(unsigned)cnt, 1, 1}, {256, 1, 1});
            }
          }
        }
      }
      if (kLayerDump != nullptr) { tap(x, dbgL[(std::size_t)V], n * H); }
      // Krea-2 encoder: snapshot the residual after this layer into the
      // requested tap slots (un-normed [n,H] == HF hidden_states[L+1]).
      if (tap_layers != nullptr && taps_out != nullptr) {
        const int tn = n - tap_row0;
        for (std::size_t j = 0; j < tap_layers->size(); ++j) {
          if ((*tap_layers)[j] != V) { continue; }
          enc.set_function(_fn_copy);
          enc.set_buffer(0, x, (std::size_t)tap_row0 * H * 2);
          enc.set_buffer(1, *taps_out, (std::size_t)j * tn * H * 2);
          const int zero = 0, count = tn * H;
          enc.set_constant(2, zero);
          enc.set_constant(3, count);
          enc.dispatch({(unsigned)count, 1, 1}, {256, 1, 1});
        }
      }
      // Taps-only early exit: once the deepest requested tap layer is captured,
      // the remaining layers (and their KV) are never read -- skip them. Used by
      // the diffusion conditioner (flux2 taps {9,18,27} of a 36-layer encoder ->
      // skips the trailing 9 layers, ~25%). No-op (stop_after_layer < 0) for the
      // LM path, which needs the final norm + lm_head.
      if (stop_after_layer >= 0 && V >= stop_after_layer) { break; }
    }
    if (raw_stream && !_rs->finish(stream, enc)) { return {}; }

    if (!last_window) {
      // A window before the sequence's last: the residual stream in `x`
      // is the whole of what carries over.
    } else if (verify_all && preds_out) {
      // MTP batched verify: final-norm ALL n rows, lm_head over the whole
      // [n, H] stack (steel GEMM M=n -> weights read ONCE for all drafts),
      // then a per-row argmax -> the per-position greedy predictions.
      rms(x, 0, _final_ln, hn, 0, n, H);
      if (_prism) { prism_rows_(enc, hn, 0, hn, 0, n, H); }
      if (_dense || _dense_embed) {
        dense_gemm_(enc, _tied ? _embed_w : _lm_w, hn, vlogits, H,
                    c.vocab, n);
      } else {
      const int lb = _tied ? _embed_bits : _lm_bits;
      enc.set_function((_mixed && lb == 8) ? _fn_qmm8 : _fn_qmm);
      enc.set_buffer(0, _tied ? _embed_w : _lm_w);
      enc.set_buffer(1, _tied ? _embed_s : _lm_s);
      enc.set_buffer(2, _tied ? _embed_b : _lm_b);
      enc.set_buffer(3, hn);
      enc.set_buffer(4, vlogits);
      enc.set_constant(5, H);
      enc.set_constant(6, c.vocab);
      enc.set_constant(7, n);
      enc.dispatch({(unsigned)(((c.vocab + 31) / 32) * 32),
                   (unsigned)(((n + 31) / 32) * 2), 2}, {32, 2, 2});
      }
      for (int k = 0; k < n; ++k) {
        encode_argmax_(enc, vlogits, (std::size_t)k * c.vocab * 2, vamax,
                       (std::size_t)k * sizeof(std::int32_t), c.vocab);
      }
    } else if (return_hidden) {
      // MOSS-TTS: final-norm the last position into hn[0:H]; the caller
      // applies its own output heads. No lm_head, no logit pull.
      rms(x, (std::size_t)(n - 1) * H * 2, _final_ln, hn, 0, 1, H);
    } else {
      // Final norm + lm_head on the last position only.
      rms(x, (std::size_t)(n - 1) * H * 2, _final_ln, hn, 0, 1, H);
      if (_prism) { prism_rows_(enc, hn, 0, hn, 0, 1, H); }
      if (_kquant) {
        kqmv_(enc, lm_head_kqt_(), lm_head_kq_(), hn, 0, logits, 0, H, c.vocab);
      } else if (_dense || _dense_embed) {
        dense_gemv_(enc, _tied ? _embed_w : _lm_w, hn, 0, logits, 0, H,
                    c.vocab);
      } else {
        const int lb = _tied ? _embed_bits : _lm_bits;
        enc.set_function((_mixed && lb == 8) ? _fn_qmv8 : _fn_qmv);
        enc.set_buffer(0, _tied ? _embed_w : _lm_w);
        enc.set_buffer(1, _tied ? _embed_s : _lm_s);
        enc.set_buffer(2, _tied ? _embed_b : _lm_b);
        enc.set_buffer(3, hn);
        enc.set_buffer(4, logits);
        enc.set_constant(5, H);
        enc.set_constant(6, c.vocab);
        enc.dispatch({32, (unsigned)(c.vocab / 4), 1}, {32, 2, 1});
      }
      if (kLayerDump != nullptr) { tap(logits, dbgLogits, c.vocab); }
    }
    // MTP prefix seed: final-norm ALL n positions into `ah` (the per-position
    // post-norm hiddens). Encoded in this same buffer so no extra round-trip.
    if (allhidden_out && last_window) {
      ah = buf((std::size_t)n * H);
      rms(x, 0, _final_ln, ah, 0, n, H);
    }
  }
  const auto t_enc = std::chrono::steady_clock::now();
  stream.commit().wait();
  // The last streamed layer, now that the GPU has consumed it. Held until
  // here rather than freed at the loop's end because the final norm +
  // lm_head were encoded into the same command buffer.
  if (streamed_live >= 0) { free_layer_(streamed_live); }
  if (kLayerDump != nullptr) {
    const std::string pre = kLayerDump;
    auto wr = [&](const std::string& nm, const SharedBuffer& b, int cnt) {
      std::ofstream f(pre + "_" + nm + ".bin", std::ios::binary);
      std::vector<float> tmp((std::size_t)cnt);
      read_elt_(b.contents(), tmp.data(), (std::size_t)cnt, _cfg.use_bf16);
      f.write(reinterpret_cast<const char*>(tmp.data()),
              (std::size_t)cnt * sizeof(float));
    };
    wr("embed", dbgEmbed, n * H);
    for (int L = 0; L < n_vis; ++L) {
      wr("layer_" + std::to_string(L), dbgL[(std::size_t)L], n * H);
    }
    wr("logits", dbgLogits, c.vocab);
  }
  if (allhidden_out) { *allhidden_out = std::move(ah); }

  // On-device AWQ calibration: fold this chunk's per-channel |x| into the
  // running abs-max accumulators (dense full-attn taps captured above).
  if (_calib_on) {
    auto acc = [&](const std::vector<SharedBuffer>& taps,
                   std::vector<std::vector<float>>& out, int dim) {
      for (int L = 0; L < c.n_layers; ++L) {
        const auto* s =
            static_cast<const _Float16*>(taps[(std::size_t)L].contents());
        auto& a = out[(std::size_t)L];
        for (int t = 0; t < n; ++t) {
          const _Float16* r = s + (std::size_t)t * dim;
          for (int d = 0; d < dim; ++d) {
            const float v = std::fabs((float)r[d]);
            if (v > a[(std::size_t)d]) { a[(std::size_t)d] = v; }
          }
        }
      }
    };
    acc(ctq, _calib_qkv, H);
    acc(ctg, _calib_gu, H);
    acc(ctd, _calib_dn, ffn);
  }

  // MTP batched verify: return the per-position greedy predictions; the
  // per-position pre-final-norm hidden stays in `x` for the caller. No
  // [vocab] logit pull (the empty return signals verify mode).
  if (verify_all && preds_out) {
    preds_out->resize((std::size_t)n);
    const auto* a = static_cast<const std::int32_t*>(vamax.contents());
    for (int k = 0; k < n; ++k) { (*preds_out)[(std::size_t)k] = a[k]; }
    return {};
  }

  // MOSS-TTS: hand the last position's final-normed hidden (hn[0:H]) to the
  // caller's own output heads. No [vocab] logit pull (the empty return).
  if (return_hidden && hidden_out) {
    *hidden_out = std::move(hn);
    return {};
  }

  // MTP drafter input: snapshot the last position's pre-final-norm hidden
  // (x holds the post-last-layer residual stream; the final norm read it but
  // did not modify it). Cheap host copy; only when an MTP head is present.
  if (_mtp.ok && !_mtp_h.empty()) {
    std::memcpy(_mtp_h.contents(),
                static_cast<const char*>(x.contents()) +
                    (std::size_t)(n - 1) * H * 2,
                (std::size_t)H * 2);
  }

  if (kPProf) {
    const auto t_gpu = std::chrono::steady_clock::now();
    auto ms = [](auto a, auto b) {
      return std::chrono::duration<double, std::milli>(b - a).count();
    };
    std::printf("[qwen-prefill-prof n=%4d] alloc %.3f ms | encode %.3f ms | "
                "commit+gpu %.3f ms\n", n, ms(t_p0, t_alloc),
                ms(t_alloc, t_enc), ms(t_enc, t_gpu));
  }

  std::vector<float> out((std::size_t)c.vocab);
  read_elt_(logits.contents(), out.data(), (std::size_t)c.vocab, _cfg.use_bf16);
  return out;
}

void
MetalQwenModel::vqmm_(ComputeEncoder& enc, int m, const SharedBuffer& w,
                      const SharedBuffer& s, const SharedBuffer& b, int bits,
                      const SharedBuffer& xin, const SharedBuffer& y, int K,
                      int N)
{
  if (s.empty()) {   // dense f16: plain GEMM (M=m rows), no scales/biases
    // A looped stack's verify rows are decode rows: decode's one-row GEMV
    // a row (dense_gemv_rows_t_f16 is dense_gemv_t_f16 a row, one dispatch).
    if (_ks_scope == KsScope::kVerify && _cfg.looped() && m <= 8) {
      if (m == 1) {
        dense_gemv_(enc, w, xin, 0, y, 0, K, N);
        return;
      }
      if (!_fn_hc_dense_gemv_rows.valid()) {
        _fn_hc_dense_gemv_rows =
            _lib_dense.function("dense_gemv_rows_t_f16");
      }
      enc.set_function(_fn_hc_dense_gemv_rows);
      enc.set_buffer(0, xin);
      enc.set_buffer(1, w);
      enc.set_buffer(2, y);
      enc.set_constant(3, K);
      enc.set_constant(4, N);
      enc.dispatch({32u * (unsigned)m, (unsigned)(((N + 7) / 8) * 2), 1},
                   {32, 2, 1});
      return;
    }
    dense_gemm_(enc, w, xin, y, K, N, m);
    return;
  }
  if (bits != 8) {
    qmm_auto_(enc, m, w, s, b, xin, y, K, N);   // 4-bit: qmv_batch/qmv/steel
    return;
  }
  if (_ks_scope == KsScope::kVerify && verify_skip_mask_() != 0
      && vskip_(_vs_head ? kVsHead : kVsW8)) {
    return;
  }
  // 8-bit, the verify's (and batched decode's) rows: split-K first, as
  // qmm_auto_ does the 4-bit ones.
  if (m <= qmv_batch_cap_(kQmvBatchMaxRows)
      && ks_dispatch_(enc, m, w, s, b, xin, y, K, N, false, 8)) {
    return;
  }
  // 8-bit, 2..kQmvBatchMaxRows: batched-GEMV (weight read once per tile
  // row set) -- qmv bandwidth, so a small-M verify costs ~1 decode step
  // instead of steel's ~3x. Follows the same probed per-m plan as the
  // 4-bit ladder (relative tile costs are ~bit-width independent: the
  // xp wins are register/occupancy effects, not dequant effects), on
  // the w8 twins.
  const int cap = qmv_batch_cap_(kQmvBatchMaxRows);
  if (m > 1 && m <= cap && _fn_qmv8_batch.valid()) {
    auto tile = [&](const metal_compute::ComputeFunction& fn,
                    std::size_t row0, int rows, unsigned tiles) {
      enc.set_function(fn);
      enc.set_buffer(0, w); enc.set_buffer(1, s); enc.set_buffer(2, b);
      enc.set_buffer(3, xin, row0 * (std::size_t)K * 2);
      enc.set_buffer(4, y, row0 * (std::size_t)N * 2);
      enc.set_constant(5, K); enc.set_constant(6, N);
      enc.set_constant(7, rows);
      enc.dispatch({32, (unsigned)(N / 4), tiles}, {32, 2, 1});
    };
    switch (_qmv_plan[m]) {
      case QmvPlan::kXp8:
        if (_qmv8_enabled && _fn_qmv8_batch8_xp.valid()) {
          tile(_fn_qmv8_batch8_xp, 0, m, (unsigned)((m + 7) / 8));
          return;
        }
        break;
      case QmvPlan::kMix4R:
        if (_qmv4_enabled && _fn_qmv8_batch4.valid() && m > 4) {
          tile(_fn_qmv8_batch4, 0, 4, 1);
          tile(_fn_qmv8_batch, 4, m - 4, (unsigned)((m - 3) / 2));
          return;
        }
        break;
      case QmvPlan::kXp4:
        if (_qmv4_enabled && _fn_qmv8_batch4.valid()) {
          tile(_fn_qmv8_batch4, 0, m, (unsigned)((m + 3) / 4));
          return;
        }
        break;
      case QmvPlan::kTile2:
        break;
    }
    tile(_fn_qmv8_batch, 0, m, (unsigned)((m + 1) / 2));
    return;
  }
  if (m == 1) {
    enc.set_function(_fn_qmv8);
    enc.set_buffer(0, w); enc.set_buffer(1, s); enc.set_buffer(2, b);
    enc.set_buffer(3, xin); enc.set_buffer(4, y);
    enc.set_constant(5, K); enc.set_constant(6, N);
    enc.dispatch({32, (unsigned)(N / 4), 1}, {32, 2, 1});
    return;
  }
  // 8-bit, large m: no batched-GEMV -> steel (reads the weight once across m).
  enc.set_function(_fn_qmm8);
  enc.set_buffer(0, w); enc.set_buffer(1, s); enc.set_buffer(2, b);
  enc.set_buffer(3, xin); enc.set_buffer(4, y);
  enc.set_constant(5, K); enc.set_constant(6, N); enc.set_constant(7, m);
  enc.dispatch({(unsigned)(((N + 31) / 32) * 32),
               (unsigned)(((m + 31) / 32) * 2), 2}, {32, 2, 2});
}

void
MetalQwenModel::head_qmm_(ComputeEncoder& enc, int m, const SharedBuffer& w,
                          const SharedBuffer& s, const SharedBuffer& b,
                          int bits, const SharedBuffer& xin,
                          const SharedBuffer& y, int K, int N)
{
  if (_use_mma && m >= _mma_min_m && !s.empty() && _mtp.deq.valid() &&
      bits == _mtp.lyr.q_bits) {
    const std::size_t need = (std::size_t)N * K * 2;
    if (_w_deq.empty() || _w_deq.byte_size() < need) {
      _w_deq = _mc->make_shared_buffer(need);
    }
    enc.set_function(_mtp.deq);
    enc.set_buffer(0, w); enc.set_buffer(1, s); enc.set_buffer(2, b);
    enc.set_buffer(3, _w_deq);
    enc.set_constant(4, K); enc.set_constant(5, N);
    enc.dispatch({(unsigned)(K * bits / 32), (unsigned)N, 1}, {64, 1, 1});
    dense_gemm_(enc, _w_deq, xin, y, K, N, m);
    return;
  }
  vqmm_(enc, m, w, s, b, bits, xin, y, K, N);
}

void
MetalQwenModel::mtp_fc_(ComputeEncoder& enc, int m, const SharedBuffer& ne,
                        const SharedBuffer& nh, const SharedBuffer& out,
                        const SharedBuffer& tmp)
{
  const int H = _cfg.hidden;
  const MtpHead& M = _mtp;
  if (M.fc_bits == 0) {
    dense_gemm_(enc, M.fc_e, ne, out, H, H, m);
    dense_gemm_(enc, M.fc_h, nh, tmp, H, H, m);
    return;
  }
  head_qmm_(enc, m, M.fc_ew, M.fc_es, M.fc_eb, M.fc_bits, ne, out, H, H);
  head_qmm_(enc, m, M.fc_hw, M.fc_hs, M.fc_hb, M.fc_bits, nh, tmp, H, H);
}

// The verify's sub-profile (VPIPE_MTP_VPROFILE: its command buffer split
// into main-forward / verifier-head (lm_head+decision) / MTP-head segments,
// each commit()+wait() timed; reset per mtp_decode, printed in its profile
// block; off by default -> one command buffer, no perturbation) and its host
// clocks (read always, printed by dflash_decode) live in _vstats.

// Decode-attn kernel selection now lives in the DecodeGqaAttnSet; these forward
// to it (for the few non-dispatch callers + the legacy fallback paths).
bool
MetalQwenModel::gqa_vec2_on(int D, int pos) const {
  return D == 256 && _decode_set.ready() && _decode_set.uses_vec2(pos);
}

int
MetalQwenModel::gqa_decode_split(int D, int pos) const {
  if (D == 256 && _decode_set.ready()) { return _decode_set.split_for(pos); }
  return gqa_split_for(pos);
}

// Decode GQA attention via the kernel set's unified entrance. The MTP per-draft
// verify loop and the batched per-branch fallback tap here; the set picks the
// member kernel (+ split) for `pos`'s regime and uses its own scratch.
void
MetalQwenModel::encode_gqa_vec2_(
    ComputeEncoder& enc, const SharedBuffer& q, std::size_t qoff,
    const SharedBuffer& kp, const SharedBuffer& vp,
    const SharedBuffer& out, std::size_t outoff, int pos, float scale, int D,
    int Hq, int Hkv, int page_tokens, int n_pages,
    const SharedBuffer& pgtab, std::size_t pgoff) {
  (void)D; (void)Hq; (void)Hkv;        // the set carries the attention dims
  DecodeGqaAttnSet::Attn a;
  a.q = &q; a.q_off = qoff;
  a.kpool = &kp; a.vpool = &vp;
  a.out = &out; a.out_off = outoff;
  a.page_table = &pgtab; a.pgt_off = pgoff;
  a.pos = pos; a.page_tokens = page_tokens; a.n_pages = n_pages;
  a.scale = scale;
  _decode_set.dispatch(enc, a);
}

void
MetalQwenModel::log_decode_attn_choice_() const {
  const SessionContextIntf* s = _mc ? _mc->session() : nullptr;
  if (s == nullptr || !_decode_set.ready()) { return; }
  const char* v2 = std::getenv("VPIPE_QWEN_GQA_VEC2");
  const char* at = std::getenv("VPIPE_QWEN_GQA_AUTOTUNE");
  const char* how = v2 ? "env-forced"
      : ((at && std::atoi(at) == 0) ? "default" : "autotuned");
  s->log_debug(fmt(
      "[qwen] decode-attn kernel ({}): short(<8k)={}@{} mid(8-24k)={}@{} "
      "long(>=24k)={}@{}", how,
      _decode_set.kernel_name(4096), _decode_set.split_for(4096),
      _decode_set.kernel_name(16384), _decode_set.split_for(16384),
      _decode_set.kernel_name(32768), _decode_set.split_for(32768)));
}

bool
MetalQwenModel::mtp_verify_chunk_(ContextId cid, const SharedBuffer& x, int n,
                                  std::vector<std::int32_t>* preds,
                                  std::vector<std::int32_t>* mtp_preds,
                                  std::vector<std::int32_t>* mtp_preds2,
                                  int rope_delta, const GpuSamplerParams& sp,
                                  int seed_slot0, GdnVerifyCache* gcache,
                                  bool lc_mode, bool gdn_ring,
                                  const SharedBuffer* mtp_cond,
                                  const std::function<void(ComputeEncoder&)>&
                                      pre_commit,
                                  const VerifyOpts* vo)
{
  // A looped stack (Config::visits) verifies through verify_rows_hidden
  // alone: the backbone's own head, at most 8 rows, the GDN ring on.
  const bool looped = _cfg.looped();
  const bool hidden_only = vo != nullptr && static_cast<bool>(vo->hidden_rows);
  if (looped && (!hidden_only || n > 8 || !gdn_ring || gcache != nullptr)) {
    return false;
  }
  // The verify forward has no rotation (see _prism): a speculative decode
  // of such a model is refused here, as a failed verify.
  if (_prism) { return false; }
  KsScopeGuard ks_scope(*this, KsScope::kVerify);
  // Leviathan-Chen mode: expose the full verifier + MTP-head logits so
  // mtp_decode can do the ratio test + residual/bonus sampling on the host.
  // The verifier's per-position decision uses ARGMAX here (it only feeds the
  // MTP head's drafting context; the committed token is chosen by mtp_decode).
  if (lc_mode) {
    const std::size_t need = (std::size_t)n * _cfg.vocab * 2;
    if (_lc_vlogits.byte_size() < need) {
      _lc_vlogits = _mc->make_shared_buffer(need);
    }
    if (_lc_mlogits.byte_size() < need) {
      _lc_mlogits = _mc->make_shared_buffer(need);
    }
    if (_lc_vlogits.empty() || _lc_mlogits.empty()) { lc_mode = false; }
    if (lc_mode && mtp_preds2 != nullptr &&     // depth-2: the chained q2
        _lc_mlogits2.byte_size() < need) {
      _lc_mlogits2 = _mc->make_shared_buffer(need);
      if (_lc_mlogits2.empty()) { lc_mode = false; }
    }
  }
  // Direct-quantized batched verify. One forward over the n drafts, a per-
  // position decision (argmax or speculative sample), and the fused MTP head.
  // Two weight layouts:
  //  * mixed-affine (OptiQ): the matmuls are direct quantized batched-GEMV
  //    (vqmm_: weight read ONCE per group across the n rows, NO f16 dequant),
  //    DE-FUSED (a batched-GEMV can't write a column slice of a fused buffer),
  //    so q|k|v and the in_proj parts each land in their own buffer.
  //  * native k-quant (GGUF NextN): the matmuls dequant the raw k-quant block
  //    into the shared f16 scratch then a dense GEMM (kqmm_), exactly as the
  //    main k-quant prefill -- the FUSED q|k|v layout (qfull) is reused here,
  //    sliced into q|gate|k|v just like encode_decode_step_.
  const Config& c = _cfg;
  const int H = c.hidden, D = c.head_dim, Hq = c.n_heads, Hkv = c.n_kv_heads;
  const int qd = c.qd(), kd = c.kd();
  const int Cd = c.gdn_conv_dim, keyd = c.key_dim(), vald = c.value_dim();
  const int Hv = c.gdn_v_heads, Dv = c.gdn_v_dim;
  const int Hk = c.gdn_k_heads, Kc = c.gdn_conv_kernel, ffn = c.ffn_inner;
  const float eps = c.rms_eps, scale = 1.0f / std::sqrt((float)D);
  const int gate = c.attn_output_gate ? 1 : 0;
  const int qdo = gate ? 2 * qd : qd;
  // UNIFORM affine (mlx-community's plain 4-bit): q|k|v and the GDN
  // in_proj stay FUSED, gate|up interleaved, every linear at the model's
  // own width -- the layout plain decode runs. Its fused branches below
  // GEMV into the wide buffer and slice, as the dense path does, and go
  // through qmm_auto_ (the model's width) rather than vqmm_ (whose w8 set
  // only a mixed model loads).
  const bool uni = !_mixed && !_kquant && !_dense;
  const bool ring2 = vo != nullptr && vo->gdn_ring2;

  struct Chunk { std::size_t page_off; int slot; int src_off; int cnt; };
  std::vector<Chunk> chunks;
  int q_offset = -1;
  for (int written = 0; written < n;) {
    const int cap = _ctx->next_append_capacity(cid);
    const int cnt = std::min(n - written, cap);
    ContextManager::AppendSlot s = _ctx->append(cid, cnt);
    if (!s.valid()) { return false; }
    if (q_offset < 0) { q_offset = s.position; }
    chunks.push_back({(std::size_t)s.page_id.v * _ctx->page_stride_bytes(),
                      s.slot_offset, written, cnt});
    written += cnt;
  }
  if (q_offset < 0) { q_offset = 0; }
  const int page_tokens = _ctx->page_tokens();
  const int n_pages =
      _ctx->fill_page_table(cid, static_cast<std::int32_t*>(_pgtab.contents()));

  using vclk = std::chrono::steady_clock;
  const auto t_v0 = vclk::now();
  // Scratch from the pool (verify_scratch_): slot, elements a row, bytes
  // an element -- sized for kQmvBatchMaxRows rows at least, so a round's
  // block length changing does not make it new.
  const std::size_t rows_cap = (std::size_t)std::max(n, kQmvBatchMaxRows);
  auto pbuf = [&](int slot, std::size_t per_row,
                  std::size_t esz = 2) -> const SharedBuffer& {
    return verify_scratch_((std::size_t)slot, rows_cap * per_row * esz);
  };
  const SharedBuffer& hn = pbuf(0, (std::size_t)H);
  const SharedBuffer& qraw = pbuf(1, (std::size_t)qdo);
  // Fused q|k|v scratch [n, qdo+2kd]: the k-quant dequant GEMM's output,
  // the dense GEMM's -- and the affine qkv_fused branch's (a layer whose
  // q/k/v share the base width: EVERY full layer of a uniform affine model,
  // and never one of OptiQ's, so it went untried). Unallocated there, the
  // fused GEMV wrote into nothing: NaN from the first full layer on, a GPU
  // hang a round later. A few KB: always made. The a|b in_proj split
  // [n, 2*Hv] stays k-quant only (the affine path GEMVs each part straight
  // into qkv/zbuf/abuf/bbuf).
  const SharedBuffer& qfull = pbuf(2, (std::size_t)(qdo + 2 * kd));
  const SharedBuffer& abtmp =
      _kquant ? pbuf(3, (std::size_t)(2 * Hv)) : _vnone;
  // Dense fused GDN in_proj scratch [n, Nf] (qkv|z|a|b), hsliced into the
  // de-fused qkv/zbuf/abuf/bbuf the recurrent path consumes.
  const int Nf_gdn = Cd + vald + 2 * Hv;
  const SharedBuffer& mixf =
      (_dense || uni) ? pbuf(4, (std::size_t)Nf_gdn) : _vnone;
  const SharedBuffer& q3 = pbuf(5, (std::size_t)qd);
  const SharedBuffer& gate3 = pbuf(6, (std::size_t)qd);
  const SharedBuffer& kbuf = pbuf(7, (std::size_t)kd);
  const SharedBuffer& vbuf = pbuf(8, (std::size_t)kd);
  const SharedBuffer& qt = pbuf(9, (std::size_t)qd);
  const SharedBuffer& kt = pbuf(10, (std::size_t)kd);
  const SharedBuffer& vt = pbuf(11, (std::size_t)kd);
  const SharedBuffer& at = pbuf(12, (std::size_t)qd);
  const SharedBuffer& att = pbuf(13, (std::size_t)qd);
  const SharedBuffer& ao = pbuf(14, (std::size_t)H);
  const SharedBuffer& qkv = pbuf(15, (std::size_t)Cd);
  const SharedBuffer& zbuf = pbuf(16, (std::size_t)vald);
  const SharedBuffer& abuf = pbuf(17, (std::size_t)Hv);
  const SharedBuffer& bbuf = pbuf(18, (std::size_t)Hv);
  const SharedBuffer& convout = pbuf(19, (std::size_t)Cd);
  const SharedBuffer& gbuf = pbuf(20, (std::size_t)Hv, 4);
  const SharedBuffer& betabuf = pbuf(21, (std::size_t)Hv, 4);
  const SharedBuffer& ygdn = pbuf(22, (std::size_t)vald);
  const SharedBuffer& normout = pbuf(23, (std::size_t)vald);
  const SharedBuffer& sg = pbuf(24, (std::size_t)ffn);
  const SharedBuffer& upb = pbuf(25, (std::size_t)ffn);
  const SharedBuffer& vlogits = pbuf(26, (std::size_t)c.vocab);
  const SharedBuffer& vamax = pbuf(27, 1, sizeof(std::int32_t));
  // Speculative-sampling scratch (only when the verify samples): per-position
  // softmax-weight workspace [n,vocab] (the sample kernel can't alias one ws
  // across the n in-flight dispatches) + the seen-set the kernel binds: a
  // row per position when penalties apply (mtp_decode's _mtp_seen_rows:
  // what pdecode's seen-set holds at that step), else one zeroed row.
  const bool vsamp = !sp.greedy && _fn_sample.valid();
  const SharedBuffer& vsample_ws =
      vsamp ? pbuf(28, (std::size_t)c.vocab) : _vnone;
  const SharedBuffer* vseen_p = &_vnone;
  std::size_t vseen_stride = 0;
  if (vsamp && vo != nullptr && vo->seen_rows != nullptr) {
    // The prologue writes the rows on the GPU (DFlash, penalised).
    vseen_p = vo->seen_rows;
    vseen_stride = (std::size_t)c.vocab;
  } else if (vsamp) {
    const bool rows =
        _mtp_seen_rows.size() == (std::size_t)n * (std::size_t)c.vocab;
    const SharedBuffer& vseen = pbuf(29, (std::size_t)c.vocab, 1);
    vseen_p = &vseen;
    if (!vsample_ws.empty() && !vseen.empty()) {
      if (rows) {
        std::memcpy(vseen.contents(), _mtp_seen_rows.data(),
                    _mtp_seen_rows.size());
        vseen_stride = (std::size_t)c.vocab;
      } else {
        std::memset(vseen.contents(), 0, (std::size_t)c.vocab);
      }
    }
  }

  // Fused MTP head: append the verify positions to the MTP layer's own
  // (fresh-per-verify) KV so the MTP drafts in the SAME command buffer. For
  // depth-2 a SECOND window of n positions is appended (the chained second MTP
  // application), so the ctx holds 2n positions and depth-2 attends causally
  // over both windows (a small leak to rejected drafts -- verification keeps
  // the output exact regardless).
  const bool run_mtp = (mtp_preds != nullptr) && _mtp.ok;
  const bool run_mtp2 = run_mtp && (mtp_preds2 != nullptr);
  const bool run_mtp3 = run_mtp2 && !lc_mode && vo != nullptr &&
                        vo->mtp_preds3 != nullptr;
  const auto mbuf = [&](int slot, std::size_t per_row,
                        std::size_t esz = 2) -> const SharedBuffer& {
    return run_mtp ? pbuf(slot, per_row, esz) : _vnone;
  };
  const SharedBuffer& emb_P = mbuf(30, (std::size_t)H);
  const SharedBuffer& mnorm_e = mbuf(31, (std::size_t)H);
  const SharedBuffer& mnorm_h = mbuf(32, (std::size_t)H);
  const SharedBuffer& mcomb = mbuf(33, (std::size_t)H);
  const SharedBuffer& mctmp = mbuf(34, (std::size_t)H);
  // base post-final-norm hidden for the MTP
  const SharedBuffer& mhs = mbuf(35, (std::size_t)H);
  const SharedBuffer& mqfull = mbuf(36, (std::size_t)(qdo + 2 * kd));
  const SharedBuffer& mvamax = mbuf(37, 1, sizeof(std::int32_t));
  const SharedBuffer& mcomb2 =
      run_mtp2 ? pbuf(38, (std::size_t)H) : _vnone;
  const SharedBuffer& mvamax2 =
      run_mtp2 ? pbuf(39, 1, sizeof(std::int32_t)) : _vnone;
  const SharedBuffer& mcomb3 =
      run_mtp3 ? pbuf(45, (std::size_t)H) : _vnone;
  const SharedBuffer& mvamax3 =
      run_mtp3 ? pbuf(46, 1, sizeof(std::int32_t)) : _vnone;
  ContextManager::AppendSlot mslot;
  std::size_t m_page_off = 0;
  int m_npages = 0;
  if (run_mtp) {
    // Persistent MTP KV: do NOT wipe each round -- append this round's draft
    // window onto the retained committed history so the head attends over the
    // decode so far. mtp_decode rolls back the rejected window after each round
    // and resets once at decode start. Non-persistent (fallback): wipe per
    // round (the old stateless behavior). Overflow of the single MTP page
    // (long decode) -> reset + retry, gracefully dropping older history.
    const int mtp_app = run_mtp3 ? 3 * n : run_mtp2 ? 2 * n : n;
    if (!_mtp_persist) { mtp_ctx_reset_(); }
    mslot = _mtp.ctx->append(_mtp.cid, mtp_app);
    if (!mslot.valid() && _mtp_persist) {
      mtp_ctx_reset_();
      mslot = _mtp.ctx->append(_mtp.cid, mtp_app);
    }
    if (!mslot.valid()) { return false; }
    m_page_off = (std::size_t)mslot.page_id.v * _mtp.ctx->page_stride_bytes();
    m_npages = _mtp.ctx->fill_page_table(
        _mtp.cid, static_cast<std::int32_t*>(_mtp.pgt.contents()));
  }

  // MAXM=4 batched GEMV (read each weight once per 4 rows) is now selected
  // adaptively by row count in qmm_auto_/kqmv_batch_ (m>2 -> MAXM=4), so the
  // MTP verify (n=3-4) and realtime-vqa batched decode (>=3 branches) both get
  // it with no per-call scoping needed.
  static const bool vprof =
      (std::getenv("VPIPE_MTP_VPROFILE") != nullptr);
  std::chrono::steady_clock::time_point t_phase;
  const auto t_v1 = vclk::now();
  metal_compute::CommandStream& stream = spec_stream_();
  {
    ComputeEncoder enc = stream.begin_compute();
    if (vo != nullptr && vo->prologue) { vo->prologue(enc); }
    // Verify sub-profile: close the current segment (end+commit+wait), credit
    // its wall time to `acc`, open a fresh command buffer. The lambdas below +
    // the vqmm_/kqmv_batch_ helpers re-read `enc` each call, so the re-seat is
    // transparent. No-op when vprof is off (one command buffer, no perturb).
    auto vp_split = [&](double& acc) {
      if (!vprof) { return; }
      enc.end();
      stream.commit().wait();
      const auto t = std::chrono::steady_clock::now();
      acc += std::chrono::duration<double, std::milli>(t - t_phase).count();
      t_phase = t;
      enc = stream.begin_compute();
    };
    auto rms = [&](const SharedBuffer& xin, std::size_t xoff,
                   const SharedBuffer& w, const SharedBuffer& y,
                   std::size_t yoff, int R, int Hd) {
      enc.set_function(rms_fn_(Hd, xoff, yoff));
      enc.set_buffer(0, xin, xoff); enc.set_buffer(1, w);
      enc.set_buffer(2, y, yoff);
      enc.set_constant(3, Hd); enc.set_constant(4, eps);
      enc.dispatch({256, (unsigned)R, 1}, {256, 1, 1});
    };
    auto hslice = [&](const SharedBuffer& in, const SharedBuffer& out, int Hh,
                      int S, int W, int off, int block, int gstride) {
      enc.set_function(_fn_head_slice);
      enc.set_buffer(0, in, 0); enc.set_buffer(1, out, 0);
      enc.set_constant(2, Hh); enc.set_constant(3, S); enc.set_constant(4, W);
      enc.set_constant(5, off); enc.set_constant(6, block);
      enc.set_constant(7, gstride);
      enc.dispatch({(unsigned)(Hh * W), 1, 1}, {256, 1, 1});
    };
    auto transpose = [&](const SharedBuffer& in, const SharedBuffer& out,
                         int A, int Bd) {
      enc.set_function(_fn_transpose);
      enc.set_buffer(0, in); enc.set_buffer(1, out);
      enc.set_constant(2, A); enc.set_constant(3, Bd); enc.set_constant(4, D);
      enc.dispatch({(unsigned)D, (unsigned)Bd, (unsigned)A},
                   {(unsigned)D, 1, 1});
    };
    // Main-model RoPE base = KV slot + rope_delta: sequential text passes
    // rope_delta 0 (rope == slot); a post-multimodal decode passes the mROPE
    // offset so the verify uses the same rotary position the serial decode
    // would. Attention masking + KV writes still use the true slot (q_offset).
    const int rope_base = q_offset + rope_delta;
    // `q`: queries also take the attention temperature at their position.
    const bool qtemp = c.attn_temp_beta != 0.0f;
    auto rope = [&](const SharedBuffer& xb, int heads, bool q = false) {
      enc.set_function(q && qtemp ? _fn_rope_qscale : _fn_rope_partial);
      enc.set_buffer(0, xb); enc.set_buffer(1, _inv_freq);
      enc.set_constant(2, heads); enc.set_constant(3, n);
      enc.set_constant(4, D); enc.set_constant(5, c.rotary_dim);
      enc.set_constant(6, rope_base);
      if (q && qtemp) {
        enc.set_constant(7, c.attn_temp_beta);
        enc.set_constant(8, c.attn_temp_orig);
      }
      enc.dispatch({(unsigned)(c.rotary_dim / 2), (unsigned)n, (unsigned)heads},
                   {(unsigned)(c.rotary_dim / 2), 1, 1});
    };
    auto residual = [&](const SharedBuffer& a, const SharedBuffer& bb,
                        const SharedBuffer& out, int nn) {
      enc.set_function(_fn_residual);
      enc.set_buffer(0, a); enc.set_buffer(1, bb); enc.set_buffer(2, out);
      enc.set_constant(3, nn);
      enc.dispatch({(unsigned)nn, 1, 1}, {256, 1, 1});
    };
    // x += xin @ W^T, the residual folded into a split-K GEMV where one
    // runs (affine, 4 or 8 bits): true when encoded, else the caller
    // GEMVs into ao and adds.
    auto lin_add = [&](const SharedBuffer& w, const SharedBuffer& ws,
                       const SharedBuffer& wb, int bits,
                       const SharedBuffer& xin, int K, int N) {
      if (_kquant || _dense || ws.empty()) { return false; }
      if (verify_skip_mask_() != 0 && vskip_(bits == 8 ? kVsW8 : kVsW4)) {
        return true;
      }
      return ks_dispatch_(enc, n, w, ws, wb, xin, x, K, N, false, bits, &x);
    };
    // A looped stack's rows on the matrix units (loop_nax_), as its decode
    // step runs them: a residual's rows land in `ao` and are added.
    auto lnax = [&](unsigned which, const SharedBuffer& w,
                    const SharedBuffer& ws, const SharedBuffer& wb,
                    const SharedBuffer& xin, const SharedBuffer& yo, int K,
                    int N) {
      return looped && loop_nax_(enc, which, w, ws, wb, xin, yo, K, N, n);
    };
    auto kv_write = [&](const SharedBuffer& src, const SharedBuffer& pool) {
      for (const Chunk& ch : chunks) {
        enc.set_function(_fn_kv_write_paged);
        enc.set_buffer(0, src); enc.set_buffer(1, pool, ch.page_off);
        enc.set_constant(2, page_tokens); enc.set_constant(3, D);
        enc.set_constant(4, n); enc.set_constant(5, ch.src_off);
        enc.set_constant(6, ch.slot);
        enc.dispatch({(unsigned)D, (unsigned)ch.cnt, (unsigned)Hkv},
                     {(unsigned)D, 1, 1});
      }
    };

    if (vprof) { t_phase = std::chrono::steady_clock::now(); }
    int gci = 0;   // linear-layer index into gcache (when capturing GDN inputs)
    // A looped stack's visit V runs physical layer L with a state of its
    // own (V == L otherwise); the visit hook as decode calls it.
    const int n_vis = c.n_visits();
    for (int V = 0; V < n_vis; ++V) {
      const int L = c.visit_layer(V);
      Layer& ly = _layers[L];
      if (_visit_hook) { _visit_hook(enc, V, x, 0, n, q_offset); }
      rms(x, 0, ly.in_ln, hn, 0, n, H);
      if (ly.is_full) {
        const SharedBuffer& kp = *_ctx->kpool(V);
        const SharedBuffer& vp = *_ctx->vpool(V);
        if (_kquant) {
          // Batched k-quant GEMV (weight read once across the n rows): q|k
          // (kqk) into qfull cols [0, kqk_n), v into [kqk_n, Nfqkv), giving the
          // exact encode_decode_step_ fused layout, then slice q|gate|k|v.
          const int Nfqkv = qdo + 2 * kd;
          if (ly.qk_q4k_aff) {
            amv_g32_batch_(enc, ly.qk_aw, ly.qk_as, ly.qk_ab, hn, qfull, H,
                           ly.kqk_n, n, Nfqkv, 0);
          } else {
            kqmv_batch_(enc, ly.kqk_t, ly.kqk, hn, qfull, H, ly.kqk_n, n,
                        Nfqkv, 0);
          }
          kqmv_batch_(enc, ly.kqv_t, ly.kqv, hn, qfull, H, kd, n, Nfqkv,
                      ly.kqk_n);
          if (gate) {
            hslice(qfull, q3, n * Hq, 2 * D, D, 0, Hq, Nfqkv);
            hslice(qfull, gate3, n * Hq, 2 * D, D, D, Hq, Nfqkv);
          } else {
            hslice(qfull, q3, n, Nfqkv, qd, 0, 0, 0);
          }
          hslice(qfull, kbuf, n, Nfqkv, kd, qdo, 0, 0);
          hslice(qfull, vbuf, n, Nfqkv, kd, qdo + kd, 0, 0);
        } else if (_dense) {
          // Dense f16: fused q|k|v GEMM (M=n) -> qfull[n, Nfqkv], then slice
          // q|gate|k|v exactly like the k-quant fused layout above.
          const int Nfqkv = qdo + 2 * kd;
          if (!lnax(kLnQkv, ly.qw, _vnone, _vnone, hn, qfull, H, Nfqkv)) {
            vqmm_(enc, n, ly.qw, _vnone, _vnone, 0, hn, qfull, H, Nfqkv);
          }
          if (gate) {
            hslice(qfull, q3, n * Hq, 2 * D, D, 0, Hq, Nfqkv);
            hslice(qfull, gate3, n * Hq, 2 * D, D, D, Hq, Nfqkv);
          } else {
            hslice(qfull, q3, n, Nfqkv, qd, 0, 0, 0);
          }
          hslice(qfull, kbuf, n, Nfqkv, kd, qdo, 0, 0);
          hslice(qfull, vbuf, n, Nfqkv, kd, qdo + kd, 0, 0);
        } else if (ly.qkv_fused || uni) {
          // Uniform-base-width fused q|k|v -> ONE affine GEMV into qfull, then
          // slice k/v from the tail (like the dense/kquant fused branches).
          const int Nfqkv = qdo + 2 * kd;
          if (lnax(kLnQkv, ly.qw, ly.qs, ly.qb, hn, qfull, H, Nfqkv)) {
            // (the decode step's rows)
          } else if (uni) {
            qmm_auto_(enc, n, ly.qw, ly.qs, ly.qb, hn, qfull, H, Nfqkv);
          } else {
            vqmm_(enc, n, ly.qw, ly.qs, ly.qb, ly.q_bits, hn, qfull, H,
                  Nfqkv);
          }
          if (gate) {
            hslice(qfull, q3, n * Hq, 2 * D, D, 0, Hq, Nfqkv);
            hslice(qfull, gate3, n * Hq, 2 * D, D, D, Hq, Nfqkv);
          } else {
            hslice(qfull, q3, n, Nfqkv, qd, 0, 0, 0);
          }
          hslice(qfull, kbuf, n, Nfqkv, kd, qdo, 0, 0);
          hslice(qfull, vbuf, n, Nfqkv, kd, qdo + kd, 0, 0);
        } else {
          // De-fused q|k|v, each a direct quantized batched-GEMV.
          vqmm_(enc, n, ly.qw, ly.qs, ly.qb, ly.q_bits, hn, qraw, H, qdo);
          vqmm_(enc, n, ly.kw, ly.ks, ly.kb, ly.k_bits, hn, kbuf, H, kd);
          vqmm_(enc, n, ly.vw, ly.vs, ly.vb, ly.v_bits, hn, vbuf, H, kd);
          if (gate) {
            hslice(qraw, q3, n * Hq, 2 * D, D, 0, Hq, qdo);
            hslice(qraw, gate3, n * Hq, 2 * D, D, D, Hq, qdo);
          } else {
            hslice(qraw, q3, n, qdo, qd, 0, 0, 0);
          }
        }
        if (c.qk_norm) {
          rms(q3, 0, ly.q_norm, q3, 0, n * Hq, D);
          rms(kbuf, 0, ly.k_norm, kbuf, 0, n * Hkv, D);
        }
        transpose(q3, qt, n, Hq);
        transpose(kbuf, kt, n, Hkv);
        transpose(vbuf, vt, n, Hkv);
        rope(qt, Hq, /*q=*/true); rope(kt, Hkv);
        kv_write(kt, kp); kv_write(vt, vp);
        // Attention. The scalar paged kernel runs one simdgroup per (head,
        // query) scanning the WHOLE KV with 32 lanes -- fine at short KV, but
        // it dominates the verify (and erodes MTP) at long context. Past the
        // mb threshold switch to the same flash-decode-GQA the single-token
        // decode uses (each KV head read ONCE for all G query heads, KV split
        // across simdgroups + merge). Query i attends causally to KV
        // 0..q_offset+i (pos = q_offset+i), and EACH ROW AS DECODE WOULD AT
        // ITS POSITION: the scalar kernel below decode's line (a round can
        // straddle it), past it the decode set's member and split for the
        // row's regime (a round can straddle one) -- off the set, the split
        // for the row's position. Another kernel or split sums the keys in
        // another order, and a bf16 near-tie can then turn.
        const bool gqa_ok = _gqa_attn && (D <= 256) && (D % 32 == 0)
                            && !_d_gqa_oacc.empty();
        // Rows [0, lo) are those decode runs on the scalar kernel.
        const int lo = !gqa_ok
            ? n : std::clamp(_sdpa_mb_min - 1 - q_offset, 0, n);
        if (vskip_(kVsAttn)) {
          // (profiling: attention left out)
        } else if (lo < n) {
          const int G = Hq / Hkv;
          const bool use_set = D == 256 && _decode_set.ready();
          // vec is latency-optimal even at G=6 -- see decode_step_fast.
          const bool use_vec =
              _gqa_vec && (D % 128 == 0) && _fn_sdpa_gqa_vec.valid();
          const bool use_kbl = use_vec && _gqa_blk && (D == 256 || D == 128);
          const metal_compute::ComputeFunction& vec_fn =
              !use_kbl ? _fn_sdpa_gqa_vec
                       : (D == 256 ? _fn_sdpa_gqa_kbl : _fn_sdpa_gqa_kbl128);
          auto split_at = [&](int pos) {
            return use_set ? _decode_set.split_for(pos) : gqa_split_for(pos);
          };
          // Per-query roped q must be contiguous [Hq, D]: transpose qt
          // [Hq,n,D] -> at [n,Hq,D] so query i = at + i*qd. Every row
          // writes att [n,Hq,D] directly (no post-attention transpose).
          transpose(qt, at, Hq, n);
          for (int i = 0; i < lo; ++i) {   // decode's scalar rows
            const int one = 1, pi = q_offset + i;
            enc.set_function(_fn_sdpa_paged);
            enc.set_buffer(0, at, (std::size_t)i * qd * 2);
            enc.set_buffer(1, kp); enc.set_buffer(2, vp);
            enc.set_buffer(3, att, (std::size_t)i * qd * 2);
            enc.set_constant(4, scale); enc.set_constant(5, D);
            enc.set_constant(6, Hq); enc.set_constant(7, Hkv);
            enc.set_constant(8, one); enc.set_constant(9, pi);
            enc.set_constant(10, page_tokens); enc.set_constant(11, n_pages);
            enc.set_buffer(12, _pgtab);
            enc.dispatch({32, (unsigned)Hq, 1}, {32, 1, 1});
          }
          // The rest at once when they share decode's member and split: one
          // pass and one merge, not two dispatches a row, each latency-
          // bound (14 of a 59 ms 8-row round at 15k tokens on an M5 Ultra)
          // -- every row's arithmetic the one-row dispatch's.
          // VPIPE_VERIFY_ATTN_ROWS=0 keeps the loop.
          static const bool rows_on = [] {
            const char* e = std::getenv("VPIPE_VERIFY_ATTN_ROWS");
            return e == nullptr || std::atoi(e) != 0;
          }();
          const int m = n - lo, p0 = q_offset + lo, p1 = q_offset + n - 1;
          const std::size_t r0 = (std::size_t)lo * qd * 2;
          const int sp = split_at(p0);
          const bool same = sp == split_at(p1)
              && (!use_set
                  || _decode_set.uses_vec2(p0) == _decode_set.uses_vec2(p1));
          const std::size_t rsp = kVerifyRowsAttnSplits;
          const bool rows_go = rows_on && m > 1 && same
              && (use_set || use_vec) && sp <= (int)rsp;
          if (rows_go) {
            const SharedBuffer& ro = pbuf(42, (std::size_t)Hq * rsp * D, 4);
            const SharedBuffer& rm = pbuf(43, (std::size_t)Hq * rsp, 4);
            const SharedBuffer& rl = pbuf(44, (std::size_t)Hq * rsp, 4);
            if (use_set) {
              DecodeGqaAttnSet::Attn a;
              a.q = &at; a.q_off = r0;
              a.kpool = &kp; a.vpool = &vp;
              a.out = &att; a.out_off = r0;
              a.page_table = &_pgtab; a.pgt_off = 0;
              a.pos = p0; a.page_tokens = page_tokens;
              a.n_pages = n_pages; a.scale = scale;
              _decode_set.dispatch_rows(enc, a, m, ro, rm, rl);
            } else {
              enc.set_function(vec_fn);
              enc.set_buffer(0, at, r0); enc.set_buffer(1, kp);
              enc.set_buffer(2, vp); enc.set_buffer(3, ro);
              enc.set_buffer(4, rm); enc.set_buffer(5, rl);
              enc.set_constant(6, scale); enc.set_constant(7, D);
              enc.set_constant(8, Hq); enc.set_constant(9, Hkv);
              enc.set_constant(10, p0);
              enc.set_constant(11, page_tokens); enc.set_constant(12, n_pages);
              enc.set_buffer(13, _pgtab); enc.set_constant(14, sp);
              enc.dispatch({32, (unsigned)Hq, (unsigned)(sp * m)},
                           {32, (unsigned)G, 1});
              const int heads = m * Hq;
              enc.set_function(_fn_sdpa_gqa_merge);
              enc.set_buffer(0, ro); enc.set_buffer(1, rm);
              enc.set_buffer(2, rl); enc.set_buffer(3, att, r0);
              enc.set_constant(4, D); enc.set_constant(5, sp);
              enc.set_constant(6, heads);
              enc.dispatch({(unsigned)(heads * D), 1, 1}, {256, 1, 1});
            }
          }
          for (int i = lo; i < n && !rows_go; ++i) {
            const int pi = q_offset + i;
            if (use_set) {
              encode_gqa_vec2_(enc, at, (std::size_t)i * qd * 2, kp, vp,
                  att, (std::size_t)i * qd * 2, pi, scale, D, Hq,
                  Hkv, page_tokens, n_pages, _pgtab, 0);
              continue;
            }
            const int spi = split_at(pi);
            enc.set_function(use_vec ? vec_fn : _fn_sdpa_gqa);
            enc.set_buffer(0, at, (std::size_t)i * qd * 2);
            enc.set_buffer(1, kp); enc.set_buffer(2, vp);
            enc.set_buffer(3, _d_gqa_oacc); enc.set_buffer(4, _d_gqa_m);
            enc.set_buffer(5, _d_gqa_l);
            enc.set_constant(6, scale); enc.set_constant(7, D);
            enc.set_constant(8, Hq); enc.set_constant(9, Hkv);
            enc.set_constant(10, pi);
            enc.set_constant(11, page_tokens); enc.set_constant(12, n_pages);
            enc.set_buffer(13, _pgtab); enc.set_constant(14, spi);
            if (use_vec) {
              enc.dispatch({32, (unsigned)Hq, (unsigned)spi},
                           {32, (unsigned)G, 1});
            } else {
              enc.dispatch({32, (unsigned)Hkv, (unsigned)spi}, {32, 1, 1});
            }
            enc.set_function(_fn_sdpa_gqa_merge);
            enc.set_buffer(0, _d_gqa_oacc); enc.set_buffer(1, _d_gqa_m);
            enc.set_buffer(2, _d_gqa_l);
            enc.set_buffer(3, att, (std::size_t)i * qd * 2);
            enc.set_constant(4, D); enc.set_constant(5, spi);
            enc.set_constant(6, Hq);
            enc.dispatch({(unsigned)(Hq * D), 1, 1}, {256, 1, 1});
          }
        } else {
          // Every row short of decode's line: the scalar multi-query
          // kernel, each query as decode's one-row call computes it.
          enc.set_function(_fn_sdpa_paged);
          enc.set_buffer(0, qt); enc.set_buffer(1, kp); enc.set_buffer(2, vp);
          enc.set_buffer(3, at);
          enc.set_constant(4, scale); enc.set_constant(5, D);
          enc.set_constant(6, Hq); enc.set_constant(7, Hkv);
          enc.set_constant(8, n); enc.set_constant(9, q_offset);
          enc.set_constant(10, page_tokens); enc.set_constant(11, n_pages);
          enc.set_buffer(12, _pgtab);
          enc.dispatch({32, (unsigned)Hq, (unsigned)n}, {32, 1, 1});
          transpose(at, att, Hq, n);
        }
        if (gate) {
          enc.set_function(_fn_mul_sigmoid);
          enc.set_buffer(0, att); enc.set_buffer(1, gate3);
          enc.set_buffer(2, att); enc.set_constant(3, n * qd);
          enc.dispatch({(unsigned)(n * qd), 1, 1}, {256, 1, 1});
        }
        if (lnax(kLnO, ly.ow, ly.os, ly.ob, att, ao, qd, H)) {
          residual(x, ao, x, n * H);
        } else if (lin_add(ly.ow, ly.os, ly.ob,
                           uni ? c.quant_bits : ly.o_bits, att, qd, H)) {
          // o_proj with the residual folded in
        } else {
          if (_kquant) {
            if (ly.o_q4k_aff) {
              amv_g32_batch_(enc, ly.o_aw, ly.o_as, ly.o_ab, att, ao, qd, H,
                             n, H, 0);
            } else {
              if (!ly.o_pq.empty()) {
                scale_cols_(enc, att, 0, ly.o_pq, qd, n);
              }
              kqmv_batch_(enc, ly.kqo_t, ly.kqo, att, ao, qd, H, n, H, 0);
            }
          } else if (uni) {
            qmm_auto_(enc, n, ly.ow, ly.os, ly.ob, att, ao, qd, H);
          } else {
            vqmm_(enc, n, ly.ow, ly.os, ly.ob, ly.o_bits, att, ao, qd, H);
          }
          residual(x, ao, x, n * H);
        }
      } else {
        // GDN recurrent-step inputs (conv input qkv, gdn_step g/beta) land in
        // this layer's verify cache when capturing (non-ring path, for
        // gdn_replay_); else shared scratch. The non-recurrent parts
        // (zbuf/abuf/bbuf/convout/ygdn) stay shared.
        const SharedBuffer& qkv_c =
            (gcache && gci < (int)gcache->qkv.size()) ? gcache->qkv[gci] : qkv;
        const SharedBuffer& gbuf_c =
            (gcache && gci < (int)gcache->gbuf.size()) ? gcache->gbuf[gci]
                                                       : gbuf;
        const SharedBuffer& betabuf_c =
            (gcache && gci < (int)gcache->betabuf.size())
                ? gcache->betabuf[gci] : betabuf;
        ++gci;
        // De-fused in_proj parts. qkv lands in its own [n, Cd] buffer, so
        // conv1d reads it with x_stride = Cd (vs Nf for the fused layout).
        if (_kquant) {
          // qkv (q5_K) + z (q4_K) batched-GEMV into their own buffers; a|b are
          // f16 (kqab [2Hv,H]) -> one dense GEMM -> abtmp[n,2Hv] split a|b.
          kqmv_batch_(enc, ly.kqkv_t, ly.kqkv, hn, qkv_c, H, Cd, n, Cd, 0);
          kqmv_batch_(enc, ly.kqz_t, ly.kqz, hn, zbuf, H, vald, n, vald, 0);
          dense_gemm_(enc, ly.kqab, hn, abtmp, H, 2 * Hv, n);
          hslice(abtmp, abuf, n, 2 * Hv, Hv, 0, 0, 0);
          hslice(abtmp, bbuf, n, 2 * Hv, Hv, Hv, 0, 0);
        } else if (_dense) {
          // Dense f16: fused in_proj GEMM (M=n) -> mixf[n, Nf] (qkv|z|a|b),
          // then slice qkv/z/a/b into the de-fused buffers the recurrent path
          // consumes (qkv_c with x_stride Cd, zbuf, abuf, bbuf).
          if (!lnax(kLnGdnIn, ly.iqw, _vnone, _vnone, hn, mixf, H,
                    Nf_gdn)) {
            vqmm_(enc, n, ly.iqw, _vnone, _vnone, 0, hn, mixf, H, Nf_gdn);
          }
          hslice(mixf, qkv_c, n, Nf_gdn, Cd, 0, 0, 0);
          hslice(mixf, zbuf, n, Nf_gdn, vald, Cd, 0, 0);
          hslice(mixf, abuf, n, Nf_gdn, Hv, Cd + vald, 0, 0);
          hslice(mixf, bbuf, n, Nf_gdn, Hv, Cd + vald + Hv, 0, 0);
        } else if (uni) {
          // Fused qkv|z|a|b in_proj -> mixf, sliced like the dense path.
          if (!lnax(kLnGdnIn, ly.iqw, ly.iqs, ly.iqb, hn, mixf, H,
                    Nf_gdn)) {
            qmm_auto_(enc, n, ly.iqw, ly.iqs, ly.iqb, hn, mixf, H, Nf_gdn);
          }
          hslice(mixf, qkv_c, n, Nf_gdn, Cd, 0, 0, 0);
          hslice(mixf, zbuf, n, Nf_gdn, vald, Cd, 0, 0);
          hslice(mixf, abuf, n, Nf_gdn, Hv, Cd + vald, 0, 0);
          hslice(mixf, bbuf, n, Nf_gdn, Hv, Cd + vald + Hv, 0, 0);
        } else {
          vqmm_(enc, n, ly.iqw, ly.iqs, ly.iqb, ly.qkv_bits, hn, qkv_c, H, Cd);
          vqmm_(enc, n, ly.izw, ly.izs, ly.izb, ly.z_bits, hn, zbuf, H, vald);
          vqmm_(enc, n, ly.iaw, ly.ias, ly.iab, ly.a_bits, hn, abuf, H, Hv);
          vqmm_(enc, n, ly.ibw, ly.ibs, ly.ibb, ly.b_bits, hn, bbuf, H, Hv);
        }
        const bool gdn4 = _fn_gdn_step_ndv4.valid() && (Dv % 4 == 0) &&
                          !_gdn_force_v1;
        const unsigned gdn_dvy = gdn_step_ys_(gdn4, Dv);
        // g_beta is position-independent (reads abuf/bbuf, not convout) -> batch
        // it for both the ring and the in-place path.
        enc.set_function(_fn_gdn_g_beta);
        enc.set_buffer(0, abuf); enc.set_buffer(1, bbuf);
        enc.set_buffer(2, ly.A_log); enc.set_buffer(3, ly.dt_bias);
        enc.set_buffer(4, gbuf_c); enc.set_buffer(5, betabuf_c);
        enc.set_constant(6, Hv); enc.set_constant(7, n);
        enc.dispatch({(unsigned)(n * Hv), 1, 1}, {256, 1, 1});
        // The ring's rows in ONE conv and ONE step, each row's state to
        // its slot: the per-row chain below rereads the 3 MB state a row
        // and runs three dependent dispatches a row a layer. The same
        // values and sums -- a row's arithmetic is the one-row call's.
        // VPIPE_VERIFY_GDN_RING_ROWS=0 keeps the per-row chain.
        static const bool ring_rows = [] {
          const char* e = std::getenv("VPIPE_VERIFY_GDN_RING_ROWS");
          return e == nullptr || std::atoi(e) != 0;
        }();
        const bool ring_one = gdn_ring && ring_rows && gdn4 && n >= 2 &&
                              n <= 4 && _fn_gdn_conv1d_ring.valid() &&
                              _fn_gdn_step_ring.valid();
        if (gdn_ring && vskip_(kVsGdn)) {
          // (profiling: the recurrence left out)
        } else if (ring_one) {
          const SharedBuffer* cr = _ctx->conv_slot(cid, V, 0);
          const SharedBuffer* sr = _ctx->ssm_slot(cid, V, 0);
          const SharedBuffer* cw[4];
          const SharedBuffer* sw[4];
          for (int p = 0; p < 4; ++p) {
            const int q = std::min(p, n - 1);   // unread past row n - 1
            cw[p] = _ctx->conv_slot(cid, V, q + 1);
            sw[p] = _ctx->ssm_slot(cid, V, q + 1);
          }
          enc.set_function(_fn_gdn_conv1d_ring);
          enc.set_buffer(0, *cr); enc.set_buffer(1, qkv_c);
          enc.set_buffer(2, ly.conv_w); enc.set_buffer(3, convout);
          enc.set_constant(4, n); enc.set_constant(5, Cd);
          enc.set_constant(6, Kc); enc.set_constant(7, Cd);
          enc.set_constant(8, keyd);
          for (int p = 0; p < 4; ++p) { enc.set_buffer(9 + p, *cw[p]); }
          enc.dispatch({(unsigned)Cd, 1, 1}, {256, 1, 1});
          const std::size_t kb_off = (std::size_t)n * keyd * 2;
          const std::size_t vb_off = 2 * kb_off;
          encode_gdn_qk_norm_(enc, convout, 0, kb_off, n * Hk);
          enc.set_function(_fn_gdn_step_ring);
          enc.set_buffer(0, convout, 0); enc.set_buffer(1, convout, kb_off);
          enc.set_buffer(2, convout, vb_off); enc.set_buffer(3, gbuf_c);
          enc.set_buffer(4, betabuf_c); enc.set_buffer(5, *sr);
          enc.set_buffer(6, ygdn); enc.set_buffer(7, *sw[0]);
          enc.set_constant(8, n);
          enc.set_constant(9, _gdn_strided_v ? -Hk : Hk);
          enc.set_constant(10, Hv);
          for (int p = 1; p < 4; ++p) { enc.set_buffer(10 + p, *sw[p]); }
          // The ring kernel is ndv4 whatever tune_gdn_ndv_ chose: Dv / 4
          // dv groups. gdn_dvy follows the tuned width, and at ndv2 it
          // launched Dv / 2 groups -- dv rows past a head, the last
          // head's past the state, read and written (NaN rows, other
          // buffers overwritten) wherever the tuner voted ndv2.
          enc.dispatch({32, (unsigned)(Dv / 4), (unsigned)Hv}, {32, 4, 1});
        } else if (gdn_ring) {
          // ZERO-COPY rollback path: advance the recurrent state ONE position
          // at a time through the GDN ring, binding each token's state-IN
          // (slot cur+p) and state-OUT (slot cur+p+1) to a DISTINCT ring slot.
          // Every intermediate S_{p+1..p+K} survives on-device, so a partial
          // accept rolls back by a pure cursor move in mtp_decode -- no host
          // snapshot, no gdn_replay_. Projections + g_beta stay batched above;
          // only the cheap conv1d + gdn_step recurrence goes per-position. The
          // cursor is fixed across this whole verify (advanced once, by `keep`,
          // afterward), so all layers stay batched per-position -- the batching
          // is NOT defeated.
          const std::size_t kb1 = (std::size_t)keyd * 2;   // n=1 section stride
          const std::size_t vb1 = 2 * kb1;
          for (int p = 0; p < n; ++p) {
            const SharedBuffer* cr = _ctx->conv_slot(cid, V, p);
            const SharedBuffer* cw = _ctx->conv_slot(cid, V, p + 1);
            const SharedBuffer* sr = _ctx->ssm_slot(cid, V, p);
            const SharedBuffer* sw = _ctx->ssm_slot(cid, V, p + 1);
            enc.set_function(_fn_gdn_conv1d);
            enc.set_buffer(0, *cr);
            enc.set_buffer(1, qkv_c, (std::size_t)p * Cd * 2);
            enc.set_buffer(2, ly.conv_w); enc.set_buffer(3, convout);
            enc.set_constant(4, 1); enc.set_constant(5, Cd);
            enc.set_constant(6, Kc); enc.set_constant(7, Cd);
            enc.set_constant(8, keyd); enc.set_buffer(9, *cw);
            enc.dispatch({(unsigned)Cd, 1, 1}, {256, 1, 1});
            encode_gdn_qk_norm_(enc, convout, 0, kb1, Hk);
            enc.set_function(gdn_step_fn_(gdn4));
            enc.set_buffer(0, convout, 0); enc.set_buffer(1, convout, kb1);
            enc.set_buffer(2, convout, vb1);
            enc.set_buffer(3, gbuf_c, (std::size_t)p * Hv * 4);
            enc.set_buffer(4, betabuf_c, (std::size_t)p * Hv * 4);
            enc.set_buffer(5, *sr);
            enc.set_buffer(6, ygdn, (std::size_t)p * vald * 2);
            enc.set_buffer(7, *sw);
            enc.set_constant(8, 1);
            enc.set_constant(9, _gdn_strided_v ? -Hk : Hk);
            enc.set_constant(10, Hv);
            enc.dispatch({32, gdn_dvy, (unsigned)Hv}, {32, 4, 1});
          }
        } else if (ring2 && vskip_(kVsGdn)) {
          // (profiling: the recurrence left out)
        } else if (ring2) {
          // DOUBLE-BUFFERED batched path (DFlash): all n rows in one
          // conv1d + one gdn_step, reading ring slot 0 and writing slot 1,
          // so the round's starting state survives for a partial-accept
          // replay (encode_gdn_replay2_) from the inputs captured above.
          const SharedBuffer* cr = _ctx->conv_slot(cid, V, 0);
          const SharedBuffer* cw = _ctx->conv_slot(cid, V, 1);
          const SharedBuffer* sr = _ctx->ssm_slot(cid, V, 0);
          const SharedBuffer* sw = _ctx->ssm_slot(cid, V, 1);
          enc.set_function(_fn_gdn_conv1d);
          enc.set_buffer(0, *cr); enc.set_buffer(1, qkv_c);
          enc.set_buffer(2, ly.conv_w); enc.set_buffer(3, convout);
          enc.set_constant(4, n); enc.set_constant(5, Cd);
          enc.set_constant(6, Kc); enc.set_constant(7, Cd);   // x_stride = Cd
          enc.set_constant(8, keyd); enc.set_buffer(9, *cw);
          enc.dispatch({(unsigned)Cd, 1, 1}, {256, 1, 1});
          const std::size_t kb_off = (std::size_t)n * keyd * 2;
          const std::size_t vb_off = 2 * kb_off;
          encode_gdn_qk_norm_(enc, convout, 0, kb_off, n * Hk);
          enc.set_function(gdn_step_fn_(gdn4));
          enc.set_buffer(0, convout, 0); enc.set_buffer(1, convout, kb_off);
          enc.set_buffer(2, convout, vb_off); enc.set_buffer(3, gbuf_c);
          enc.set_buffer(4, betabuf_c); enc.set_buffer(5, *sr);
          enc.set_buffer(6, ygdn); enc.set_buffer(7, *sw);
          enc.set_constant(8, n);
          enc.set_constant(9, _gdn_strided_v ? -Hk : Hk);
          enc.set_constant(10, Hv);
          enc.dispatch({32, gdn_dvy, (unsigned)Hv}, {32, 4, 1});
        } else {
          // In-place batched path (host snapshot + gdn_replay_ on reject).
          const SharedBuffer* csb = _ctx->conv_state(cid, V);
          const SharedBuffer* ssb = _ctx->ssm_state(cid, V);
          enc.set_function(_fn_gdn_conv1d);
          enc.set_buffer(0, *csb); enc.set_buffer(1, qkv_c);
          enc.set_buffer(2, ly.conv_w); enc.set_buffer(3, convout);
          enc.set_constant(4, n); enc.set_constant(5, Cd);
          enc.set_constant(6, Kc); enc.set_constant(7, Cd);   // x_stride = Cd
          enc.set_constant(8, keyd); enc.set_buffer(9, *csb);
          enc.dispatch({(unsigned)Cd, 1, 1}, {256, 1, 1});
          const std::size_t kb_off = (std::size_t)n * keyd * 2;
          const std::size_t vb_off = 2 * kb_off;
          encode_gdn_qk_norm_(enc, convout, 0, kb_off, n * Hk);
          enc.set_function(gdn_step_fn_(gdn4));
          enc.set_buffer(0, convout, 0); enc.set_buffer(1, convout, kb_off);
          enc.set_buffer(2, convout, vb_off); enc.set_buffer(3, gbuf_c);
          enc.set_buffer(4, betabuf_c); enc.set_buffer(5, *ssb);
          enc.set_buffer(6, ygdn); enc.set_buffer(7, *ssb);
          enc.set_constant(8, n);
          // strided GQA for a GGUF -- see _gdn_strided_v
          enc.set_constant(9, _gdn_strided_v ? -Hk : Hk);
          enc.set_constant(10, Hv);
          enc.dispatch({32, gdn_dvy, (unsigned)Hv}, {32, 4, 1});
        }
        if (_fn_gdn_gated_rms.valid() && gdn_fuse_()) {
          // rms_norm(y, w) * silu(z) in one pass, as decode runs it.
          enc.set_function(_fn_gdn_gated_rms);
          enc.set_buffer(0, ygdn); enc.set_buffer(1, ly.gdn_norm);
          enc.set_buffer(2, zbuf); enc.set_buffer(3, normout);
          enc.set_constant(4, Dv); enc.set_constant(5, eps);
          enc.dispatch({128, (unsigned)(n * Hv), 1}, {128, 1, 1});
        } else {
          rms(ygdn, 0, ly.gdn_norm, normout, 0, n * Hv, Dv);
          enc.set_function(_fn_swiglu);
          enc.set_buffer(0, zbuf); enc.set_buffer(1, normout);
          enc.set_buffer(2, normout); enc.set_constant(3, n * vald);
          enc.dispatch({(unsigned)(n * vald), 1, 1}, {256, 1, 1});
        }
        if (lnax(kLnGdnOut, ly.gow, ly.gos, ly.gob, normout, ao, vald, H)) {
          residual(x, ao, x, n * H);
        } else if (lin_add(ly.gow, ly.gos, ly.gob,
                           uni ? c.quant_bits : ly.gout_bits, normout, vald,
                           H)) {
          // out_proj with the residual folded in
        } else {
          if (_kquant) {
            kqmv_batch_(enc, ly.kqout_t, ly.kqout, normout, ao, vald, H, n, H,
                        0);
          } else if (uni) {
            qmm_auto_(enc, n, ly.gow, ly.gos, ly.gob, normout, ao, vald, H);
          } else {
            vqmm_(enc, n, ly.gow, ly.gos, ly.gob, ly.gout_bits, normout, ao,
                  vald, H);
          }
          residual(x, ao, x, n * H);
        }
      }
      // MLP: gate/up GEMM + SwiGLU + down (all rows). k-quant batched-GEMV
      // (weight read once) into sg/upb; affine direct batched-GEMV (vqmm_).
      rms(x, 0, ly.post_ln, hn, 0, n, H);
      if (!_dense &&
          lnax(kLnUp, ly.guw, ly.gus, ly.gub, hn, _loop_gu, H, 2 * ffn)) {
        // gate|up's interleaved rows, then the SwiGLU (the decode step's)
        enc.set_function(_fn_swiglu_inter);
        enc.set_buffer(0, _loop_gu); enc.set_buffer(1, sg);
        enc.set_constant(2, n); enc.set_constant(3, ffn);
        enc.dispatch({(unsigned)(n * ffn), 1, 1}, {256, 1, 1});
      } else if (!_kquant && (ly.mlp_fused || uni)) {
        // Mixed-fused (gate|up both w4) or uniform (always interleaved):
        // fused swiglu qmm straight into sg (weights read once, no
        // standalone swiglu pass).
        qmm_auto_swiglu_(enc, n, ly.guw, ly.gus, ly.gub, hn, sg, H, 2 * ffn);
      } else {
        if (_kquant) {
          if (ly.ffn_q4k_aff) {
            amv_g32_batch_(enc, ly.gate_aw, ly.gate_as, ly.gate_ab, hn, sg, H,
                           ffn, n, ffn, 0);
            amv_g32_batch_(enc, ly.up_aw, ly.up_as, ly.up_ab, hn, upb, H, ffn,
                           n, ffn, 0);
          } else {
            kqmv_batch_(enc, ly.kqgate_t, ly.kqgate, hn, sg, H, ffn, n, ffn, 0);
            kqmv_batch_(enc, ly.kqup_t, ly.kqup, hn, upb, H, ffn, n, ffn, 0);
          }
        } else {
          if (!lnax(kLnUp, ly.guw, ly.gus, ly.gub, hn, sg, H, ffn)) {
            vqmm_(enc, n, ly.guw, ly.gus, ly.gub, ly.gate_bits, hn, sg, H,
                  ffn);
          }
          if (!lnax(kLnUp, ly.uw, ly.us, ly.ub, hn, upb, H, ffn)) {
            vqmm_(enc, n, ly.uw, ly.us, ly.ub, ly.up_bits, hn, upb, H, ffn);
          }
        }
        enc.set_function(_fn_swiglu);
        enc.set_buffer(0, sg); enc.set_buffer(1, upb); enc.set_buffer(2, sg);
        enc.set_constant(3, n * ffn);
        enc.dispatch({(unsigned)(n * ffn), 1, 1}, {256, 1, 1});
      }
      if (lnax(kLnDown, ly.dw, ly.ds, ly.db, sg, ao, ffn, H)) {
        residual(x, ao, x, n * H);
      } else if (lin_add(ly.dw, ly.ds, ly.db,
                         uni ? c.quant_bits : ly.down_bits, sg, ffn, H)) {
        // down_proj with the residual folded in
      } else {
        if (_kquant) {
          kqmv_batch_(enc, ly.kqdown_t, ly.kqdown, sg, ao, ffn, H, n, H, 0);
        } else if (uni) {
          qmm_auto_(enc, n, ly.dw, ly.ds, ly.db, sg, ao, ffn, H);
        } else {
          vqmm_(enc, n, ly.dw, ly.ds, ly.db, ly.down_bits, sg, ao, ffn, H);
        }
        residual(x, ao, x, n * H);
      }
      // DFlash taps: the residual after this layer, every row.
      if (vo != nullptr && vo->tap_layers != nullptr && vo->taps != nullptr) {
        for (std::size_t j = 0; j < vo->tap_layers->size(); ++j) {
          if ((*vo->tap_layers)[j] != V) { continue; }
          enc.set_function(_fn_copy);
          enc.set_buffer(0, x);
          enc.set_buffer(1, *vo->taps, j * (std::size_t)n * H * 2);
          const int zero = 0, count = n * H;
          enc.set_constant(2, zero); enc.set_constant(3, count);
          enc.dispatch({(unsigned)count, 1, 1}, {256, 1, 1});
        }
      }
    }
    vp_split(_vstats.vp_main);   // main 36-layer forward over the n drafts
    // Final norm + per-position lm_head (direct quantized, M=n) + the verifier's
    // per-position DECISION -> vamax[k] (the token after drafts[0..k]). Greedy:
    // argmax. Speculative sampling: a token sampled from P at slot q_offset+k+1,
    // seeded by that ABSOLUTE slot (q_offset+k+1 - seed_slot0) so it is
    // byte-identical to decode_pipelined's per-step seed -- every committed
    // token is then the verifier's sample from the right conditional P, i.e.
    // exact autoregressive sampling; the drafts only gate how many land/round.
    rms(x, 0, _final_ln, hn, 0, n, H);
    if (hidden_only) {
      vo->hidden_rows(enc, hn);
    } else {   // the model's own head (closed before the commit)
    _vs_head = true;
    if (_kquant) {
      // Tied q6_K lm_head (the embed table doubles as the head): ONE batched
      // q6_K GEMV reads the [vocab, H] table once for all n positions (vs n
      // re-reads of the huge table, or a ~1 GB fused dequant of it).
      kqmv_batch_(enc, lm_head_kqt_(), lm_head_kq_(), hn, vlogits, H,
                  c.vocab, n, c.vocab, 0);
    } else if (_dense_embed) {
      dense_gemm_(enc, _tied ? _embed_w : _lm_w, hn, vlogits, H, c.vocab, n);
    } else if (uni && (_tied ? _embed_bits : _lm_bits) == c.quant_bits) {
      qmm_auto_(enc, n, _tied ? _embed_w : _lm_w, _tied ? _embed_s : _lm_s,
                _tied ? _embed_b : _lm_b, hn, vlogits, H, c.vocab);
    } else {
      const int lb = _tied ? _embed_bits : _lm_bits;
      vqmm_(enc, n, _tied ? _embed_w : _lm_w, _tied ? _embed_s : _lm_s,
            _tied ? _embed_b : _lm_b, lb, hn, vlogits, H, c.vocab);
    }
    _vs_head = false;
    if (_row_hash_on) {   // set_row_hashes: before the MTP head reuses it
      const int cnt = n * c.vocab, zero = 0;
      if (_row_hash_buf.byte_size() < (std::size_t)cnt * 2) {
        _row_hash_buf = _mc->make_shared_buffer((std::size_t)cnt * 2);
      }
      enc.set_function(_fn_copy);
      enc.set_buffer(0, vlogits); enc.set_buffer(1, _row_hash_buf);
      enc.set_constant(2, zero); enc.set_constant(3, cnt);
      enc.dispatch({(unsigned)cnt, 1, 1}, {256, 1, 1});
    }
    // lc_mode keeps vamax = ARGMAX (the MTP drafting context); the committed
    // token is chosen by mtp_decode's Leviathan-Chen step from _lc_vlogits.
    const bool vsample = !sp.greedy && !vsample_ws.empty()
                         && !vseen_p->empty() && !lc_mode;
    if (lc_mode) {   // stash the verifier logits before the MTP head reuses them
      enc.set_function(_fn_copy);
      enc.set_buffer(0, vlogits); enc.set_buffer(1, _lc_vlogits);
      const int zero = 0, cnt = n * c.vocab;
      enc.set_constant(2, zero); enc.set_constant(3, cnt);
      enc.dispatch({(unsigned)cnt, 1, 1}, {256, 1, 1});
    }
    for (int k = 0; k < n && !vskip_(kVsSample); ++k) {
      const std::size_t vamax_off = (std::size_t)k * sizeof(std::int32_t);
      const std::size_t vlog_off = (std::size_t)k * c.vocab * 2;
      if (!vsample) {
        encode_argmax_(enc, vlogits, vlog_off, vamax, vamax_off, c.vocab);
      } else {
        const std::uint32_t step_seed = (std::uint32_t)(
            sp.seed + 0x9e3779b9ull *
                          (std::uint64_t)(q_offset + k + 1 - seed_slot0));
        encode_sample_core_(enc, vlogits, vlog_off, vamax, vamax_off,
                            vsample_ws, (std::size_t)k * c.vocab * 2,
                            *vseen_p, (std::size_t)k * vseen_stride, sp,
                            step_seed, c.vocab);
      }
    }

    // final norm + verifier lm_head + per-pos decision
    vp_split(_vstats.vp_vhead);
    // ---- Fused MTP head (the "verify is a decode step that drafts") ----
    // At each position i: combined = fc_e@norm_e(embed(P_i)) + fc_h@norm_h(H_i),
    // one full-attn MTP layer (its own KV), then argmax(lm_head(mtp.norm(.))) =
    // the next-next-token draft. Runs in THIS command buffer on the on-GPU main
    // preds (vamax) + hiddens (x) -- no separate draft forward.
    if (run_mtp) {
      // The MTP head conditions on the POST-final-norm hidden, matching the
      // reference contract (base_hidden_variant=post_norm / mtp_hidden_variant=
      // post_norm): depth-1 from model.norm(main hidden), depth-2 from
      // mtp.norm(prev MTP hidden) -- NOT the pre-norm residual stream. Feeding
      // the pre-norm hidden mis-conditions the trained head and tanks draft
      // acceptance (~0.58 vs ~0.92 measured) while staying invisible to the
      // token-exact tests (the verifier-corrected output is independent of the
      // draft). VPIPE_MTP_PRENORM_HIDDEN reverts to the old pre-norm feed for
      // an A/B.
      const bool mtp_prenorm =
          std::getenv("VPIPE_MTP_PRENORM_HIDDEN") != nullptr;
      Layer& mly = _mtp.lyr;
      const int Nfqkv = qdo + 2 * kd;
      const SharedBuffer& mkp = *_mtp.ctx->kpool(0);
      const SharedBuffer& mvp = *_mtp.ctx->vpool(0);
      const int mpt = _mtp.ctx->page_tokens();
      // One MTP application over the n positions: combined = fc_e@norm_e(emb(
      // ids)) + fc_h@norm_h(hsrc); the full-attn MTP layer (MTP-ctx window at
      // slot_off / RoPE qpos); mtp.norm + shared lm_head + argmax -> the draft
      // (argmax_out). hidden_out gets the pre-final-norm MTP hidden, which the
      // depth-2 application chains from.
      auto mtp_step = [&](const SharedBuffer& ids, const SharedBuffer& hsrc,
                          int slot_off, int qpos, const SharedBuffer& hidden_out,
                          const SharedBuffer& argmax_out) {
        if (_kquant) {
          embed_q6k_(enc, ids, 0, emb_P, n);    // tied q6_K table
        } else if (_dense || _dense_embed) {
          // Dense f16 embed gather: embed_gather_f16(ids, table, out, H).
          enc.set_function(_fn_embed_dense);
          enc.set_buffer(0, ids); enc.set_buffer(1, _embed_w);
          enc.set_buffer(2, emb_P); enc.set_constant(3, H);
          enc.dispatch({(unsigned)H, (unsigned)n, 1}, {256, 1, 1});
        } else {
          enc.set_function(_fn_embed);
          enc.set_buffer(0, ids);
          enc.set_buffer(1, _embed_w); enc.set_buffer(2, _embed_s);
          enc.set_buffer(3, _embed_b); enc.set_buffer(4, emb_P);
          enc.set_constant(5, H);
          enc.dispatch({(unsigned)H, (unsigned)n, 1}, {256, 1, 1});
        }
        rms(emb_P, 0, _mtp.prenorm_e, mnorm_e, 0, n, H);
        rms(hsrc, 0, _mtp.prenorm_h, mnorm_h, 0, n, H);
        mtp_fc_(enc, n, mnorm_e, mnorm_h, hidden_out, mctmp);
        residual(hidden_out, mctmp, hidden_out, n * H);
        rms(hidden_out, 0, mly.in_ln, hn, 0, n, H);
        if (_kquant) {
          // q|k (kqk) + v (kqv) batched-GEMV into mqfull[n, Nfqkv].
          kqmv_batch_(enc, mly.kqk_t, mly.kqk, hn, mqfull, H, mly.kqk_n, n,
                      Nfqkv, 0);
          kqmv_batch_(enc, mly.kqv_t, mly.kqv, hn, mqfull, H, kd, n, Nfqkv,
                      mly.kqk_n);
        } else if (mly.qs.empty()) {
          // Dense f16: fused q|k|v GEMM (M=n) -> mqfull[n, Nfqkv].
          dense_gemm_(enc, mly.qw, hn, mqfull, H, Nfqkv, n);
        } else {
          vqmm_(enc, n, mly.qw, mly.qs, mly.qb, mly.q_bits, hn, mqfull, H,
                Nfqkv);
        }
        hslice(mqfull, q3, n * Hq, 2 * D, D, 0, Hq, Nfqkv);
        hslice(mqfull, gate3, n * Hq, 2 * D, D, D, Hq, Nfqkv);
        hslice(mqfull, kbuf, n, Nfqkv, kd, qdo, 0, 0);
        hslice(mqfull, vbuf, n, Nfqkv, kd, qdo + kd, 0, 0);
        rms(q3, 0, mly.q_norm, q3, 0, n * Hq, D);
        rms(kbuf, 0, mly.k_norm, kbuf, 0, n * Hkv, D);
        transpose(q3, qt, n, Hq);
        transpose(kbuf, kt, n, Hkv);
        transpose(vbuf, vt, n, Hkv);
        for (int two = 0; two < 2; ++two) {     // RoPE q, then k, at qpos
          enc.set_function(_fn_rope_partial);
          enc.set_buffer(0, two == 0 ? qt : kt);
          enc.set_buffer(1, _inv_freq);
          enc.set_constant(2, two == 0 ? Hq : Hkv); enc.set_constant(3, n);
          enc.set_constant(4, D); enc.set_constant(5, c.rotary_dim);
          enc.set_constant(6, qpos);
          enc.dispatch({(unsigned)(c.rotary_dim / 2), (unsigned)n,
                        (unsigned)(two == 0 ? Hq : Hkv)},
                       {(unsigned)(c.rotary_dim / 2), 1, 1});
        }
        for (int two = 0; two < 2; ++two) {     // KV write k, then v, at slot
          enc.set_function(_fn_kv_write_paged);
          enc.set_buffer(0, two == 0 ? kt : vt);
          enc.set_buffer(1, two == 0 ? mkp : mvp, m_page_off);
          enc.set_constant(2, mpt); enc.set_constant(3, D);
          enc.set_constant(4, n); enc.set_constant(5, 0);
          enc.set_constant(6, mslot.slot_offset + slot_off);
          enc.dispatch({(unsigned)D, (unsigned)n, (unsigned)Hkv},
                       {(unsigned)D, 1, 1});
        }
        // The head's attention over its own KV (the prompt it was seeded
        // with and the decode so far): the flash-decode GQA rows -- the
        // keys split across simdgroups, each split's partials merged --
        // where they load. The scalar kernel, one simdgroup per (head,
        // row) walking every key, cost ~2 ms an application over a 1k
        // prefix on the M4 Pro, as much as the head's lm_head, and grows
        // with the context. A draft is verified, so either serves.
        // VPIPE_MTP_HEAD_SCALAR=1 is the A/B.
        static const bool head_scalar =
            std::getenv("VPIPE_MTP_HEAD_SCALAR") != nullptr;
        if (!head_scalar && _gqa_attn && D % 128 == 0 && D <= 256 &&
            _fn_sdpa_gqa_vec.valid() && _fn_sdpa_gqa_merge.valid()) {
          const int rsp = kVerifyRowsAttnSplits;
          const int sp = std::clamp(gqa_split_for(qpos + n - 1), 1, rsp);
          const SharedBuffer& ro = pbuf(42, (std::size_t)Hq * rsp * D, 4);
          const SharedBuffer& rm = pbuf(43, (std::size_t)Hq * rsp, 4);
          const SharedBuffer& rl = pbuf(44, (std::size_t)Hq * rsp, 4);
          transpose(qt, at, Hq, n);             // [n, Hq, D]
          enc.set_function(_fn_sdpa_gqa_vec);
          enc.set_buffer(0, at); enc.set_buffer(1, mkp);
          enc.set_buffer(2, mvp); enc.set_buffer(3, ro);
          enc.set_buffer(4, rm); enc.set_buffer(5, rl);
          enc.set_constant(6, scale); enc.set_constant(7, D);
          enc.set_constant(8, Hq); enc.set_constant(9, Hkv);
          enc.set_constant(10, qpos);
          enc.set_constant(11, mpt); enc.set_constant(12, m_npages);
          enc.set_buffer(13, _mtp.pgt); enc.set_constant(14, sp);
          // grid in threads: a threadgroup a (kv head, split, row)
          enc.dispatch({32, (unsigned)Hq, (unsigned)(sp * n)},
                       {32, (unsigned)(Hq / Hkv), 1});
          const int heads = n * Hq;
          enc.set_function(_fn_sdpa_gqa_merge);
          enc.set_buffer(0, ro); enc.set_buffer(1, rm);
          enc.set_buffer(2, rl); enc.set_buffer(3, att);
          enc.set_constant(4, D); enc.set_constant(5, sp);
          enc.set_constant(6, heads);
          enc.dispatch({(unsigned)(heads * D), 1, 1}, {256, 1, 1});
        } else {
          enc.set_function(_fn_sdpa_paged);
          enc.set_buffer(0, qt); enc.set_buffer(1, mkp);
          enc.set_buffer(2, mvp); enc.set_buffer(3, at);
          enc.set_constant(4, scale); enc.set_constant(5, D);
          enc.set_constant(6, Hq); enc.set_constant(7, Hkv);
          enc.set_constant(8, n); enc.set_constant(9, qpos);
          enc.set_constant(10, mpt); enc.set_constant(11, m_npages);
          enc.set_buffer(12, _mtp.pgt);
          enc.dispatch({32, (unsigned)Hq, (unsigned)n}, {32, 1, 1});
          transpose(at, att, Hq, n);
        }
        enc.set_function(_fn_mul_sigmoid);
        enc.set_buffer(0, att); enc.set_buffer(1, gate3);
        enc.set_buffer(2, att); enc.set_constant(3, n * qd);
        enc.dispatch({(unsigned)(n * qd), 1, 1}, {256, 1, 1});
        if (_kquant) {
          kqmv_batch_(enc, mly.kqo_t, mly.kqo, att, ao, qd, H, n, H, 0);
        } else if (mly.os.empty()) {
          dense_gemm_(enc, mly.ow, att, ao, qd, H, n);   // dense f16 o_proj
        } else {
          vqmm_(enc, n, mly.ow, mly.os, mly.ob, mly.o_bits, att, ao, qd, H);
        }
        residual(hidden_out, ao, hidden_out, n * H);
        rms(hidden_out, 0, mly.post_ln, hn, 0, n, H);
        if (_kquant) {
          // gate/up batched-GEMV into sg/upb, SwiGLU, then down.
          kqmv_batch_(enc, mly.kqgate_t, mly.kqgate, hn, sg, H, ffn, n, ffn, 0);
          kqmv_batch_(enc, mly.kqup_t, mly.kqup, hn, upb, H, ffn, n, ffn, 0);
          enc.set_function(_fn_swiglu);
          enc.set_buffer(0, sg); enc.set_buffer(1, upb); enc.set_buffer(2, sg);
          enc.set_constant(3, n * ffn);
          enc.dispatch({(unsigned)(n * ffn), 1, 1}, {256, 1, 1});
          kqmv_batch_(enc, mly.kqdown_t, mly.kqdown, sg, ao, ffn, H, n, H, 0);
        } else if (mly.gus.empty()) {
          // Dense f16: gate/up are DE-FUSED (guw/uw) -> two GEMMs + plain
          // SwiGLU, then down GEMM. Mirrors the backbone dense MLP.
          dense_gemm_(enc, mly.guw, hn, sg, H, ffn, n);
          dense_gemm_(enc, mly.uw, hn, upb, H, ffn, n);
          enc.set_function(_fn_swiglu);
          enc.set_buffer(0, sg); enc.set_buffer(1, upb); enc.set_buffer(2, sg);
          enc.set_constant(3, n * ffn);
          enc.dispatch({(unsigned)(n * ffn), 1, 1}, {256, 1, 1});
          dense_gemm_(enc, mly.dw, sg, ao, ffn, H, n);
        } else if (mly.mlp_fused) {
          // 4-bit interleaved gate/up SwiGLU via the size-adaptive path: at the
          // small M of a verify it picks the batched-GEMV swiglu (weight read
          // once across rows) instead of steel (~3x slower; run 1-2x/round).
          qmm_auto_swiglu_(enc, n, mly.guw, mly.gus, mly.gub, hn, sg, H,
                           2 * ffn);
          vqmm_(enc, n, mly.dw, mly.ds, mly.db, mly.down_bits, sg, ao, ffn, H);
        } else {
          // 8-bit head (no fused w8 swiglu): de-fused gate/up GEMVs + plain
          // SwiGLU, then down -- each at its own bits. Mirrors the kquant path.
          vqmm_(enc, n, mly.guw, mly.gus, mly.gub, mly.gate_bits, hn, sg, H,
                ffn);
          vqmm_(enc, n, mly.uw, mly.us, mly.ub, mly.up_bits, hn, upb, H, ffn);
          enc.set_function(_fn_swiglu);
          enc.set_buffer(0, sg); enc.set_buffer(1, upb); enc.set_buffer(2, sg);
          enc.set_constant(3, n * ffn);
          enc.dispatch({(unsigned)(n * ffn), 1, 1}, {256, 1, 1});
          vqmm_(enc, n, mly.dw, mly.ds, mly.db, mly.down_bits, sg, ao, ffn, H);
        }
        residual(hidden_out, ao, hidden_out, n * H);
        rms(hidden_out, 0, _mtp.final_norm, hn, 0, n, H);
        if (_kquant) {
          kqmv_batch_(enc, lm_head_kqt_(), lm_head_kq_(), hn, vlogits, H,
                      c.vocab, n, c.vocab, 0);
        } else if (_mtp.draft_head) {
          // 4-bit DRAFT head: half the vocab-matrix bandwidth of the 8-bit
          // verifier head. Draft-only -> verify-corrected, output stays exact.
          vqmm_(enc, n, _mtp.dlm_w, _mtp.dlm_s, _mtp.dlm_b, 4, hn, vlogits, H,
                c.vocab);
        } else if (_dense || _dense_embed) {
          // Dense f16 shared lm_head (tied embed or separate lm_w), M=n GEMM.
          dense_gemm_(enc, _tied ? _embed_w : _lm_w, hn, vlogits, H,
                    c.vocab, n);
        } else {
          const int mlb = _tied ? _embed_bits : _lm_bits;
          vqmm_(enc, n, _tied ? _embed_w : _lm_w, _tied ? _embed_s : _lm_s,
                _tied ? _embed_b : _lm_b, mlb, hn, vlogits, H, c.vocab);
        }
        for (int k = 0; k < n; ++k) {
          encode_argmax_(enc, vlogits, (std::size_t)k * c.vocab * 2,
                         argmax_out, (std::size_t)k * sizeof(std::int32_t),
                         c.vocab);
        }
        // Chain the POST-final-norm MTP hidden (mtp.norm output, now in hn) so
        // a depth-2 step conditions on post_norm, not the pre-norm residual.
        if (!mtp_prenorm) {
          enc.set_function(_fn_copy);
          enc.set_buffer(0, hn); enc.set_buffer(1, hidden_out);
          const int zc = 0, cc = n * H;
          enc.set_constant(2, zc); enc.set_constant(3, cc);
          enc.dispatch({(unsigned)cc, 1, 1}, {256, 1, 1});
        }
      };
      // depth-1: from the main hidden + emb(main pred). depth-2: chain from the
      // depth-1 MTP hidden + emb(depth-1 draft), into the SECOND ctx window.
      // Conditioning on the chained ARGMAX (not the candidate token) is what
      // gives good drafts here: the boundary's next token is the main model's
      // prediction, which lies past the candidate window -- conditioning on a
      // candidate instead collapsed acceptance to ~0 (measured). This argmax
      // dependency is also why the MTP output heads can't be batched.
      auto lc_stash = [&](const SharedBuffer& dst) {   // vlogits -> dst (q)
        enc.set_function(_fn_copy);
        enc.set_buffer(0, vlogits); enc.set_buffer(1, dst);
        const int zero = 0, cnt = n * c.vocab;
        enc.set_constant(2, zero); enc.set_constant(3, cnt);
        enc.dispatch({(unsigned)cnt, 1, 1}, {256, 1, 1});
      };
      // depth-1 hidden = model.norm(main hidden) (post_norm), not the pre-norm
      // residual x. mhs holds it; the verifier's hn (= _final_ln(x)) is reused
      // as scratch inside mtp_step, so compute a dedicated copy here.
      if (!mtp_prenorm) { rms(x, 0, _final_ln, mhs, 0, n, H); }
      // mtp_cond (teacher-forcing) overrides the conditioning token: condition
      // the head on a caller-supplied token instead of the verifier's argmax.
      mtp_step(mtp_cond ? *mtp_cond : vamax, mtp_prenorm ? x : mhs, 0,
               mslot.position, mcomb, mvamax);
      if (lc_mode) { lc_stash(_lc_mlogits); }   // q1 (1st MTP application)
      if (run_mtp2) {
        mtp_step(mvamax, mcomb, n, mslot.position + n, mcomb2, mvamax2);
        if (lc_mode) { lc_stash(_lc_mlogits2); }   // q2 (chained 2nd)
      }
      if (run_mtp3) {   // the third, into a THIRD window
        mtp_step(mvamax2, mcomb2, 2 * n, mslot.position + 2 * n, mcomb3,
                 mvamax3);
      }
      // Lever (b): fold the L-C step into THIS command buffer (one commit per
      // round, not a second stream + sync). The verifier p (_lc_vlogits) and
      // drafter q1/q2 (_lc_mlogits/_lc_mlogits2) are now stashed; the caller's
      // pre_commit encodes lc_accept/lc_sample reading them, so the commit below
      // covers the whole round's GPU work and the host reads only token ids.
      if (pre_commit) { pre_commit(enc); }
    }
    }   // !hidden_only
  }
  const auto t_v2 = vclk::now();
  stream.commit().wait();
  if (_row_hash_on && !_row_hash_buf.empty()) {
    const auto* r = static_cast<const unsigned char*>(_row_hash_buf.contents());
    const std::size_t rb = (std::size_t)c.vocab * 2;
    for (int k = 0; k < n; ++k) {
      note_row_hash_(cid, q_offset + k, r + (std::size_t)k * rb, rb);
    }
  }
  {
    const auto t_v3 = vclk::now();
    auto ms = [](vclk::duration d) {
      return std::chrono::duration<double, std::milli>(d).count();
    };
    _vstats.alloc += ms(t_v1 - t_v0);
    _vstats.enc += ms(t_v2 - t_v1);
    _vstats.wait += ms(t_v3 - t_v2);
    ++_vstats.n;
    static const bool marks = [] {
      const char* e = std::getenv("VPIPE_MC_GPU_TIME");
      return e != nullptr && std::atoi(e) >= 2;
    }();
    if (marks) {
      const double now = metal_compute::CommandStream::host_seconds();
      auto& mk = _vstats.marks;
      if (mk.size() >= VerifyStats::kMaxMarks) {   // the newest half kept
        mk.erase(mk.begin(), mk.begin() + (std::ptrdiff_t)(mk.size() / 2));
      }
      mk.emplace_back(
          now - std::chrono::duration<double>(t_v3 - t_v0).count(), now);
    }
  }
  if (vprof) {   // last segment: the fused MTP head (1x depth-1, 2x depth-2)
    _vstats.vp_mtp += std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_phase).count();
    ++_vstats.vp_n;
  }
  if (hidden_only) {
    if (preds != nullptr) { preds->clear(); }
    return true;
  }
  preds->resize((std::size_t)n);
  const auto* a = static_cast<const std::int32_t*>(vamax.contents());
  for (int k = 0; k < n; ++k) { (*preds)[(std::size_t)k] = a[k]; }
  if (verify_skip_mask_() != 0) {
    for (auto& t : *preds) {
      if (t < 0 || t >= c.vocab) { t = 0; }
    }
  }
  if (run_mtp) {
    mtp_preds->resize((std::size_t)n);
    const auto* mp = static_cast<const std::int32_t*>(mvamax.contents());
    for (int k = 0; k < n; ++k) { (*mtp_preds)[(std::size_t)k] = mp[k]; }
  }
  if (run_mtp2) {
    mtp_preds2->resize((std::size_t)n);
    const auto* mp = static_cast<const std::int32_t*>(mvamax2.contents());
    for (int k = 0; k < n; ++k) { (*mtp_preds2)[(std::size_t)k] = mp[k]; }
  }
  if (run_mtp3) {
    vo->mtp_preds3->resize((std::size_t)n);
    const auto* mp = static_cast<const std::int32_t*>(mvamax3.contents());
    for (int k = 0; k < n; ++k) { (*vo->mtp_preds3)[(std::size_t)k] = mp[k]; }
  }
  return true;
}

bool
MetalQwenModel::verify_rows_hidden(
    ContextId cid, const SharedBuffer& x, int n,
    const std::function<void(ComputeEncoder&)>& prologue,
    const std::function<void(ComputeEncoder&, const SharedBuffer&)>&
        hidden_rows)
{
  if (!_cfg.looped() || n < 1 || n > 8 || !hidden_rows) { return false; }
  VerifyOpts vo;
  vo.prologue = prologue;
  vo.hidden_rows = hidden_rows;
  return mtp_verify_chunk_(cid, x, n, nullptr, nullptr, nullptr, 0, {}, 0,
                           nullptr, false, /*gdn_ring=*/true, nullptr, {},
                           &vo);
}

void
MetalQwenModel::take_verify_profile(double ms[3], long* n)
{
  ms[0] = _vstats.vp_main;
  ms[1] = _vstats.vp_vhead;
  ms[2] = _vstats.vp_mtp;
  *n = _vstats.vp_n;
  _vstats.vp_main = _vstats.vp_vhead = _vstats.vp_mtp = 0.0;
  _vstats.vp_n = 0;
}

void
MetalQwenModel::gdn_replay_(ContextId cid, int keep, const GdnVerifyCache& gc)
{
  // Re-advance every linear layer's GDN recurrent state to S_keep using the
  // verify's cached conv/step inputs (the caller has already restored each
  // state to the round's S0 snapshot). Same kernels + same inputs as the
  // verify's first `keep` tokens -> bit-identical state. No attention /
  // projections / lm_head.
  if (keep <= 0 || gc.layers.empty()) { return; }
  const Config& c = _cfg;
  const int Cd = c.gdn_conv_dim, keyd = c.key_dim(), vald = c.value_dim();
  const int Hv = c.gdn_v_heads, Dv = c.gdn_v_dim;
  const int Hk = c.gdn_k_heads, Kc = c.gdn_conv_kernel;
  auto buf = [&](std::size_t e) { return _mc->make_shared_buffer(e * 2); };
  SharedBuffer convout = buf((std::size_t)keep * Cd);
  SharedBuffer ygdn = buf((std::size_t)keep * vald);
  const std::size_t kb_off = (std::size_t)keep * keyd * 2;
  const std::size_t vb_off = 2 * kb_off;
  const bool gdn4 =
      _fn_gdn_step_ndv4.valid() && (Dv % 4 == 0) && !_gdn_force_v1;
  metal_compute::CommandStream& stream = spec_stream_();
  {
    ComputeEncoder enc = stream.begin_compute();
    for (std::size_t gi = 0; gi < gc.layers.size(); ++gi) {
      const int L = gc.layers[gi];
      const Layer& ly = _layers[(std::size_t)L];
      const SharedBuffer* csb = _ctx->conv_state(cid, L);
      const SharedBuffer* ssb = _ctx->ssm_state(cid, L);
      if (csb == nullptr || ssb == nullptr) { continue; }
      enc.set_function(_fn_gdn_conv1d);
      enc.set_buffer(0, *csb); enc.set_buffer(1, gc.qkv[gi]);
      enc.set_buffer(2, ly.conv_w); enc.set_buffer(3, convout);
      enc.set_constant(4, keep); enc.set_constant(5, Cd);
      enc.set_constant(6, Kc); enc.set_constant(7, Cd);   // x_stride = Cd
      enc.set_constant(8, keyd); enc.set_buffer(9, *csb);
      enc.dispatch({(unsigned)Cd, 1, 1}, {256, 1, 1});
      encode_gdn_qk_norm_(enc, convout, 0, kb_off, keep * Hk);
      enc.set_function(gdn_step_fn_(gdn4));
      enc.set_buffer(0, convout, 0); enc.set_buffer(1, convout, kb_off);
      enc.set_buffer(2, convout, vb_off); enc.set_buffer(3, gc.gbuf[gi]);
      enc.set_buffer(4, gc.betabuf[gi]); enc.set_buffer(5, *ssb);
      enc.set_buffer(6, ygdn); enc.set_buffer(7, *ssb);
      enc.set_constant(8, keep);
      // strided GQA for a GGUF -- see _gdn_strided_v
      enc.set_constant(9, _gdn_strided_v ? -Hk : Hk);
      enc.set_constant(10, Hv);
      const unsigned gdn_dvy = gdn_step_ys_(gdn4, Dv);
      enc.dispatch({32, gdn_dvy, (unsigned)Hv}, {32, 4, 1});
    }
  }
  stream.commit().wait();
}

std::vector<float>
MetalQwenModel::embed_text(const std::vector<std::int32_t>& ids)
{
  std::vector<float> out;
  if (ids.empty()) { return out; }
  SharedBuffer e =
      _muxer->fetch_text(std::span<const std::int32_t>(ids.data(), ids.size()));
  if (e.empty()) { return out; }
  out.resize(ids.size() * (std::size_t)_cfg.hidden);
  read_elt_(e.contents(), out.data(), out.size(), _cfg.use_bf16);
  return out;
}

std::int32_t
MetalQwenModel::forward_argmax(std::int32_t token_id)
{
  // Prefer the in-stream fast path (embed gather + on-GPU argmax folded into
  // the decode command buffer -- no separate embed submit, no [vocab] host
  // pull); fall back to forward()+host argmax when unavailable.
  const std::int32_t r = decode_step_fast(_cid, token_id);
  if (r != std::numeric_limits<std::int32_t>::min()) { return r; }
  std::vector<float> l = forward(token_id);
  std::int32_t best = 0;
  float bv = l.empty() ? 0.0f : l[0];
  for (std::size_t i = 1; i < l.size(); ++i) {
    if (l[i] > bv) { bv = l[i]; best = (std::int32_t)i; }
  }
  return best;
}

bool
MetalQwenModel::decode_pipelined(
    ContextId cid, std::int32_t first_token, int n_steps,
    std::vector<std::int32_t>& out_ids, float temperature, float top_p,
    std::uint64_t seed)
{
  out_ids.clear();
  if (n_steps <= 0) { return true; }
  const bool embed_ok =
      _kquant ? (_embed_is_q6k || _kq_embed_dense) : _fn_embed.valid();
  if (!embed_ok || !_fn_argmax.valid() || !_fn_sample.valid()) {
    return false;
  }
  if (!ensure_decode_scratch_()) { return false; }
  const Config& c = _cfg;
  const int H = c.hidden;
  const bool greedy = (temperature <= 0.0f);

  // GPU-resident token chain (gen_ids[0]=seed; argmax/sample writes [s+1],
  // embed reads [s] -- the token never round-trips to the host).
  metal_compute::SharedBuffer gen_ids = _mc->make_shared_buffer(
      (std::size_t)(n_steps + 1) * sizeof(std::int32_t));
  if (gen_ids.empty()) { return false; }
  static_cast<std::int32_t*>(gen_ids.contents())[0] = first_token;

  // Per-step page-table slices for the full-attn layers (host fills all
  // ahead of GPU execution, so they must not alias). GDN conv/ssm state
  // is updated IN PLACE each step -- the event chain orders those writes.
  const int pt_stride = _ctx->max_pages() * 3;
  metal_compute::SharedBuffer pgt = _mc->make_shared_buffer(
      (std::size_t)n_steps * pt_stride * sizeof(std::int32_t));
  if (pgt.empty()) { return false; }

  // Top-p sampling scratch: [vocab] cached softmax weights + a (here
  // unused, rep=1/pres=0) seen-set the shared sampler kernel still binds.
  metal_compute::SharedBuffer sample_ws, seen_batch;
  int sample_iters = 16;
  if (!greedy) {
    sample_ws = _mc->make_shared_buffer((std::size_t)c.vocab * 2);
    seen_batch = _mc->make_shared_buffer((std::size_t)c.vocab);
    if (sample_ws.empty() || seen_batch.empty()) { return false; }
    std::memset(seen_batch.contents(), 0, (std::size_t)c.vocab);
    if (const char* e = std::getenv("VPIPE_SAMPLE_ITERS")) {
      sample_iters = std::atoi(e);
      if (sample_iters < 1) { sample_iters = 1; }
    }
  }
  GpuSamplerParams bsp;          // batch path: plain temperature + top-p
  bsp.greedy = greedy;
  bsp.temperature = temperature;
  bsp.top_p = top_p;
  bsp.seed = seed;
  bsp.n_iter = sample_iters;

  metal_compute::CommandStream stream = _mc->make_command_stream();
  metal_compute::Event ev = _mc->make_event();
  metal_compute::CommandStream::Fence last;

  for (int s = 0; s < n_steps; ++s) {
    ContextManager::AppendSlot slot = _ctx->append(cid, 1);
    if (!slot.valid()) { return false; }
    const int pos = slot.position;
    const std::size_t page_off =
        (std::size_t)slot.page_id.v * _ctx->page_stride_bytes();
    std::int32_t* pt_ptr = static_cast<std::int32_t*>(pgt.contents()) +
                           (std::size_t)s * pt_stride;
    const int n_pages = _ctx->fill_page_table(cid, pt_ptr);
    const std::size_t pt_off =
        (std::size_t)s * pt_stride * sizeof(std::int32_t);

    stream.encode_wait(ev, (std::uint64_t)s);
    {
      ComputeEncoder enc = stream.begin_compute();
      // Zero-copy embed: gather row gen_ids[s] -> _d_x in this command
      // buffer (no muxer command buffer + host memcpy).
      if (_kquant) {
        embed_q6k_(enc, gen_ids, (std::size_t)s, _d_x, 1);
      } else {
        enc.set_function(_fn_embed);
        enc.set_buffer(0, gen_ids, (std::size_t)s * sizeof(std::int32_t));
        enc.set_buffer(1, _embed_w);
        enc.set_buffer(2, _embed_s);
        enc.set_buffer(3, _embed_b);
        enc.set_buffer(4, _d_x);
        enc.set_constant(5, H);
        enc.dispatch({(unsigned)H, 1, 1}, {256, 1, 1});
        if (_prism) { prism_rows_(enc, _d_x, 0, _d_x, 0, 1, H, true); }
      }

      // Text decode: rope position == KV slot position.
      encode_decode_step_(enc, cid, pos, pos, page_off, n_pages, slot, pgt,
                          pt_off);

      // Next token -> gen_ids[s+1], on-GPU (greedy argmax or temp+top-p).
      const std::uint32_t step_seed =
          (std::uint32_t)(seed + 0x9e3779b9ull * (std::uint64_t)(s + 1));
      encode_sample_(enc, _d_logits, gen_ids,
                     (std::size_t)(s + 1) * sizeof(std::int32_t), bsp,
                     step_seed, sample_ws, seen_batch);
    }
    stream.encode_signal(ev, (std::uint64_t)(s + 1));
    last = stream.commit();
  }
  last.wait();
  out_ids.resize(n_steps);
  const auto* g = static_cast<const std::int32_t*>(gen_ids.contents());
  for (int s = 0; s < n_steps; ++s) { out_ids[s] = g[s + 1]; }
  return true;
}

bool
MetalQwenModel::ensure_sampler_scratch_()
{
  if (_smp_scratch_ready) { return true; }
  // [2*kArgmaxM] f32 (val,idx) partials for the two-stage argmax.
  _d_argmax_part =
      _mc->make_shared_buffer((std::size_t)2 * kArgmaxM * sizeof(float));
  // Histogram-sampler scratch (multi-tg sample_*_f16). Sizes derive from
  // kSampM (stage-1 tgs) and kSampB (bins); kSampB MUST match the .metal value.
  _d_smp_maxpart =
      _mc->make_shared_buffer((std::size_t)kSampM * sizeof(float));
  _d_smp_hpart = _mc->make_shared_buffer(
      (std::size_t)kSampM * (2 * kSampB + 1) * sizeof(float));
  _d_smp_hist =
      _mc->make_shared_buffer((std::size_t)(2 * kSampB + 1) * sizeof(float));
  _d_smp_maxl = _mc->make_shared_buffer(sizeof(float));
  _d_smp_wt   = _mc->make_shared_buffer(sizeof(float));
  _d_smp_pickpart =
      _mc->make_shared_buffer((std::size_t)2 * kSampM * sizeof(float));
  _smp_scratch_ready = !_d_argmax_part.empty() && !_d_smp_hpart.empty();
  return _smp_scratch_ready;
}

// Two-stage parallel argmax over logits[logits_off..] -> out[out_off].
// VPIPE_QWEN_ARGMAX1=1 forces the single-tg argmax (A/B). Token/bit-exact.
void
MetalQwenModel::encode_argmax_(metal_compute::ComputeEncoder& enc,
                               const metal_compute::SharedBuffer& logits,
                               std::size_t logits_off,
                               const metal_compute::SharedBuffer& out,
                               std::size_t out_off, int vocab)
{
  static const bool kForce1 = std::getenv("VPIPE_QWEN_ARGMAX1") != nullptr;
  if (!kForce1 && _fn_argmax_partial.valid() && _fn_argmax_combine.valid()
      && ensure_sampler_scratch_()) {
    enc.set_function(_fn_argmax_partial);
    enc.set_buffer(0, logits, logits_off);
    enc.set_buffer(1, _d_argmax_part);
    enc.set_constant(2, vocab);
    enc.set_constant(3, kArgmaxM);
    enc.dispatch({(unsigned)(256 * kArgmaxM), 1, 1}, {256, 1, 1});
    enc.set_function(_fn_argmax_combine);
    enc.set_buffer(0, _d_argmax_part);
    enc.set_buffer(1, out, out_off);
    enc.set_constant(2, kArgmaxM);
    enc.dispatch({256, 1, 1}, {256, 1, 1});
  } else {
    enc.set_function(_fn_argmax);
    enc.set_buffer(0, logits, logits_off);
    enc.set_buffer(1, out, out_off);
    enc.set_constant(2, vocab);
    enc.dispatch({256, 1, 1}, {256, 1, 1});
  }
}

// Histogram multi-tg sampler over logits[logits_off..] -> out[out_off],
// updating seen[seen_off..]. VPIPE_QWEN_SAMPLE1=1 (or missing kernels/scratch)
// falls back to the single-tg _fn_sample. Deterministic (integer-atomic hist).
void
MetalQwenModel::encode_sample_core_(
    metal_compute::ComputeEncoder& enc,
    const metal_compute::SharedBuffer& logits, std::size_t logits_off,
    const metal_compute::SharedBuffer& out, std::size_t out_off,
    const metal_compute::SharedBuffer& sample_ws, std::size_t ws_off,
    const metal_compute::SharedBuffer& seen, std::size_t seen_off,
    const GpuSamplerParams& sp, std::uint32_t step_seed, int vocab)
{
  static const bool kForce1 = std::getenv("VPIPE_QWEN_SAMPLE1") != nullptr;
  const bool hist_ok =
      _fn_smp_max_partial.valid() && _fn_smp_max_combine.valid() &&
      _fn_smp_zhist_partial.valid() && _fn_smp_zhist_combine.valid() &&
      _fn_smp_thresh.valid() && _fn_smp_pick_partial.valid() &&
      _fn_smp_pick_combine.valid() && ensure_sampler_scratch_();
  if (kForce1 || !hist_ok) {
    enc.set_function(_fn_sample);
    enc.set_buffer(0, logits, logits_off);
    enc.set_buffer(1, out, out_off);
    enc.set_constant(2, vocab);
    enc.set_constant(3, sp.temperature);
    enc.set_constant(4, sp.top_p);
    enc.set_constant(5, step_seed);
    enc.set_buffer(6, sample_ws, ws_off);
    enc.set_constant(7, sp.n_iter);
    enc.set_constant(8, sp.repetition_penalty);
    enc.set_constant(9, sp.presence_penalty);
    enc.set_constant(10, sp.top_k);
    enc.set_constant(11, sp.min_p);
    enc.set_buffer(12, seen, seen_off);
    enc.dispatch({256, 1, 1}, {256, 1, 1});
    return;
  }
  const int M = kSampM;
  const float rep = sp.repetition_penalty, pres = sp.presence_penalty;
  // Pass A: max of penalised eff (partial -> combine).
  enc.set_function(_fn_smp_max_partial);
  enc.set_buffer(0, logits, logits_off);
  enc.set_buffer(1, _d_smp_maxpart);
  enc.set_constant(2, vocab);
  enc.set_constant(3, M);
  enc.set_constant(4, rep);
  enc.set_constant(5, pres);
  enc.set_buffer(6, seen, seen_off);
  enc.dispatch({(unsigned)(256 * M), 1, 1}, {256, 1, 1});
  enc.set_function(_fn_smp_max_combine);
  enc.set_buffer(0, _d_smp_maxpart);
  enc.set_buffer(1, _d_smp_maxl);
  enc.set_constant(2, M);
  enc.dispatch({256, 1, 1}, {256, 1, 1});
  // Pass B: ws + partial Z + per-tg histogram, then combine.
  enc.set_function(_fn_smp_zhist_partial);
  enc.set_buffer(0, logits, logits_off);
  enc.set_buffer(1, sample_ws, ws_off);
  enc.set_buffer(2, _d_smp_hpart);
  enc.set_constant(3, vocab);
  enc.set_constant(4, M);
  enc.set_constant(5, sp.temperature);
  enc.set_constant(6, rep);
  enc.set_constant(7, pres);
  enc.set_buffer(8, seen, seen_off);
  enc.set_buffer(9, _d_smp_maxl);
  enc.dispatch({(unsigned)(256 * M), 1, 1}, {256, 1, 1});
  enc.set_function(_fn_smp_zhist_combine);
  enc.set_buffer(0, _d_smp_hpart);
  enc.set_buffer(1, _d_smp_hist);
  enc.set_constant(2, M);
  enc.dispatch({256, 1, 1}, {256, 1, 1});
  // Threshold scan over the bins (single tg, cheap).
  enc.set_function(_fn_smp_thresh);
  enc.set_buffer(0, _d_smp_hist);
  enc.set_buffer(1, _d_smp_wt);
  enc.set_constant(2, sp.top_p);
  enc.set_constant(3, sp.top_k);
  enc.set_constant(4, sp.min_p);
  enc.set_constant(5, vocab);
  enc.dispatch({256, 1, 1}, {256, 1, 1});
  // Pass C: Gumbel-max pick over the nucleus (partial -> combine, sets seen).
  enc.set_function(_fn_smp_pick_partial);
  enc.set_buffer(0, logits, logits_off);
  enc.set_buffer(1, sample_ws, ws_off);
  enc.set_buffer(2, _d_smp_pickpart);
  enc.set_constant(3, vocab);
  enc.set_constant(4, M);
  enc.set_constant(5, sp.temperature);
  enc.set_constant(6, step_seed);
  enc.set_constant(7, rep);
  enc.set_constant(8, pres);
  enc.set_buffer(9, seen, seen_off);
  enc.set_buffer(10, _d_smp_wt);
  enc.dispatch({(unsigned)(256 * M), 1, 1}, {256, 1, 1});
  enc.set_function(_fn_smp_pick_combine);
  enc.set_buffer(0, _d_smp_pickpart);
  enc.set_buffer(1, out, out_off);
  enc.set_constant(2, M);
  enc.set_buffer(3, seen, seen_off);
  enc.dispatch({256, 1, 1}, {256, 1, 1});
}

void
MetalQwenModel::encode_sample_(
    metal_compute::ComputeEncoder& enc,
    const metal_compute::SharedBuffer& logits,
    const metal_compute::SharedBuffer& out_id, std::size_t out_off,
    const GpuSamplerParams& sp, std::uint32_t step_seed,
    const metal_compute::SharedBuffer& sample_ws,
    const metal_compute::SharedBuffer& seen)
{
  if (sp.greedy) {
    encode_argmax_(enc, logits, 0, out_id, out_off, _cfg.vocab);
  } else {
    encode_sample_core_(enc, logits, 0, out_id, out_off, sample_ws, 0,
                        seen, 0, sp, step_seed, _cfg.vocab);
  }
}

bool
MetalQwenModel::pdecode_begin(ContextId cid, std::int32_t first_token,
                              std::span<const std::int32_t> prompt,
                              const GpuSamplerParams& sp, int max_tokens,
                              int rope_first)
{
  const bool embed_ok =
      _kquant ? (_embed_is_q6k || _kq_embed_dense) : _fn_embed.valid();
  if (!embed_ok || !_fn_argmax.valid() ||
      (!sp.greedy && !_fn_sample.valid())) {
    return false;
  }
  if (!ensure_decode_scratch_()) { return false; }
  if (max_tokens < 1) { max_tokens = 1; }

  PDecode& pd = _pdec[cid.v];
  pd = PDecode{};                 // reset any stale session for this cid
  pd.cid = cid;
  pd.sp = sp;
  pd.produced = 1;                // gen_ids[0] = first_token
  pd.committed = 1;               // next forward writes gen_ids[1]
  // Default depth-1 (no run-ahead). The GDN ssm/conv ring makes depth>=2
  // CORRECT (token-exact + rollback-safe), but measured depth-2 ~= depth-1 for
  // Qwen3.5-4B: its CPU-encode bubble (~0.26ms) is tiny vs the ~21ms/token GPU
  // decode, so run-ahead has almost nothing to hide (unlike gemma-e4b's
  // +3.6%). Keeping depth-1 avoids the ~96MB ssm shadow alloc for no gain.
  // VPIPE_QWEN_PDECODE_DEPTH=2 opts in (lower variance; MTP foundation).
  pd.depth = 1;
  if (const char* e = std::getenv("VPIPE_QWEN_PDECODE_DEPTH");
      e != nullptr && !_cfg.hc()) {
    pd.depth = std::max(1, std::min(4, std::atoi(e)));
  }
  pd.cap = max_tokens + 1 + pd.depth;
  // mROPE anchor: the first decode token lands at KV slot seq_len with
  // rotary position `rope_first` (-1 => sequential, rope == KV slot).
  pd.rope_base = rope_first;
  pd.kv_base = _ctx->seq_len_of(cid);

  pd.gen_ids = _mc->make_shared_buffer(
      (std::size_t)pd.cap * sizeof(std::int32_t));
  const int pt_stride = _ctx->max_pages() * 3;
  pd.pgt = _mc->make_shared_buffer(
      (std::size_t)pt_stride * sizeof(std::int32_t));
  if (pd.gen_ids.empty() || pd.pgt.empty()) { _pdec.erase(cid.v); return false; }
  static_cast<std::int32_t*>(pd.gen_ids.contents())[0] = first_token;

  if (!sp.greedy) {
    pd.sample_ws = _mc->make_shared_buffer((std::size_t)_cfg.vocab * 2);
    pd.seen = _mc->make_shared_buffer((std::size_t)_cfg.vocab);   // uint8
    if (pd.sample_ws.empty() || pd.seen.empty()) {
      _pdec.erase(cid.v); return false;
    }
    // Prime the penalty seen-set with the prompt tokens + first id.
    std::memset(pd.seen.contents(), 0, (std::size_t)_cfg.vocab);
    auto* sb = static_cast<std::uint8_t*>(pd.seen.contents());
    for (std::int32_t t : prompt) {
      if (t >= 0 && t < _cfg.vocab) { sb[t] = 1; }
    }
    if (first_token >= 0 && first_token < _cfg.vocab) { sb[first_token] = 1; }
  }

  pd.stream = _mc->make_command_stream();
  pd.ev = _mc->make_event();

  // Arm the GDN recurrent-state run-ahead ring for depth>1 (no-op on a dense
  // model with no GDN layers, or when depth==1). If the shadow alloc fails,
  // fall back to depth-1 (no run-ahead) rather than abort decode. Done LAST so
  // there is no failure path after it that could leave the ring half-armed.
  if (!_ctx->gdn_ring_begin(cid, pd.depth)) { pd.depth = 1; }
  return true;
}

bool
MetalQwenModel::pdecode_commit(ContextId cid)
{
  auto it = _pdec.find(cid.v);
  if (it == _pdec.end()) { return false; }
  PDecode& pd = it->second;
  if ((int)pd.ring.size() >= pd.depth) { return false; }  // pipeline full
  const int in_idx = pd.committed - 1;
  const int out_idx = pd.committed;
  if (out_idx >= pd.cap) { return false; }

  if (_cfg.hc()) {
    // Hyper-connection model: one synchronous step (depth 1 -- the
    // previous step was drained, so its token is on the host), then the
    // same GPU sampler over its logits.
    const std::int32_t tok =
        static_cast<const std::int32_t*>(pd.gen_ids.contents())[in_idx];
    const int pos = _ctx->seq_len_of(cid);
    const int rp = pd.rope_base < 0 ? -1 : pd.rope_base + (pos - pd.kv_base);
    if (forward_hc_(cid, std::span<const std::int32_t>(&tok, 1), nullptr,
                    nullptr, nullptr, rp, nullptr).empty()) {
      return false;
    }
    const std::uint64_t s = pd.gpu_step;
    {
      ComputeEncoder enc = pd.stream.begin_compute();
      const std::uint32_t step_seed = (std::uint32_t)(
          pd.sp.seed + 0x9e3779b9ull * (std::uint64_t)(s + 1));
      encode_sample_(enc, _hc_logits, pd.gen_ids,
                     (std::size_t)out_idx * sizeof(std::int32_t), pd.sp,
                     step_seed, pd.sample_ws, pd.seen);
    }
    PDecode::InFlight f;
    f.fence = pd.stream.commit();
    f.idx = out_idx;
    pd.ring.push_back(std::move(f));
    pd.gpu_step = s + 1;
    pd.committed = out_idx + 1;
    return true;
  }

  ContextManager::AppendSlot slot = _ctx->append(cid, 1);
  if (!slot.valid()) { return false; }
  const int pos = slot.position;
  // Rotary position: sequential text decode (rope_base<0) uses the KV
  // slot; after a multimodal prefill rope advances from the mROPE anchor.
  const int rpos = (pd.rope_base < 0) ? pos
                                      : pd.rope_base + (pos - pd.kv_base);
  const std::size_t page_off =
      (std::size_t)slot.page_id.v * _ctx->page_stride_bytes();
  const int n_pages =
      _ctx->fill_page_table(cid, static_cast<std::int32_t*>(pd.pgt.contents()));

  const std::uint64_t s = pd.gpu_step;
  pd.stream.encode_wait(pd.ev, s);
  {
    ComputeEncoder enc = pd.stream.begin_compute();
    // In-stream embed gather of gen_ids[in_idx] -> _d_x.
    if (_kquant) {
      embed_q6k_(enc, pd.gen_ids, (std::size_t)in_idx, _d_x, 1);
    } else {
      enc.set_function(_fn_embed);
      enc.set_buffer(0, pd.gen_ids,
                     (std::size_t)in_idx * sizeof(std::int32_t));
      enc.set_buffer(1, _embed_w);
      enc.set_buffer(2, _embed_s);
      enc.set_buffer(3, _embed_b);
      enc.set_buffer(4, _d_x);
      enc.set_constant(5, _cfg.hidden);
      enc.dispatch({(unsigned)_cfg.hidden, 1, 1}, {256, 1, 1});
      if (_prism) {
        prism_rows_(enc, _d_x, 0, _d_x, 0, 1, _cfg.hidden, true);
      }
    }

    encode_decode_step_(enc, cid, pos, rpos, page_off, n_pages, slot, pd.pgt, 0);

    const std::uint32_t step_seed = (std::uint32_t)(
        pd.sp.seed + 0x9e3779b9ull * (std::uint64_t)(s + 1));
    encode_sample_(enc, _d_logits, pd.gen_ids,
                   (std::size_t)out_idx * sizeof(std::int32_t), pd.sp,
                   step_seed, pd.sample_ws, pd.seen);
  }
  pd.stream.encode_signal(pd.ev, s + 1);
  PDecode::InFlight f;
  f.fence = pd.stream.commit();
  f.idx = out_idx;
  pd.ring.push_back(std::move(f));
  pd.gpu_step = s + 1;
  pd.committed = out_idx + 1;
  // One GDN advance per committed forward: the slot this step WROTE becomes
  // the next commit's read slot. No-op when the ring is off (depth-1).
  _ctx->gdn_ring_advance(cid);
  return true;
}

std::int32_t
MetalQwenModel::pdecode_next(ContextId cid)
{
  auto it = _pdec.find(cid.v);
  if (it == _pdec.end()) { return -1; }
  PDecode& pd = it->second;
  if (pd.ring.empty()) { return -1; }
  PDecode::InFlight f = std::move(pd.ring.front());
  pd.ring.pop_front();
  f.fence.wait();
  const std::int32_t tok =
      static_cast<const std::int32_t*>(pd.gen_ids.contents())[f.idx];
  pd.produced = f.idx + 1;
  return tok;
}

void
MetalQwenModel::pdecode_end(ContextId cid)
{
  auto it = _pdec.find(cid.v);
  if (it == _pdec.end()) { return; }
  PDecode& pd = it->second;
  for (auto& f : pd.ring) { f.fence.wait(); }
  pd.ring.clear();
  // Discard a run-ahead speculative tail: roll the paged KV AND the GDN
  // recurrent (ssm/conv) ring back to the last drained token, matching the
  // synchronous loop (a stop token's forward is never committed). depth-1
  // has committed == produced -> spec 0 (no behavior change); gdn_ring_end
  // then restores the canonical GDN buffers and disarms the ring. All ring
  // fences are already waited above, so the end-time handle swap is safe.
  const int spec = pd.committed - pd.produced;
  if (spec > 0) { _ctx->kv_rollback(pd.cid, spec); }
  _ctx->gdn_ring_rollback(pd.cid, spec);
  _ctx->gdn_ring_end(pd.cid);
  _pdec.erase(it);
}

// ---------------------------------------------------------------------
// MTP speculative decode (MTP head FUSED into the verify + rollback).
// ---------------------------------------------------------------------
void
MetalQwenModel::mtp_ctx_reset_()
{
  if (!_mtp.ok) { return; }
  const int seq = _mtp.ctx->seq_len_of(_mtp.cid);
  if (seq > 0) { _mtp.ctx->kv_rollback(_mtp.cid, seq); }
}

int
MetalQwenModel::mtp_seed_prefix_(std::int32_t first_token)
{
  if (!_mtp.ok || !_mtp_persist || !_mtp_seed_enabled) { return 0; }
  if (!_mtp_prefix_valid || _mtp_prefix_len <= 0 || _mtp_prefix_h.empty()) {
    return 0;
  }
  // The prenorm-hidden diagnostic conditions the head on raw x, but the seed
  // captured POST-norm hiddens -> skip seeding on that (non-default) path.
  if (std::getenv("VPIPE_MTP_PRENORM_HIDDEN") != nullptr) { return 0; }
  const Config& c = _cfg;
  const int H = c.hidden, D = c.head_dim, Hq = c.n_heads, Hkv = c.n_kv_heads;
  const int qd = c.qd(), kd = c.kd();
  const int gate = c.attn_output_gate ? 1 : 0;
  const int qdo = gate ? 2 * qd : qd;
  const int Nfqkv = qdo + 2 * kd;
  const float eps = c.rms_eps;
  (void)Hq;
  // Seed the most-recent M prefix positions that fit the MTP page after leaving
  // a quarter of it to the decode (a partial seed keeps the tail; RoPE
  // attention is shift-invariant so a tail at slots 0.. preserves all relative
  // distances). Single page (page_tokens == max_seq), so one append + dispatch.
  // The decode past that room overflows the page, and the verify resets it.
  const int cap = _mtp.ctx->page_tokens();
  const int reserve = std::max(16, cap / 4);
  const int s = _mtp_prefix_len;
  int M = (s > cap - reserve) ? (cap - reserve) : s;
  if (M <= 0) { return 0; }
  const int tail0 = s - M;            // first prefix position seeded
  ContextManager::AppendSlot mslot = _mtp.ctx->append(_mtp.cid, M);
  if (!mslot.valid()) {
    const int seq = _mtp.ctx->seq_len_of(_mtp.cid);
    if (seq > 0) { _mtp.ctx->kv_rollback(_mtp.cid, seq); }
    mslot = _mtp.ctx->append(_mtp.cid, M);
    if (!mslot.valid()) { return 0; }
  }
  const std::size_t m_page_off =
      (std::size_t)mslot.page_id.v * _mtp.ctx->page_stride_bytes();
  const int mpt = _mtp.ctx->page_tokens();
  const SharedBuffer& mkp = *_mtp.ctx->kpool(0);
  const SharedBuffer& mvp = *_mtp.ctx->vpool(0);
  Layer& mly = _mtp.lyr;

  // Conditioning tokens: position (tail0 + i) conditions on the token at
  // (tail0 + i + 1); the last seeded position uses the decode's first token.
  SharedBuffer ids =
      _mc->make_shared_buffer((std::size_t)M * sizeof(std::int32_t));
  if (ids.empty()) { return 0; }
  auto* idp = static_cast<std::int32_t*>(ids.contents());
  for (int i = 0; i < M; ++i) {
    const int t = tail0 + i;
    idp[i] = (t + 1 < s) ? _mtp_prefix_ids[(std::size_t)(t + 1)] : first_token;
  }

  auto buf = [&](std::size_t e) { return _mc->make_shared_buffer(e * 2); };
  SharedBuffer emb_P = buf((std::size_t)M * H);
  SharedBuffer mnorm_e = buf((std::size_t)M * H);
  SharedBuffer mnorm_h = buf((std::size_t)M * H);
  SharedBuffer mcomb = buf((std::size_t)M * H);
  SharedBuffer mctmp = buf((std::size_t)M * H);
  SharedBuffer hn = buf((std::size_t)M * H);
  SharedBuffer mqfull = buf((std::size_t)M * Nfqkv);
  SharedBuffer kbuf = buf((std::size_t)M * kd);
  SharedBuffer vbuf = buf((std::size_t)M * kd);
  SharedBuffer kt = buf((std::size_t)M * kd);
  SharedBuffer vt = buf((std::size_t)M * kd);
  if (emb_P.empty() || hn.empty() || mqfull.empty() || kt.empty()
      || vt.empty()) {
    return 0;
  }
  const std::size_t hsrc_off = (std::size_t)tail0 * H * 2;   // tail of _mtp_h

  // The verify's kept stream: a new queue's first buffer waits ~5.5 ms on
  // the M5 Ultra before the GPU starts it.
  metal_compute::CommandStream& stream = spec_stream_();
  {
    ComputeEncoder enc = stream.begin_compute();
    auto rms = [&](const SharedBuffer& xin, std::size_t xoff,
                   const SharedBuffer& w, const SharedBuffer& y,
                   std::size_t yoff, int R, int Hd) {
      enc.set_function(rms_fn_(Hd, xoff, yoff));
      enc.set_buffer(0, xin, xoff); enc.set_buffer(1, w);
      enc.set_buffer(2, y, yoff);
      enc.set_constant(3, Hd); enc.set_constant(4, eps);
      enc.dispatch({256, (unsigned)R, 1}, {256, 1, 1});
    };
    auto residual = [&](const SharedBuffer& a, const SharedBuffer& bb,
                        const SharedBuffer& out, int nn) {
      enc.set_function(_fn_residual);
      enc.set_buffer(0, a); enc.set_buffer(1, bb); enc.set_buffer(2, out);
      enc.set_constant(3, nn);
      enc.dispatch({(unsigned)nn, 1, 1}, {256, 1, 1});
    };
    auto hslice = [&](const SharedBuffer& in, const SharedBuffer& out, int Hh,
                      int S, int W, int off, int block, int gstride) {
      enc.set_function(_fn_head_slice);
      enc.set_buffer(0, in, 0); enc.set_buffer(1, out, 0);
      enc.set_constant(2, Hh); enc.set_constant(3, S); enc.set_constant(4, W);
      enc.set_constant(5, off); enc.set_constant(6, block);
      enc.set_constant(7, gstride);
      enc.dispatch({(unsigned)(Hh * W), 1, 1}, {256, 1, 1});
    };
    auto transpose = [&](const SharedBuffer& in, const SharedBuffer& out,
                         int A, int Bd) {
      enc.set_function(_fn_transpose);
      enc.set_buffer(0, in); enc.set_buffer(1, out);
      enc.set_constant(2, A); enc.set_constant(3, Bd); enc.set_constant(4, D);
      enc.dispatch({(unsigned)D, (unsigned)Bd, (unsigned)A},
                   {(unsigned)D, 1, 1});
    };
    // combined = fc_e@norm_e(emb(ids)) + fc_h@norm_h(hsrc); MTP-layer in_ln.
    if (_kquant) {
      embed_q6k_(enc, ids, 0, emb_P, M);
    } else if (_dense || _dense_embed) {
      enc.set_function(_fn_embed_dense);
      enc.set_buffer(0, ids); enc.set_buffer(1, _embed_w);
      enc.set_buffer(2, emb_P); enc.set_constant(3, H);
      enc.dispatch({(unsigned)H, (unsigned)M, 1}, {256, 1, 1});
    } else {
      enc.set_function(_fn_embed);
      enc.set_buffer(0, ids);
      enc.set_buffer(1, _embed_w); enc.set_buffer(2, _embed_s);
      enc.set_buffer(3, _embed_b); enc.set_buffer(4, emb_P);
      enc.set_constant(5, H);
      enc.dispatch({(unsigned)H, (unsigned)M, 1}, {256, 1, 1});
    }
    rms(emb_P, 0, _mtp.prenorm_e, mnorm_e, 0, M, H);
    rms(_mtp_prefix_h, hsrc_off, _mtp.prenorm_h, mnorm_h, 0, M, H);
    mtp_fc_(enc, M, mnorm_e, mnorm_h, mcomb, mctmp);
    residual(mcomb, mctmp, mcomb, M * H);
    rms(mcomb, 0, mly.in_ln, hn, 0, M, H);
    // q|k|v projection -> slice k,v only (q/attention not needed to seed KV).
    if (_kquant) {
      kqmv_batch_(enc, mly.kqk_t, mly.kqk, hn, mqfull, H, mly.kqk_n, M,
                  Nfqkv, 0);
      kqmv_batch_(enc, mly.kqv_t, mly.kqv, hn, mqfull, H, kd, M, Nfqkv,
                  mly.kqk_n);
    } else {
      head_qmm_(enc, M, mly.qw, mly.qs, mly.qb, mly.q_bits, hn, mqfull, H,
                Nfqkv);
    }
    hslice(mqfull, kbuf, M, Nfqkv, kd, qdo, 0, 0);
    hslice(mqfull, vbuf, M, Nfqkv, kd, qdo + kd, 0, 0);
    rms(kbuf, 0, mly.k_norm, kbuf, 0, M * Hkv, D);
    transpose(kbuf, kt, M, Hkv);
    transpose(vbuf, vt, M, Hkv);
    // RoPE k at positions mslot.position .. +M-1 (rope_partial adds the row).
    enc.set_function(_fn_rope_partial);
    enc.set_buffer(0, kt); enc.set_buffer(1, _inv_freq);
    enc.set_constant(2, Hkv); enc.set_constant(3, M);
    enc.set_constant(4, D); enc.set_constant(5, c.rotary_dim);
    enc.set_constant(6, mslot.position);
    enc.dispatch({(unsigned)(c.rotary_dim / 2), (unsigned)M, (unsigned)Hkv},
                 {(unsigned)(c.rotary_dim / 2), 1, 1});
    // Write K/V to the MTP ctx at slots [mslot.slot_offset, +M).
    for (int two = 0; two < 2; ++two) {
      enc.set_function(_fn_kv_write_paged);
      enc.set_buffer(0, two == 0 ? kt : vt);
      enc.set_buffer(1, two == 0 ? mkp : mvp, m_page_off);
      enc.set_constant(2, mpt); enc.set_constant(3, D);
      enc.set_constant(4, M); enc.set_constant(5, 0);
      enc.set_constant(6, mslot.slot_offset);
      enc.dispatch({(unsigned)D, (unsigned)M, (unsigned)Hkv},
                   {(unsigned)D, 1, 1});
    }
  }
  stream.commit().wait();
  return M;
}

namespace {
// The priors until a cost or a share is measured: a round a depth deeper
// (a row more verified, the head once more) against the one before it
// (MEASURED on the 27B, depth 2 against 1: 1.17x on the M4 Pro, 1.15x on
// the M5 Ultra), and a draft's chance it is kept, each worth two rounds.
constexpr double kMtpDepthStepCost = 1.15;
constexpr double kMtpKeptPrior = 0.7;
}  // namespace

int
MetalQwenModel::MtpDepthChoice::best(int cap) const
{
  // E(d) = 1 + sum_{j <= d} P(drafts 1..j kept), each the kept share at
  // its position; a round of depth d costs ms[d] -- unmeasured, the
  // nearest measured depth's by the prior's step; 2 before any is.
  cap = std::clamp(cap, 1, kMax);
  double t[kMax + 1] = {};
  for (int d = 1; d <= kMax; ++d) {
    int near = -1;
    for (int k = 1; k <= kMax; ++k) {
      if (nms[k] > 0 && (near < 0 || std::abs(k - d) < std::abs(near - d))) {
        near = k;
      }
    }
    if (near < 0) { return std::min(2, cap); }
    t[d] = ms[near] * std::pow(kMtpDepthStepCost, d - near);
  }
  int b = 1;
  double best_rate = 0.0, e = 1.0, p = 1.0;
  for (int d = 1; d <= cap; ++d) {
    p *= (kept[d - 1] + 2.0 * kMtpKeptPrior) / (reached[d - 1] + 2.0);
    e += p;
    if (e / t[d] > best_rate) {
      best_rate = e / t[d];
      b = d;
    }
  }
  return b;
}

int
MetalQwenModel::MtpDepthChoice::next(int cap)
{
  ++rounds;
  if (rounds % (std::uint64_t)kHalve == 0) {
    for (int i = 0; i < kMax; ++i) {
      reached[i] *= 0.5;
      kept[i] *= 0.5;
    }
  }
  cap = std::clamp(cap, 1, kMax);
  if (explore_left > 0 && explore_depth <= cap) {
    --explore_left;
    return explore_depth;
  }
  explore_left = 0;
  const int b = best(cap);
  // An exploring block (the first round of one verifies the old depth's
  // drafts, the rest are steady): the depth past the best, never
  // measured, as soon as the best has been -- else a short decode may
  // never meet it (at 8k on the M5 Ultra 47 rounds stayed at 2, where 3
  // ran 7% faster) -- then the last kBlock rounds of every kEvery, the
  // depths beside the best in turn.
  int pick = 0;
  if (b < cap && nms[b] > 0 && nms[b + 1] == 0) { pick = b + 1; }
  const std::uint64_t ph = rounds % (std::uint64_t)kEvery;
  if (pick == 0 && cap > 1 && ph == (std::uint64_t)(kEvery - kBlock)) {
    int others[kMax];
    int no = 0;
    for (int d = 1; d <= cap; ++d) {
      if (d != b) { others[no++] = d; }
    }
    const std::uint64_t block = rounds / (std::uint64_t)kEvery;
    pick = others[block % (std::uint64_t)no];
  }
  if (pick == 0) { return b; }
  explore_depth = pick;
  explore_left = kBlock - 1;
  return pick;
}

void
MetalQwenModel::MtpDepthChoice::note(int rows, int depth, int run, double t)
{
  for (int i = 1; i < rows && i <= kMax; ++i) {
    if (run < i) { break; }
    reached[i - 1] += 1.0;
    if (run >= i + 1) { kept[i - 1] += 1.0; }
  }
  // a steady round: it verified this depth's drafts (the first not timed)
  if (depth >= 1 && depth <= kMax && rows == depth + 1 && t > 0.0 &&
      seen[depth]++ > 0) {
    const int w = std::min(nms[depth] + 1, 8);   // an EMA of ~8 rounds
    ms[depth] = nms[depth] == 0 ? t : ms[depth] + (t - ms[depth]) / w;
    ++nms[depth];
  }
}

bool
MetalQwenModel::mtp_decode(ContextId cid, std::int32_t first_token,
                           int n_steps, std::vector<std::int32_t>& out_ids,
                           int draft_len, long* accepted_out, long* rounds_out,
                           const MtpDecodeCtl& ctl)
{
  if (_cfg.hc()) {
    // Qwen3.8-Flash-Next's Lightning head: its own loop (metal-qwen-hc.cc),
    // which sets its drafts a round itself.
    (void)draft_len;
    return mtp_decode_hc_(cid, first_token, n_steps, out_ids, accepted_out,
                          rounds_out, ctl);
  }
  out_ids.clear();
  if (ctl.hit_stop) { *ctl.hit_stop = false; }
  if (ctl.drafted) { *ctl.drafted = 0; }
  // The MTP head is fused into mtp_verify_chunk_, supported on the de-fused
  // affine (mixed) path, the native k-quant (GGUF NextN) path, and the dense
  // (raw-HF bf16/f16) path.
  if (!_mtp.ok || n_steps <= 0 || !(_mixed || _kquant || _dense)) {
    return false;
  }
  if (!ensure_decode_scratch_()) { return false; }
  const Config& c = _cfg;
  // Persistent MTP self-attention KV over this decode's committed positions
  // (default ON; VPIPE_MTP_NO_PERSIST reverts to the per-round wipe). Reset the
  // MTP ctx ONCE here so the head starts fresh and accumulates as the decode
  // commits tokens; mtp_verify_chunk_ then appends without wiping and the loop
  // below rolls back each round's rejected draft window.
  _mtp_persist = (std::getenv("VPIPE_MTP_NO_PERSIST") == nullptr);
  if (_mtp_persist) {
    mtp_ctx_reset_();
    // Prefix-seed the drafter's KV with the captured prompt (auto when an MTP
    // head + a text prefill preceded this; no-op otherwise). The head then
    // attends over the whole prompt from round 1, lifting draft acceptance.
    mtp_seed_prefix_(first_token);
  }
  // The depth -- the head's chained applications a round, the next
  // round's drafts: draft_len 1 or 2 pins it (VPIPE_MTP_DRAFT_LEN over the
  // caller's), 0 MEASURES it (MtpDepthChoice). A fixed 1 had been the
  // default; 2 measured faster on both boxes at 1k and 4k of code (M4 Pro
  // +24% / +6%, M5 Ultra +16% / +8%), and which wins follows the text.
  // VPIPE_MTP_PROFILE prints a per-round wall-clock breakdown so the
  // speedup ceiling can be attributed to the verify forward vs the
  // partial-accept re-run vs the GDN snapshot. mtp_verify_chunk_ commits+
  // waits internally, so these wraps time the GPU+sync of each piece.
  if (const char* e = std::getenv("VPIPE_MTP_DRAFT_LEN")) {
    const int d = std::atoi(e);
    if (d >= 1) { draft_len = d; }
  }
  const bool pinned = draft_len >= 1;
  const int dmax =
      pinned ? std::min(draft_len, MtpDepthChoice::kMax) : MtpDepthChoice::kMax;
  long by_depth[MtpDepthChoice::kMax + 1] = {};
  static const bool mtp_prof = (std::getenv("VPIPE_MTP_PROFILE") != nullptr);
  // Verify sub-profile (VPIPE_MTP_VPROFILE): reset the per-segment accumulators
  // mtp_verify_chunk_ fills so this decode's breakdown stands alone.
  static const bool vprof_d = (std::getenv("VPIPE_MTP_VPROFILE") != nullptr);
  if (vprof_d) {
    _vstats.vp_main = _vstats.vp_vhead = _vstats.vp_mtp = 0.0;
    _vstats.vp_n = 0;
  }
  using mtp_clock = std::chrono::steady_clock;
  double prof_verify_ms = 0.0, prof_rerun_ms = 0.0, prof_snap_ms = 0.0;
  // L-C step wall-time (host post()/sample() grind vs the GPU lc_* kernels).
  static const bool lc_prof = (std::getenv("VPIPE_MTP_LC_PROFILE") != nullptr);
  double prof_lc_ms = 0.0;
  long prof_reruns = 0;
  auto prof_ms = [](mtp_clock::time_point a, mtp_clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
  };
  // k-quant gathers the MTP drafter's embed via embed_q6k (tied q6_K table),
  // not the affine _fn_embed; both paths still need the per-position argmax.
  const bool kembed_ok = _kquant ? ((_embed_is_q6k && _fn_embed_q6k.valid()) ||
                                    (_kq_embed_dense &&
                                     _fn_embed_dense.valid()))
                       : ((_dense || _dense_embed) ? _fn_embed_dense.valid()
                                                   : _fn_embed.valid());
  if (!kembed_ok || !_fn_argmax.valid()) { return false; }
  // Speculative SAMPLING needs the sample kernel.
  const bool sampling = !ctl.sampler.greedy;
  if (sampling && !_fn_sample.valid()) { return false; }

  // KV slot of the first decoded token (= seq_len now). Anchors both the RoPE
  // offset and (for sampling) the per-slot seed so the verify reproduces the
  // serial decode path's positions AND its per-slot randomness.
  const int seed_slot0 = _ctx->seq_len_of(cid);

  // RoPE offset: rope_first (the first decoded token's rotary position) minus
  // its KV slot (the current seq length). 0 for sequential text; the mROPE
  // gap after a multimodal prefill otherwise. Constant across the whole decode
  // (every token's rope advances in lockstep with its KV slot), so the verify
  // just adds it to each token's slot -- matching the serial decode path.
  const int rope_delta =
      (ctl.rope_first < 0) ? 0 : (ctl.rope_first - seed_slot0);

  // GDN recurrent-state snapshot (one conv + ssm buffer per linear layer) --
  // the FALLBACK path (VPIPE_MTP_NO_RING / ring alloc failure). The batched
  // verify advances the canonical GDN state in place by K; a partial accept
  // restores this snapshot and re-runs the accepted tokens (gdn_replay_). The
  // default path instead drives the GDN ring (gdn_ring_begin below): the verify
  // writes each token's state to a DISTINCT ring slot (state-in cur+p, state-out
  // cur+p+1) -- the cursor is fixed across the verify (advanced once, by `keep`,
  // afterward), so all layers stay batched per-position and rollback is a pure
  // cursor move, no host copy / replay.
  // GDN run-ahead ring: size R = K_max+1 = (dmax+1)+1 slots so the verify
  // can write every speculative token's recurrent state into a DISTINCT slot
  // (state-in cur+p, state-out cur+p+1) and a partial accept rolls back by a
  // pure cursor move (advance by `keep`) -- no host snapshot, no gdn_replay_.
  // Falls back to the in-place snapshot path on alloc failure or
  // VPIPE_MTP_NO_RING; only that path allocates the snapshot and the replay
  // cache (~150 MB a call on a 27B, untouched on the ring).
  bool use_ring = (std::getenv("VPIPE_MTP_NO_RING") == nullptr);
  if (use_ring && !_ctx->gdn_ring_begin(cid, dmax + 1)) {
    use_ring = false;
  }
  std::vector<int> glayers;
  std::vector<SharedBuffer> gconv, gssm;
  for (int L = 0; L < c.n_layers; ++L) {
    if (c.layer_is_full(L)) { continue; }
    const SharedBuffer* cs = _ctx->conv_state(cid, L);
    const SharedBuffer* ss = _ctx->ssm_state(cid, L);
    if (cs == nullptr || ss == nullptr) { continue; }
    glayers.push_back(L);
    if (!use_ring) {
      gconv.push_back(_mc->make_shared_buffer(cs->byte_size()));
      gssm.push_back(_mc->make_shared_buffer(ss->byte_size()));
    }
  }
  auto snapshot_gdn = [&](bool save) {
    for (std::size_t i = 0; i < glayers.size(); ++i) {
      const SharedBuffer* cs = _ctx->conv_state(cid, glayers[i]);
      const SharedBuffer* ss = _ctx->ssm_state(cid, glayers[i]);
      if (save) {
        std::memcpy(gconv[i].contents(), cs->contents(), cs->byte_size());
        std::memcpy(gssm[i].contents(), ss->contents(), ss->byte_size());
      } else {
        std::memcpy(cs->contents(), gconv[i].contents(), cs->byte_size());
        std::memcpy(ss->contents(), gssm[i].contents(), ss->byte_size());
      }
    }
  };

  // Depth (per round): 2 chains a 2nd MTP application (3 rows verified the
  // next round); 1 one (2 rows). Both are FULLY fused -- the verify emits
  // all the next round's drafts, no separate draft forward.

  // Per-(linear layer) GDN-input cache for the partial-accept GDN replay
  // (the snapshot path): sized for the max drafts/round. Each verify writes
  // its recurrent-step inputs here; gdn_replay_ reads them on a partial
  // accept. Allocated once, reused across rounds.
  GdnVerifyCache gcache;
  gcache.layers = glayers;
  if (!use_ring) {
    const int maxK = dmax + 1;
    const int Cd = c.gdn_conv_dim, Hv = c.gdn_v_heads;
    for (std::size_t i = 0; i < glayers.size(); ++i) {
      gcache.qkv.push_back(
          _mc->make_shared_buffer((std::size_t)maxK * Cd * 2));
      gcache.gbuf.push_back(
          _mc->make_shared_buffer((std::size_t)maxK * Hv * 4));
      gcache.betabuf.push_back(
          _mc->make_shared_buffer((std::size_t)maxK * Hv * 4));
    }
  }

  // Round state: the next round's drafts, produced by THIS round's fused
  // verify at the accepted boundary. drafts[0] is always the verified next
  // token; d1/d2v/d3v are the depth-1/2/3 MTP drafts (absent for round 1).
  std::int32_t d0 = first_token, d1 = -1, d2v = -1, d3v = -1;
  bool have_d1 = false, have_d2 = false, have_d3 = false;
  long accepted = 0, rounds = 0;

  // Leviathan-Chen rejection sampling (opt-in). Covers depth-1 and depth-2 and
  // temperature + top_k/top_p/min_p (the CPU post-processing replicates the GPU
  // sampler's nucleus). Repetition/presence penalties are NOT modelled -> fall
  // back to the exact-match sampler. qcarry/qcarry2 hold the drafter dists q for
  // the pending drafts d1/d2 (carried from the round that produced them -- the
  // ratio p(d)/q(d) and the residual norm(max(0,p-q)) need them).
  const GpuSamplerParams& sp = ctl.sampler;
  const bool lc_mode =
      _leviathan && !sp.greedy && sp.repetition_penalty == 1.0f
      && sp.presence_penalty == 0.0f && c.vocab > 0;
  // qcarry/qcarry2 are valid whenever a draft is verified: drafts[1]/drafts[2]
  // exist only when have_d1/have_d2 were set last round, which (in lc_mode) set
  // qcarry/qcarry2 in the same block -- so they stay in sync with the drafts.
  std::vector<float> qcarry, qcarry2;
  // Penalised sampling (not L-C): the seen-set pdecode keeps -- `prime` and
  // every token kept so far; each round's verify rows add the drafts up to
  // their position (_mtp_seen_rows).
  const bool penal = !sp.greedy && !lc_mode &&
                     (sp.repetition_penalty != 1.0f ||
                      sp.presence_penalty != 0.0f) && c.vocab > 0;
  std::vector<std::uint8_t> seen_base;
  if (penal) {
    seen_base.assign((std::size_t)c.vocab, 0);
    for (const std::int32_t t : ctl.prime) {
      if (t >= 0 && t < c.vocab) { seen_base[(std::size_t)t] = 1; }
    }
  }
  std::uint64_t lc_rng =
      sp.seed * 0x2545F4914F6CDD1Dull + 0x9E3779B97F4A7C15ull;

  // On-GPU L-C: do the nucleus + accept/residual in lc_accept_f16/lc_sample_f16
  // instead of the host post()/sample() full-vocab grind. Opt-in via set_lc_gpu
  // or VPIPE_MTP_GPU_LC; falls back to the host path on alloc/function failure.
  static const bool gpu_lc_env = (std::getenv("VPIPE_MTP_GPU_LC") != nullptr);
  bool gpu_lc = lc_mode && (_lc_gpu || gpu_lc_env)
                && _fn_lc_sample.valid() && _fn_lc_accept.valid()
                && _fn_lc_sample_batch.valid();
  // Max concurrent sample rows in one batched dispatch (depth-2: bonus is 1,
  // q1/q2 are K=3 rows each); _lc_ws_p must hold that many [vocab] scratches.
  // Leviathan-Chen carries a draft distribution per depth, two of them:
  // its rounds chain the head at most twice.
  const int dcap = lc_mode ? std::min(dmax, 2) : dmax;
  const int lc_kmax = dcap + 1;
  if (gpu_lc) {
    const std::size_t vb = (std::size_t)c.vocab * 2;
    const std::size_t wpb = (std::size_t)lc_kmax * vb;
    if (_lc_ws_p.byte_size() < wpb) { _lc_ws_p = _mc->make_shared_buffer(wpb); }
    if (_lc_ws_q.byte_size() < vb) { _lc_ws_q = _mc->make_shared_buffer(vb); }
    if (_lc_qcarry.byte_size() < vb) {
      _lc_qcarry = _mc->make_shared_buffer(vb);
    }
    if (_lc_qcarry2.byte_size() < vb) {
      _lc_qcarry2 = _mc->make_shared_buffer(vb);
    }
    const std::size_t ob = 16 * sizeof(std::int32_t);
    if (_lc_out.byte_size() < ob) { _lc_out = _mc->make_shared_buffer(ob); }
    if (_lc_seed_in.byte_size() < ob) {
      _lc_seed_in = _mc->make_shared_buffer(ob);
    }
    if (_lc_ws_p.empty() || _lc_ws_q.empty() || _lc_qcarry.empty()
        || _lc_qcarry2.empty() || _lc_out.empty() || _lc_seed_in.empty()) {
      gpu_lc = false;
    }
  }
  // Per-(round,purpose,position) seed for the GPU L-C draws. Counter-based (vs
  // the host's sequential lc_rng) so each draw is an independent deterministic
  // sub-stream -- L-C is lossless either way; the scheme only fixes the seed.
  auto lc_seed32 = [&](long round, int purpose, int i) -> std::uint32_t {
    std::uint64_t s = sp.seed * 0x2545F4914F6CDD1Dull + 0x9E3779B97F4A7C15ull;
    s ^= (std::uint64_t)round * 0x9E3779B97F4A7C15ull;
    s ^= (std::uint64_t)purpose * 0xD1B54A32D192ED03ull;
    s ^= (std::uint64_t)(i + 1) * 0xBF58476D1CE4E5B9ull;
    s ^= s >> 31;
    return (std::uint32_t)s;
  };
  // GPU L-C step config (read once). lc_niter: bisection iters (diagnostic
  // override). lc_hist: histogram nucleus (default) vs the n_iter bisection
  // (VPIPE_MTP_LC_NO_HIST). lc_nofold: run the L-C dispatches in a separate
  // command buffer + sync instead of folding them into the verify's buffer
  // (default folded -> one commit/round); VPIPE_MTP_LC_NOFOLD opts out (A/B).
  int lc_niter = sp.n_iter;
  if (const char* e = std::getenv("VPIPE_MTP_LC_NITER")) {
    const int v = std::atoi(e);
    if (v > 0) { lc_niter = v; }
  }
  const int lc_hist =
      (std::getenv("VPIPE_MTP_LC_NO_HIST") != nullptr) ? 0 : 1;
  const bool lc_nofold = (std::getenv("VPIPE_MTP_LC_NOFOLD") != nullptr);

  // A round's drafts and their embeddings: gathered in the verify's own
  // command buffer (its prologue), so a round is one buffer on the kept
  // stream. The muxer's fetch_text, the fallback, is a buffer and a NEW
  // queue a round -- on an M5 Ultra ~5.5 ms before the GPU starts it.
  const bool fold_embed = embed_in_stream_ok_();
  SharedBuffer mtp_ids, mtp_x;
  if (fold_embed) {
    mtp_ids = _mc->make_shared_buffer((std::size_t)(dmax + 1) * 4);
    mtp_x = _mc->make_shared_buffer((std::size_t)(dmax + 1) * c.hidden * 2);
    if (mtp_ids.empty() || mtp_x.empty()) {
      if (use_ring) { _ctx->gdn_ring_end(cid); }
      return false;
    }
  }

  bool terminate = false;   // stop token or caller abort
  while (!terminate && (int)out_ids.size() < n_steps) {
    ++rounds;
    // This round's depth: the next round's drafts.
    const int depth = pinned ? dcap : _mtp_dc.next(dcap);
    const bool d2 = depth >= 2;
    ++by_depth[depth];
    std::vector<std::int32_t> drafts;
    drafts.push_back(d0);
    if (have_d1) { drafts.push_back(d1); }
    if (have_d2) { drafts.push_back(d2v); }
    if (have_d3) { drafts.push_back(d3v); }
    const int K = (int)drafts.size();
    if (ctl.drafted) { *ctl.drafted += K - 1; }

    // ONE fused forward: the main model verifies the K drafts AND the MTP head
    // (run 1x for depth-1, 2x chained for depth-2, in the SAME command buffer
    // on the main preds + hiddens) emits the next round's drafts. The paged KV
    // grows by K, GDN advances by K.
    auto t_snap0 = mtp_clock::now();
    SharedBuffer x_fetched;
    const SharedBuffer* xK = &mtp_x;
    VerifyOpts vo;
    if (fold_embed) {
      auto* idp = static_cast<std::int32_t*>(mtp_ids.contents());
      for (int i = 0; i < K; ++i) { idp[i] = drafts[(std::size_t)i]; }
      vo.prologue = [&](ComputeEncoder& enc) {
        encode_embed_ids_(enc, mtp_ids, 0, mtp_x, K);
      };
    } else {
      x_fetched = _muxer->fetch_text(
          std::span<const std::int32_t>(drafts.data(), drafts.size()));
      if (x_fetched.empty()) { break; }
      xK = &x_fetched;
    }
    if (!use_ring) { snapshot_gdn(/*save=*/true); }
    auto t_ver0 = mtp_clock::now();
    prof_snap_ms += prof_ms(t_snap0, t_ver0);
    std::vector<std::int32_t> preds, mpreds, mpreds2, mpreds3;
    if (depth >= 3) { vo.mtp_preds3 = &mpreds3; }
    std::vector<std::vector<float>> qnew, qnew2;   // L-C: per-pos drafter dists
    // L-C encoder closure for this round: encodes lc_accept (verifier p vs the
    // carried q) + batched lc_sample (bonus + new q1/q2 drafts) reading the
    // verify's stashed logits, writing token ids to _lc_out. Folded into the
    // verify's command buffer via pre_commit (one commit/round); or run in a
    // separate stream below when lc_nofold. Called synchronously this round, so
    // the by-ref captures stay valid.
    std::function<void(ComputeEncoder&)> encode_lc;
    if (gpu_lc) {
      const int V = c.vocab;
      encode_lc = [&, V](ComputeEncoder& enc) {
        auto* sd = static_cast<std::uint32_t*>(_lc_seed_in.contents());
        // Batched nucleus sample: `rows` rows from `src` (starting at logit row
        // `row0`) run as `rows` CONCURRENT threadgroups; out -> _lc_out[out0..],
        // per-row seed lc_seed32(round, purpose, pos0+r) -> _lc_seed_in[sd0..].
        auto sample_batch = [&](const SharedBuffer& src, int row0, int rows,
                                int out0, int sd0, int purpose, int pos0) {
          for (int r = 0; r < rows; ++r) {
            sd[sd0 + r] = lc_seed32(rounds, purpose, pos0 + r);
          }
          enc.set_function(_fn_lc_sample_batch);
          enc.set_buffer(0, src, (std::size_t)row0 * V * 2);
          enc.set_buffer(1, _lc_out, (std::size_t)out0 * sizeof(std::int32_t));
          enc.set_constant(2, V);
          enc.set_constant(3, sp.temperature);
          enc.set_constant(4, sp.top_p);
          enc.set_buffer(5, _lc_seed_in,
                         (std::size_t)sd0 * sizeof(std::uint32_t));
          enc.set_buffer(6, _lc_ws_p);
          enc.set_constant(7, lc_niter);
          enc.set_constant(8, sp.top_k);
          enc.set_constant(9, sp.min_p);
          enc.set_constant(10, lc_hist);
          enc.dispatch({256 * (unsigned)rows, 1, 1}, {256, 1, 1});
        };
        // Accept positions 0..K-2: verify drafts[i+1] against the carried q.
        for (int i = 0; i + 1 < K; ++i) {
          const SharedBuffer& q = (i == 0) ? _lc_qcarry : _lc_qcarry2;
          enc.set_function(_fn_lc_accept);
          enc.set_buffer(0, _lc_vlogits, (std::size_t)i * V * 2);
          enc.set_buffer(1, q);
          enc.set_buffer(2, _lc_out, (std::size_t)i * sizeof(std::int32_t));
          enc.set_constant(3, V);
          enc.set_constant(4, sp.temperature);
          enc.set_constant(5, sp.top_p);
          const std::uint32_t aseed = lc_seed32(rounds, 0, i);
          enc.set_constant(6, aseed);
          enc.set_buffer(7, _lc_ws_p);
          enc.set_buffer(8, _lc_ws_q);
          enc.set_constant(9, lc_niter);
          enc.set_constant(10, sp.top_k);
          enc.set_constant(11, sp.min_p);
          enc.set_constant(12, drafts[(std::size_t)(i + 1)]);
          enc.set_constant(13, lc_hist);
          enc.dispatch({256, 1, 1}, {256, 1, 1});
        }
        // Bonus at position K-1 (sample from the verifier dist p). seeds[0].
        sample_batch(_lc_vlogits, K - 1, 1, K - 1, 0, 1, K - 1);
        // New depth-1 drafts q1 (K concurrent rows). seeds[1..K].
        sample_batch(_lc_mlogits, 0, K, K, 1, 2, 0);
        if (d2) {           // new depth-2 drafts q2 (K concurrent rows).
          sample_batch(_lc_mlogits2, 0, K, 2 * K, 1 + K, 3, 0);
        }
      };
    }
    // Position k samples the token after drafts[0..k]: its seen-set is the
    // kept tokens' plus those drafts.
    if (penal) {
      const std::size_t V = (std::size_t)c.vocab;
      _mtp_seen_rows.resize((std::size_t)K * V);
      for (int k = 0; k < K; ++k) {
        std::uint8_t* row = _mtp_seen_rows.data() + (std::size_t)k * V;
        std::memcpy(row, seen_base.data(), V);
        for (int i = 0; i <= k; ++i) {
          const std::int32_t t = drafts[(std::size_t)i];
          if (t >= 0 && t < c.vocab) { row[(std::size_t)t] = 1; }
        }
      }
    }
    const bool vok = mtp_verify_chunk_(cid, *xK, K, &preds, &mpreds,
                                       d2 ? &mpreds2 : nullptr, rope_delta,
                                       ctl.sampler, seed_slot0,
                                       use_ring ? nullptr : &gcache, lc_mode,
                                       use_ring, nullptr,
                                       (gpu_lc && !lc_nofold)
                                           ? encode_lc
                                           : std::function<void(
                                                 ComputeEncoder&)>{},
                                       &vo);
    _mtp_seen_rows.clear();   // this verify's alone
    prof_verify_ms += prof_ms(t_ver0, mtp_clock::now());
    if (!vok ||
        (int)preds.size() != K || (int)mpreds.size() != K ||
        (d2 && (int)mpreds2.size() != K) ||
        (depth >= 3 && (int)mpreds3.size() != K)) {
      // Verify aborted: nothing committed this round. The ring's cursor never
      // advanced, so slot `cur` still holds S0 -- finalize it back to canonical.
      if (use_ring) { _ctx->gdn_ring_end(cid); }
      else { snapshot_gdn(/*save=*/false); }
      break;
    }
    auto t_lc0 = mtp_clock::now();
    // Leviathan-Chen step: the GPU kernels already ran -- folded into the
    // verify's command buffer (pre_commit = encode_lc, default) or, when
    // lc_nofold, in a separate stream encoded here. Either way the corrected
    // token ids are now in _lc_out; read them into preds/mpreds(/mpreds2).
    if (lc_mode && gpu_lc) {
      if (lc_nofold) {
        metal_compute::CommandStream& stream = spec_stream_();
        { ComputeEncoder enc = stream.begin_compute(); encode_lc(enc); }
        stream.commit().wait();
      }
      const auto* o = static_cast<const std::int32_t*>(_lc_out.contents());
      for (int i = 0; i < K; ++i) {
        preds[(std::size_t)i] = o[i];
        mpreds[(std::size_t)i] = o[K + i];
        if (d2) { mpreds2[(std::size_t)i] = o[2 * K + i]; }
      }
    }
    // Leviathan-Chen step ON HOST: from the full verifier/MTP logits the verify
    // stashed (_lc_vlogits / _lc_mlogits / _lc_mlogits2), post-process each row
    // into the SAME nucleus distribution the GPU sampler draws from, then run
    // the ratio test + residual/bonus sampling. The accept loop below is
    // unchanged (the L-C decision is encoded into preds so `drafts[i]==
    // preds[i-1]` reproduces accept/reject). New drafts (mpreds) are SAMPLED
    // from the MTP dist q and that dist is carried (qnew) for next round.
    if (lc_mode && !gpu_lc) {
      const int V = c.vocab;
      const float temp = (sp.temperature > 1e-3f) ? sp.temperature : 1e-3f;
      const auto* vl =
          static_cast<const std::uint16_t*>(_lc_vlogits.contents());
      const auto* ml =
          static_cast<const std::uint16_t*>(_lc_mlogits.contents());
      auto h2f = [](std::uint16_t h) -> float {
        const std::uint32_t s = (std::uint32_t)(h & 0x8000u) << 16;
        const std::uint32_t e = (h >> 10) & 0x1Fu;
        const std::uint32_t m = h & 0x3FFu;
        std::uint32_t bits;
        if (e == 0u) {
          if (m == 0u) { bits = s; }
          else {
            std::uint32_t ee = 127u - 15u + 1u, mm = m;
            while ((mm & 0x400u) == 0u) { mm <<= 1; --ee; }
            mm &= 0x3FFu;
            bits = s | (ee << 23) | (mm << 13);
          }
        } else if (e == 0x1Fu) {
          bits = s | 0x7F800000u | (m << 13);
        } else {
          bits = s | ((e - 15u + 127u) << 23) | (m << 13);
        }
        float f; std::memcpy(&f, &bits, 4); return f;
      };
      auto next_u = [&]() -> float {
        lc_rng += 0x9E3779B97F4A7C15ull;
        std::uint64_t z = lc_rng;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z ^= (z >> 31);
        return (float)((double)(z >> 11) * (1.0 / 9007199254740992.0));
      };
      auto sample = [&](const std::vector<float>& d, float u) -> std::int32_t {
        float cdf = 0.0f;
        for (int v = 0; v < V; ++v) {
          cdf += d[(std::size_t)v];
          if (u < cdf) { return v; }
        }
        return V - 1;
      };
      // Post-process logits into the SAME distribution the GPU sampler draws
      // from: softmax weights w=exp((logit-max)/temp), then the top_k weight
      // threshold + min_p floor + top_p nucleus (binary search, matching
      // sample_topp_f16), renormalized over the kept set. Pure temperature
      // skips the nucleus search.
      const int n_iter = (sp.n_iter > 0) ? sp.n_iter : 24;
      const bool nucleus = (sp.top_k > 0 && sp.top_k < V) || sp.top_p < 1.0f
                           || sp.min_p > 0.0f;
      auto post = [&](const std::uint16_t* row, std::vector<float>& out) {
        out.resize((std::size_t)V);
        float maxl = -1e30f;
        for (int v = 0; v < V; ++v) {
          const float l = h2f(row[v]);
          out[(std::size_t)v] = l; if (l > maxl) { maxl = l; }
        }
        const float inv_t = 1.0f / temp;
        float Z = 0.0f;
        for (int v = 0; v < V; ++v) {
          const float w = std::exp((out[(std::size_t)v] - maxl) * inv_t);
          out[(std::size_t)v] = w; Z += w;
        }
        if (!nucleus) {
          const float inv = (Z > 0.0f) ? 1.0f / Z : 0.0f;
          for (int v = 0; v < V; ++v) { out[(std::size_t)v] *= inv; }
          return;
        }
        float t_k = 0.0f;
        if (sp.top_k > 0 && sp.top_k < V) {
          float lo = 0.0f, hi = 1.0f;
          for (int it = 0; it < n_iter; ++it) {
            const float mid = 0.5f * (lo + hi);
            int cnt = 0;
            for (int v = 0; v < V; ++v) {
              if (out[(std::size_t)v] >= mid) { ++cnt; }
            }
            if (cnt >= sp.top_k) { lo = mid; } else { hi = mid; }
          }
          t_k = lo;
        }
        const float t_floor = std::max(t_k, std::max(sp.min_p, 0.0f));
        const float target = sp.top_p * Z;
        float lo = t_floor, hi = 1.0f;
        for (int it = 0; it < n_iter; ++it) {
          const float mid = 0.5f * (lo + hi);
          float mass = 0.0f;
          for (int v = 0; v < V; ++v) {
            const float w = out[(std::size_t)v];
            if (w >= mid) { mass += w; }
          }
          if (mass >= target) { lo = mid; } else { hi = mid; }
        }
        const float wt = std::max(lo, t_floor);
        float kept = 0.0f;
        for (int v = 0; v < V; ++v) {
          if (out[(std::size_t)v] < wt) { out[(std::size_t)v] = 0.0f; }
          else { kept += out[(std::size_t)v]; }
        }
        const float inv = (kept > 0.0f) ? 1.0f / kept : 0.0f;
        for (int v = 0; v < V; ++v) { out[(std::size_t)v] *= inv; }
      };
      // L-C accept of draft `dft` against target `p` using carried draft dist
      // `q`: accept w/ min(1,p(d)/q(d)) -> dft; else a residual sample from
      // norm(max(0,p-q)). Encodes accept/reject into preds for the loop below.
      std::vector<float> res;
      auto lc_accept = [&](std::int32_t dft, const std::vector<float>& p,
                           const std::vector<float>& q) -> std::int32_t {
        const float pd = p[(std::size_t)dft];
        const float qd = q[(std::size_t)dft];
        const float acc = (qd > 0.0f) ? std::min(1.0f, pd / qd) : 1.0f;
        if (next_u() < acc) { return dft; }            // accept
        float s = 0.0f; res.assign((std::size_t)V, 0.0f);
        for (int v = 0; v < V; ++v) {
          float r = p[(std::size_t)v] - q[(std::size_t)v];
          r = (r > 0.0f) ? r : 0.0f;
          res[(std::size_t)v] = r; s += r;
        }
        if (s > 0.0f) {
          const float inv = 1.0f / s;
          for (int v = 0; v < V; ++v) { res[(std::size_t)v] *= inv; }
          return sample(res, next_u());
        }
        return sample(p, next_u());
      };
      // Verifier preds: position i verifies drafts[i+1] (the i-th chained draft,
      // carried dist q1=qcarry / q2=qcarry2); the last position is the bonus.
      std::vector<float> p;
      preds.assign((std::size_t)K, 0);
      for (int i = 0; i < K; ++i) {
        post(vl + (std::size_t)i * V, p);
        if (i + 1 < K) {
          const std::vector<float>& q = (i == 0) ? qcarry : qcarry2;
          preds[(std::size_t)i] = lc_accept(drafts[(std::size_t)(i + 1)], p, q);
        } else {
          preds[(std::size_t)i] = sample(p, next_u());   // bonus / anchor
        }
      }
      // New drafts: SAMPLE from the (post-processed) MTP dists, carry the dists.
      mpreds.assign((std::size_t)K, 0);
      qnew.assign((std::size_t)K, std::vector<float>());
      for (int i = 0; i < K; ++i) {
        post(ml + (std::size_t)i * V, qnew[(std::size_t)i]);
        mpreds[(std::size_t)i] = sample(qnew[(std::size_t)i], next_u());
      }
      if (d2) {
        const auto* ml2 =
            static_cast<const std::uint16_t*>(_lc_mlogits2.contents());
        mpreds2.assign((std::size_t)K, 0);
        qnew2.assign((std::size_t)K, std::vector<float>());
        for (int i = 0; i < K; ++i) {
          post(ml2 + (std::size_t)i * V, qnew2[(std::size_t)i]);
          mpreds2[(std::size_t)i] = sample(qnew2[(std::size_t)i], next_u());
        }
      }
    }
    if (lc_prof && lc_mode) { prof_lc_ms += prof_ms(t_lc0, mtp_clock::now()); }
    // Accept the longest prefix matching the verifier's greedy preds (drafts[0]
    // is always correct -- it IS the prior round's verified next token).
    int j = 1;
    for (int i = 1; i < K; ++i) {
      if (drafts[(std::size_t)i] == preds[(std::size_t)(i - 1)]) { ++j; }
      else { break; }
    }
    if (!pinned) {
      _mtp_dc.note(K, depth, j, prof_ms(t_snap0, mtp_clock::now()));
    }
    // Stop-token cap: the serial loop never appends a stop token's KV nor emits
    // it, so accept only up to (excluding) the first stop within [0, j) and end
    // the decode. j becomes the stop's index, so the rollback below truncates
    // the stop (and any tail) out of the KV/GDN, leaving the context at the
    // last kept token -- ready for the caller's assistant_close commit.
    if (ctl.is_stop) {
      for (int i = 0; i < j; ++i) {
        if (ctl.is_stop(drafts[(std::size_t)i])) {
          j = i;
          terminate = true;
          if (ctl.hit_stop) { *ctl.hit_stop = true; }
          break;
        }
      }
    }
    // Keep at most the remaining budget. `keep` (<= j) drives both out_ids and
    // the KV/GDN rollback boundary, unifying partial-accept, stop, and budget.
    int keep = 0;
    for (int i = 0; i < j && (int)out_ids.size() < n_steps; ++i) {
      out_ids.push_back(drafts[(std::size_t)i]);
      if (penal) {
        const std::int32_t t = drafts[(std::size_t)i];
        if (t >= 0 && t < c.vocab) { seen_base[(std::size_t)t] = 1; }
      }
      ++keep;
    }
    if (keep > 0) { accepted += (keep - 1); }
    if (ctl.next_token && keep > 0) {
      *ctl.next_token = preds[(std::size_t)(keep - 1)];
    }
    // GDN ring commit: advance the cursor by `keep`, so slot cur now holds the
    // committed S_{p+keep}. The (K-keep) rejected states sit in cur+1.. and are
    // overwritten next round -- a pure cursor move, NO host copy / replay.
    if (use_ring) {
      for (int a = 0; a < keep; ++a) { _ctx->gdn_ring_advance(cid); }
    }
    // Persistent MTP KV commit: the verify appended (d2?2:1)*K draft positions
    // onto the MTP ctx; retain the `keep` committed ones and roll back the rest
    // (rejected depth-1 drafts + the whole depth-2 lookahead window) so next
    // round's drafts attend over exactly the committed decode history.
    if (_mtp_persist) {
      const int mtp_rb = depth * K - keep;
      if (mtp_rb > 0) { _mtp.ctx->kv_rollback(_mtp.cid, mtp_rb); }
    }
    const bool budget_done = ((int)out_ids.size() >= n_steps);
    // Next round's drafts come straight out of THIS verify at the boundary --
    // only when we will actually continue (no stop, abort, or budget end).
    if (!terminate && !budget_done && keep > 0) {
      d0 = preds[(std::size_t)(keep - 1)];
      d1 = mpreds[(std::size_t)(keep - 1)];
      have_d1 = true;
      // Carry the drafter dists q1/q2 for the new d1/d2 (next round's ratios).
      // GPU L-C carries the logit ROWS (copied out before next round's verify
      // overwrites _lc_mlogits); the host path carries the post()'d dists.
      if (lc_mode && gpu_lc) {
        const std::size_t vb = (std::size_t)c.vocab * 2;
        const std::size_t off = (std::size_t)(keep - 1) * vb;
        std::memcpy(_lc_qcarry.contents(),
                    static_cast<const std::uint8_t*>(_lc_mlogits.contents())
                        + off, vb);
        if (d2) {
          std::memcpy(_lc_qcarry2.contents(),
                      static_cast<const std::uint8_t*>(_lc_mlogits2.contents())
                          + off, vb);
        }
      } else if (lc_mode) {
        qcarry = std::move(qnew[(std::size_t)(keep - 1)]);
        if (d2) { qcarry2 = std::move(qnew2[(std::size_t)(keep - 1)]); }
      }
      if (d2) { d2v = mpreds2[(std::size_t)(keep - 1)]; }
      have_d2 = d2;
      if (depth >= 3) { d3v = mpreds3[(std::size_t)(keep - 1)]; }
      have_d3 = depth >= 3;
    }
    // Over-append rollback: the main KV + GDN advanced by K but we keep only
    // `keep`. Drop ONLY the rejected tokens' KV (kv_rollback K-keep) -- the kept
    // tokens' KV is valid (each was written with the same causal prefix a
    // keep-token forward sees). The GDN recurrent state has no positional
    // rewind, so restore the round's S0 snapshot and replay conv1d->qk_norm->
    // gdn_step for the kept tokens from the verify's cached inputs: bit-
    // identical to S_{p+keep}, GDN-only (no attention / projections / lm_head),
    // so far cheaper than the full main re-forward this used to do.
    if (keep < K) {
      auto t_rb0 = mtp_clock::now();
      _ctx->kv_rollback(cid, K - keep);
      if (!use_ring) {
        // In-place GDN: restore the round's S0 then replay the kept tokens to
        // S_{p+keep}. (The ring path already committed S_{p+keep} via the cursor
        // advance above -- the rejected states are abandoned, zero copy.)
        snapshot_gdn(/*save=*/false);
        auto t_rr0 = mtp_clock::now();
        prof_snap_ms += prof_ms(t_rb0, t_rr0);
        if (keep > 0) {
          gdn_replay_(cid, keep, gcache);
          prof_rerun_ms += prof_ms(t_rr0, mtp_clock::now());
          ++prof_reruns;
        }
      }
    }
    // Stream this round's kept tokens; an on_round false return aborts.
    if (ctl.on_round && keep > 0) {
      std::span<const std::int32_t> fresh(
          out_ids.data() + (out_ids.size() - (std::size_t)keep),
          (std::size_t)keep);
      if (!ctl.on_round(fresh)) { terminate = true; }
    }
  }
  // Finalize the GDN ring: O(1) handle-swap the cursor's (final committed) state
  // into the canonical slot so the caller's assistant_close / next sync decode
  // read the correct recurrent state. No-op when the ring was off.
  if (use_ring) { _ctx->gdn_ring_end(cid); }
  if (accepted_out) { *accepted_out = accepted; }
  if (rounds_out) { *rounds_out = rounds; }
  if (mtp_prof) {
    const double tot = prof_verify_ms + prof_rerun_ms + prof_snap_ms;
    std::printf(
        "[mtp_prof] depth=%s rounds at 1/2/3=%ld/%ld/%ld tok=%d rounds=%ld "
        "reruns=%ld (%.0f%% of rounds) "
        "| verify=%.1fms (%.2f/round) rerun=%.1fms (%.2f/rerun) snap=%.1fms "
        "| sum=%.1fms\n",
        pinned ? "pinned" : "measured", by_depth[1], by_depth[2],
        by_depth[3],
        (int)out_ids.size(), rounds, prof_reruns,
        rounds > 0 ? 100.0 * (double)prof_reruns / (double)rounds : 0.0,
        prof_verify_ms, rounds > 0 ? prof_verify_ms / (double)rounds : 0.0,
        prof_rerun_ms,
        prof_reruns > 0 ? prof_rerun_ms / (double)prof_reruns : 0.0,
        prof_snap_ms, tot);
  }
  if (lc_prof) {
    std::printf(
        "[mtp_lc] %s | tok=%d rounds=%ld | lc-step=%.1fms (%.3f/round)\n",
        gpu_lc ? "GPU" : "host", (int)out_ids.size(), rounds, prof_lc_ms,
        rounds > 0 ? prof_lc_ms / (double)rounds : 0.0);
  }
  if (vprof_d && _vstats.vp_n > 0) {
    const VerifyStats& vs = _vstats;
    const double v = (double)vs.vp_n;
    const double sum = vs.vp_main + vs.vp_vhead + vs.vp_mtp;
    std::printf(
        "[mtp_vprof] depth=%d verifies=%ld | main=%.2f/v vhead=%.2f/v "
        "mtp=%.2f/v (%.0fx head) | sum/v=%.2fms (main %.0f%% vhead %.0f%% "
        "mtp %.0f%%)\n",
        dmax, vs.vp_n, vs.vp_main / v, vs.vp_vhead / v,
        vs.vp_mtp / v, vs.vp_vhead > 0 ? vs.vp_mtp / vs.vp_vhead : 0.0,
        sum / v, 100.0 * vs.vp_main / sum, 100.0 * vs.vp_vhead / sum,
        100.0 * vs.vp_mtp / sum);
  }
  return true;
}

bool
MetalQwenModel::mtp_teacher_force(ContextId cid,
                                  const std::vector<std::int32_t>& cont,
                                  int chunk, long* d1_hits, long* d1_total)
{
  if (_cfg.hc() || !_mtp.ok || !(_mixed || _kquant)) { return false; }
  if (!ensure_decode_scratch_()) { return false; }
  const Config& c = _cfg;
  if (chunk < 1) { chunk = 1; }
  const int N = (int)cont.size();
  // Honor the persistent-MTP-KV flag so this hook measures the SAME head the
  // decode uses: persistent accumulates the walked history (no per-chunk wipe),
  // non-persistent (VPIPE_MTP_NO_PERSIST) wipes each chunk. Reset once here so
  // the walk starts from a clean MTP ctx either way.
  _mtp_persist = (std::getenv("VPIPE_MTP_NO_PERSIST") == nullptr);
  mtp_ctx_reset_();
  // Seed the MTP KV with the prefill's prompt (the "full history" mode -- this
  // is what the production mtp_decode now does), so the measured draft accuracy
  // matches the decode. cont[0] is the decode's first token (the last seeded
  // position's conditioning). VPIPE_MTP_NO_SEED disables the capture upstream,
  // leaving the decode-only ("no prefix") baseline for an A/B.
  if (_mtp_persist && !cont.empty()) { mtp_seed_prefix_(cont[0]); }

  // GDN snapshot cache for the use_ring=false verify path. Teacher-forcing keeps
  // every token (keep==W each chunk), so the GDN advances in place and the cache
  // is filled but never replayed.
  std::vector<int> glayers;
  for (int L = 0; L < c.n_layers; ++L) {
    if (c.layer_is_full(L)) { continue; }
    if (_ctx->conv_state(cid, L) != nullptr &&
        _ctx->ssm_state(cid, L) != nullptr) {
      glayers.push_back(L);
    }
  }
  GdnVerifyCache gcache;
  gcache.layers = glayers;
  {
    const int Cd = c.gdn_conv_dim, Hv = c.gdn_v_heads;
    for (std::size_t i = 0; i < glayers.size(); ++i) {
      gcache.qkv.push_back(
          _mc->make_shared_buffer((std::size_t)chunk * Cd * 2));
      gcache.gbuf.push_back(
          _mc->make_shared_buffer((std::size_t)chunk * Hv * 4));
      gcache.betabuf.push_back(
          _mc->make_shared_buffer((std::size_t)chunk * Hv * 4));
    }
  }
  const int seed_slot0 = _ctx->seq_len_of(cid);
  const GpuSamplerParams sp;   // greedy
  SharedBuffer condbuf =
      _mc->make_shared_buffer((std::size_t)chunk * sizeof(std::int32_t));

  long hits = 0, total = 0, aligned = 0, atot = 0;
  int j = 0;
  while (j + 1 < N) {
    const int W = std::min(chunk, N - 1 - j);   // need cont[j+W] to condition
    if (W < 1) { break; }
    SharedBuffer xK = _muxer->fetch_text(
        std::span<const std::int32_t>(cont.data() + j, (std::size_t)W));
    if (xK.empty()) { break; }
    // Position k conditions the MTP head on the TRUE next token cont[j+k+1].
    auto* cb = static_cast<std::int32_t*>(condbuf.contents());
    for (int k = 0; k < W; ++k) { cb[k] = cont[(std::size_t)(j + k + 1)]; }
    std::vector<std::int32_t> preds, mpreds;
    const bool ok =
        mtp_verify_chunk_(cid, xK, W, &preds, &mpreds, nullptr, 0, sp,
                          seed_slot0, &gcache, false, false, &condbuf);
    if (!ok || (int)mpreds.size() != W) { return false; }
    for (int k = 0; k < W; ++k) {
      if ((int)preds.size() == W) {
        ++atot;
        if (preds[(std::size_t)k] == cont[(std::size_t)(j + k + 1)]) {
          ++aligned;
        }
      }
      const int tgt = j + k + 2;   // MTP draft predicts cont[j+k+2]
      if (tgt < N) {
        ++total;
        if (mpreds[(std::size_t)k] == cont[(std::size_t)tgt]) { ++hits; }
      }
    }
    j += W;
  }
  if (d1_hits) { *d1_hits = hits; }
  if (d1_total) { *d1_total = total; }
  std::printf("[mtp_tf] depth-1 draft acc %ld/%ld = %.3f | greedy-align "
              "%ld/%ld = %.3f (chunk=%d)\n",
              hits, total, total ? (double)hits / (double)total : 0.0,
              aligned, atot, atot ? (double)aligned / (double)atot : 0.0,
              chunk);
  return true;
}


// ---------------------------------------------------------------------
// DFlash block-drafter speculative decode
// ---------------------------------------------------------------------

bool
MetalQwenModel::attach_dflash(std::unique_ptr<MetalDFlashDrafter> drafter,
                              std::string* err)
{
  auto fail = [&](const std::string& why) {
    if (err) { *err = why; }
    return false;
  };
  if (!drafter) {
    _dflash.reset();
    _dflash_hooks.reset();
    _dflash_cid = {};
    return true;
  }
  const DFlashConfig& dc = drafter->config();
  if (_cfg.backbone_only) {
    return fail("a backbone-only model has no embedding or head to lend");
  }
  if (dc.hidden != _cfg.hidden) {
    return fail("drafter hidden_size " + std::to_string(dc.hidden) +
                " != the model's " + std::to_string(_cfg.hidden));
  }
  if (dc.vocab != _cfg.vocab) {
    return fail("drafter vocab_size " + std::to_string(dc.vocab) +
                " != the model's " + std::to_string(_cfg.vocab));
  }
  if (dc.num_target_layers > 0 && dc.num_target_layers != _cfg.n_layers) {
    return fail("drafter was trained on a " +
                std::to_string(dc.num_target_layers) +
                "-layer target, this model has " +
                std::to_string(_cfg.n_layers));
  }
  for (const int t : dc.target_layer_ids) {
    if (t < 0 || t >= _cfg.n_layers) {
      return fail("drafter target layer " + std::to_string(t) +
                  " is out of range");
    }
  }
  if (drafter->options().target_bf16 != _cfg.use_bf16) {
    return fail("the drafter was built for the other target dtype");
  }
  if (_stream_layers || (_rs != nullptr && _rs->streaming)) {
    // The verify reads the resident layer stack a forward at a time.
    return fail("a layer-streamed model cannot verify drafts");
  }
  if (!_fn_embed.valid() && !_fn_embed_dense.valid() && !_kquant) {
    return fail("the model has no embedding gather to lend");
  }
  if (_cfg.hc() && !_fn_hc_stream_mean.valid()) {
    return fail("the hyper-connection tap kernel did not load");
  }
  // WHICH ROW A HYPER-CONNECTION MODEL TAPS. Qwen3.8-Flash-Next's DFlash 2
  // was trained on layer L's output averaged over its four streams (the
  // capture in sglang's patch, read as data). No source states Qwen4's
  // (RadixArk/Qwen4-35B-A3B-Dflash2, trained by SpecForge on a private
  // sglang build): a CUDA port measured it accepting 3.26 tokens a round
  // on greedy code fed the mixed row layer L + 1's attention reads, 2.58
  // fed the mean, and the measurement here agrees (docs/QWEN4.md "A
  // DFlash 2 drafter"). The mixed row: Qwen4's default;
  // VPIPE_DFLASH_TAP=mean | mixed | moe_in | attn_in picks (an A/B).
  bool mixed = _cfg.hc() && _cfg.hc_family == "Qwen4";
  int mode = mixed ? 1 : 0;
  if (const char* e = std::getenv("VPIPE_DFLASH_TAP")) {
    const std::string v = e;
    mode = v == "mean" ? 0 : v == "mixed" ? 1 : v == "moe_in" ? 2
         : v == "attn_in" ? 3 : mode;
    mixed = _cfg.hc() && mode == 1;
  }
  _dflash_tap_mode = _cfg.hc() ? mode : 0;
  if (mixed) {
    for (const int t : dc.target_layer_ids) {
      if (t + 1 >= _cfg.n_layers) {
        return fail("a mixed-row tap of layer " + std::to_string(t) +
                    " needs a layer after it");
      }
    }
  }
  _dflash_tap_mixed = mixed;
  _dflash = std::move(drafter);
  _dflash_hooks = std::make_unique<DFlashHooks>(this);
  _dflash_cid = {};
  _dflash_tuner.reset(_dflash->config().block_size);
  return true;
}

void
MetalQwenModel::DFlashTuner::reset(int trained)
{
  cand.clear();
  for (const int L : {2, 3, 4, 5, 6, 8, 12, 16, 24, 32}) {
    if (L < trained) { cand.push_back(L); }
  }
  cand.push_back(std::max(trained, 2));
  cost.assign(cand.size(), 0.0);
  seen.assign(cand.size(), 0);
  reach.assign((std::size_t)cand.back() + 1, 0);
  hit.assign((std::size_t)cand.back() + 1, 0);
  rounds = 0;
  last = -1;
}

double
MetalQwenModel::DFlashTuner::expect(int L) const
{
  // 1 (the anchor's verified successor) + sum over draft positions of the
  // chance every draft up to it is accepted. A Beta(1, 1) prior keeps an
  // unseen position at even odds rather than certain.
  double e = 1.0, run = 1.0;
  for (int i = 1; i < L && i < (int)reach.size(); ++i) {
    run *= ((double)hit[(std::size_t)i] + 1.0) /
           ((double)reach[(std::size_t)i] + 2.0);
    e += run;
  }
  return e;
}

int
MetalQwenModel::DFlashTuner::pick(int budget)
{
  ++rounds;
  if (cand.empty() || budget < 2) { last = -1; return std::max(budget, 1); }
  int best = -1;
  double best_rate = -1.0;
  for (std::size_t c = 0; c < cand.size(); ++c) {
    if (cand[c] > budget || seen[c] < 2) { continue; }
    const double rate = expect(cand[c]) / cost[c];
    if (rate > best_rate) { best_rate = rate; best = (int)c; }
  }
  // Explore a candidate (twice, shortest first) only while it could still
  // win: its cost is at least that of any shorter one measured (a longer
  // round never costs less), and a draft position not yet observed is
  // taken to accept as often as the deepest one observed (acceptance
  // decays with depth, so this flatters the longer round).
  // The cost bound also grows past the longest measured length by HALF
  // the measured per-row slope (a tile boundary can make the next length
  // nearly free, so not the whole slope).
  double cost_lb = 0.0, slope = 0.0;
  int lm = 0;
  for (std::size_t c = 0; c < cand.size(); ++c) {
    if (cand[c] > budget) { break; }
    if (seen[c] >= 2) {
      if (lm > 0 && cost[c] > cost_lb) {
        slope = (cost[c] - cost_lb) / (double)(cand[c] - lm);
      }
      cost_lb = std::max(cost_lb, cost[c]);
      lm = cand[c];
      continue;
    }
    if (best < 0 || cost_lb <= 0.0) {
      last = (int)c;
      return cand[c];
    }
    const double clb = cost_lb + 0.5 * slope * (double)(cand[c] - lm);
    double e = 1.0, run = 1.0, p_last = 0.9;
    for (int i = 1; i < cand[c] && i < (int)reach.size(); ++i) {
      if (reach[(std::size_t)i] >= 4) {
        p_last = ((double)hit[(std::size_t)i] + 1.0) /
                 ((double)reach[(std::size_t)i] + 2.0);
      }
      run *= p_last;
      e += run;
    }
    if (e / clb >= best_rate) {
      last = (int)c;
      return cand[c];
    }
  }
  if (best < 0) { last = -1; return std::min(budget, cand.front()); }
  // Now and then re-measure a neighbour of the best, as the content and
  // the machine's clock drift.
  if (rounds % 48 == 0) {
    const int nb = best + ((rounds / 48) % 2 == 0 ? 1 : -1);
    if (nb >= 0 && nb < (int)cand.size() && cand[(std::size_t)nb] <= budget &&
        seen[(std::size_t)nb] >= 2) {
      best = nb;
    }
  }
  last = best;
  return cand[(std::size_t)best];
}

void
MetalQwenModel::DFlashTuner::record(int L, double ms, int run)
{
  // `run`: drafts accepted before the first rejection (L - 1 when all
  // were). Draft i was reached iff every draft before it was accepted.
  for (int i = 1; i < L && i < (int)reach.size(); ++i) {
    if (i - 1 > run) { break; }
    ++reach[(std::size_t)i];
    if (i <= run) { ++hit[(std::size_t)i]; }
  }
  if (last >= 0 && cand[(std::size_t)last] == L) {
    double& c = cost[(std::size_t)last];
    c = seen[(std::size_t)last] == 0 ? ms : 0.8 * c + 0.2 * ms;
    ++seen[(std::size_t)last];
  }
}

DFlashTarget*
MetalQwenModel::dflash_target() noexcept
{
  return _dflash_hooks.get();
}

int
MetalQwenModel::dflash_tap_rows_(int n) const
{
  if (!_dflash || n <= 0) { return 0; }
  const DFlashConfig& dc = _dflash->config();
  int need = 0;
  for (const int w : dc.layer_window) {
    // A sliding layer sees the w - 1 positions before the block; a full
    // one everything its cache can hold.
    need = std::max(need, w > 0 ? w - 1
                                : std::max(_dflash->options().max_context,
                                           1024));
  }
  return std::min(n, need);
}

void
MetalQwenModel::dflash_untapped_(ContextId cid)
{
  // A prefill the drafter does not see leaves its positions as holes,
  // which only costs acceptance. One at position 0 starts a fresh
  // context, though, and its id may be a recycled one: drop whatever the
  // drafter remembers of the conversation that id last held.
  if (_dflash && _ctx->seq_len_of(cid) == 0) {
    dflash_bind_ctx_(cid, /*fresh=*/true);
  }
}

void
MetalQwenModel::trim_context(ContextId cid)
{
  if (_ctx) { _ctx->gdn_ring_free(cid); }
}

void
MetalQwenModel::set_dflash_contexts(int n)
{
  if (_dflash) { _dflash->set_max_contexts(n); }
}

std::size_t
MetalQwenModel::dflash_context_bytes() const
{
  return _dflash ? _dflash->cache_bytes() : 0;
}

void
MetalQwenModel::dflash_bind_ctx_(ContextId cid, bool fresh)
{
  if (!_dflash) { return; }
  // Each conversation keeps its own cache (the drafter puts the others
  // aside), so clients decoding in turns each draft from their own
  // context rather than from an empty one after every switch.
  if (!_dflash_cid.valid() || _dflash_cid.v != cid.v) {
    _dflash->select_context(cid.v);
    _dflash_cid = cid;
  }
  if (fresh) { _dflash->reset(); }
}

const metal_compute::ComputeFunction&
MetalQwenModel::rms_fn_(int Hd, std::size_t xoff, std::size_t yoff) const
{
  // Hidden-size rows only (the residual stream's norms, decode's and the
  // verify's alike): a per-head q / k norm stays scalar, as decode's fused
  // rms_rope reduces -- the verify's per-head norms must match it.
  const bool vec = _fn_rms_vec.valid() && Hd >= 1024 && Hd % 4 == 0
                   && Hd <= 256 * 4 * 8 && xoff % 8 == 0 && yoff % 8 == 0;
  return vec ? _fn_rms_vec : _fn_rms;
}

metal_compute::CommandStream&
MetalQwenModel::spec_stream_()
{
  static const bool fresh = [] {   // VPIPE_SPEC_STREAM=0: a stream a call
    const char* e = std::getenv("VPIPE_SPEC_STREAM");
    return e != nullptr && std::atoi(e) == 0;
  }();
  if (fresh || !_spec_stream.valid()) {
    _spec_stream = _mc->make_command_stream();
  }
  return _spec_stream;
}

const SharedBuffer&
MetalQwenModel::verify_scratch_(std::size_t slot, std::size_t bytes)
{
  while (_vscratch.size() <= slot) { _vscratch.emplace_back(); }
  SharedBuffer& b = _vscratch[slot];
  if (b.empty() || b.byte_size() < bytes) {
    b = _mc->make_shared_buffer(std::max<std::size_t>(bytes, 16));
  }
  return b;
}

int
MetalQwenModel::pinned_layer_count(const MetalLlamaWeights& wts,
                                   const Config& c)
{
  if (!c.stream_layers || c.pin_frac <= 0.0) { return 0; }
  // The raw-source path grows its resident set by measurement instead,
  // and an NVFP4 stack never pins (it streams that way or loads resident).
  if (streams_raw(wts, c) || nvfp4_stack_(wts, c)) { return 0; }
  std::vector<std::string> pfx;
  pfx.reserve((std::size_t)c.n_layers);
  for (int i = 0; i < c.n_layers; ++i) {
    pfx.push_back(c.weight_prefix + c.model_seg + "layers." +
                  std::to_string(i) + ".");
  }
  return std::min(stream_pin_count(wts, pfx, c.pin_frac), c.n_layers);
}

std::size_t
MetalQwenModel::verify_scratch_bytes(const Config& c, int rows,
                                     bool mtp_head, std::size_t* conditional)
{
  // verify_scratch_'s slots as mtp_verify_chunk_ and gdn_replay_ take
  // them, each at its widest layout: elements a row, bytes an element,
  // whether only some rounds take it (38..39 depth 2, 45..46 depth 3;
  // 40..41 a replay, which a verify on the GDN ring never runs). Keep in
  // step with those (the speculative tests hold a model's pool to it).
  struct Slot { std::size_t per_row, esz; bool cond = false; };
  const std::size_t H = c.hidden, qd = c.qd(), kd = c.kd();
  const std::size_t qdo = c.attn_output_gate ? 2 * qd : qd;
  const std::size_t Cd = c.gdn_conv_dim, vald = c.value_dim();
  const std::size_t Hv = c.gdn_v_heads, ffn = c.ffn_inner;
  const std::size_t V = c.vocab;
  const std::size_t sp = (std::size_t)c.n_heads * kVerifyRowsAttnSplits;
  const Slot main[] = {
      {H, 2}, {qdo, 2}, {qdo + 2 * kd, 2}, {2 * Hv, 2, true},    // 0..3
      {Cd + vald + 2 * Hv, 2, true}, {qd, 2}, {qd, 2}, {kd, 2},  // 4..7
      {kd, 2}, {qd, 2}, {kd, 2}, {kd, 2}, {qd, 2}, {qd, 2},      // 8..13
      {H, 2}, {Cd, 2}, {vald, 2}, {Hv, 2}, {Hv, 2}, {Cd, 2},     // 14..19
      {Hv, 4}, {Hv, 4}, {vald, 2}, {vald, 2}, {ffn, 2},          // 20..24
      {ffn, 2}, {V, 2}, {1, 4}, {V, 2, true}, {V, 1, true},      // 25..29
      {Cd, 2, true}, {vald, 2, true},                            // 40..41
      {sp * (std::size_t)c.head_dim, 4, true}, {sp, 4, true},    // 42..43
      {sp, 4, true},                                             // 44
  };
  const Slot mtp[] = {
      {H, 2}, {H, 2}, {H, 2}, {H, 2}, {H, 2}, {H, 2},            // 30..35
      {qdo + 2 * kd, 2}, {1, 4}, {H, 2, true}, {1, 4, true},     // 36..39
      {H, 2, true}, {1, 4, true},                                // 45..46
  };
  const std::size_t R = (std::size_t)std::max(rows, kQmvBatchMaxRows);
  std::size_t total = 0, cond = 0;
  auto add = [&](const Slot& s) {
    const std::size_t b = std::max<std::size_t>(R * s.per_row * s.esz, 16);
    total += b;
    if (s.cond) { cond += b; }
  };
  for (const Slot& s : main) { add(s); }
  if (mtp_head) {
    for (const Slot& s : mtp) { add(s); }
  }
  if (conditional != nullptr) { *conditional = cond; }
  return total;
}


void
MetalQwenModel::set_row_hashes(bool on)
{
  _row_hash_on = on;
  _row_hashes.clear();
}

std::uint64_t
MetalQwenModel::row_hash(ContextId cid, int pos) const
{
  const auto it =
      _row_hashes.find(((std::uint64_t)cid.v << 32) | (std::uint32_t)pos);
  return it == _row_hashes.end() ? 0 : it->second;
}

void
MetalQwenModel::note_row_hash_(ContextId cid, int pos, const void* row,
                               std::size_t bytes)
{
  // FNV-1a over 8-byte words (a row is read once, so the timed loops it
  // rides barely notice), then the tail bytes.
  std::uint64_t h = 1469598103934665603ull;
  const auto* p = static_cast<const unsigned char*>(row);
  std::size_t i = 0;
  for (; i + 8 <= bytes; i += 8) {
    std::uint64_t w;
    std::memcpy(&w, p + i, 8);
    h = (h ^ w) * 1099511628211ull;
  }
  for (; i < bytes; ++i) { h = (h ^ p[i]) * 1099511628211ull; }
  _row_hashes[((std::uint64_t)cid.v << 32) | (std::uint32_t)pos] = h | 1;
}

std::size_t
MetalQwenModel::verify_scratch_held() const
{
  std::size_t total = 0;
  for (const SharedBuffer& b : _vscratch) { total += b.byte_size(); }
  return total;
}

void
MetalQwenModel::encode_gdn_qk_norm_(ComputeEncoder& enc,
                                    const SharedBuffer& buf,
                                    std::size_t qoff, std::size_t koff,
                                    int heads) const
{
  const Config& c = _cfg;
  const int Dk = c.gdn_k_dim;
  const float eps = _gdn_qk_eps;
  if (_fn_gdn_qk_norm.valid() && gdn_fuse_()
      && koff == qoff + (std::size_t)heads * Dk * 2) {
    const float inv = 1.0f / std::sqrt((float)Dk);
    const float s_q = inv * inv, s_k = inv;
    enc.set_function(_fn_gdn_qk_norm);
    enc.set_buffer(0, buf, qoff);
    enc.set_constant(1, heads); enc.set_constant(2, Dk);
    enc.set_constant(3, s_q); enc.set_constant(4, s_k);
    enc.set_constant(5, eps);
    enc.dispatch({128, (unsigned)(2 * heads), 1}, {128, 1, 1});
    return;
  }
  for (const auto& [off, w] : {std::pair{qoff, &_gdn_qscale},
                               std::pair{koff, &_gdn_kscale}}) {
    enc.set_function(rms_fn_(Dk, off, off));
    enc.set_buffer(0, buf, off); enc.set_buffer(1, *w);
    enc.set_buffer(2, buf, off);
    enc.set_constant(3, Dk); enc.set_constant(4, eps);
    enc.dispatch({256, (unsigned)heads, 1}, {256, 1, 1});
  }
}

void
MetalQwenModel::encode_gdn_replay2_(ComputeEncoder& enc, ContextId cid,
                                    int keep, const GdnVerifyCache& gc)
{
  if (keep <= 0 || gc.layers.empty()) { return; }
  const Config& c = _cfg;
  const int Cd = c.gdn_conv_dim, keyd = c.key_dim(), vald = c.value_dim();
  const int Hv = c.gdn_v_heads, Dv = c.gdn_v_dim;
  const int Hk = c.gdn_k_heads, Kc = c.gdn_conv_kernel;
  // Pooled past the verify's slots: it is encoded into the verify's
  // command buffer (its prologue).
  const std::size_t rcap = (std::size_t)std::max(keep, kQmvBatchMaxRows);
  const SharedBuffer& convout = verify_scratch_(40, rcap * Cd * 2);
  const SharedBuffer& ygdn = verify_scratch_(41, rcap * vald * 2);
  const std::size_t kb_off = (std::size_t)keep * keyd * 2;
  const std::size_t vb_off = 2 * kb_off;
  const bool gdn4 =
      _fn_gdn_step_ndv4.valid() && (Dv % 4 == 0) && !_gdn_force_v1;
  const unsigned gdn_dvy = gdn_step_ys_(gdn4, Dv);
  for (std::size_t gi = 0; gi < gc.layers.size(); ++gi) {
    const int L = gc.layers[gi];
    const Layer& ly = _layers[(std::size_t)L];
    const SharedBuffer* cr = _ctx->conv_slot(cid, L, 0);
    const SharedBuffer* cw = _ctx->conv_slot(cid, L, 1);
    const SharedBuffer* sr = _ctx->ssm_slot(cid, L, 0);
    const SharedBuffer* sw = _ctx->ssm_slot(cid, L, 1);
    if (!cr || !cw || !sr || !sw) { continue; }
    enc.set_function(_fn_gdn_conv1d);
    enc.set_buffer(0, *cr); enc.set_buffer(1, gc.qkv[gi]);
    enc.set_buffer(2, ly.conv_w); enc.set_buffer(3, convout);
    enc.set_constant(4, keep); enc.set_constant(5, Cd);
    enc.set_constant(6, Kc); enc.set_constant(7, Cd);   // x_stride = Cd
    enc.set_constant(8, keyd); enc.set_buffer(9, *cw);
    enc.dispatch({(unsigned)Cd, 1, 1}, {256, 1, 1});
    encode_gdn_qk_norm_(enc, convout, 0, kb_off, keep * Hk);
    enc.set_function(gdn_step_fn_(gdn4));
    enc.set_buffer(0, convout, 0); enc.set_buffer(1, convout, kb_off);
    enc.set_buffer(2, convout, vb_off); enc.set_buffer(3, gc.gbuf[gi]);
    enc.set_buffer(4, gc.betabuf[gi]); enc.set_buffer(5, *sr);
    enc.set_buffer(6, ygdn); enc.set_buffer(7, *sw);
    enc.set_constant(8, keep);
    enc.set_constant(9, _gdn_strided_v ? -Hk : Hk);
    enc.set_constant(10, Hv);
    enc.dispatch({32, gdn_dvy, (unsigned)Hv}, {32, 4, 1});
  }
}

bool
MetalQwenModel::dflash_decode(ContextId cid, std::int32_t first_token,
                              int n_steps, std::vector<std::int32_t>& out_ids,
                              const MtpDecodeCtl& ctl, int block,
                              SpecStats* stats)
{
  out_ids.clear();
  if (ctl.hit_stop) { *ctl.hit_stop = false; }
  if (stats) { *stats = SpecStats{}; }
  if (!_dflash || !_dflash_hooks || n_steps <= 0) { return false; }
  if (_cfg.hc()) {
    return dflash_decode_hc_(cid, first_token, n_steps, out_ids, ctl, block,
                             stats);
  }
  if (!ensure_decode_scratch_()) { return false; }
  const Config& c = _cfg;
  const DFlashConfig& dc = _dflash->config();
  // Block length: the anchor plus the drafts the verifier sees -- fixed
  // when asked for, else adapted per round (DFlashTuner).
  const bool adaptive = block <= 0;
  const int Lmax = std::max(dc.block_size, 2);
  int Lb = adaptive ? Lmax : std::max(2, std::min(block, Lmax));
  const GpuSamplerParams& sp = ctl.sampler;
  const bool sampling = !sp.greedy;
  if (sampling && !_fn_sample.valid()) { return false; }
  if (!_fn_argmax.valid()) { return false; }
  const bool penal = sampling && (sp.repetition_penalty != 1.0f ||
                                  sp.presence_penalty != 0.0f);
  // KV slot of the first decoded token: anchors the RoPE offset and the
  // per-slot sampling seed (see mtp_decode).
  const int seed_slot0 = _ctx->seq_len_of(cid);
  const int rope_delta =
      (ctl.rope_first < 0) ? 0 : (ctl.rope_first - seed_slot0);
  dflash_bind_ctx_(cid);
  // GDN double buffer: slot 0 holds the round's starting state, the
  // verify writes slot 1. Depth 2 = three slots, so a replay (0 -> 1)
  // followed by the next verify (1 -> 2) never writes what it reads.
  if (!_ctx->gdn_ring_begin(cid, 2)) { return false; }

  const int H = c.hidden;
  const int nT = (int)dc.target_layer_ids.size();
  GdnVerifyCache gcache;
  for (int L = 0; L < c.n_layers; ++L) {
    if (c.layer_is_full(L) || _ctx->conv_state(cid, L) == nullptr) {
      continue;
    }
    gcache.layers.push_back(L);
    gcache.qkv.push_back(
        _mc->make_shared_buffer((std::size_t)Lb * c.gdn_conv_dim * 2));
    gcache.gbuf.push_back(
        _mc->make_shared_buffer((std::size_t)Lb * c.gdn_v_heads * 4));
    gcache.betabuf.push_back(
        _mc->make_shared_buffer((std::size_t)Lb * c.gdn_v_heads * 4));
  }
  SharedBuffer taps =
      _mc->make_shared_buffer((std::size_t)nT * Lb * H * 2);
  SharedBuffer ids = _mc->make_shared_buffer((std::size_t)Lb * 4);
  SharedBuffer blk = _mc->make_shared_buffer((std::size_t)Lb * 4);
  SharedBuffer x = _mc->make_shared_buffer((std::size_t)Lb * H * 2);
  if (taps.empty() || ids.empty() || blk.empty() || x.empty()) {
    _ctx->gdn_ring_end(cid);
    return false;
  }
  auto* idp = static_cast<std::int32_t*>(ids.contents());
  auto* blkp = static_cast<std::int32_t*>(blk.contents());

  // Penalised sampling: the seen-set pdecode holds -- `prime` and every
  // token kept so far; each verify row adds the block's tokens up to it.
  // Kept in a GPU buffer and spread into the rows by seen_rows_from_ids
  // inside the round's command buffer, so the draft need not be read
  // back first: the host build cost a round its own command buffer and a
  // wait (14 of a 46 ms round on an M5 Ultra). VPIPE_DFLASH_SEEN_GPU=0
  // builds them on the host as before.
  static const bool seen_gpu_on = [] {
    const char* e = std::getenv("VPIPE_DFLASH_SEEN_GPU");
    return e == nullptr || std::atoi(e) != 0;
  }();
  const bool gpu_seen = penal && seen_gpu_on && _fn_seen_rows.valid();
  std::vector<std::uint8_t> seen_host;
  SharedBuffer seen_buf, seen_rows;
  std::uint8_t* seen_base = nullptr;
  if (gpu_seen) {
    seen_buf = _mc->make_shared_buffer((std::size_t)c.vocab);
    seen_rows = _mc->make_shared_buffer((std::size_t)Lb * c.vocab);
    if (seen_buf.empty() || seen_rows.empty()) {
      _ctx->gdn_ring_end(cid);
      return false;
    }
    seen_base = static_cast<std::uint8_t*>(seen_buf.contents());
  } else if (penal) {
    seen_host.resize((std::size_t)c.vocab);
    seen_base = seen_host.data();
  }
  if (penal) {
    std::memset(seen_base, 0, (std::size_t)c.vocab);
    for (const std::int32_t t : ctl.prime) {
      if (t >= 0 && t < c.vocab) { seen_base[(std::size_t)t] = 1; }
    }
  }

  // What a round leaves owed to the next one's command buffer: the GDN
  // replay of a partial accept, and the kept rows' taps for the drafter.
  int pend_keep = 0;
  int pend_rows = 0, pend_pos = 0, pend_L = 0;
  auto encode_owed = [&](ComputeEncoder& enc) {
    if (pend_keep > 0 && !vskip_(kVsReplay)) {
      encode_gdn_replay2_(enc, cid, pend_keep, gcache);
      _ctx->gdn_ring_advance(cid);
      pend_keep = 0;
    }
    if (pend_keep > 0) {   // replay left out (profiling): still advance
      _ctx->gdn_ring_advance(cid);
      pend_keep = 0;
    }
    if (pend_rows > 0) {
      if (!vskip_(kVsIngest)) {
        _dflash->encode_ingest(enc, taps, pend_L, 0, pend_rows, pend_pos);
      }
      pend_rows = 0;
    }
  };

  using clk = std::chrono::steady_clock;
  // VPIPE_DFLASH_PROFILE=2 commits the draft on its own, to split a
  // round's time between the drafter and the verify (costs a sync).
  static const bool prof_split = [] {
    const char* e = std::getenv("VPIPE_DFLASH_PROFILE");
    return e != nullptr && std::atoi(e) >= 2;
  }();
  double draft_ms = 0.0;
  if (std::getenv("VPIPE_MTP_VPROFILE") != nullptr) {
    _vstats.vp_main = _vstats.vp_vhead = _vstats.vp_mtp = 0.0;
    _vstats.vp_n = 0;
  }
  _vstats.alloc = _vstats.enc = _vstats.wait = 0.0;
  _vstats.n = 0;
  _vstats.marks.clear();
  (void)metal_compute::CommandStream::take_gpu_spans();
  double gpu0 = 0.0;
  metal_compute::CommandStream::gpu_time_stats(&gpu0, nullptr);
  SpecStats st;
  int pos = seed_slot0;            // KV slot of this round's anchor
  std::int32_t anchor = first_token;
  bool terminate = false;
  bool failed = false;
  while (!terminate && (int)out_ids.size() < n_steps) {
    // Never draft past the budget: a round keeps at most L tokens.
    const int budget = n_steps - (int)out_ids.size();
    const int L = adaptive ? _dflash_tuner.pick(std::min(budget, Lmax))
                           : std::min(Lb, budget);
    idp[0] = anchor;
    if (L >= 2) { _dflash->fill_block_ids(blkp, anchor, L); }
    auto draft_enc = [&](ComputeEncoder& enc) {
      encode_owed(enc);
      if (L >= 2 && !vskip_(kVsDraft)) {
        _dflash->encode_draft(enc, *_dflash_hooks, blk, L, pos, ids, 1);
      }
    };
    auto embed_enc = [&](ComputeEncoder& enc) {
      _dflash_hooks->encode_embed(enc, ids, 0, x, L);
    };
    VerifyOpts vo;
    vo.tap_layers = &dc.target_layer_ids;
    vo.taps = &taps;
    vo.gdn_ring2 = true;
    // Row k's seen-set from the drafted ids, on the GPU (gpu_seen).
    auto seen_enc = [&](ComputeEncoder& enc) {
      enc.set_function(_fn_seen_rows);
      enc.set_buffer(0, seen_buf); enc.set_buffer(1, ids);
      enc.set_buffer(2, seen_rows);
      enc.set_constant(3, c.vocab); enc.set_constant(4, L);
      enc.dispatch({(unsigned)c.vocab, (unsigned)L, 1}, {256, 1, 1});
    };
    if (gpu_seen) { vo.seen_rows = &seen_rows; }
    const auto t0 = clk::now();
    if ((penal && !gpu_seen) || prof_split) {
      // The host's per-row seen-sets need the drafts read back first.
      metal_compute::CommandStream& ds = spec_stream_();
      {
        ComputeEncoder enc = ds.begin_compute();
        draft_enc(enc);
      }
      ds.commit().wait();
      draft_ms += std::chrono::duration<double, std::milli>(
          clk::now() - t0).count();
    }
    if (penal && !gpu_seen) {
      const std::size_t V = (std::size_t)c.vocab;
      _mtp_seen_rows.resize((std::size_t)L * V);
      for (int k = 0; k < L; ++k) {
        std::uint8_t* row = _mtp_seen_rows.data() + (std::size_t)k * V;
        std::memcpy(row, seen_base, V);
        for (int i = 0; i <= k; ++i) {
          const std::int32_t t = idp[i];
          if (t >= 0 && t < c.vocab) { row[(std::size_t)t] = 1; }
        }
      }
      vo.prologue = embed_enc;
    } else if (prof_split) {
      vo.prologue = [&](ComputeEncoder& enc) {
        if (gpu_seen) { seen_enc(enc); }
        embed_enc(enc);
      };
    } else {
      vo.prologue = [&](ComputeEncoder& enc) {
        draft_enc(enc);
        if (gpu_seen) { seen_enc(enc); }
        embed_enc(enc);
      };
    }
    std::vector<std::int32_t> preds;
    const bool vok = mtp_verify_chunk_(cid, x, L, &preds, nullptr, nullptr,
                                       rope_delta, sp, seed_slot0, &gcache,
                                       false, false, nullptr, {}, &vo);
    _mtp_seen_rows.clear();
    const double round_ms = std::chrono::duration<double, std::milli>(
        clk::now() - t0).count();
    st.gpu_ms += round_ms;
    if (!vok || (int)preds.size() != L) {
      // An append that failed part way leaves slots behind; give them back.
      const int extra = _ctx->seq_len_of(cid) - pos;
      if (extra > 0) { _ctx->kv_rollback(cid, extra); }
      failed = true;
      break;
    }
    ++st.rounds;
    // The longest prefix the verifier agrees with. Row 0 (the anchor) is
    // always right: it IS the last round's verified token.
    int j = 1;
    for (int i = 1; i < L; ++i) {
      if (idp[i] == preds[(std::size_t)(i - 1)]) { ++j; } else { break; }
    }
    if (adaptive) { _dflash_tuner.record(L, round_ms, j - 1); }
    // A stop token ends the decode WITHOUT being kept, as in mtp_decode.
    if (ctl.is_stop) {
      for (int i = 0; i < j; ++i) {
        if (ctl.is_stop(idp[i])) {
          j = i;
          terminate = true;
          if (ctl.hit_stop) { *ctl.hit_stop = true; }
          break;
        }
      }
    }
    int keep = 0;
    for (int i = 0; i < j && (int)out_ids.size() < n_steps; ++i) {
      out_ids.push_back(idp[i]);
      if (penal) {
        const std::int32_t t = idp[i];
        if (t >= 0 && t < c.vocab) { seen_base[(std::size_t)t] = 1; }
      }
      ++keep;
    }
    st.drafted += L - 1;
    if (keep > 1) { st.accepted += keep - 1; }
    if (ctl.next_token && keep > 0) {
      *ctl.next_token = preds[(std::size_t)(keep - 1)];
    }
    // Roll the rejected tail out: paged KV by count; the GDN state by
    // keeping slot 1 (full accept), replaying the kept prefix into it
    // (partial, owed to the next buffer), or keeping slot 0 (nothing).
    if (keep < L) { _ctx->kv_rollback(cid, L - keep); }
    if (keep == L) {
      _ctx->gdn_ring_advance(cid);
    } else if (keep > 0) {
      pend_keep = keep;
    }
    if (keep > 0) {
      pend_rows = keep;
      pend_pos = pos;
      pend_L = L;
    }
    if (ctl.on_round && keep > 0) {
      const std::span<const std::int32_t> fresh(
          out_ids.data() + (out_ids.size() - (std::size_t)keep),
          (std::size_t)keep);
      if (!ctl.on_round(fresh)) { terminate = true; }
    }
    if (keep == 0) { terminate = true; }
    if (!terminate) { anchor = preds[(std::size_t)(keep - 1)]; }
    pos += keep;
  }
  // Settle what the last round owes, so the context's state is the kept
  // tokens' and the drafter has seen them.
  if (pend_keep > 0 || pend_rows > 0) {
    metal_compute::CommandStream& fs = spec_stream_();
    {
      ComputeEncoder enc = fs.begin_compute();
      encode_owed(enc);
    }
    fs.commit().wait();
  }
  _ctx->gdn_ring_end(cid);
  if (stats) { *stats = st; }
  if (std::getenv("VPIPE_DFLASH_PROFILE") != nullptr && st.rounds > 0) {
    std::printf("[dflash] %s block %s: %zu tokens in %ld rounds (%.2f a "
                "round), accepted %ld/%ld drafts, %.1f ms/round\n",
                dc.kind(), adaptive ? "auto" : std::to_string(Lb).c_str(),
                out_ids.size(), st.rounds,
                (double)out_ids.size() / (double)st.rounds, st.accepted,
                st.drafted, st.gpu_ms / (double)st.rounds);
    if (prof_split) {
      std::printf("[dflash]   draft %.1f ms/round, verify %.1f ms/round\n",
                  draft_ms / (double)st.rounds,
                  (st.gpu_ms - draft_ms) / (double)st.rounds);
    }
    if (_vstats.n > 0) {
      const double vn = (double)_vstats.n;
      std::printf("[dflash]   verify host: scratch %.2f, encode %.2f, "
                  "commit+wait %.2f ms/round\n", _vstats.alloc / vn,
                  _vstats.enc / vn, _vstats.wait / vn);
    }
    double gpu1 = 0.0;
    metal_compute::CommandStream::gpu_time_stats(&gpu1, nullptr);
    if (gpu1 > gpu0) {
      std::printf("[dflash]   GPU busy %.1f of %.1f ms/round\n",
                  (gpu1 - gpu0) / (double)st.rounds,
                  st.gpu_ms / (double)st.rounds);
    }
    auto spans = metal_compute::CommandStream::take_gpu_spans();
    if (spans.size() > 1 && !_vstats.marks.empty()) {
      // Round to round: the last buffer's GPU end -> the host's wait
      // returning (wake) -> the next verify entered (the host's turn) ->
      // its first buffer committed (encode) -> that buffer's GPU start
      // (the driver).
      std::sort(spans.begin(), spans.end(),
                [](const auto& a, const auto& b) { return a.start < b.start; });
      double wake = 0, turn = 0, enc = 0, drv = 0, k0 = 0, k1 = 0;
      long n = 0;
      for (std::size_t r = 0; r + 1 < _vstats.marks.size(); ++r) {
        const double ret = _vstats.marks[r].second;
        const double next = _vstats.marks[r + 1].first;
        // the last buffer ending before ret, the first starting after it
        const auto* last = (const decltype(spans)::value_type*)nullptr;
        const auto* first = last;
        for (const auto& s : spans) {
          if (s.end <= ret) { last = &s; }
          if (s.start >= ret && first == nullptr) { first = &s; }
        }
        if (last == nullptr || first == nullptr) { continue; }
        wake += ret - last->end;
        turn += next - ret;
        enc += first->commit - next;
        drv += first->start - first->commit;
        k0 += first->kstart - first->commit;
        k1 += first->kend - first->kstart;
        ++n;
      }
      // The driver's work on each buffer, by its place in the round.
      {
        double kw[4] = {0, 0, 0, 0};
        long kn[4] = {0, 0, 0, 0};
        std::sort(spans.begin(), spans.end(), [](const auto& a,
                                                 const auto& b) {
          return a.commit < b.commit;
        });
        for (const auto& mk : _vstats.marks) {
          int idx = 0;
          for (const auto& sp : spans) {
            if (sp.commit < mk.first || sp.commit > mk.second) { continue; }
            const int slot = std::min(idx, 3);
            kw[slot] += sp.kend - sp.kstart;
            ++kn[slot];
            ++idx;
          }
        }
        std::printf("[dflash]   driver per buffer (ms): 1st %.2f, 2nd %.2f, "
                    "3rd %.2f, rest %.3f\n",
                    kn[0] ? kw[0] * 1e3 / kn[0] : 0.0,
                    kn[1] ? kw[1] * 1e3 / kn[1] : 0.0,
                    kn[2] ? kw[2] * 1e3 / kn[2] : 0.0,
                    kn[3] ? kw[3] * 1e3 / kn[3] : 0.0);
      }
      if (n > 0) {
        std::printf("[dflash]   round to round (ms): GPU end -> wait back "
                    "%.2f, -> next verify %.2f, -> first commit %.2f, -> GPU "
                    "start %.2f (driver picks it up %.2f, works %.2f)\n",
                    wake * 1e3 / n, turn * 1e3 / n, enc * 1e3 / n,
                    drv * 1e3 / n, k0 * 1e3 / n, k1 * 1e3 / n);
      }
    }
    _vstats.marks.clear();
    if (adaptive) {
      std::string tl;
      for (std::size_t ci = 0; ci < _dflash_tuner.cand.size(); ++ci) {
        char b[96];
        std::snprintf(b, sizeof(b), " L%d:%.0fms/%.2ftok",
                      _dflash_tuner.cand[ci], _dflash_tuner.cost[ci],
                      _dflash_tuner.expect(_dflash_tuner.cand[ci]));
        tl += b;
      }
      std::printf("[dflash]   tuner:%s\n", tl.c_str());
    }
    if (std::getenv("VPIPE_MTP_VPROFILE") != nullptr && _vstats.vp_n > 0) {
      std::printf("[dflash]   verify split: layers %.1f, head %.1f ms "
                  "(%ld verifies)\n", _vstats.vp_main / (double)_vstats.vp_n,
                  _vstats.vp_vhead / (double)_vstats.vp_n, _vstats.vp_n);
    }
  }
  return !(failed && out_ids.empty());
}

}  // namespace vpipe::genai
