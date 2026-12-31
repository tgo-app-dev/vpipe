#include "generative-models/magi2/magi2-accel.h"

#include "apple-silicon/metal-compute/command-stream.h"
#include "common/vpipe-format.h"
#include "generative-models/llama3/metal-llama-weights.h"
#include "generative-models/tensor-parallel.h"
#include "generative-models/shared/dit-flops.h"
#include "generative-models/shared/accel-settings.h"
#include "generative-models/shared/i8-gemm.h"
#include "generative-models/shared/tp-cut.h"
#include "generative-models/weight-set.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace vpipe {
namespace genai {
namespace magi2 {

using metal_compute::ComputeEncoder;
using metal_compute::ComputeFunction;
using metal_compute::MetalCompute;
using metal_compute::SharedBuffer;

namespace {

bool
env_on_(const char* name)
{
  const char* e = std::getenv(name);
  return e != nullptr && e[0] != '\0' && e[0] != '0';
}

}  // namespace

// ---- the int8 tiers --------------------------------------------------------

int
asked_i8_tier(const FlexData* accel)
{
  if (!accel::flag(accel, accel::kI8Gemm, false)) { return -1; }
  const std::string t = accel::text(accel, accel::kI8GemmTier);
  return t == accel::kI8TierTokenPlain ? 3
         : t == accel::kI8TierToken    ? 2
         : t == accel::kI8TierFast     ? 1
                                       : 0;
}

int
effective_i8_tier(int asked, bool matrix_cores)
{
  bool on = asked >= 0;
  if (const char* e = std::getenv("VPIPE_I8_GEMM")) { on = std::atoi(e) != 0; }
  if (!on || !matrix_cores) { return -1; }
  int t = std::clamp(asked, 0, 3);
  if (const char* e = std::getenv("VPIPE_I8_TIER")) {
    if (std::strcmp(e, "token_plain") == 0 || std::strcmp(e, "3") == 0) {
      t = 3;
    } else if (std::strcmp(e, "token") == 0 || std::strcmp(e, "2") == 0) {
      t = 2;
    } else if (std::strcmp(e, "fast") == 0 || std::strcmp(e, "1") == 0) {
      t = 1;
    } else if (std::strcmp(e, "accurate") == 0 || std::strcmp(e, "0") == 0) {
      t = 0;
    }
  }
  if (t < 2) { return t; }
  bool rot = t == 2;
  if (const char* e = std::getenv("VPIPE_I8_TOKEN_ROT")) {
    rot = std::atoi(e) != 0;
  }
  return rot ? 2 : 3;
}

const char*
tier_name(int tier)
{
  switch (tier) {
    case 0: return "accurate";
    case 1: return "fast";
    case 2: return "token";
    case 3: return "token_plain";
    default: return "off";
  }
}

int
held_group(int K, int tier)
{
  if (K <= 0) { return 0; }
  if (tier == 1) {
    int target = 512;
    if (const char* e = std::getenv("VPIPE_I8_FAST_GROUP")) {
      target = std::atoi(e);
    }
    for (const int g : {1024, 512, 256}) {
      if (g <= target && K % g == 0) { return g; }
    }
    return 0;
  }
  if (tier == 2 || tier == 3) {
    return K % (tier == 2 ? 256 : 64) == 0 && K <= 16384
               ? I8GemmContext::kTokenGroup
               : 0;
  }
  return 0;
}

std::uint64_t
proj_bytes(int N, int K, int tier, int bits)
{
  const std::uint64_t nk = (std::uint64_t)N * (std::uint64_t)K;
  const int gc = held_group(K, tier);
  if (gc > 0) { return nk + I8GemmContext::fast_scale_bytes(N, K, gc); }
  if (bits > 0) {
    return nk * (std::uint64_t)bits / 8u +
           2u * (std::uint64_t)N * (std::uint64_t)(K / 64) * 2u;
  }
  return nk * 2u;
}

// ---- model-quantize packs --------------------------------------------------

std::string
pack_part(const std::string& name, const char* part)
{
  static const std::string kW = ".weight";
  if (name.size() > kW.size() &&
      name.compare(name.size() - kW.size(), kW.size(), kW) == 0) {
    return name.substr(0, name.size() - kW.size()) + "." + part;
  }
  return name + "." + part;
}

std::uint64_t
stack_bytes(int m, int N, int K, int tier, const PackInfo& pk)
{
  if (held_group(K, tier) != 0 || pk.bits == 0) {
    return (std::uint64_t)m * proj_bytes(N, K, tier);
  }
  return pk.bytes;
}

namespace {

// A tensor ComfyUI quantized (a record beside it): how it is stored, or
// false (`f8` kNone) when it is not one; false with `err` when it is one
// this port cannot read.
bool
comfy_of_(const MetalLlamaWeights& src, const std::string& name,
          fp8::Weight* f8, std::string* err)
{
  *f8 = fp8::Weight{};
  const auto* ti = src.info(name);
  if (ti == nullptr || (ti->dtype != "I8" && ti->dtype != "U8")) {
    return false;
  }
  std::string e;
  if (!fp8::resolve(src, name, f8, &e, /*int8=*/true, /*nvfp4=*/true,
                    /*w4a4=*/true)) {
    if (!e.empty() && err != nullptr) { *err = e; }
    return false;
  }
  return f8->format == fp8::Format::kI8 ||
         f8->format == fp8::Format::kW4A8 ||
         f8->format == fp8::Format::kNVFP4;
}

}  // namespace

std::int64_t
logical_cols(const MetalLlamaWeights& src, const std::string& name)
{
  const auto* ti = src.info(name);
  if (ti == nullptr || ti->shape.empty()) { return 0; }
  {
    fp8::Weight f8;
    if (comfy_of_(src, name, &f8, nullptr)) {
      return fp8::logical_cols(f8, ti->shape.back());
    }
  }
  if (ti->dtype == "U32") {
    const auto* s = src.info(pack_part(name, "scales"));
    if (s != nullptr && s->shape.size() == ti->shape.size()) {
      return s->shape.back() * 64;
    }
  }
  return ti->shape.back();
}

bool
pack_of(const MetalLlamaWeights& src, const std::string& name,
        std::int64_t cols, PackInfo* out, std::string* err)
{
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = fmt("{}: {}", name, m)(); }
    return false;
  };
  *out = PackInfo{};
  const auto* q = src.info(name);
  if (q == nullptr) { return fail("missing"); }
  if (q->dtype == "I8" || q->dtype == "U8") {
    // A COMFYUI-QUANTIZED tensor: what it is, and every part's bytes.
    fp8::Weight f8;
    std::string e;
    if (!comfy_of_(src, name, &f8, &e)) {
      if (!e.empty()) { return fail(e); }
      return true;
    }
    if (q->shape.size() != 2) { return fail("not a 2-D projection"); }
    const std::int64_t K = fp8::logical_cols(f8, q->shape.back());
    if (cols > 0 && K != cols) {
      return fail(fmt("{} columns where {} are asked", K, cols)());
    }
    const std::uint64_t rows = (std::uint64_t)q->shape[0];
    std::uint64_t b = q->nbytes;
    if (!f8.scale.empty()) { b += f8.per_row ? rows * 4 : 4; }
    if (!f8.s_rel.empty()) {
      const auto* r = src.info(f8.s_rel);
      if (r == nullptr) { return fail("its relative scales are missing"); }
      b += r->nbytes;
    }
    if (!f8.codebook.empty()) { b += 16 * 4; }
    if (!f8.pre_quant.empty()) {
      return fail("an AWQ pre_quant_scale (this port does not read it)");
    }
    out->comfy = true;
    out->f8 = f8;
    out->bits = f8.format == fp8::Format::kI8 ? 8 : 4;
    out->group = 0;
    out->bytes = b;
    return true;
  }
  if (q->dtype != "U32") { return true; }
  const auto* s = src.info(pack_part(name, "scales"));
  const auto* b = src.info(pack_part(name, "biases"));
  if (s == nullptr || b == nullptr) {
    return fail("u32 codes with no scales and biases beside them");
  }
  if (s->dtype != "BF16" || b->dtype != "BF16") {
    return fail(fmt("a pack's scales in {} (this port runs bf16 scales: "
                    "quantize with run_dtype bf16)", s->dtype)());
  }
  const auto& qs = q->shape;
  if (qs.empty() || s->shape.size() != qs.size() || s->shape != b->shape) {
    return fail("the scales are not the codes' shape");
  }
  for (std::size_t i = 0; i + 1 < qs.size(); ++i) {
    if (s->shape[i] != qs[i]) {
      return fail("the scales are not the codes' shape");
    }
  }
  const std::int64_t cw = qs.back(), sg = s->shape.back();
  if (cols <= 0 || sg <= 0 || cols % sg != 0 || cw * 32 % cols != 0) {
    return fail(fmt("{} code words and {} groups a row for {} columns", cw,
                    sg, cols)());
  }
  const int group = (int)(cols / sg);
  const int bits = (int)(cw * 32 / cols);
  if (group != 64 || (bits != 4 && bits != 8)) {
    return fail(fmt("a {}-bit pack at group {} (this port runs 4 and 8 "
                    "bits at group 64)", bits, group)());
  }
  out->bits = bits;
  out->group = group;
  out->bytes = q->nbytes + s->nbytes + b->nbytes;
  return true;
}

// ---- SageAttention ---------------------------------------------------------

bool
sage_runs(const sage::Config& cfg, bool matrix_cores)
{
  return cfg.enabled && matrix_cores &&
         std::getenv("VPIPE_NO_SAGE_ATTN") == nullptr &&
         !env_on_("VPIPE_MAGI2_NO_NAX_ATTN");
}

bool
sage_pv8_at(const sage::Config& cfg, int step)
{
  if (!cfg.pv8) { return false; }
  return step < 0 || step >= std::max(0, cfg.pv8_from_step);
}

// ---- the GEMM routes -------------------------------------------------------

namespace {

// A projection loaded with `i8` false is marked so on every way out.
struct Mark16 {
  std::vector<Proj>* out;
  bool i8;
  ~Mark16()
  {
    if (!i8) {
      for (Proj& p : *out) { p.i8 = false; }
    }
  }
};

}  // namespace

Gemms::Gemms() = default;
Gemms::~Gemms() = default;

bool
Gemms::load(MetalCompute* mc, std::string* err)
{
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = m; }
    return false;
  };
  _mc = mc;
  _lib_gemm = mc->load_library("dense_gemm_bf16");
  _fn_dgemm = _lib_gemm.function("dense_gemm_t_bm64_f16");
  _fn_dgemm_bn64 = _lib_gemm.function("dense_gemm_t_bm64bn64_f16");
  if (!_fn_dgemm.valid() || !_fn_dgemm_bn64.valid()) {
    return fail("the steel GEMM kernels did not load");
  }
  // THE M5 ROUTE. It takes over only when every entry it needs loads.
  if (mc->supports_matrix_cores() && !env_on_("VPIPE_MAGI2_NO_MMA2")) {
    _lib_mma = mc->load_library("dense_gemm_mma_bf16");
    _fn_mma_n128 = _lib_mma.function("dense_gemm_mma_t_n128_f16");
    _fn_mma_deep = _lib_mma.function("dense_gemm_mma_t_n128x256_f16");
    _fn_mma_tn2 = _lib_mma.function("dense_gemm_mma_t_n128x256_tn2_f16");
    _mma = _fn_mma_n128.valid() && _fn_mma_deep.valid();
    _fn_mma_n128_b = _lib_mma.function("dense_gemm_mma_t_n128_bias_f16");
    _fn_mma_deep_b = _lib_mma.function("dense_gemm_mma_t_n128x256_bias_f16");
    _mma_bias = _fn_mma_n128_b.valid() && _fn_mma_deep_b.valid();
  }
  // A pack's per-call widening (affine_dequant.metal, the bf16 twin).
  _lib_dq = mc->load_library("affine_dequant_bf16");
  _fn_dq4 = _lib_dq.function("affine_dequant_w4g64");
  _fn_dq8 = _lib_dq.function("affine_dequant_w8g64");
  // ...and a ComfyUI tensor's (each format's kernel optional: a tensor
  // whose kernel is missing is refused at its load).
  _f8x_ok = _f8x.load(mc);
  return true;
}

bool
Gemms::comfy_parts_(WeightSet& ws, const std::string& name,
                    const PackInfo& pk, bool cached, SharedBuffer* q,
                    SharedBuffer* s, SharedBuffer* r, SharedBuffer* cb,
                    std::string* err)
{
  const MetalLlamaWeights& src = ws.src();
  const auto C = WeightSet::Residency::Copied;
  auto get = [&](const std::string& nm) {
    return cached ? ws.tensor(nm, _mc, C) : ws.read(nm, _mc, C);
  };
  // The scale as f32 (a row's, or one), as the widening reads it.
  auto f32 = [&](const std::string& nm, std::size_t rows) -> SharedBuffer {
    auto build = [&]() -> SharedBuffer {
      std::vector<float> v;
      if (!fp8::read_scale(src, pk.f8, rows, &v, err) || v.empty()) {
        return {};
      }
      SharedBuffer b = _mc->make_shared_buffer(v.size() * sizeof(float));
      if (!b.empty()) {
        std::memcpy(b.contents(), v.data(), v.size() * sizeof(float));
      }
      return b;
    };
    return cached ? ws.derived("magi2-comfy-scale/" + nm, build) : build();
  };
  const auto* ti = src.info(name);
  if (ti == nullptr || ti->shape.empty()) { return false; }
  const std::size_t rows = (std::size_t)ti->shape[0];
  *q = get(name);
  *s = pk.f8.scale.empty() ? SharedBuffer{} : f32(pk.f8.scale, rows);
  *r = pk.f8.s_rel.empty() ? SharedBuffer{} : get(pk.f8.s_rel);
  *cb = pk.f8.codebook.empty() ? SharedBuffer{} : get(pk.f8.codebook);
  return !q->empty() && (pk.f8.scale.empty() || !s->empty()) &&
         (pk.f8.s_rel.empty() || !r->empty()) &&
         (pk.f8.codebook.empty() || !cb->empty());
}

bool
Gemms::comfy_widen_(ComputeEncoder& enc, const fp8::Weight& f8,
                    const SharedBuffer& q, const SharedBuffer& s,
                    const SharedBuffer& r, const SharedBuffer& cb,
                    const SharedBuffer& dst, int N, int K) const
{
  if (!_f8x_ok) { return false; }
  fp8::Codes c;
  c.codes = &q;
  c.format = f8.format;
  c.scale = s.empty() ? nullptr : &s;
  c.per_row = f8.per_row;
  c.rot_group = f8.rot_group;
  c.s_rel = r.empty() ? nullptr : &r;
  c.codebook = cb.empty() ? nullptr : &cb;
  c.qgroup = f8.format == fp8::Format::kNVFP4 ? 16 : f8.qgroup;
  c.nibble_hi = f8.nibble_hi;
  c.swizzled = f8.swizzled;
  c.w4a4 = f8.w4a4;
  return _f8x.encode(enc, c, dst, (std::size_t)N, (std::size_t)K);
}

bool
Gemms::set_i8(int tier, bool autotune)
{
  _i8.reset();
  _i8_tier = -1;
  if (tier < 0 || _mc == nullptr) { return false; }
  auto i8 = std::make_unique<I8GemmContext>(_mc, true, /*bf16=*/true);
  i8->set_tier(tier >= 2   ? I8GemmContext::Tier::kToken
               : tier == 1 ? I8GemmContext::Tier::kFast
                           : I8GemmContext::Tier::kAccurate);
  i8->set_token_rotation(tier == 2);
  i8->set_autotune(autotune);
  if (!i8->enabled()) { return false; }
  _i8 = std::move(i8);
  _i8_tier = _i8->tier() == I8GemmContext::Tier::kAccurate ? 0
             : _i8->tier() == I8GemmContext::Tier::kFast   ? 1
             : _i8->token_rotated()                        ? 2
                                                           : 3;
  // A held layout takes its tier's GEMM at any row count -- the audio and
  // text spans are a few hundred rows -- rather than being widened back.
  if (_i8_tier >= 1) { _i8->set_min_rows(1); }
  return true;
}

bool
Gemms::load_stacked(WeightSet& ws, const std::string& name, int m, int N,
                    int K, const std::string& key, std::vector<Proj>* out,
                    std::string* err, bool want_i8)
{
  auto fail = [&](const std::string& msg) {
    if (err != nullptr) { *err = fmt("{}: {}", name, msg)(); }
    return false;
  };
  out->clear();
  const Mark16 mark{out, want_i8};
  const bool hold = _i8 && _i8_tier >= 1 && want_i8;
  const auto* info = ws.src().info(name);
  if (info == nullptr) { return fail("missing"); }
  const std::size_t nk = (std::size_t)N * (std::size_t)K;
  if (info->dtype == "I8" || info->dtype == "U8") {
    // A COMFYUI-QUANTIZED tensor (int8 ConvRot, W4A4, W4A8, NVFP4).
    PackInfo pk;
    std::string pe;
    if (!pack_of(ws.src(), name, K, &pk, &pe) || !pk.comfy) {
      return fail(pe.empty() ? "int8 / u8 with no quantization record the "
                               "port reads" : pe);
    }
    if (info->shape.size() != 2 || info->shape[0] != (std::int64_t)m * N) {
      return fail(fmt("{} rows where {} x {} are asked",
                      info->shape.empty() ? 0 : info->shape[0], m, N)());
    }
    const bool nib = pk.bits == 4;
    const bool nv = pk.f8.format == fp8::Format::kNVFP4;
    if (nv && pk.f8.swizzled && (N % 128 != 0 || (K / 16) % 4 != 0)) {
      return fail("NVFP4 slabs that do not start on a scale tile");
    }
    const int gc = hold ? _i8->fast_group(K) : 0;
    if (gc != 0) {
      // THE HELD LAYOUT: the stack widened whole to bf16 (its stored
      // arithmetic, once), then quantized into the tier's layout -- the
      // parts read uncached and consumed here.
      const std::size_t sb = I8GemmContext::fast_scale_bytes(N, K, gc);
      const std::size_t codes = (std::size_t)m * nk;
      MetalCompute* mc = _mc;
      I8GemmContext* i8 = _i8.get();
      std::string be;
      SharedBuffer both = ws.derived(
          key + "comfy/" + _i8->layout_tag(gc) + "/" + name,
          [&]() -> SharedBuffer {
            SharedBuffer q, s, r, cb;
            if (!comfy_parts_(ws, name, pk, /*cached=*/false, &q, &s, &r,
                              &cb, &be)) {
              return {};
            }
            SharedBuffer wide = mc->make_shared_buffer(codes * 2);
            SharedBuffer o =
                mc->make_shared_buffer(codes + (std::size_t)m * sb);
            if (wide.empty() || o.empty()) { return {}; }
            metal_compute::CommandStream st = mc->make_command_stream();
            bool ok = false;
            {
              ComputeEncoder e = st.begin_compute();
              ok = comfy_widen_(e, pk.f8, q, s, r, cb, wide, m * N, K) &&
                   i8->encode_quant_fast(
                       e, wide, o.subview(0, codes),
                       o.subview(codes, (std::size_t)m * sb), gc, m * N, K);
            }
            return ok && st.commit().wait_ok(nullptr) ? std::move(o)
                                                      : SharedBuffer{};
          });
      if (both.empty()) {
        return fail("the int8 layout did not build" +
                    (be.empty() ? std::string{} : ": " + be));
      }
      for (int i = 0; i < m; ++i) {
        Proj p;
        p.n = N;
        p.k = K;
        p.gc = gc;
        p.bits = pk.bits;
        p.codes = both.subview((std::size_t)i * nk, nk);
        p.scales = both.subview(codes + (std::size_t)i * sb, sb);
        out->push_back(std::move(p));
      }
      return !_keep16 || need_wdeq_(nk * 2, err);
    }
    SharedBuffer q, s, r, cb;
    std::string be;
    if (!comfy_parts_(ws, name, pk, /*cached=*/true, &q, &s, &r, &cb, &be)) {
      return fail("its parts did not read" +
                  (be.empty() ? std::string{} : ": " + be));
    }
    const std::size_t qb = nib ? nk / 2 : nk;
    const std::size_t rb =
        r.empty() ? 0 : r.byte_size() / (std::size_t)m;
    for (int i = 0; i < m; ++i) {
      Proj p;
      p.n = N;
      p.k = K;
      p.bits = pk.bits;
      p.comfy = true;
      p.f8 = pk.f8;
      p.q = q.subview((std::size_t)i * qb, qb);
      p.qs = pk.f8.per_row
                 ? s.subview((std::size_t)i * N * 4, (std::size_t)N * 4)
                 : s.subview(0, s.byte_size());
      if (!r.empty()) { p.qb = r.subview((std::size_t)i * rb, rb); }
      if (!cb.empty()) { p.qcb = cb.subview(0, cb.byte_size()); }
      p.shares = i > 0;
      out->push_back(std::move(p));
    }
    _wdeq_need = std::max<std::uint64_t>(_wdeq_need, (std::uint64_t)nk * 2);
    if (_wdeq.byte_size() < _wdeq_need) {
      _wdeq = SharedBuffer{};
      _wdeq = _mc->make_shared_buffer((std::size_t)_wdeq_need);
      if (_wdeq.empty()) { return fail("no room for its widening"); }
    }
    return true;
  }
  if (info->dtype == "U32") {
    // A MODEL-QUANTIZE PACK.
    PackInfo pk;
    std::string pe;
    if (!pack_of(ws.src(), name, K, &pk, &pe)) {
      if (err != nullptr) { *err = pe; }
      return false;
    }
    if (info->shape.size() != 2 || info->shape[0] != (std::int64_t)m * N) {
      return fail(fmt("a pack of {} rows where {} x {} are asked",
                      info->shape.empty() ? 0 : info->shape[0], m, N)());
    }
    const std::size_t qb = nk * (std::size_t)pk.bits / 8;
    const std::size_t sb64 = (std::size_t)N * (std::size_t)(K / 64) * 2;
    const int gc = hold ? _i8->fast_group(K) : 0;
    if (gc != 0 && _i8->fast_converts(pk.bits, gc)) {
      // THE HELD LAYOUT, from the pack: each value dequantized, its group
      // rotated and requantized (encode_to_fast), rows of the whole stack.
      const std::size_t sb = I8GemmContext::fast_scale_bytes(N, K, gc);
      const std::size_t codes = (std::size_t)m * nk;
      MetalCompute* mc = _mc;
      I8GemmContext* i8 = _i8.get();
      const int bits = pk.bits;
      SharedBuffer both = ws.derived(
          key + fmt("w{}g64/", bits)() + _i8->layout_tag(gc) + "/" + name,
          [&]() -> SharedBuffer {
            // The pack, read uncached and consumed here.
            const auto R = WeightSet::Residency::Copied;
            SharedBuffer q = ws.read(name, mc, R);
            SharedBuffer sc = ws.read(pack_part(name, "scales"), mc, R);
            SharedBuffer bi = ws.read(pack_part(name, "biases"), mc, R);
            SharedBuffer o =
                mc->make_shared_buffer(codes + (std::size_t)m * sb);
            if (q.empty() || sc.empty() || bi.empty() || o.empty()) {
              return {};
            }
            metal_compute::CommandStream st = mc->make_command_stream();
            bool ok = false;
            {
              ComputeEncoder e = st.begin_compute();
              ok = i8->encode_to_fast(e, q, sc, bi, o.subview(0, codes),
                                      o.subview(codes, (std::size_t)m * sb),
                                      gc, m * N, K, bits);
            }
            return ok && st.commit().wait_ok(nullptr) ? std::move(o)
                                                      : SharedBuffer{};
          });
      if (both.empty()) {
        return fail("the int8 layout did not build from the pack");
      }
      for (int i = 0; i < m; ++i) {
        Proj p;
        p.n = N;
        p.k = K;
        p.gc = gc;
        p.bits = pk.bits;
        p.codes = both.subview((std::size_t)i * nk, nk);
        p.scales = both.subview(codes + (std::size_t)i * sb, sb);
        out->push_back(std::move(p));
      }
      return !_keep16 || need_wdeq_(nk * 2, err);
    }
    const ComputeFunction& dq = pk.bits == 8 ? _fn_dq8 : _fn_dq4;
    if (!dq.valid()) { return fail("the pack's dequant kernel is missing"); }
    const auto C = WeightSet::Residency::Copied;
    SharedBuffer q = ws.tensor(name, _mc, C);
    SharedBuffer sc = ws.tensor(pack_part(name, "scales"), _mc, C);
    SharedBuffer bi = ws.tensor(pack_part(name, "biases"), _mc, C);
    if (q.empty() || sc.empty() || bi.empty()) {
      return fail("the pack did not read");
    }
    for (int i = 0; i < m; ++i) {
      Proj p;
      p.n = N;
      p.k = K;
      p.bits = pk.bits;
      p.q = q.subview((std::size_t)i * qb, qb);
      p.qs = sc.subview((std::size_t)i * sb64, sb64);
      p.qb = bi.subview((std::size_t)i * sb64, sb64);
      out->push_back(std::move(p));
    }
    // The widening scratch, at the widest pack, made now: grown at a call
    // inside a command buffer, the smaller copy would live to its end.
    _wdeq_need = std::max<std::uint64_t>(_wdeq_need, (std::uint64_t)nk * 2);
    if (_wdeq.byte_size() < _wdeq_need) {
      _wdeq = SharedBuffer{};
      _wdeq = _mc->make_shared_buffer((std::size_t)_wdeq_need);
      if (_wdeq.empty()) { return fail("no room for the pack's widening"); }
    }
    return true;
  }
  if (info->dtype != "BF16") { return fail("not bf16"); }
  if ((std::size_t)info->nbytes != (std::size_t)m * nk * 2) {
    return fail(fmt("{} bytes where [{} x {}, {}] bf16 takes {}",
                    info->nbytes, m, N, K, (std::size_t)m * nk * 2)());
  }
  const int gc = hold ? _i8->fast_group(K) : 0;
  if (gc == 0) {
    SharedBuffer w = ws.tensor(name, _mc, WeightSet::Residency::Copied);
    if (w.empty()) { return fail("did not read"); }
    for (int i = 0; i < m; ++i) {
      Proj p;
      p.n = N;
      p.k = K;
      p.w = w.subview((std::size_t)i * nk * 2, nk * 2);
      out->push_back(std::move(p));
    }
    return true;
  }
  // THE HELD LAYOUT, rows of the whole stack at once: its scales are [rows,
  // K / gc] (or [rows] at the token group), so modality i's slab is rows
  // [i N, (i + 1) N) of both.
  const std::size_t sb = I8GemmContext::fast_scale_bytes(N, K, gc);
  const std::size_t codes = (std::size_t)m * nk;
  MetalCompute* mc = _mc;
  I8GemmContext* i8 = _i8.get();
  SharedBuffer both = ws.derived(
      key + "bf16/" + _i8->layout_tag(gc) + "/" + name,
      [&]() -> SharedBuffer {
        // The bf16 weight, read uncached and consumed here.
        SharedBuffer f = ws.read(name, mc, WeightSet::Residency::Copied);
        SharedBuffer o = mc->make_shared_buffer(codes + (std::size_t)m * sb);
        if (f.empty() || o.empty()) { return {}; }
        metal_compute::CommandStream st = mc->make_command_stream();
        bool ok = false;
        {
          ComputeEncoder e = st.begin_compute();
          ok = i8->encode_quant_fast(e, f, o.subview(0, codes),
                                     o.subview(codes, (std::size_t)m * sb),
                                     gc, m * N, K);
        }
        return ok && st.commit().wait_ok(nullptr) ? std::move(o)
                                                  : SharedBuffer{};
      });
  if (both.empty()) { return fail("the int8 layout did not build"); }
  for (int i = 0; i < m; ++i) {
    Proj p;
    p.n = N;
    p.k = K;
    p.gc = gc;
    p.codes = both.subview((std::size_t)i * nk, nk);
    p.scales = both.subview(codes + (std::size_t)i * sb, sb);
    out->push_back(std::move(p));
  }
  return !_keep16 || need_wdeq_(nk * 2, err);
}

bool
Gemms::load_cut(WeightSet& ws, const std::string& name, int m, int N, int K,
                const std::vector<std::pair<int, int>>& rows, int c0, int c1,
                std::vector<Proj>* out, std::string* err, bool want_i8)
{
  auto fail = [&](const std::string& msg) {
    if (err != nullptr) { *err = fmt("{}: {}", name, msg)(); }
    return false;
  };
  out->clear();
  const Mark16 mark{out, want_i8};
  const bool hold = _i8 && _i8_tier >= 1 && want_i8;
  const auto* info = ws.src().info(name);
  if (info == nullptr) { return fail("missing"); }
  // A MODEL-QUANTIZE PACK: widened whole to bf16 on the GPU -- each value
  // the dequant every pack GEMM widens to -- and cut as the bf16 is (its
  // shares' columns fall anywhere in a group of 64). The share is then
  // held as a bf16 share is: dense, or in the tier's layout.
  SharedBuffer wide;
  if (info->dtype == "I8" || info->dtype == "U8") {
    // A COMFYUI-QUANTIZED tensor: widened whole (its stored arithmetic),
    // then cut as the bf16 is.
    PackInfo pk;
    std::string pe;
    if (!pack_of(ws.src(), name, K, &pk, &pe) || !pk.comfy) {
      return fail(pe.empty() ? "int8 / u8 with no quantization record the "
                               "port reads" : pe);
    }
    if (info->shape.size() != 2 || info->shape[0] != (std::int64_t)m * N) {
      return fail(fmt("{} rows where {} x {} are asked",
                      info->shape.empty() ? 0 : info->shape[0], m, N)());
    }
    SharedBuffer q, s, r, cb;
    std::string be;
    if (!comfy_parts_(ws, name, pk, /*cached=*/false, &q, &s, &r, &cb,
                      &be)) {
      return fail("its parts did not read" +
                  (be.empty() ? std::string{} : ": " + be));
    }
    wide = _mc->make_shared_buffer((std::size_t)m * N * K * 2);
    if (wide.empty()) { return fail("no room to widen it"); }
    metal_compute::CommandStream& st = cut_stream_();
    bool ok = false;
    {
      ComputeEncoder e = st.begin_compute();
      ok = comfy_widen_(e, pk.f8, q, s, r, cb, wide, m * N, K);
    }
    if (!ok || !st.commit().wait_ok(nullptr)) {
      return fail("it did not widen");
    }
  } else if (info->dtype == "U32") {
    PackInfo pk;
    std::string pe;
    if (!pack_of(ws.src(), name, K, &pk, &pe)) {
      if (err != nullptr) { *err = pe; }
      return false;
    }
    if (info->shape.size() != 2 || info->shape[0] != (std::int64_t)m * N) {
      return fail(fmt("a pack of {} rows where {} x {} are asked",
                      info->shape.empty() ? 0 : info->shape[0], m, N)());
    }
    const ComputeFunction& dq = pk.bits == 8 ? _fn_dq8 : _fn_dq4;
    if (!dq.valid()) { return fail("the pack's dequant kernel is missing"); }
    const auto R = WeightSet::Residency::Copied;
    SharedBuffer q = ws.read(name, _mc, R);
    SharedBuffer sc = ws.read(pack_part(name, "scales"), _mc, R);
    SharedBuffer bi = ws.read(pack_part(name, "biases"), _mc, R);
    wide = _mc->make_shared_buffer((std::size_t)m * N * K * 2);
    if (q.empty() || sc.empty() || bi.empty() || wide.empty()) {
      return fail("the pack did not read");
    }
    metal_compute::CommandStream& st = cut_stream_();
    {
      ComputeEncoder e = st.begin_compute();
      e.set_function(dq);
      e.set_buffer(0, q);
      e.set_buffer(1, sc);
      e.set_buffer(2, bi);
      e.set_buffer(3, wide);
      e.set_constant(4, K);
      e.set_constant(5, m * N);
      e.dispatch({(unsigned)(K / (pk.bits == 8 ? 4 : 8)),
                  (unsigned)(m * N), 1},
                 {64, 1, 1});
    }
    if (!st.commit().wait_ok(nullptr)) {
      return fail("the pack did not widen");
    }
  } else if (info->dtype != "BF16") {
    return fail("not bf16");
  } else if ((std::size_t)info->nbytes != (std::size_t)m * N * K * 2) {
    return fail(fmt("{} bytes where [{} x {}, {}] bf16 takes {}",
                    info->nbytes, m, N, K, (std::size_t)m * N * K * 2)());
  }
  if (c1 <= 0) { c1 = K; }
  int nl = 0;
  for (const auto& [a, b] : rows) {
    if (a < 0 || b > N || a >= b) { return fail("a share outside its rows"); }
    nl += b - a;
  }
  if (nl <= 0 || c0 < 0 || c1 > K || c0 >= c1) {
    return fail("an empty share");
  }
  const int kl = c1 - c0;
  // Every slab's rows, in order, as rows of the stacked tensor.
  std::vector<std::pair<int, int>> all;
  for (int i = 0; i < m; ++i) {
    for (const auto& [a, b] : rows) { all.emplace_back(i * N + a, i * N + b); }
  }
  SharedBuffer cut;
  if (!wide.empty()) {
    cut = tp_cut(_mc, wide, m * N, all, (std::size_t)c0 * 2,
                 (std::size_t)c1 * 2);
    wide = SharedBuffer{};
  } else {
    if (c0 == 0 && c1 == K) {
      cut = tp_read_rows(_mc, ws.src(), name, "BF16", m * N, all);
    }
    if (cut.empty()) {
      SharedBuffer f = ws.read(name, _mc, WeightSet::Residency::Copied);
      if (f.empty()) { return fail("did not read"); }
      cut = tp_cut(_mc, f, m * N, all, (std::size_t)c0 * 2,
                   (std::size_t)c1 * 2);
    }
  }
  if (cut.empty()) { return fail("the share did not cut"); }
  const std::size_t nk = (std::size_t)nl * (std::size_t)kl;
  const int gc = hold ? _i8->fast_group(kl) : 0;
  if (gc == 0) {
    for (int i = 0; i < m; ++i) {
      Proj p;
      p.n = nl;
      p.k = kl;
      p.w = cut.subview((std::size_t)i * nk * 2, nk * 2);
      out->push_back(std::move(p));
    }
    return true;
  }
  // The share's layout, converted from the cut (consumed here).
  const std::size_t sb = I8GemmContext::fast_scale_bytes(nl, kl, gc);
  const std::size_t codes = (std::size_t)m * nk;
  SharedBuffer o = _mc->make_shared_buffer(codes + (std::size_t)m * sb);
  if (o.empty()) { return fail("no room for the share's int8 layout"); }
  metal_compute::CommandStream& st = cut_stream_();
  bool ok = false;
  {
    ComputeEncoder e = st.begin_compute();
    ok = _i8->encode_quant_fast(e, cut, o.subview(0, codes),
                                o.subview(codes, (std::size_t)m * sb), gc,
                                m * nl, kl);
  }
  if (!ok || !st.commit().wait_ok(nullptr)) {
    return fail("the share's int8 layout did not build");
  }
  for (int i = 0; i < m; ++i) {
    Proj p;
    p.n = nl;
    p.k = kl;
    p.gc = gc;
    p.codes = o.subview((std::size_t)i * nk, nk);
    p.scales = o.subview(codes + (std::size_t)i * sb, sb);
    out->push_back(std::move(p));
  }
  return !_keep16 || need_wdeq_(nk * 2, err);
}

metal_compute::CommandStream&
Gemms::cut_stream_()
{
  if (!_cut_cs) { _cut_cs = _mc->make_command_stream(); }
  return *_cut_cs;
}

int
Gemms::band_rows(int N, int K)
{
  return std::max(128, (int)(((std::size_t)1 << 30) /
                             (std::size_t)std::max(1, std::max(N, K))) /
                           128 * 128);
}

void
Gemms::dense(ComputeEncoder& enc, const SharedBuffer& x, std::size_t x_off,
             const SharedBuffer& w, std::size_t w_off, const SharedBuffer& y,
             std::size_t y_off, int M, int N, int K,
             const SharedBuffer* bias) const
{
  if (M <= 0 || N <= 0) { return; }
  if (_flops != nullptr) { _flops->gemm(M, N, K); }
  dense_(enc, x, x_off, w, w_off, y, y_off, M, N, K,
         fused_bias() ? bias : nullptr);
}

void
Gemms::dense_(ComputeEncoder& enc, const SharedBuffer& x, std::size_t x_off,
              const SharedBuffer& w, std::size_t w_off, const SharedBuffer& y,
              std::size_t y_off, int M, int N, int K,
              const SharedBuffer* bias) const
{
  if (M <= 0 || N <= 0) { return; }
  const int band = band_rows(N, K);
  for (int r0 = 0; r0 < M; r0 += band) {
    const int rn = std::min(band, M - r0);
    const std::size_t xo = x_off + (std::size_t)r0 * K * 2;
    const std::size_t yo = y_off + (std::size_t)r0 * N * 2;
    if (_mma && rn >= 64) {
      int RN = 256;
      const ComputeFunction* fn = &_fn_mma_deep;
      if (bias != nullptr) {
        // The bias in the epilogue (f32, one rounding): no tn2 twin.
        fn = K < 6144 ? &_fn_mma_n128_b : &_fn_mma_deep_b;
        RN = K < 6144 ? 128 : 256;
      } else if (K < 6144) {
        fn = &_fn_mma_n128;
        RN = 128;
      } else if (K < 12288 && _fn_mma_tn2.valid()) {
        fn = &_fn_mma_tn2;
        RN = 512;
      }
      enc.set_function(*fn);
      enc.set_buffer(0, x, xo);
      enc.set_buffer(1, w, w_off);
      enc.set_buffer(2, bias != nullptr ? *bias : w,
                     bias != nullptr ? 0 : w_off);
      enc.set_buffer(3, y, yo);
      enc.set_constant(4, K);
      enc.set_constant(5, N);
      enc.set_constant(6, rn);
      enc.set_constant(7, 0);
      enc.dispatch({(unsigned)(((N + RN - 1) / RN) * 256),
                    (unsigned)((rn + 127) / 128), 1},
                   {256, 1, 1});
      continue;
    }
    const bool bn64 = N >= 512;
    enc.set_function(bn64 ? _fn_dgemm_bn64 : _fn_dgemm);
    enc.set_buffer(0, x, xo);
    enc.set_buffer(1, w, w_off);
    enc.set_buffer(2, bias != nullptr ? *bias : w,
                   bias != nullptr ? 0 : w_off);
    enc.set_buffer(3, y, yo);
    enc.set_constant(4, K);
    enc.set_constant(5, N);
    enc.set_constant(6, rn);
    enc.set_constant(7, bias != nullptr ? 1 : 0);
    const unsigned gx =
        (unsigned)(((N + (bn64 ? 63 : 31)) / (bn64 ? 64 : 32)) * 32);
    enc.dispatch({gx, (unsigned)(((rn + 63) / 64) * 2), 2}, {32, 2, 2});
  }
}

void
Gemms::proj(ComputeEncoder& enc, const SharedBuffer& x, std::size_t x_off,
            const Proj& p, const SharedBuffer& y, std::size_t y_off,
            int M) const
{
  if (M <= 0) { return; }
  // Counted once, as asked: every route below does this arithmetic.
  if (_flops != nullptr) { _flops->gemm(M, p.n, p.k); }
  // A pack kept as stored: widened to bf16 once a call, then the bf16
  // weight's routes over the widened copy.
  if (p.packed() && !widen_(enc, p)) { return; }
  const SharedBuffer& w = p.packed() ? _wdeq : p.w;
  if (!_i8 || !p.i8) {
    ++_n_dense;
    dense_(enc, x, x_off, w, 0, y, y_off, M, p.n, p.k);
    return;
  }
  const SharedBuffer none;
  const int band = band_rows(p.n, p.k);
  for (int r0 = 0; r0 < M; r0 += band) {
    const int rn = std::min(band, M - r0);
    const std::size_t xo = x_off + (std::size_t)r0 * p.k * 2;
    const std::size_t yo = y_off + (std::size_t)r0 * p.n * 2;
    if (p.held()) {
      if (_i8->gemm_fast(enc, x, xo / 2, p.codes, p.scales, p.gc, none, y,
                         yo / 2, rn, p.n, p.k)) {
        ++_n_i8;
        continue;
      }
      // Declined (the tier's floor): widened back to bf16.
      const std::size_t need = (std::size_t)p.n * p.k * 2;
      if (_wdeq.byte_size() < need) { _wdeq = _mc->make_shared_buffer(need); }
      if (_wdeq.empty() ||
          !_i8->encode_dequant_fast(enc, p.codes, p.scales, p.gc, _wdeq, p.n,
                                    p.k)) {
        return;
      }
      ++_n_dense;
      dense_(enc, x, xo, _wdeq, 0, y, yo, rn, p.n, p.k);
      continue;
    }
    // The bf16 weight: the int8 requant route where the context takes the
    // shape (K >= 1024 and the rows, on any tier -- a depth a held layout
    // cannot take stays accurate), else dense.
    if (_i8->gemm(enc, x, xo / 2, w, y, yo / 2, rn, p.n, p.k)) {
      ++_n_i8;
      continue;
    }
    ++_n_dense;
    dense_(enc, x, xo, w, 0, y, yo, rn, p.n, p.k);
  }
}

bool
Gemms::need_wdeq_(std::uint64_t bytes, std::string* err)
{
  _wdeq_need = std::max(_wdeq_need, bytes);
  if (_wdeq.byte_size() < _wdeq_need) {
    _wdeq = SharedBuffer{};
    _wdeq = _mc->make_shared_buffer((std::size_t)_wdeq_need);
    if (_wdeq.empty()) {
      if (err != nullptr) { *err = "no room for the 16-bit rows' widening"; }
      return false;
    }
  }
  return true;
}

void
Gemms::proj_rows(ComputeEncoder& enc, const SharedBuffer& x,
                 std::size_t x_off, const Proj& p, const SharedBuffer& y,
                 std::size_t y_off, int M, int r16) const
{
  const int r = std::max(0, std::min(r16, M));
  proj(enc, x, x_off, p, y, y_off, r);
  if (r < M) {
    proj16(enc, x, x_off + (std::size_t)r * p.k * 2, p, y,
           y_off + (std::size_t)r * p.n * 2, M - r);
  }
}

void
Gemms::proj16(ComputeEncoder& enc, const SharedBuffer& x, std::size_t x_off,
              const Proj& p, const SharedBuffer& y, std::size_t y_off,
              int M) const
{
  if (M <= 0) { return; }
  if (_flops != nullptr) { _flops->gemm(M, p.n, p.k); }
  const SharedBuffer* w = &p.w;
  if (p.packed()) {
    if (!widen_(enc, p)) { return; }
    w = &_wdeq;
  } else if (p.held()) {
    const std::size_t need = (std::size_t)p.n * p.k * 2;
    if (_wdeq.byte_size() < need ||
        !_i8->encode_dequant_fast(enc, p.codes, p.scales, p.gc, _wdeq, p.n,
                                  p.k)) {
      return;
    }
    ++_n_widened;
    w = &_wdeq;
  }
  ++_n_dense;
  dense_(enc, x, x_off, *w, 0, y, y_off, M, p.n, p.k);
}

bool
Gemms::act_rotated(int gc) const noexcept
{
  if (!_i8) { return false; }
  return gc == I8GemmContext::kTokenGroup ? _i8->token_rotated() : gc > 0;
}

bool
Gemms::act_scratch(int M, int K, int gc, SharedBuffer* xq,
                   SharedBuffer* as) const
{
  return _i8 && _i8->fast_act_scratch(M, K, gc, xq, as);
}

bool
Gemms::quantized_accepts(const Proj& p, int M) const noexcept
{
  return _i8 && p.held() && _i8->fast_accepts(M, p.n, p.k);
}

bool
Gemms::proj_quantized(ComputeEncoder& enc, const Proj& p,
                      const SharedBuffer& y, std::size_t y_off, int M) const
{
  if (!_i8 || !p.held() || M <= 0 ||
      !_i8->gemm_fast_quantized(enc, p.codes, p.scales, p.gc,
                                SharedBuffer{}, y, y_off / 2, M, p.n,
                                p.k)) {
    return false;
  }
  if (_flops != nullptr) { _flops->gemm(M, p.n, p.k); }
  ++_n_i8;
  return true;
}

bool
Gemms::widen_(ComputeEncoder& enc, const Proj& p) const
{
  const std::size_t need = (std::size_t)p.n * (std::size_t)p.k * 2;
  if (p.comfy) {
    if (_wdeq.byte_size() < need ||
        !comfy_widen_(enc, p.f8, p.q, p.qs, p.qb, p.qcb, _wdeq, p.n, p.k)) {
      return false;
    }
    ++_n_widened;
    return true;
  }
  const ComputeFunction& fn = p.bits == 8 ? _fn_dq8 : _fn_dq4;
  if (_wdeq.byte_size() < need || !fn.valid()) { return false; }
  enc.set_function(fn);
  enc.set_buffer(0, p.q);
  enc.set_buffer(1, p.qs);
  enc.set_buffer(2, p.qb);
  enc.set_buffer(3, _wdeq);
  enc.set_constant(4, p.k);
  enc.set_constant(5, p.n);
  enc.dispatch({(unsigned)(p.k / (p.bits == 8 ? 4 : 8)), (unsigned)p.n, 1},
               {64, 1, 1});
  ++_n_widened;
  return true;
}

void
Gemms::tune_pending()
{
  if (_i8) { _i8->tune_pending(_mc); }
}

void
Gemms::release_scratch()
{
  if (_i8) { _i8->release_scratch(); }
  // A pack's widening stays: a generation after this one needs it whole.
  if (_wdeq_need == 0) { _wdeq = SharedBuffer{}; }
}

namespace {

// What the int8 context holds for a forward's projections at `tier`: each
// of its buffers at the largest shape that reaches it (reserve()).
struct I8Plan {
  std::uint64_t xq = 0, as = 0, wq = 0, ws = 0;   // its four buffers
  std::uint64_t nw = 0, mw = 0;                   // the accurate GEMMs'
  bool deep = false;
  // The (rows, k) and (n, k) reserve() is asked for, per buffer.
  std::vector<std::pair<int, int>> act, w;
};

I8Plan
i8_plan_(int tier, int M, const std::vector<Gemms::Shape>& projs)
{
  I8Plan p;
  if (tier < 0 || M <= 0) { return p; }
  for (const Gemms::Shape& s : projs) {
    const bool held = held_group(s.k, tier) != 0;
    const bool acc = !held && s.k >= 1024;
    if (!held && !acc) { continue; }          // the dense GEMM
    const int m = s.rows > 0 ? std::min(s.rows, M) : M;
    const int rows = std::min(m, Gemms::band_rows(s.n, s.k));
    p.xq = std::max<std::uint64_t>(
        p.xq, I8GemmContext::act_codes_bytes(rows, s.k));
    p.as = std::max<std::uint64_t>(
        p.as, I8GemmContext::act_scale_bytes(rows, s.k));
    p.act.emplace_back(rows, s.k);
    if (!acc) { continue; }
    p.wq = std::max<std::uint64_t>(
        p.wq, I8GemmContext::act_codes_bytes(s.n, s.k));
    p.ws = std::max<std::uint64_t>(
        p.ws, I8GemmContext::act_scale_bytes(s.n, s.k));
    p.w.emplace_back(s.n, s.k);
    p.nw = std::max<std::uint64_t>(p.nw, (std::uint64_t)s.n);
    p.mw = std::max<std::uint64_t>(p.mw, (std::uint64_t)rows);
    p.deep = p.deep || s.k >= 9216;
  }
  return p;
}

// A buffer's bytes as the device holds it: whole 16 KB pages.
std::uint64_t
paged_(std::uint64_t b)
{
  return (b + 16383) / 16384 * 16384;
}

}  // namespace

bool
Gemms::reserve(int M, const std::vector<Shape>& projs)
{
  if (!_i8) { return true; }
  const I8Plan p = i8_plan_(_i8_tier, M, projs);
  bool ok = true;
  for (const auto& a : p.act) {
    ok = ok && _i8->reserve(a.first, a.second, 0, 0);
  }
  for (const auto& w : p.w) {
    ok = ok && _i8->reserve(0, 0, w.first, w.second);
  }
  return ok;
}

std::uint64_t
Gemms::i8_scratch_bytes(int tier, bool autotune, int M,
                        const std::vector<Shape>& projs)
{
  const I8Plan p = i8_plan_(tier, M, projs);
  std::uint64_t b = paged_(p.xq) + paged_(p.as) + paged_(p.wq) +
                    paged_(p.ws);
  if (p.wq == 0 || !autotune) { return b; }
  // Where the accurate route runs and its tuner with it: the tuner's
  // output rows and the split-K planes.
  b += paged_(2048u * p.nw * 2u);       // the tuner's rows (its kTuneRows)
  const std::uint64_t budget = (std::uint64_t)512 << 20;
  const std::uint64_t m64 = (p.mw + 63) / 64 * 64;
  const std::uint64_t two = 2u * m64 * p.nw * 4u;
  b += p.deep ? budget : std::min(two, budget);    // the split planes
  return b;
}

std::uint64_t
checkpoint_id(const MetalLlamaWeights& src)
{
  std::uint64_t h = 1469598103934665603ull;
  auto mix = [&](const void* p, std::size_t n) {
    const auto* b = static_cast<const std::uint8_t*>(p);
    for (std::size_t i = 0; i < n; ++i) {
      h = (h ^ b[i]) * 1099511628211ull;
    }
  };
  std::vector<std::string> names = src.tensor_names();
  std::sort(names.begin(), names.end());
  for (std::size_t i = 0; i < names.size(); ++i) {
    const std::string& nm = names[i];
    const auto* ti = src.info(nm);
    if (ti == nullptr) { continue; }
    mix(nm.data(), nm.size());
    mix(ti->dtype.data(), ti->dtype.size());
    for (std::int64_t d : ti->shape) { mix(&d, sizeof d); }
    // 64 bytes at its start, middle and end: a fine-tune that moved any
    // projection kind, or some experts of a stack, shows in one of them.
    const std::uint64_t n = std::min<std::uint64_t>(64, ti->nbytes);
    if (n == 0) { continue; }
    for (const std::uint64_t at :
         {std::uint64_t(0), (ti->nbytes - n) / 2, ti->nbytes - n}) {
      std::uint8_t b[64] = {};
      if (src.pread_range_into(nm, at, (std::size_t)n, b)) {
        mix(b, (std::size_t)n);
      }
    }
  }
  return h;
}

bool
tp_checks_checkpoint(const TpShare& share)
{
  return share.active() && share.extra.is_object() &&
         share.extra.as_object().contains(tp_extra::kCheckpointId) &&
         share.extra.as_object().at(tp_extra::kCheckpointId).as_bool(false);
}

bool
tp_same_checkpoint(MetalCompute* mc, TpChannel& ch, int ranks,
                   std::uint64_t id, std::uint64_t seq, std::string* err)
{
  // The id's four 16-bit pieces, exact in f32; the others' come back
  // copied (two ranks) or summed (more): (ranks - 1) times each.
  constexpr std::size_t kN = 8;
  SharedBuffer mine = mc->make_shared_buffer(kN * 4);
  SharedBuffer theirs = mc->make_shared_buffer(kN * 4);
  if (mine.empty() || theirs.empty()) {
    if (err != nullptr) { *err = "no room for the checkpoint's identity"; }
    return false;
  }
  auto* m = static_cast<float*>(mine.contents());
  auto* o = static_cast<float*>(theirs.contents());
  for (std::size_t i = 0; i < kN; ++i) {
    m[i] = i < 4 ? (float)((id >> (16 * i)) & 0xffffu) : 0.0f;
    o[i] = 0.0f;
  }
  std::string xe;
  bool ok = false;
  try {
    ok = ch.exchange(mine.contents(), theirs.contents(), kN * 4,
                     TpDType::kF32, seq, &xe);
  } catch (...) {
    xe = "the transport threw";
  }
  try {
    ch.forget(mine.contents(), kN * 4);
    ch.forget(theirs.contents(), kN * 4);
  } catch (...) {
  }
  if (!ok) {
    if (err != nullptr) { *err = "the checkpoints' exchange: " + xe; }
    return false;
  }
  const float k = (float)std::max(1, ranks - 1);
  for (std::size_t i = 0; i < kN; ++i) {
    if (o[i] != m[i] * k) {
      std::uint64_t peer = 0;
      for (std::size_t j = 0; j < 4; ++j) {
        peer |= (std::uint64_t)(o[j] / k) << (16 * j);
      }
      if (err != nullptr) {
        *err = fmt("the ranks run different checkpoints (this one {:016x}, "
                   "{} {:016x}) -- a compressed copy beside its original, "
                   "or two models of one shape: run the same on every "
                   "rank",
                   id, ranks > 2 ? "the others' about" : "the other's",
                   peer)();
      }
      return false;
    }
  }
  return true;
}

}  // namespace magi2
}  // namespace genai
}  // namespace vpipe
