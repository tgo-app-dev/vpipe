#include "generative-models/shared/fp8-expand.h"

#include "apple-silicon/metal-compute/compute-encoder.h"
#include "apple-silicon/metal-compute/metal-compute.h"
#include "common/vpipe-format.h"
#include "generative-models/llama3/metal-llama-weights.h"

#include <cstdint>
#include <cstring>

namespace vpipe::genai::fp8 {

using metal_compute::ComputeEncoder;
using metal_compute::MetalCompute;
using metal_compute::SharedBuffer;

bool
Expander::load(MetalCompute* mc)
{
  if (mc == nullptr) { return false; }
  _lib    = mc->load_library("affine_dequant_bf16");
  _e4m3   = _lib.function("fp8_e4m3_dequant");
  _e5m2   = _lib.function("fp8_e5m2_dequant");
  _e4m3_s = _lib.function("fp8_e4m3_dequant_scaled");
  _e5m2_s = _lib.function("fp8_e5m2_dequant_scaled");
  _i8_s   = _lib.function("i8_dequant_scaled");
  _i8_rot = _lib.function("i8_convrot_dequant");
  _w4a8   = _lib.function("w4a8_convrot_dequant");
  _nvfp4  = _lib.function("nvfp4_dequant");
  if (_w4a8.valid()) {
    _w4a4_cb = mc->make_shared_buffer(16 * sizeof(float));
    _unit_srel = mc->make_shared_buffer(16);
    if (!_w4a4_cb.empty() && !_unit_srel.empty()) {
      auto* t = static_cast<float*>(_w4a4_cb.contents());
      for (int i = 0; i < 16; ++i) { t[i] = (float)(i < 8 ? i : i - 16); }
      std::memset(_unit_srel.contents(), 0x38, 16);   // E4M3 1.0
    }
  }
  return valid();
}

bool
Expander::valid() const noexcept
{
  return _e4m3.valid() && _e5m2.valid() && _e4m3_s.valid() &&
         _e5m2_s.valid();
}

bool
Expander::int8_valid() const noexcept
{
  return _i8_s.valid() && _i8_rot.valid();
}

bool
Expander::encode(ComputeEncoder& enc, const Codes& w, const SharedBuffer& dst,
                 std::size_t N, std::size_t K) const
{
  if (!w.any() || !valid()) { return false; }
  const std::size_t n = N * K;
  // One launch expands the whole [N, K], four codes a thread, so the
  // count has to fit the kernels' 32-bit index: 4 G elements, far past
  // any single weight these models carry.
  if (n == 0 || n > 0xFFFFFFFFull || dst.byte_size() < n * 2) {
    return false;
  }
  if (w.format == Format::kNVFP4) {
    // Nibbles, eight elements a thread -- one 16-column block's half,
    // so a thread reads one block scale.
    const std::size_t blocks = K / 16;
    const std::size_t sbytes =
        w.swizzled ? (N + 127) / 128 * 128 * ((blocks + 3) / 4 * 4)
                   : N * blocks;
    const bool pq = w.pre_quant != nullptr && !w.pre_quant->empty();
    if (!nvfp4_valid() || !w.scaled() || w.s_rel == nullptr ||
        K % 16 != 0 || w.codes->byte_size() < n / 2 ||
        w.s_rel->byte_size() < sbytes ||
        w.scale->byte_size() <
            (w.scale_span > 0 ? n / w.scale_span : w.per_row ? N : 1) *
                sizeof(float) ||
        (w.scale_span > 0 && n % w.scale_span != 0) ||
        (pq && w.pre_quant->byte_size() < K * sizeof(float))) {
      return false;
    }
    enc.set_function(_nvfp4);
    enc.set_buffer(0, *w.codes);
    enc.set_buffer(1, dst);
    enc.set_constant(2, (std::uint32_t)n);
    enc.set_buffer(3, *w.scale);
    enc.set_constant(4, (std::uint32_t)(w.scale_span > 0 ? w.scale_span
                                        : w.per_row      ? K
                                                         : n));
    enc.set_constant(5, (std::uint32_t)K);
    enc.set_buffer(6, *w.s_rel);
    // The pre_quant slot is bound either way; without one it is not read.
    enc.set_buffer(7, pq ? *w.pre_quant : *w.scale);
    enc.set_constant(8, (std::uint32_t)((w.nibble_hi ? 1u : 0u) |
                                        (w.swizzled ? 2u : 0u) |
                                        (pq ? 4u : 0u)));
    enc.dispatch({(unsigned)((n + 7) / 8), 1, 1}, {256, 1, 1});
    return true;
  }
  if (w.format == Format::kW4A8) {
    // Nibbles, two a byte; the int8 pass after the decode (a 1024-element
    // threadgroup, whole rotation groups -- 1 when unrotated).
    const int g = w.rot_group > 0 ? w.rot_group : 1;
    if (w.w4a4) {
      // Signed int4: the table and a unit relative scale for every
      // element (a group the whole call).
      if (!w4a8_valid() || _w4a4_cb.empty() || !w.scaled() ||
          K % 2 != 0 || w.codes->byte_size() < n / 2 ||
          w.scale->byte_size() < N * sizeof(float) ||
          (w.rot_group > 0 &&
           (!convrot_group_ok(w.rot_group) || K % w.rot_group != 0))) {
        return false;
      }
      enc.set_function(_w4a8);
      enc.set_buffer(0, *w.codes);
      enc.set_buffer(1, dst);
      enc.set_constant(2, (std::uint32_t)n);
      enc.set_buffer(3, *w.scale);
      enc.set_constant(4, (std::uint32_t)K);
      enc.set_constant(5, (std::uint32_t)g);
      enc.set_buffer(6, _unit_srel);
      enc.set_buffer(7, _w4a4_cb);
      enc.set_constant(8, 0xFFFFFFFFu);
      enc.set_constant(9, 1u);
      enc.dispatch({(unsigned)((n + 1023) / 1024 * 256), 1, 1},
                   {256, 1, 1});
      return true;
    }
    if (!w4a8_valid() || !w.scaled() || w.s_rel == nullptr ||
        w.qgroup <= 0 || K % 2 != 0 || K % (std::size_t)w.qgroup != 0 ||
        w.codes->byte_size() < n / 2 ||
        w.s_rel->byte_size() < n / (std::size_t)w.qgroup ||
        w.scale->byte_size() < N * sizeof(float) ||
        (w.codebook != nullptr && !w.codebook->empty() &&
         w.codebook->byte_size() < 16 * sizeof(float)) ||
        (w.rot_group > 0 &&
         (!convrot_group_ok(w.rot_group) || K % w.rot_group != 0))) {
      return false;
    }
    const bool cb = w.codebook != nullptr && !w.codebook->empty();
    enc.set_function(_w4a8);
    enc.set_buffer(0, *w.codes);
    enc.set_buffer(1, dst);
    enc.set_constant(2, (std::uint32_t)n);
    enc.set_buffer(3, *w.scale);
    enc.set_constant(4, (std::uint32_t)K);
    enc.set_constant(5, (std::uint32_t)g);
    enc.set_buffer(6, *w.s_rel);
    // The codebook slot is bound either way; without one it is not read.
    enc.set_buffer(7, cb ? *w.codebook : *w.scale);
    enc.set_constant(8, (std::uint32_t)w.qgroup);
    enc.set_constant(9, (std::uint32_t)(cb ? 1 : 0));
    enc.dispatch({(unsigned)((n + 1023) / 1024 * 256), 1, 1}, {256, 1, 1});
    return true;
  }
  if (w.codes->byte_size() < n) { return false; }
  const bool e5 = w.format == Format::kE5M2;
  if (w.format == Format::kI8) {
    // int8 is always scaled (fp8-layout.h); ConvRot whole groups a
    // threadgroup, a 1024 elements each, its group in a constant. The
    // kernels are optional (int8_valid).
    const std::size_t want = w.per_row ? N : 1;
    if (!int8_valid() || !w.scaled() ||
        w.scale->byte_size() < want * sizeof(float) ||
        (w.rot_group > 0 &&
         (!convrot_group_ok(w.rot_group) || K % w.rot_group != 0))) {
      return false;
    }
    enc.set_function(w.rot_group > 0 ? _i8_rot : _i8_s);
    enc.set_buffer(0, *w.codes);
    enc.set_buffer(1, dst);
    enc.set_constant(2, (std::uint32_t)n);
    enc.set_buffer(3, *w.scale);
    enc.set_constant(4, (std::uint32_t)(w.per_row ? K : n));
    if (w.rot_group > 0) {
      // Whole threadgroups of 256, one a chunk of 1024 elements.
      enc.set_constant(5, (std::uint32_t)w.rot_group);
      enc.dispatch({(unsigned)((n + 1023) / 1024 * 256), 1, 1},
                   {256, 1, 1});
    } else {
      enc.dispatch({(unsigned)((n + 3) / 4), 1, 1}, {256, 1, 1});
    }
    return true;
  }
  if (!w.scaled()) {
    enc.set_function(e5 ? _e5m2 : _e4m3);
  } else {
    // Element e takes scale[e / div]: div = K gives one scale a row,
    // div = n the one scale to every element.
    const std::size_t want = w.per_row ? N : 1;
    if (w.scale->byte_size() < want * sizeof(float)) { return false; }
    enc.set_function(e5 ? _e5m2_s : _e4m3_s);
    enc.set_buffer(3, *w.scale);
    enc.set_constant(4, (std::uint32_t)(w.per_row ? K : n));
  }
  enc.set_buffer(0, *w.codes);
  enc.set_buffer(1, dst);
  enc.set_constant(2, (std::uint32_t)n);
  enc.dispatch({(unsigned)((n + 3) / 4), 1, 1}, {256, 1, 1});
  return true;
}

SharedBuffer
scale_buffer(const MetalLlamaWeights& w, const Weight& x, std::size_t rows,
             MetalCompute* mc, bool* ok)
{
  if (ok != nullptr) { *ok = true; }
  if (x.scale.empty()) { return {}; }
  std::vector<float> v;
  if (mc == nullptr || !read_scale(w, x, rows, &v, nullptr) || v.empty()) {
    if (ok != nullptr) { *ok = false; }
    return {};
  }
  SharedBuffer b = mc->make_shared_buffer(v.size() * sizeof(float));
  if (b.empty()) {
    if (ok != nullptr) { *ok = false; }
    return {};
  }
  std::memcpy(b.contents(), v.data(), v.size() * sizeof(float));
  return b;
}

SharedBuffer
pre_quant_buffer(const MetalLlamaWeights& w, const Weight& x,
                 MetalCompute* mc, bool* ok)
{
  if (ok != nullptr) { *ok = true; }
  if (x.pre_quant.empty()) { return {}; }
  const auto* pi = w.info(x.pre_quant);
  std::size_t n = 1;
  if (pi != nullptr) {
    for (auto d : pi->shape) { n *= (std::size_t)d; }
  }
  Weight as_scale;
  as_scale.scale = x.pre_quant;
  as_scale.per_row = true;
  std::vector<float> v;
  SharedBuffer b;
  if (mc != nullptr && pi != nullptr &&
      read_scale(w, as_scale, n, &v, nullptr) && v.size() == n) {
    b = mc->make_shared_buffer(n * sizeof(float));
    if (!b.empty()) { std::memcpy(b.contents(), v.data(), n * sizeof(float)); }
  }
  if (b.empty() && ok != nullptr) { *ok = false; }
  return b;
}

namespace {

// The codes and scale of `name`, read for a host decode.
bool
host_codes_(const MetalLlamaWeights& w, const std::string& name,
            std::size_t n, Weight* x, std::vector<std::uint8_t>* codes,
            std::vector<float>* scale, std::size_t* rows, std::string* err)
{
  std::string e;
  // int8 too: a model whose scan refused it never asks for one, and the
  // decode below carries its rotation.
  if (!resolve(w, name, x, &e, /*int8=*/true)) {
    if (err != nullptr) {
      *err = e.empty() ? "'" + name + "' is not an FP8 tensor" : e;
    }
    return false;
  }
  const auto* ti = w.info(name);
  std::size_t count = 1;
  for (auto d : ti->shape) { count *= (std::size_t)d; }
  if (count != n || (std::size_t)ti->nbytes != n) {
    if (err != nullptr) {
      *err = fmt("'{}' holds {} codes, not {}", name, count, n)();
    }
    return false;
  }
  *rows = ti->shape.empty() ? 1 : (std::size_t)ti->shape[0];
  codes->resize(n);
  if (!w.read_into(name, codes->data(), n)) {
    if (err != nullptr) { *err = "cannot read '" + name + "'"; }
    return false;
  }
  return read_scale(w, *x, *rows, scale, err);
}

// A W4A8 tensor decoded on the host: `n` the LOGICAL element count.
bool
w4a8_host_(const MetalLlamaWeights& w, const std::string& name,
           const Weight& x, std::uint16_t* dst, std::size_t n,
           std::string* err)
{
  const auto* ti = w.info(name);
  const auto* ri = x.w4a4 ? nullptr : w.info(x.s_rel);
  if (ti == nullptr || (ri == nullptr && !x.w4a4) ||
      ti->shape.size() != 2) {
    if (err != nullptr) { *err = "'" + name + "' is not a W4A8 tensor"; }
    return false;
  }
  const std::size_t rows = (std::size_t)ti->shape[0];
  const std::size_t cols = (std::size_t)ti->shape[1] * 2;
  if (rows * cols != n) {
    if (err != nullptr) {
      *err = fmt("'{}' holds {} values, not {}", name, rows * cols, n)();
    }
    return false;
  }
  std::vector<std::uint8_t> codes((std::size_t)ti->nbytes);
  std::vector<std::uint8_t> sr;
  std::vector<float> cb, scale;
  int qgroup = x.qgroup;
  if (x.w4a4) {
    // Signed int4: the two's-complement table, every relative scale 1.
    qgroup = 16;
    sr.assign(rows * cols / 16, 0x38);
    cb.resize(16);
    for (int i = 0; i < 16; ++i) { cb[i] = (float)(i < 8 ? i : i - 16); }
  } else {
    sr.resize((std::size_t)ri->nbytes);
  }
  if (!w.read_into(name, codes.data(), codes.size()) ||
      (!x.w4a4 && !w.read_into(x.s_rel, sr.data(), sr.size())) ||
      !read_scale(w, x, rows, &scale, err)) {
    if (err != nullptr && err->empty()) { *err = "cannot read " + name; }
    return false;
  }
  if (!x.w4a4 && !x.codebook.empty()) {
    cb.resize(16);
    if (!w.read_into(x.codebook, cb.data(), 16 * sizeof(float))) {
      if (err != nullptr) { *err = "cannot read '" + x.codebook + "'"; }
      return false;
    }
  }
  decode_w4a8_bf16(codes.data(), sr.data(), cb.empty() ? nullptr : cb.data(),
                   scale, rows, cols, qgroup, x.rot_group, dst);
  return true;
}

// An NVFP4 tensor decoded on the host: `n` the LOGICAL element count.
bool
nvfp4_host_(const MetalLlamaWeights& w, const std::string& name,
            const Weight& x, std::uint16_t* dst, std::size_t n,
            std::string* err)
{
  const auto* ti = w.info(name);
  const auto* bi = w.info(x.s_rel);
  if (ti == nullptr || bi == nullptr || ti->shape.size() != 2) {
    if (err != nullptr) { *err = "'" + name + "' is not an NVFP4 tensor"; }
    return false;
  }
  const std::size_t rows = (std::size_t)ti->shape[0];
  const std::size_t cols = (std::size_t)ti->shape[1] * 2;
  if (rows * cols != n) {
    if (err != nullptr) {
      *err = fmt("'{}' holds {} values, not {}", name, rows * cols, n)();
    }
    return false;
  }
  std::vector<std::uint8_t> codes((std::size_t)ti->nbytes),
      bs((std::size_t)bi->nbytes);
  std::vector<float> scale, pq;
  if (!w.read_into(name, codes.data(), codes.size()) ||
      !w.read_into(x.s_rel, bs.data(), bs.size()) ||
      !read_scale(w, x, rows, &scale, err) || scale.size() != 1) {
    if (err != nullptr && err->empty()) { *err = "cannot read " + name; }
    return false;
  }
  if (!x.pre_quant.empty()) {
    Weight as_scale;
    as_scale.scale = x.pre_quant;
    as_scale.per_row = true;
    if (!read_scale(w, as_scale, cols, &pq, err) || pq.size() != cols) {
      if (err != nullptr && err->empty()) {
        *err = "cannot read '" + x.pre_quant + "'";
      }
      return false;
    }
  }
  decode_nvfp4_bf16(codes.data(), bs.data(), scale[0],
                    pq.empty() ? nullptr : pq.data(), rows, cols,
                    x.nibble_hi, x.swizzled, dst);
  return true;
}

}  // namespace

bool
decode_tensor_bf16(const MetalLlamaWeights& w, const std::string& name,
                   std::uint16_t* dst, std::size_t n, std::string* err)
{
  {
    Weight x;
    std::string e;
    if (resolve(w, name, &x, &e, /*int8=*/true, /*nvfp4=*/true)) {
      if (x.format == Format::kW4A8) {
        return w4a8_host_(w, name, x, dst, n, err);
      }
      if (x.format == Format::kNVFP4) {
        return nvfp4_host_(w, name, x, dst, n, err);
      }
    }
  }
  Weight x;
  std::vector<std::uint8_t> codes;
  std::vector<float> scale;
  std::size_t rows = 0;
  if (!host_codes_(w, name, n, &x, &codes, &scale, &rows, err)) {
    return false;
  }
  decode_bf16(codes.data(), dst, rows, rows > 0 ? n / rows : 0, x.format,
              scale, x.rot_group);
  return true;
}

bool
decode_tensor_f32(const MetalLlamaWeights& w, const std::string& name,
                  float* dst, std::size_t n, std::string* err)
{
  {
    Weight x;
    std::string e;
    if (resolve(w, name, &x, &e, /*int8=*/true, /*nvfp4=*/true) &&
        (x.format == Format::kW4A8 || x.format == Format::kNVFP4)) {
      std::vector<std::uint16_t> b(n);
      if (!(x.format == Format::kW4A8
                ? w4a8_host_(w, name, x, b.data(), n, err)
                : nvfp4_host_(w, name, x, b.data(), n, err))) {
        return false;
      }
      for (std::size_t i = 0; i < n; ++i) {
        const std::uint32_t u = (std::uint32_t)b[i] << 16;
        std::memcpy(&dst[i], &u, sizeof(float));
      }
      return true;
    }
  }
  Weight x;
  std::vector<std::uint8_t> codes;
  std::vector<float> scale;
  std::size_t rows = 0;
  if (!host_codes_(w, name, n, &x, &codes, &scale, &rows, err)) {
    return false;
  }
  // Through bf16 rather than straight to f32: a scaled product rounds
  // there first in the dense conversion of this file, and in the GPU
  // expansion, so an f32 reader has to see the same value or the two
  // stop agreeing to the bit. Unscaled codes are exact either way.
  std::vector<std::uint16_t> b(n);
  decode_bf16(codes.data(), b.data(), rows, rows > 0 ? n / rows : 0,
              x.format, scale, x.rot_group);
  for (std::size_t i = 0; i < n; ++i) {
    const std::uint32_t u = (std::uint32_t)b[i] << 16;
    std::memcpy(&dst[i], &u, sizeof(float));
  }
  return true;
}

}  // namespace vpipe::genai::fp8
