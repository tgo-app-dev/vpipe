#include "generative-models/metal-token-muxer.h"

#include "apple-silicon/metal-compute/command-stream.h"
#include "apple-silicon/metal-compute/compute-encoder.h"
#include "apple-silicon/metal-compute/metal-compute.h"

#include <cstring>

namespace vpipe::genai {

using metal_compute::ComputeEncoder;
using metal_compute::SharedBuffer;

MetalTokenMuxer::MetalTokenMuxer(metal_compute::MetalCompute* mc,
                                 const SharedBuffer* w,
                                 const SharedBuffer* scales,
                                 const SharedBuffer* biases, int hidden,
                                 bool bf16, int quant_bits, int group)
    : _mc(mc), _w(w), _scales(scales), _biases(biases), _hidden(hidden)
{
  // A width / group no gather takes leaves _fn invalid (valid() says so).
  const bool w2 = quant_bits == 2 && group == 128;
  const bool ok = (group == 64 && quant_bits != 2) ||
                  (quant_bits == 8 && group == 32) || w2;
  if (mc != nullptr && mc->valid() && ok) {
    _lib = mc->load_library(bf16 ? "llm_elementwise_bf16" : "llm_elementwise");
    _fn = _lib.function(w2               ? "dequant_embed_gather_w2_g128_f16"
                        : quant_bits != 8 ? "dequant_embed_gather_f16"
                        : group == 32     ? "dequant_embed_gather_w8_g32_f16"
                                          : "dequant_embed_gather_w8_f16");
  }
}

MetalTokenMuxer::MetalTokenMuxer(metal_compute::MetalCompute* mc,
                                 const SharedBuffer* q6k, int hidden,
                                 bool bf16)
    : _mc(mc), _hidden(hidden), _q6k(true), _q6k_table(q6k)
{
  if (mc != nullptr && mc->valid()) {
    _lib = mc->load_library(bf16 ? "llm_elementwise_bf16" : "llm_elementwise");
    _fn = _lib.function("embed_gather_q6k_f16");
  }
}

MetalTokenMuxer::MetalTokenMuxer(metal_compute::MetalCompute* mc,
                                 const SharedBuffer* kq, int hidden,
                                 bool bf16, bool table_is_q4k)
    : _mc(mc), _hidden(hidden), _q6k(true), _q6k_table(kq)
{
  if (mc != nullptr && mc->valid()) {
    _lib = mc->load_library(bf16 ? "llm_elementwise_bf16" : "llm_elementwise");
    // The raw-table fetch path (the `_q6k` branch of fetch_text) is identical
    // for Q4_K and Q6_K -- only the per-row gather kernel differs.
    _fn = _lib.function(table_is_q4k ? "embed_gather_q4k_f16"
                                     : "embed_gather_q6k_f16");
  }
}

MetalTokenMuxer::MetalTokenMuxer(DenseTag, metal_compute::MetalCompute* mc,
                                 const SharedBuffer* table, int hidden,
                                 bool bf16)
    : _mc(mc), _hidden(hidden), _q6k(true), _q6k_table(table)
{
  if (mc != nullptr && mc->valid()) {
    _lib = mc->load_library(bf16 ? "llm_elementwise_bf16" : "llm_elementwise");
    // The raw-table fetch path (the `_q6k` branch of fetch_text) binds
    // (ids, table, out, H) -- exactly embed_gather_f16's signature; only the
    // per-row gather kernel differs from the k-quant tables.
    _fn = _lib.function("embed_gather_f16");
  }
}

bool
MetalTokenMuxer::valid() const noexcept
{
  if (_mc == nullptr || !_fn.valid() || _hidden <= 0) { return false; }
  if (_q6k) { return _q6k_table != nullptr; }
  return _w != nullptr && _scales != nullptr && _biases != nullptr;
}

bool
MetalTokenMuxer::set_inverse_rotation(const SharedBuffer* signs)
{
  if (signs == nullptr || _hidden % 1024 != 0) { return false; }
  _fn_rot = _lib.function("prism_hadamard_rows_1024");
  if (!_fn_rot.valid()) { return false; }
  _rot_signs = signs;
  return true;
}

SharedBuffer
MetalTokenMuxer::fetch_text(std::span<const std::int32_t> ids) const
{
  if (!valid() || ids.empty()) {
    return {};
  }
  const int n = (int)ids.size();
  SharedBuffer idbuf = _mc->make_shared_buffer((std::size_t)n * 4);
  auto* idp = static_cast<std::int32_t*>(idbuf.contents());
  for (int i = 0; i < n; ++i) { idp[i] = ids[i]; }

  SharedBuffer out =
      _mc->make_shared_buffer((std::size_t)n * _hidden * 2);

  metal_compute::CommandStream stream = _mc->make_command_stream();
  {
    ComputeEncoder enc = stream.begin_compute();
    encode_text(enc, idbuf, 0, out, n);
  }
  stream.commit().wait();
  return out;
}

bool
MetalTokenMuxer::encode_text(ComputeEncoder& enc, const SharedBuffer& ids,
                             std::size_t ids_off, const SharedBuffer& out,
                             int n) const
{
  if (!valid() || n <= 0) { return false; }
  enc.set_function(_fn);
  if (_q6k) {
    // embed_gather_q6k_f16(ids, table, out, H); grid (H, n, 1).
    enc.set_buffer(0, ids, ids_off);
    enc.set_buffer(1, *_q6k_table);
    enc.set_buffer(2, out);
    enc.set_constant(3, _hidden);
  } else {
    enc.set_buffer(0, ids, ids_off);
    enc.set_buffer(1, *_w);
    enc.set_buffer(2, *_scales);
    enc.set_buffer(3, *_biases);
    enc.set_buffer(4, out);
    enc.set_constant(5, _hidden);
  }
  enc.dispatch({(unsigned)_hidden, (unsigned)n, 1}, {256, 1, 1});
  if (_rot_signs != nullptr) {
    // prism_hadamard_rows_1024 in place, inverse, no permutation.
    const int inv = 1, one = 1;
    enc.set_function(_fn_rot);
    enc.set_buffer(0, out);
    enc.set_buffer(1, out);
    enc.set_buffer(2, *_rot_signs);
    enc.set_constant(3, _hidden);
    enc.set_constant(4, inv);
    enc.set_constant(5, _hidden);
    enc.set_constant(6, _hidden);
    enc.set_constant(7, one);
    enc.set_constant(8, one);
    enc.set_constant(9, one);
    enc.dispatch({(unsigned)(_hidden / 1024 * 256), (unsigned)n, 1},
                 {256, 1, 1});
  }
  return true;
}

}  // namespace vpipe::genai
