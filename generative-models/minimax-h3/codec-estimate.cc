#include "generative-models/minimax-h3/codec-estimate.h"

#include "apple-silicon/metal-compute/compute-encoder.h"
#include "apple-silicon/metal-compute/metal-compute.h"
#include "common/vpipe-format.h"

#include <cmath>
#include <cstring>
#include <utility>

namespace vpipe {
namespace genai {
namespace codecopsd {

using metal_compute::ComputeEncoder;
using metal_compute::LaunchDims;
using metal_compute::SharedBuffer;

namespace {

// gpu-kernels/metal/image-processing/codecopsd_estimate.metal's CopsP.
struct CopsP {
  int W, H, MW, MH, frame, qp, LW, LH, BW, BH;
};

// The rate model (tools/dump_codecopsd_estimate.py): x264's CRF without
// mbtree on the low-resolution cost, fitted to x264's own q.
constexpr double kQpA = 28.849, kQpB = 1.951, kQpBeta = 1.5;
constexpr double kPictureScale = 0.6;

std::uint64_t
pages_(std::uint64_t b)
{
  return (b + 16383u) & ~std::uint64_t{16383u};
}

int
qp_of_(double q)
{
  return (int)std::nearbyint((double)(float)q);
}

}  // namespace

std::unique_ptr<GpuEstimator>
GpuEstimator::create(metal_compute::MetalCompute* mc, std::string* err)
{
  auto fail = [&](const std::string& why) -> std::unique_ptr<GpuEstimator> {
    if (err != nullptr) { *err = why; }
    return nullptr;
  };
  if (mc == nullptr) { return fail("no Metal device"); }
  std::unique_ptr<GpuEstimator> g(new GpuEstimator());
  g->_mc = mc;
  g->_lib = mc->load_library("codecopsd_estimate");
  if (!g->_lib.valid()) {
    return fail("the codec pruning estimate's kernels did not load");
  }
  const std::pair<metal_compute::ComputeFunction*, const char*> want[] = {
      {&g->_fn_luma, "cops_luma"},       {&g->_fn_lowres, "cops_lowres"},
      {&g->_fn_lcost, "cops_lowres_cost"}, {&g->_fn_intra, "cops_intra"},
      {&g->_fn_motion, "cops_motion"},   {&g->_fn_inter, "cops_inter"},
  };
  for (const auto& [fn, name] : want) {
    *fn = g->_lib.function(name);
    if (!fn->valid()) { return fail(fmt("kernel '{}' did not load", name)()); }
  }
  g->_stream = mc->make_command_stream();
  return g;
}

std::uint64_t
GpuEstimator::scratch_bytes(int frames, int h, int w)
{
  const std::uint64_t t = (std::uint64_t)frames;
  const std::uint64_t px = (std::uint64_t)h * (std::uint64_t)w;
  const std::uint64_t nmb = px / 256u;
  const std::uint64_t nlb = px / 256u;   // low-resolution 8 x 8 blocks
  return pages_(t * px * 3u) + pages_(t * px * 2u) +
         pages_(t * px / 4u * 2u) + pages_(t * nlb * 4u) +
         3u * pages_(px) + 3u * pages_(nmb * 4u) + pages_(nmb * 8u) +
         2u * pages_(t * nmb * 4u) + pages_(t * nmb);
}

std::uint64_t
GpuEstimator::held_bytes() const noexcept
{
  std::uint64_t b = 0;
  for (const SharedBuffer* x :
       {&_rgb, &_y, &_lo, &_lcost, &_irec, &_rec[0], &_rec[1], &_ci, &_ires,
        &_cm, &_mv, &_motion, &_residual, &_skip}) {
    if (!x->empty()) { b += x->byte_size(); }
  }
  return b;
}

void
GpuEstimator::release_scratch()
{
  for (SharedBuffer* x :
       {&_rgb, &_y, &_lo, &_lcost, &_irec, &_rec[0], &_rec[1], &_ci, &_ires,
        &_cm, &_mv, &_motion, &_residual, &_skip}) {
    *x = SharedBuffer{};
  }
}

bool
GpuEstimator::ensure_(SharedBuffer* b, std::uint64_t bytes, std::string* err)
{
  bytes = pages_(bytes);
  if (!b->empty() && b->byte_size() == bytes) { return true; }
  *b = SharedBuffer{};
  *b = _mc->make_shared_buffer((std::size_t)bytes);
  if (b->empty()) {
    if (err != nullptr) {
      *err = fmt("could not allocate {} bytes on the GPU", bytes)();
    }
    return false;
  }
  return true;
}

bool
GpuEstimator::run(const std::uint8_t* rgb, int frames, int h, int w,
                  Kind kind, MacroblockSignals* out, std::string* err)
{
  auto fail = [&](const std::string& why) {
    if (err != nullptr) { *err = why; }
    return false;
  };
  if (frames <= 0 || h <= 0 || w <= 0 || h % 32 != 0 || w % 32 != 0) {
    return fail(fmt("the estimate needs whole tokens, not {} x {} x {}",
                    frames, h, w)());
  }
  if (kind == Kind::kImage && frames != 1) {
    return fail("a picture is one frame");
  }
  const std::uint64_t t = (std::uint64_t)frames;
  const std::uint64_t px = (std::uint64_t)h * (std::uint64_t)w;
  const int MW = w / 16, MH = h / 16;
  const std::uint64_t nmb = (std::uint64_t)MW * (std::uint64_t)MH;
  CopsP p{};
  p.W = w;
  p.H = h;
  p.MW = MW;
  p.MH = MH;
  p.LW = w / 2;
  p.LH = h / 2;
  p.BW = p.LW / 8;
  p.BH = p.LH / 8;
  const std::uint64_t nlb = (std::uint64_t)p.BW * (std::uint64_t)p.BH;
  if (!ensure_(&_rgb, t * px * 3u, err) || !ensure_(&_y, t * px * 2u, err) ||
      !ensure_(&_lo, t * px / 4u * 2u, err) ||
      !ensure_(&_lcost, t * nlb * 4u, err) || !ensure_(&_irec, px, err) ||
      !ensure_(&_rec[0], px, err) || !ensure_(&_rec[1], px, err) ||
      !ensure_(&_ci, nmb * 4u, err) || !ensure_(&_ires, nmb * 4u, err) ||
      !ensure_(&_cm, nmb * 4u, err) || !ensure_(&_mv, nmb * 8u, err) ||
      !ensure_(&_motion, t * nmb * 4u, err) ||
      !ensure_(&_residual, t * nmb * 4u, err) ||
      !ensure_(&_skip, t * nmb, err)) {
    return false;
  }
  std::memcpy(_rgb.contents(), rgb, (std::size_t)(t * px * 3u));
  std::memset(_motion.contents(), 0, (std::size_t)(t * nmb * 4u));
  std::memset(_skip.contents(), 0, (std::size_t)(t * nmb));
  auto commit = [&](const char* what) {
    std::string ge;
    if (!_stream.commit().wait_ok(&ge)) {
      return fail(fmt("the codec pruning estimate failed on the GPU ({}): "
                      "{}", what, ge)());
    }
    return true;
  };
  // Luma, and for a video the rate model's low-resolution costs.
  {
    ComputeEncoder enc = _stream.begin_compute();
    enc.set_function(_fn_luma);
    enc.set_buffer(0, _rgb);
    enc.set_buffer(1, _y);
    const std::uint32_t n = (std::uint32_t)(t * px);
    enc.set_constant(2, n);
    enc.dispatch(LaunchDims{n, 1, 1}, LaunchDims{256, 1, 1});
  }
  if (kind == Kind::kVideo) {
    {
      ComputeEncoder enc = _stream.begin_compute();
      enc.set_function(_fn_lowres);
      enc.set_buffer(0, _y);
      enc.set_buffer(1, _lo);
      enc.set_constant(2, p);
      enc.dispatch(LaunchDims{(unsigned)p.LW, (unsigned)p.LH,
                              (unsigned)frames},
                   LaunchDims{16, 16, 1});
    }
    {
      ComputeEncoder enc = _stream.begin_compute();
      enc.set_function(_fn_lcost);
      enc.set_buffer(0, _lo);
      enc.set_buffer(1, _lcost);
      enc.set_constant(2, p);
      enc.dispatch(LaunchDims{(unsigned)p.BW, (unsigned)p.BH,
                              (unsigned)frames},
                   LaunchDims{8, 8, 1});
    }
  }
  if (!commit("luma")) { return false; }
  _qps.assign((std::size_t)frames, 0);
  if (kind == Kind::kImage) {
    _qps[0] = qp_of_(35.0 - 6.0 * std::log2(1.4));
  } else {
    const auto* lc = static_cast<const std::int32_t*>(_lcost.contents());
    auto frame_cost = [&](int f) {
      std::int64_t s = 0;
      for (std::uint64_t k = 0; k < nlb; ++k) { s += lc[f * nlb + k]; }
      return (double)s;
    };
    _qps[0] = qp_of_(33.0 - 6.0 * std::log2(1.4));
    double s = kQpBeta * frame_cost(0), c = 1.0;
    for (int f = 1; f < frames; ++f) {
      s = s * 0.5 + frame_cost(f);
      c = c * 0.5 + 1.0;
      _qps[(std::size_t)f] =
          qp_of_(kQpA + kQpB * std::log2(s / c / (80.0 * (double)nmb)));
    }
  }
  const LaunchDims mb16{(unsigned)MW * 16u, (unsigned)MH, 1};
  const LaunchDims tg16{16, 1, 1};
  // Frame 0: intra, its reconstruction the first reference.
  p.frame = 0;
  p.qp = _qps[0];
  {
    ComputeEncoder enc = _stream.begin_compute();
    enc.set_function(_fn_intra);
    enc.set_buffer(0, _y);
    enc.set_buffer(1, _ci);
    enc.set_buffer(2, _ires);
    enc.set_buffer(3, _rec[0]);
    enc.set_constant(4, p);
    enc.dispatch(mb16, tg16);
  }
  if (!commit("intra")) { return false; }
  out->frames = frames;
  out->mb_h = MH;
  out->mb_w = MW;
  out->residual.assign((std::size_t)(t * nmb), 0);
  {
    const auto* r = static_cast<const std::int32_t*>(_ires.contents());
    for (std::uint64_t k = 0; k < nmb; ++k) {
      out->residual[k] = kind == Kind::kImage
                             ? (std::int32_t)((double)r[k] * kPictureScale)
                             : r[k];
    }
  }
  for (int f = 1; f < frames; ++f) {
    p.frame = f;
    p.qp = _qps[(std::size_t)f];
    const SharedBuffer& ref = _rec[(f - 1) & 1];
    {
      ComputeEncoder enc = _stream.begin_compute();
      enc.set_function(_fn_intra);
      enc.set_buffer(0, _y);
      enc.set_buffer(1, _ci);
      enc.set_buffer(2, _ires);
      enc.set_buffer(3, _irec);
      enc.set_constant(4, p);
      enc.dispatch(mb16, tg16);
    }
    {
      ComputeEncoder enc = _stream.begin_compute();
      enc.set_function(_fn_motion);
      enc.set_buffer(0, _y);
      enc.set_buffer(1, ref);
      enc.set_buffer(2, _mv);
      enc.set_buffer(3, _cm);
      enc.set_constant(4, p);
      enc.dispatch(LaunchDims{(unsigned)MW * 256u, (unsigned)MH, 1},
                   LaunchDims{256, 1, 1});
    }
    {
      ComputeEncoder enc = _stream.begin_compute();
      enc.set_function(_fn_inter);
      enc.set_buffer(0, _y);
      enc.set_buffer(1, ref);
      enc.set_buffer(2, _mv);
      enc.set_buffer(3, _cm);
      enc.set_buffer(4, _ci);
      enc.set_buffer(5, _ires);
      enc.set_buffer(6, _irec);
      enc.set_buffer(7, _rec[f & 1]);
      enc.set_buffer(8, _motion);
      enc.set_buffer(9, _residual);
      enc.set_buffer(10, _skip);
      enc.set_constant(11, p);
      enc.dispatch(mb16, tg16);
    }
  }
  if (frames > 1 && !commit("frames")) { return false; }
  out->motion.assign(static_cast<const std::int32_t*>(_motion.contents()),
                     static_cast<const std::int32_t*>(_motion.contents()) +
                         t * nmb);
  out->skip.assign(static_cast<const std::uint8_t*>(_skip.contents()),
                   static_cast<const std::uint8_t*>(_skip.contents()) +
                       t * nmb);
  if (frames > 1) {
    const auto* r = static_cast<const std::int32_t*>(_residual.contents());
    std::memcpy(out->residual.data() + nmb, r + nmb,
                (std::size_t)((t - 1) * nmb * 4u));
  }
  return true;
}

}  // namespace codecopsd
}  // namespace genai
}  // namespace vpipe
