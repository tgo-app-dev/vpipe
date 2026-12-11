#include "stages/vision/canny-gpu.h"

#include "apple-silicon/metal-compute/compute-encoder.h"
#include "apple-silicon/metal-compute/metal-compute.h"
#include "common/vpipe-format.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>

namespace vpipe {
namespace edge {

using metal_compute::ComputeEncoder;
using metal_compute::SharedBuffer;

namespace {

// image-processing/canny_u8.metal's CannyP.
struct CannyP {
  int W, H, C;
  int gray;
  int ks;
  int l2;
  int low, high;
  int out_c;
  int invert;
};

constexpr int kTile = 16;

std::uint64_t
pages_(std::uint64_t b)
{
  return (b + 16383u) / 16384u * 16384u;
}

}  // namespace

void
canny_thresholds(const CannyParams& p, int* low, int* high)
{
  double lo = p.low, hi = p.high;
  if (lo > hi) { std::swap(lo, hi); }
  if (p.l2) {
    lo = std::min(32767.0, lo);
    hi = std::min(32767.0, hi);
    if (lo > 0) { lo *= lo; }
    if (hi > 0) { hi *= hi; }
  }
  *low = (int)std::floor(lo);
  *high = (int)std::floor(hi);
}

std::unique_ptr<CannyGpu>
CannyGpu::create(MetalCompute* mc, std::string* err)
{
  auto fail = [&](const std::string& why) -> std::unique_ptr<CannyGpu> {
    if (err != nullptr) { *err = why; }
    return nullptr;
  };
  if (mc == nullptr) { return fail("no Metal device"); }
  std::unique_ptr<CannyGpu> g(new CannyGpu());
  g->_mc = mc;
  g->_lib = mc->load_library("canny_u8");
  if (!g->_lib.valid()) { return fail("the canny kernels did not load"); }
  const std::pair<metal_compute::ComputeFunction*, const char*> want[] = {
      {&g->_fn_grad, "canny_grad_nms"},
      {&g->_fn_merge, "canny_uf_merge"},
      {&g->_fn_mark, "canny_uf_mark"},
      {&g->_fn_out, "canny_uf_output"},
  };
  for (const auto& [fn, name] : want) {
    *fn = g->_lib.function(name);
    if (!fn->valid()) { return fail(fmt("kernel '{}' did not load", name)()); }
  }
  g->_stream = mc->make_command_stream();
  return g;
}

std::uint64_t
CannyGpu::scratch_bytes(int c, int w, int h, int out_channels)
{
  const std::uint64_t px = (std::uint64_t)w * (std::uint64_t)h;
  return pages_(px * (std::uint64_t)c) + pages_(px) + pages_(px * 4u) +
         pages_(px) + pages_(px * (std::uint64_t)out_channels);
}

void
CannyGpu::release_scratch()
{
  _in = SharedBuffer{};
  _state = SharedBuffer{};
  _labels = SharedBuffer{};
  _strong = SharedBuffer{};
  _out = SharedBuffer{};
}

std::uint64_t
CannyGpu::held_bytes() const noexcept
{
  std::uint64_t b = 0;
  for (const SharedBuffer* x : {&_in, &_state, &_labels, &_strong, &_out}) {
    if (!x->empty()) { b += x->byte_size(); }
  }
  return b;
}

bool
CannyGpu::ensure_(SharedBuffer* b, std::uint64_t bytes, std::string* err)
{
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
CannyGpu::run(const std::uint8_t* src, int c, int w, int h,
              const CannyParams& p, std::uint8_t* out, std::string* err)
{
  if (w <= 0 || h <= 0) { return true; }
  if (p.gray && c < 3) {
    if (err != nullptr) { *err = "a gray reading needs three channels"; }
    return false;
  }
  const int cin = p.gray ? 3 : c;
  const std::uint64_t px = (std::uint64_t)w * (std::uint64_t)h;
  if (!ensure_(&_in, pages_(px * (std::uint64_t)cin), err) ||
      !ensure_(&_state, pages_(px), err) ||
      !ensure_(&_labels, pages_(px * 4u), err) ||
      !ensure_(&_strong, pages_(px), err) ||
      !ensure_(&_out, pages_(px * (std::uint64_t)p.out_channels), err)) {
    return false;
  }
  std::memcpy(_in.contents(), src, (std::size_t)(px * (std::uint64_t)cin));
  CannyP cp{};
  cp.W = w;
  cp.H = h;
  cp.C = cin;
  cp.gray = p.gray ? 1 : 0;
  cp.ks = p.aperture;
  cp.l2 = p.l2 ? 1 : 0;
  canny_thresholds(p, &cp.low, &cp.high);
  cp.out_c = p.out_channels;
  cp.invert = p.invert ? 1 : 0;
  const metal_compute::LaunchDims grid{(unsigned)w, (unsigned)h, 1};
  const metal_compute::LaunchDims tg{kTile, kTile, 1};
  const metal_compute::LaunchDims tiles{
      (unsigned)((w + kTile - 1) / kTile * kTile),
      (unsigned)((h + kTile - 1) / kTile * kTile), 1};
  const bool prof = std::getenv("VPIPE_CANNY_PROFILE") != nullptr;
  using clk = std::chrono::steady_clock;
  auto tp = clk::now();
  // VPIPE_CANNY_PROFILE: a commit and wait a kernel, each one's time.
  auto mark = [&](const char* what) {
    if (!prof) { return true; }
    std::string ge;
    const bool ok = _stream.commit().wait_ok(&ge);
    const auto t = clk::now();
    std::fprintf(stderr, "[canny] %-10s %8.3f ms\n", what,
                 1e3 * std::chrono::duration<double>(t - tp).count());
    tp = t;
    return ok;
  };
  {
    ComputeEncoder enc = _stream.begin_compute();
    enc.set_function(_fn_grad);
    enc.set_buffer(0, _in);
    enc.set_buffer(1, _state);
    enc.set_constant(2, cp);
    enc.set_buffer(3, _labels);
    enc.set_buffer(4, _strong);
    enc.dispatch(tiles, tg);
  }
  mark("grad+nms");
  {
    ComputeEncoder enc = _stream.begin_compute();
    enc.set_function(_fn_merge);
    enc.set_buffer(0, _state);
    enc.set_buffer(1, _labels);
    enc.set_constant(2, cp);
    enc.dispatch(grid, tg);
  }
  mark("merge");
  {
    ComputeEncoder enc = _stream.begin_compute();
    enc.set_function(_fn_mark);
    enc.set_buffer(0, _state);
    enc.set_buffer(1, _labels);
    enc.set_buffer(2, _strong);
    enc.set_constant(3, cp);
    enc.dispatch(grid, tg);
  }
  mark("mark");
  {
    ComputeEncoder enc = _stream.begin_compute();
    enc.set_function(_fn_out);
    enc.set_buffer(0, _state);
    enc.set_buffer(1, _labels);
    enc.set_buffer(2, _strong);
    enc.set_buffer(3, _out);
    enc.set_constant(4, cp);
    enc.dispatch(grid, tg);
  }
  std::string ge;
  if (!_stream.commit().wait_ok(&ge)) {
    if (err != nullptr) { *err = fmt("canny failed on the GPU: {}", ge)(); }
    return false;
  }
  if (prof) {
    std::fprintf(stderr, "[canny] %-10s %8.3f ms\n", "output",
                 1e3 * std::chrono::duration<double>(clk::now() - tp)
                           .count());
    tp = clk::now();
  }
  std::memcpy(out, _out.contents(),
              (std::size_t)(px * (std::uint64_t)p.out_channels));
  if (prof) {
    std::fprintf(stderr, "[canny] %-10s %8.3f ms\n", "download",
                 1e3 * std::chrono::duration<double>(clk::now() - tp)
                           .count());
  }
  return true;
}

}  // namespace edge
}  // namespace vpipe
