#include "generative-models/vidu-s3/vidu-s3-tp.h"

#include "common/vpipe-format.h"
#include "generative-models/llama3/metal-llama-weights.h"
#include "generative-models/magi2/magi2-accel.h"
#include "generative-models/shared/dit-flops.h"
#include "generative-models/shared/tp-overlap.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace vpipe {
namespace genai {
namespace vidu_s3 {

using metal_compute::CommandStream;
using metal_compute::ComputeEncoder;
using metal_compute::MetalCompute;
using metal_compute::SharedBuffer;

int
ffn_at(int h, int heads, int ffn, int unit)
{
  if (heads <= 0 || h <= 0 || unit <= 0) { return 0; }
  if (h >= heads) { return ffn; }
  const double g = (double)(ffn / unit) * (double)h / (double)heads;
  return (int)std::nearbyint(g) * unit;   // half to even (the default)
}

bool
cut_of(const TpShare& share, int heads, bool pro, TpCut* out,
       std::string* err)
{
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = m; }
    return false;
  };
  *out = TpCut{};
  if (!share.active()) { return true; }
  TpCut c;
  c.active = true;
  c.rank = share.rank;
  c.ranks = share.ranks;
  c.h0 = share.head0;
  c.h1 = share.head1;
  c.n_heads = heads;
  c.share = share;
  if (share.n_heads != heads || c.h0 < 0 || c.h1 > heads || c.h0 >= c.h1) {
    return fail(fmt("vidu-s3: heads [{}, {}) of {} do not fit this model's "
                    "{}", c.h0, c.h1, share.n_heads, heads)());
  }
  if (pro) {
    // Whole release ranks: the files hold a [4, ...] slice a rank.
    const int per = heads / 4;
    if (per * 4 != heads || c.h0 % per != 0 || c.h1 % per != 0) {
      return fail(fmt("vidu-s3: a Pro rank takes whole quarters of the "
                      "heads (multiples of {}: the release's four ranks' "
                      "slices), not [{}, {})", per, c.h0, c.h1)());
    }
    c.r0 = c.h0 / per;
    c.r1 = c.h1 / per;
  }
  *out = c;
  return true;
}

TpRole
tp_role_of(const std::string& stem)
{
  auto ends = [&](const char* x) {
    const std::size_t n = std::strlen(x);
    return stem.size() >= n && stem.compare(stem.size() - n, n, x) == 0;
  };
  if (ends("_qkv")) { return TpRole::kQkv; }
  if (ends("_proj")) { return TpRole::kOut; }
  if (ends("linear_fc1")) { return TpRole::kFc1; }
  if (ends("linear_fc2")) { return TpRole::kFc2; }
  return TpRole::kWhole;
}

TpSlice
tp_slice(const TpCut& c, TpRole role, int n, int k, int unit)
{
  constexpr int kHd = 128;
  TpSlice s;
  s.c0 = 0;
  s.c1 = k;
  if (!c.active) { role = TpRole::kWhole; }
  switch (role) {
    case TpRole::kQkv:
      s.rows.emplace_back(c.h0 * 3 * kHd, c.h1 * 3 * kHd);
      break;
    case TpRole::kOut:
      s.rows.emplace_back(0, n);
      s.c0 = c.h0 * kHd;
      s.c1 = c.h1 * kHd;
      break;
    case TpRole::kFc1: {
      const int F = n / 2;
      const int f0 = c.f_first(F, unit), f1 = c.f_end(F, unit);
      s.rows.emplace_back(f0, f1);
      s.rows.emplace_back(F + f0, F + f1);
      break;
    }
    case TpRole::kFc2:
      s.rows.emplace_back(0, n);
      s.c0 = c.f_first(k, unit);
      s.c1 = c.f_end(k, unit);
      break;
    default:
      s.rows.emplace_back(0, n);
      break;
  }
  return s;
}

std::string
cut_key(const TpCut& c)
{
  if (!c.active) { return {}; }
  return fmt("tp{}-{}.{}/", c.h0, c.h1, c.n_heads)();
}

TpLink::TpLink(MetalCompute* mc) : _mc(mc)
{
  if (mc == nullptr) { return; }
  _lib = mc->load_library("llm_elementwise_bf16");
  _add = _lib.function("residual_add_f16");
  _copy = _lib.function("copy_rect_wide_f16");
}

TpLink::~TpLink() { end(); }

bool
TpLink::begin(std::shared_ptr<TpChannel> ch, std::function<bool()> stop,
              std::uint64_t first_seq, std::string* err)
{
  auto fail = [&](const std::string& why) {
    if (err != nullptr) { *err = "tensor parallel: " + why; }
    return false;
  };
  end();
  if (!valid()) { return fail("the exchange's kernels did not load"); }
  if (!ch) { return fail("no channel to the other ranks"); }
  auto pipe = std::make_unique<TpOverlap>(_mc, ch, 2, TpDType::kBF16);
  if (!pipe->valid()) {
    return fail("no events or thread for the exchanges");
  }
  _ch = std::move(ch);
  _pipe = std::move(pipe);
  _seq = first_seq;
  _agreed = false;
  // The run's stop, which the channel polls while it waits on the others.
  try {
    _ch->set_stop(std::move(stop));
  } catch (...) {
  }
  return true;
}

void
TpLink::end()
{
  if (_pipe == nullptr && !_ch) { return; }
  // An exchange still waiting on a peer would hold the worker the join
  // below waits for: the channel is told to stop waiting first.
  if (_pipe != nullptr && _ch && (_pipe->pending() || _pipe->failed())) {
    try {
      _ch->set_stop([]() { return true; });
    } catch (...) {
    }
  }
  _pipe.reset();
  if (_ch) {
    // Every buffer the channel was handed, forgotten before it goes (a
    // transport may keep a device's registration of each).
    for (const SharedBuffer* b : {&_part, &_recv, &_send}) {
      if (b->empty()) { continue; }
      try {
        _ch->forget(b->contents(), b->byte_size());
      } catch (...) {
      }
    }
    try {
      _ch->set_stop({});
    } catch (...) {
    }
  }
  _ch.reset();
  _seq = 0;
}

bool
TpLink::agree(const TpCut& c, const MetalLlamaWeights& src, std::string* err)
{
  if (!c.active || _agreed || !magi2::tp_checks_checkpoint(c.share)) {
    return true;
  }
  if (_pipe == nullptr || !_ch) {
    if (err != nullptr) { *err = "tensor parallel: no channel"; }
    return false;
  }
  if (_ckpt == 0) { _ckpt = magi2::checkpoint_id(src); }
  std::string ce;
  if (!magi2::tp_same_checkpoint(_mc, *_ch, c.ranks, _ckpt, _seq++, &ce)) {
    if (err != nullptr) { *err = "tensor parallel: " + ce; }
    return false;
  }
  _agreed = true;
  return true;
}

namespace {

std::uint64_t
page_(std::uint64_t b)
{
  constexpr std::uint64_t kPage = 16384;
  return (std::max<std::uint64_t>(b, 256) + kPage - 1) / kPage * kPage;
}

}  // namespace

std::uint64_t
TpLink::bytes_for(std::size_t reduce, std::size_t gather)
{
  auto pg = [](std::size_t b) { return b > 0 ? page_(b) : 0; };
  return pg(reduce) + pg(std::max(reduce, gather)) + pg(gather);
}

std::uint64_t
TpLink::held() const noexcept
{
  return (std::uint64_t)_part.byte_size() + _recv.byte_size() +
         _send.byte_size();
}

void
TpLink::release()
{
  for (SharedBuffer* b : {&_part, &_recv, &_send}) {
    if (b->empty()) { continue; }
    if (_pipe != nullptr) {
      _pipe->forget(*b);
    } else if (_ch) {
      try {
        _ch->forget(b->contents(), b->byte_size());
      } catch (...) {
      }
    }
    *b = SharedBuffer();
  }
  _cap = 0;
}

bool
TpLink::grow_(SharedBuffer& b, std::size_t bytes, bool zero)
{
  if (!b.empty() && b.byte_size() >= bytes) { return true; }
  if (_mc == nullptr) { return false; }
  // An exchange buffer stays at one address until the channel is told it
  // goes (TpChannel::forget), after what was posted from it is answered.
  if (!b.empty() && _pipe != nullptr) { _pipe->forget(b); }
  b = SharedBuffer();
  b = _mc->make_shared_buffer((std::size_t)page_(bytes));
  if (b.empty()) { return false; }
  // The gather's row: a rank writes its own columns alone, the others
  // stay zero for the run.
  if (zero) { std::memset(b.contents(), 0, b.byte_size()); }
  return true;
}

bool
TpLink::reserve(std::size_t reduce, std::size_t gather)
{
  if ((reduce > 0 && !grow_(_part, reduce, false)) ||
      !grow_(_recv, std::max(reduce, gather), false) ||
      (gather > 0 && !grow_(_send, gather, true))) {
    return false;
  }
  _cap = std::max({_cap, reduce, gather});
  return true;
}

const SharedBuffer*
TpLink::partial(std::size_t bytes)
{
  if (!grow_(_part, bytes, false)) { return nullptr; }
  return &_part;
}

void
TpLink::add_(ComputeEncoder& enc, const SharedBuffer& a,
             const SharedBuffer& b, const SharedBuffer& y, std::size_t y_off,
             std::size_t count)
{
  // residual_add_f16 counts in int: a large partial in pieces.
  constexpr std::size_t kPiece = (std::size_t)1 << 30;
  for (std::size_t at = 0; at < count; at += kPiece) {
    const int n = (int)std::min(kPiece, count - at);
    enc.set_function(_add);
    enc.set_buffer(0, a, at * 2);
    enc.set_buffer(1, b, at * 2);
    enc.set_buffer(2, y, y_off + at * 2);
    enc.set_constant(3, n);
    enc.dispatch({(unsigned)n, 1, 1}, {256, 1, 1});
  }
}

bool
TpLink::exchange_(ComputeEncoder& enc, CommandStream& cs,
                  GpuFlopsTally& flops, int lane, const SharedBuffer& part,
                  std::size_t bytes, std::string* err)
{
  if (_pipe == nullptr) {
    if (err != nullptr) {
      *err = "tensor parallel: no channel to the other ranks (a clip "
             "opens one)";
    }
    return false;
  }
  if (!grow_(_recv, bytes, false)) {
    if (err != nullptr) { *err = "tensor parallel: no room for a sum"; }
    return false;
  }
  const TpOverlap::Ticket t = _pipe->post(lane, part, _recv, bytes, _seq++);
  ++_exchanges;
  enc.end();
  cs.encode_signal(*t.ready, t.ready_at);
  flops.flush(cs);
  CommandStream::Fence fence = cs.commit();
  // Watched while waiting: a faulted buffer never signals its partial
  // (MAGI-2's tp_sum, whose comment has the rest).
  const bool ok = _pipe->wait_done(t.done_at, [&fence]() {
    return fence.valid() &&
           (fence.errored() || (fence.completed() && !fence.wait_ok()));
  });
  cs.encode_wait(_pipe->done(), t.done_at);
  enc = cs.begin_compute();
  if (!ok || _pipe->failed()) {
    if (err != nullptr) {
      *err = "tensor parallel: " +
             (_pipe->failed() ? _pipe->error()
                              : std::string("the exchange failed"));
    }
    return false;
  }
  return true;
}

bool
TpLink::reduce(ComputeEncoder& enc, CommandStream& cs, GpuFlopsTally& flops,
               const SharedBuffer& y, std::size_t y_off, std::size_t count,
               std::string* err)
{
  if (!exchange_(enc, cs, flops, 0, _part, count * 2, err)) { return false; }
  add_(enc, _part, _recv, y, y_off, count);
  return true;
}

bool
TpLink::gather(ComputeEncoder& enc, CommandStream& cs, GpuFlopsTally& flops,
               const SharedBuffer& src, std::size_t src_off, long src_ld,
               int rows, int local, int col0, int width,
               const SharedBuffer& dst, std::size_t dst_off,
               std::string* err)
{
  const std::size_t count = (std::size_t)rows * (std::size_t)width;
  if (!grow_(_send, count * 2, true)) {
    if (err != nullptr) { *err = "tensor parallel: no room for a gather"; }
    return false;
  }
  // This rank's columns into the zeroed row: the others' stay zero, so
  // the ranks' rows added are every rank's columns, exactly.
  const long so = (long)(src_off / 2), d0 = (long)col0;
  const long sl = src_ld, dl = width;
  enc.set_function(_copy);
  enc.set_buffer(0, src);
  enc.set_buffer(1, _send);
  enc.set_constant(2, so);
  enc.set_constant(3, d0);
  enc.set_constant(4, rows);
  enc.set_constant(5, local);
  enc.set_constant(6, sl);
  enc.set_constant(7, dl);
  enc.dispatch({(unsigned)local, (unsigned)rows, 1}, {256, 1, 1});
  if (!exchange_(enc, cs, flops, 1, _send, count * 2, err)) { return false; }
  add_(enc, _send, _recv, dst, dst_off, count);
  return true;
}

}  // namespace vidu_s3
}  // namespace genai
}  // namespace vpipe
