#include "generative-models/seedvr2/metal-seedvr2-dit.h"

#include "common/vpipe-format.h"
#include "generative-models/generative-model-manager.h"
#include "generative-models/llama3/metal-llama-weights.h"
#include "generative-models/relayvsr/relayvsr-ops.h"
#include "generative-models/shared/ane-ffn.h"
#include "generative-models/shared/block-residency.h"
#include "generative-models/shared/block-slots.h"
#include "generative-models/shared/i8-gemm.h"
#include "generative-models/shared/metal-sage-attention.h"
#include "generative-models/shared/streamed-refill.h"
#include "generative-models/shared/sage-attention.h"
#include "generative-models/shared/wired-pool.h"
#include "generative-models/weight-set.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstring>

namespace vpipe {
namespace genai {

using metal_compute::ComputeEncoder;
using metal_compute::FunctionConstants;
using metal_compute::MetalCompute;
using metal_compute::SharedBuffer;
using relayvsr::Proj;

namespace {

constexpr const char* kKey = "seedvr2-dit/";
constexpr int kAlign = 64;        // a segment: a whole number of tiles
constexpr int kBand = 16384;      // the feed-forward's rows at a time
constexpr int kPatch = 132;       // 4 x (16 + 16 + 1)
constexpr int kOut = 64;          // 4 x 16

// The vendored steel attention's parameter blocks (steel/attn/params.h).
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
struct AttnMaskParams {
  std::int64_t M_strides[3];
};
struct AttnSpanParams {
  int video_start;
  int tokens_per_frame;
  int num_frames;
  int anchors;
  int qb_stride;
};

std::uint64_t
pages(std::uint64_t b)
{
  return (b + 16383) / 16384 * 16384;
}

}  // namespace

struct MetalSeedVr2Dit::Block {
  // [0] the video's, [1] the text's -- one set (index 0) when shared.
  Proj qkv[2], out[2], f1[2], f2[2], f3[2];
  SharedBuffer nq[2], nk[2];
  bool shared = false;
  int idx = 0;
  int br(int kind) const noexcept { return shared ? 0 : kind; }
};

struct MetalSeedVr2Dit::Layout {
  seedvr2::Packed p;
  SharedBuffer meta, pos, row_of, seg0, mask, qb_off, qb_blocks;
};

struct MetalSeedVr2Dit::Scratch {
  Grid g{};
  int n = 0;
  int rmax = 0;
  Layout lay[2];
  SharedBuffer rows, x, y, qkv, qp, kp, vp, o, hrows;
  SharedBuffer tx, ty, tqkv, to;
  SharedBuffer ffg, ffu, ffo;
  SharedBuffer mod;    // f32 [blocks, 2, 6, dim] + [2, dim]
};

// A STREAMING load's two block destinations (shared/block-slots.h), the
// stream a refill rebuilds a held int8 layout on, and the bf16 scratch an
// int8 weight is widened into for that; and the residency that keeps
// streamed blocks (shared/block-residency.h) -- `kept` marks a position
// residency holds (the load's own resident blocks are the weight set's
// cached entries, which an eviction could not free, so they are never
// given back), wired through the pool where it is on.
struct MetalSeedVr2Dit::Streaming {
  BlockSlots<Block> slots;
  metal_compute::CommandStream cvt;
  SharedBuffer tmp;
  int resident = 0;
  BlockResidency resid;
  WiredPool wire;
  std::vector<char> kept;
  std::size_t blk_hint = 0;   // the widest kept block, from the file
  // A KEPT BLOCK FINISHED UNDER THE NEXT BLOCK'S GPU WORK: at its wait the
  // block leaves its slot for `spare` (the slot takes the spare's buffers
  // and is free for the next read at once), and the next block's commit
  // is where it is copied out of the spare (or MOVED, with
  // VPIPE_SEEDVR2_KEEP_MOVE=1: no copy, the next spare a fresh one).
  // `pend` the position waiting, -1 none. VPIPE_SEEDVR2_PROMOTE_INLINE=1
  // keeps it at the wait, as before (the A/B).
  Block spare;
  int pend = -1;
  std::size_t pend_bytes = 0;
  bool keep_inline = false, keep_move = false;
  int deferred = 0;           // kept under the next block, this forward
  int staged_ahead = 0;       // streamed q|k|v staged ahead, this forward
  bool ane_ahead = true;      // VPIPE_SEEDVR2_ANE_NO_AHEAD=1: at its turn
};

namespace {

// Every projection of block `i` -- its checkpoint stem, [N, K], whether it
// has a bias, its destination -- in one order (the resident load's).
template <class Fn>
void
each_proj(const MetalSeedVr2Dit::Config& c, int i, MetalSeedVr2Dit::Block& b,
          Fn fn)
{
  const bool sh = i >= c.mm_layers;
  const int D = c.dim, F = c.ffn;
  for (int k = 0; k < (sh ? 1 : 2); ++k) {
    const std::string br = sh ? "all" : (k == 0 ? "vid" : "txt");
    const std::string a = fmt("blocks.{}.attn.", i)();
    const std::string p = fmt("blocks.{}.mlp.{}.", i, br)();
    fn(a + "proj_qkv." + br, 3 * D, D, false, b.qkv[k]);
    fn(a + "proj_out." + br, D, D, true, b.out[k]);
    if (c.swiglu) {
      fn(p + "proj_in_gate", F, D, false, b.f1[k]);
      fn(p + "proj_in", F, D, false, b.f3[k]);
      fn(p + "proj_out", D, F, false, b.f2[k]);
    } else {
      fn(p + "proj_in", F, D, true, b.f1[k]);
      fn(p + "proj_out", D, F, true, b.f2[k]);
    }
  }
}

// ...and its q / k norms.
template <class Fn>
void
each_norm(const MetalSeedVr2Dit::Config& c, int i, MetalSeedVr2Dit::Block& b,
          Fn fn)
{
  const bool sh = i >= c.mm_layers;
  for (int k = 0; k < (sh ? 1 : 2); ++k) {
    const std::string br = sh ? "all" : (k == 0 ? "vid" : "txt");
    const std::string a = fmt("blocks.{}.attn.", i)();
    fn(a + "norm_q." + br + ".weight", b.nq[k]);
    fn(a + "norm_k." + br + ".weight", b.nk[k]);
  }
}

// A slot's buffers, each paged (a token-layout alias of the stored int8
// counted once).
std::uint64_t
slot_block_bytes(const MetalSeedVr2Dit::Block& b)
{
  std::uint64_t t = 0;
  auto pg = [&](const SharedBuffer& x) {
    if (!x.empty()) { t += pages(x.byte_size()); }
  };
  for (int k = 0; k < 2; ++k) {
    for (const Proj* p : {&b.qkv[k], &b.out[k], &b.f1[k], &b.f2[k],
                          &b.f3[k]}) {
      pg(p->w); pg(p->b); pg(p->i8); pg(p->i8s);
      if (!p->cr) { pg(p->codes); pg(p->scales); }
    }
    pg(b.nq[k]); pg(b.nk[k]);
  }
  return t;
}

// What a block KEPT by residency holds (keep_block_'s rule): a resident
// load's buffers -- the held int8 layout without the source it was built
// from, ComfyUI's int8 where it runs as stored or as the token layout, the
// bf16 weight otherwise -- each paged. Asked of a slot before the keep, so
// admission asks what is kept, not what the slot holds.
std::uint64_t
kept_bytes(const MetalSeedVr2Dit::Block& b)
{
  std::uint64_t t = 0;
  auto pg = [&](const SharedBuffer& x) {
    if (!x.empty()) { t += pages(x.byte_size()); }
  };
  for (int k = 0; k < 2; ++k) {
    for (const Proj* p : {&b.qkv[k], &b.out[k], &b.f1[k], &b.f2[k],
                          &b.f3[k]}) {
      if (p->n == 0) { continue; }
      if (p->held() && !p->cr) {
        pg(p->codes); pg(p->scales);
      } else if (!p->i8.empty()) {
        pg(p->i8); pg(p->i8s);
      } else {
        pg(p->w);
      }
      pg(p->b);
    }
    pg(b.nq[k]); pg(b.nk[k]);
  }
  return t;
}

template <class Fn>
void
each_buffer(MetalSeedVr2Dit::Block& b, Fn fn)
{
  for (int k = 0; k < 2; ++k) {
    for (Proj* p : {&b.qkv[k], &b.out[k], &b.f1[k], &b.f2[k], &b.f3[k]}) {
      fn(p->w); fn(p->b); fn(p->i8); fn(p->i8s);
      if (!p->cr) { fn(p->codes); fn(p->scales); }
    }
    fn(b.nq[k]); fn(b.nk[k]);
  }
}

}  // namespace

MetalSeedVr2Dit::~MetalSeedVr2Dit()
{
  if (_streaming) { _streaming->slots.join(); }
  ane_join_();
  if (_streaming && _streaming->wire.on()) {
    for (std::size_t i = 0; i < _blocks.size(); ++i) {
      if (_streaming->kept[i]) { (void)wire_block_(_blocks[i], false); }
    }
  }
}

int
MetalSeedVr2Dit::resident_blocks() const noexcept
{
  int n = 0;
  for (const Block& b : _blocks) { n += b.qkv[0].n != 0 ? 1 : 0; }
  return n;
}

int
MetalSeedVr2Dit::kept_blocks() const noexcept
{
  return _streaming ? _streaming->resid.count() : 0;
}

std::uint64_t
MetalSeedVr2Dit::kept_block_bytes() const noexcept
{
  return _streaming ? _streaming->resid.bytes() : 0;
}

int
MetalSeedVr2Dit::deferred_keeps() const noexcept
{
  return _streaming ? _streaming->deferred : 0;
}

int
MetalSeedVr2Dit::ane_staged_ahead() const noexcept
{
  return _streaming ? _streaming->staged_ahead : 0;
}

// ---- block residency --------------------------------------------------------

void
MetalSeedVr2Dit::set_residency_reserve(std::size_t bytes)
{
  if (_streaming) { _streaming->resid.set_reserve(bytes); }
}

void
MetalSeedVr2Dit::set_residency_schedule(int forwards)
{
  if (!_streaming) { return; }
  Streaming& st = *_streaming;
  st.wire.new_run();
  st.resid.set_schedule(forwards, (int)_blocks.size(), st.blk_hint,
                        st.wire.on(), _mc->memory_budget());
}

std::uint64_t
MetalSeedVr2Dit::release_idle_slots()
{
  if (!_streaming) { return 0; }
  std::uint64_t n = _streaming->slots.release_if_saturated(_blocks);
  if (n > 0) {
    n += slot_block_bytes(_streaming->spare);
    _streaming->spare = Block{};
  }
  return n;
}

std::uint64_t
MetalSeedVr2Dit::release_kept_blocks(std::uint64_t bytes)
{
  if (!_streaming) { return 0; }
  const std::size_t freed = _streaming->resid.release(
      (std::size_t)bytes, [this]() { return evict_tail_block_(); });
  if (freed > 0 && _mc->session() != nullptr) {
    _mc->session()->log_debug(fmt(
        "seedvr2: released {} MB of kept blocks ({} left)", freed >> 20,
        _streaming->resid.count()));
  }
  return freed;
}

std::size_t
MetalSeedVr2Dit::wire_block_(Block& b, bool on)
{
  Streaming& st = *_streaming;
  std::size_t changed = 0;
  bool stop = false;
  each_buffer(b, [&](SharedBuffer& x) {
    if (stop) { return; }
    const std::size_t n = st.wire.wire_one(_mc, x, on);
    if (on && n == 0 && x.byte_size() > 0 && !x.is_wired() &&
        st.wire.refused(_mc, x)) {
      stop = true;
      return;
    }
    changed += n;
  });
  return changed;
}

// The last kept block back to a placeholder (its index and sharing), its
// bytes; 0 when residency keeps none.
std::size_t
MetalSeedVr2Dit::evict_tail_block_()
{
  Streaming& st = *_streaming;
  for (int i = (int)_blocks.size() - 1; i >= 0; --i) {
    if (!st.kept[(std::size_t)i]) { continue; }
    Block& b = _blocks[(std::size_t)i];
    const std::size_t n = (std::size_t)kept_bytes(b);
    st.wire.note_unwired(wire_block_(b, false));
    Block ph;
    ph.idx = b.idx;
    ph.shared = b.shared;
    b = std::move(ph);
    st.kept[(std::size_t)i] = 0;
    return n;
  }
  return 0;
}

void
MetalSeedVr2Dit::kept_pages_(std::size_t* examined, std::size_t* incore,
                             std::size_t* paged_out) const
{
  *examined = *incore = *paged_out = 0;
  const Streaming& st = *_streaming;
  for (std::size_t i = 0; i < _blocks.size(); ++i) {
    if (!st.kept[i]) { continue; }
    each_buffer(const_cast<Block&>(_blocks[i]), [&](SharedBuffer& x) {
      if (x.byte_size() == 0 || x.is_wired()) { return; }
      if (!GenerativeModelManager::pool_wirable(x)) { return; }
      const auto r = x.page_residency(64);
      if (!r.valid) { return; }
      *examined += r.examined;
      *incore += r.incore;
      *paged_out += r.paged_out;
    });
  }
}

// At a forward's top, nothing on the GPU: a saturated slot pair given
// back, the wired pool's retry, a shed under system paging, and -- where
// our own pages are being compressed -- the walk of what was kept, one
// block given back for any of it found out of RAM.
void
MetalSeedVr2Dit::residency_begin_()
{
  Streaming& st = *_streaming;
  st.deferred = 0;
  st.staged_ahead = 0;
  if (st.slots.release_if_saturated(_blocks) > 0) { st.spare = Block{}; }
  if (st.wire.on() && st.wire.retry(_mc, st.blk_hint)) {
    st.resid.note_landscape_changed();
  }
  const auto mb = _mc->memory_budget();
  auto evict = [this]() { return evict_tail_block_(); };
  st.resid.begin_forward(mb, evict);
  bool shortfall = false;
  if (st.resid.count() > 0 &&
      st.resid.self_compression_grew(mb.self_compressed)) {
    std::size_t ex = 0, in = 0, out = 0;
    kept_pages_(&ex, &in, &out);
    if (ex > 0 && in < ex) {
      shortfall = true;
      const std::size_t freed = st.resid.note_weight_residency(ex, in, evict);
      if (_mc->session() != nullptr) {
        _mc->session()->log_normal(fmt(
            "seedvr2: kept blocks only {}% in RAM ({} of {} sampled pages "
            "paged out, {} MB wired) -- released {} MB, {} kept",
            (int)(100.0 * (double)in / (double)ex), out, ex,
            st.wire.wired_bytes() >> 20, freed >> 20, st.resid.count()));
      }
    }
  }
  if (!shortfall) { st.resid.note_healthy_forward(); }
}

// After block `bpos` ran from a slot and its GPU work finished: keep it
// where residency admits it. Admission at the KEPT bytes; then, with a
// slot pair, the block leaves its slot for the spare and is finished by
// keep_finish_() under the next block's GPU work. Otherwise (no pair, no
// slots, the inline A/B) it is kept here: the slot's copy (a MOVE without
// slots) and what a resident load would not hold dropped.
bool
MetalSeedVr2Dit::keep_block_(int bpos, const Block& ran)
{
  Streaming& st = *_streaming;
  const std::size_t nb = (std::size_t)kept_bytes(ran);
  if (nb == 0 || !st.wire.wirable(nb) || !st.resid.admit(_mc, nb)) {
    return false;
  }
  Block& dst = _blocks[(std::size_t)bpos];
  // The position's own index and sharing: a slot keeps those of the block
  // it was BUILT for -- a refill places bytes, not the block's identity.
  const int idx = dst.idx;
  const bool shared = dst.shared;
  if (!st.keep_inline && st.pend < 0 &&
      st.slots.swap_out_last(idx, st.spare)) {
    st.spare.idx = idx;
    st.spare.shared = shared;
    st.pend = bpos;
    st.pend_bytes = nb;
    return true;
  }
  if (!st.slots.promote_into(dst)) {
    Block ph;
    ph.idx = idx;
    ph.shared = shared;
    dst = std::move(ph);
    return false;
  }
  dst.idx = idx;
  dst.shared = shared;
  st.resid.note_admitted(nb);
  keep_held_(bpos, nb);
  return true;
}

// A kept block in place at `bpos`: the buffers a resident load would not
// hold dropped, marked, wired.
void
MetalSeedVr2Dit::keep_held_(int bpos, std::size_t nb)
{
  Streaming& st = *_streaming;
  Block& dst = _blocks[(std::size_t)bpos];
  for (int k = 0; k < 2; ++k) {
    for (Proj* p : {&dst.qkv[k], &dst.out[k], &dst.f1[k], &dst.f2[k],
                    &dst.f3[k]}) {
      if (p->n == 0) { continue; }
      if (p->held() && !p->cr) {
        p->w = SharedBuffer{};
        p->i8 = SharedBuffer{};
        p->i8s = SharedBuffer{};
      } else if (!p->held()) {
        p->codes = SharedBuffer{};
        p->scales = SharedBuffer{};
      }
    }
  }
  st.kept[(std::size_t)bpos] = 1;
  st.wire.note_wired(_mc, wire_block_(dst, true), nb);
}

// The pending kept block out of the spare into its position -- under the
// GPU work just committed. Copied (only what it keeps), or MOVED. A copy
// that cannot be allocated gives the admission back.
void
MetalSeedVr2Dit::keep_finish_()
{
  Streaming& st = *_streaming;
  if (st.pend < 0) { return; }
  const int bpos = st.pend;
  const std::size_t nb = st.pend_bytes;
  st.pend = -1;
  Block& dst = _blocks[(std::size_t)bpos];
  const int idx = dst.idx;
  const bool shared = dst.shared;
  bool ok = true;
  if (st.keep_move) {
    dst = std::move(st.spare);
    st.spare = Block{};
  } else {
    Block b;
    ok = clone_block_(st.spare, b, true, true);
    if (ok) { dst = std::move(b); }
  }
  if (!ok) { return; }
  dst.idx = idx;
  dst.shared = shared;
  // Booked here, before the next block's admission (at its wait) asks.
  st.resid.note_admitted(nb);
  keep_held_(bpos, nb);
  ++st.deferred;
}

int
MetalSeedVr2Dit::prefetch_hits() const noexcept
{
  return _streaming ? _streaming->slots.prefetch_hits() : 0;
}

int
MetalSeedVr2Dit::slot_relayouts() const noexcept
{
  return _streaming ? _streaming->slots.relaid() : 0;
}

// A slot built from scratch for block `i`: every buffer at the size the
// file stores it (so a refill lands in place), filled the way a refill
// fills it, the held layout allocated beside its source and built from it.
bool
MetalSeedVr2Dit::build_slot_(int i, Block& b)
{
  b = Block{};
  b.idx = i;
  b.shared = i >= _cfg.mm_layers;
  WeightSet& w = *_ws;
  bool ok = true;
  auto mk = [&](std::size_t bytes) {
    SharedBuffer x = _mc->make_shared_buffer(std::max<std::size_t>(bytes, 4));
    if (x.empty()) { ok = false; }
    return x;
  };
  // The file's bytes as they are (int8 codes, an f32 scale [N, 1]).
  auto raw = [&](const std::string& nm, SharedBuffer& dst) {
    const auto* info = w.src().info(nm);
    if (info == nullptr) { ok = false; return; }
    dst = mk((std::size_t)info->nbytes);
    if (ok && !w.stream_into(nm, dst.contents(), (std::size_t)info->nbytes)) {
      ok = false;
    }
  };
  // bf16, as a refill places it (f16 converted in place).
  auto elt = [&](const std::string& nm, SharedBuffer& dst) {
    const auto* info = w.src().info(nm);
    if (info == nullptr) { ok = false; return; }
    std::size_t n = 1;
    for (const auto d : info->shape) { n *= (std::size_t)d; }
    dst = mk(n * 2);
    if (!ok) { return; }
    if (refill_streamed_tensor(w, nm, dst, RefillDst::kBf16) !=
        Refill::kFilled) {
      relayvsr::RawTensor r;
      dst = relayvsr::read_raw(w, _mc, nm, &r)
                ? relayvsr::convert_elt(_mc, r, true)
                : SharedBuffer{};
      if (dst.empty()) { ok = false; }
    }
  };
  std::string e;
  each_proj(_cfg, i, b, [&](const std::string& stem, int n, int k,
                            bool bias, Proj& p) {
    if (!ok) { return; }
    p.n = n;
    p.k = k;
    const fp8::Weight* q = _f8.find(stem + ".weight");
    relayvsr::Ops::Form f;
    if (!_ops->form(k, q, &f, &e)) { ok = false; return; }
    p.gc = f.gc;
    p.cr = f.cr;
    p.rot = f.rot;
    if (f.i8) {
      raw(stem + ".weight", p.i8);
      // The scale one f32 a row, as the resident load holds it -- the
      // file's [N, 1] placed as it is; a tensor-wide one repeated.
      const auto* si = q != nullptr ? w.src().info(q->scale) : nullptr;
      if (ok && si != nullptr && si->dtype == "F32" &&
          si->nbytes == (std::uint64_t)n * 4) {
        raw(q->scale, p.i8s);
      } else if (ok && q != nullptr) {
        std::vector<float> v;
        if (!fp8::read_scale(w.src(), *q, (std::size_t)n, &v, nullptr) ||
            v.empty()) {
          ok = false;
          return;
        }
        if (v.size() == 1) { v.assign((std::size_t)n, v[0]); }
        p.i8s = relayvsr::upload_f32(_mc, v);
        if (p.i8s.empty()) { ok = false; }
      }
    } else {
      elt(stem + ".weight", p.w);
    }
    if (bias) { elt(stem + ".bias", p.b); }
    if (ok && p.gc != 0 && !p.cr) {
      p.codes = mk((std::size_t)n * k);
      p.scales = mk(I8GemmContext::fast_scale_bytes(n, k, p.gc));
    }
  });
  each_norm(_cfg, i, b, [&](const std::string& nm, SharedBuffer& d) {
    if (ok) { elt(nm, d); }
  });
  return ok && post_refill_(b);
}

// After a refill (or a build): the token layout's aliases pointed at the
// stored int8 again, and every held layout rebuilt from its source -- one
// command buffer for the block, on the slots' own stream.
bool
MetalSeedVr2Dit::post_refill_(Block& b)
{
  bool any = false;
  std::vector<Proj*> held;
  for (int k = 0; k < 2; ++k) {
    for (Proj* p : {&b.qkv[k], &b.out[k], &b.f1[k], &b.f2[k], &b.f3[k]}) {
      if (p->n == 0) { continue; }
      if (p->cr) {
        p->codes = p->i8.subview(0, p->i8.byte_size());
        p->scales = p->i8s.subview(0, p->i8s.byte_size());
      } else if (p->gc != 0) {
        held.push_back(p);
        any = true;
      }
    }
  }
  if (!any) { return true; }
  Streaming& st = *_streaming;
  bool ok = true;
  for (Proj* p : held) {
    // One projection a command buffer where it widens an int8 weight: the
    // scratch serves them in turn.
    ComputeEncoder enc = st.cvt.begin_compute();
    ok = _ops->rebuild_held(enc, *p, st.tmp);
    enc.end();
    if (!ok) { break; }
    if (!p->i8.empty() && !st.cvt.commit().wait_ok(nullptr)) { return false; }
  }
  return st.cvt.commit().wait_ok(nullptr) && ok;
}

// A block's buffers allocated alike, copied with `copy`. `kept`: only
// what a kept block keeps (keep_block_'s rule) -- no source for a held
// layout.
bool
MetalSeedVr2Dit::clone_block_(const Block& src, Block& dst, bool copy,
                              bool kept) const
{
  bool ok = true;
  auto dup = [&](const SharedBuffer& a, SharedBuffer& d) {
    if (a.empty()) { d = SharedBuffer{}; return; }
    d = _mc->make_shared_buffer(a.byte_size());
    if (d.empty()) { ok = false; return; }
    if (copy) { std::memcpy(d.contents(), a.contents(), a.byte_size()); }
  };
  dst = Block{};
  dst.idx = src.idx;
  dst.shared = src.shared;
  for (int k = 0; k < 2; ++k) {
    const Proj* sp[] = {&src.qkv[k], &src.out[k], &src.f1[k], &src.f2[k],
                        &src.f3[k]};
    Proj* dp[] = {&dst.qkv[k], &dst.out[k], &dst.f1[k], &dst.f2[k],
                  &dst.f3[k]};
    for (int j = 0; j < 5; ++j) {
      const Proj& a = *sp[j];
      Proj& d = *dp[j];
      d.n = a.n; d.k = a.k; d.gc = a.gc; d.cr = a.cr; d.rot = a.rot;
      const bool no_src = kept && a.held() && !a.cr;
      if (!no_src) {
        dup(a.w, d.w);
        dup(a.i8, d.i8);
        dup(a.i8s, d.i8s);
      }
      dup(a.b, d.b);
      if (a.cr) {
        if (!d.i8.empty()) {
          d.codes = d.i8.subview(0, d.i8.byte_size());
          d.scales = d.i8s.subview(0, d.i8s.byte_size());
        }
      } else {
        dup(a.codes, d.codes);
        dup(a.scales, d.scales);
      }
    }
    dup(src.nq[k], dst.nq[k]);
    dup(src.nk[k], dst.nk[k]);
  }
  return ok;
}

void
MetalSeedVr2Dit::configure_streaming_()
{
  Streaming& st = *_streaming;
  st.cvt = _mc->make_command_stream();
  if (_cfg.int8 && _cfg.i8_tier == 1) {
    st.tmp = _mc->make_shared_buffer(
        (std::size_t)std::max(3 * _cfg.dim, _cfg.ffn) * _cfg.dim * 2);
  }
  using TensorFn = BlockSlots<Block>::TensorFn;
  BlockSlots<Block>::Ops ops;
  ops.each = [this](int i, Block& b, const TensorFn& fn) {
    each_proj(_cfg, i, b, [&](const std::string& stem, int, int, bool bias,
                              Proj& p) {
      if (!p.i8.empty()) {
        fn(stem + ".weight", p.i8, Placement::kRaw);
        const fp8::Weight* q = _f8.find(stem + ".weight");
        if (q != nullptr) { fn(q->scale, p.i8s, Placement::kRaw); }
      } else {
        fn(stem + ".weight", p.w, Placement::kBf16);
      }
      if (bias) { fn(stem + ".bias", p.b, Placement::kBf16); }
    });
    each_norm(_cfg, i, b, [&](const std::string& nm, SharedBuffer& d) {
      fn(nm, d, Placement::kBf16);
    });
  };
  // What a raw read cannot place: rebuilt whole (a new buffer).
  ops.rebuild_one = [this](const std::string& nm,
                           Placement how) -> SharedBuffer {
    const auto* info = _ws->src().info(nm);
    if (info == nullptr) { return SharedBuffer{}; }
    if (how == Placement::kRaw) {
      SharedBuffer x = _mc->make_shared_buffer((std::size_t)info->nbytes);
      if (x.empty() || !_ws->stream_into(nm, x.contents(),
                                         (std::size_t)info->nbytes)) {
        return SharedBuffer{};
      }
      return x;
    }
    relayvsr::RawTensor r;
    return relayvsr::read_raw(*_ws, _mc, nm, &r)
               ? relayvsr::convert_elt(_mc, r, true)
               : SharedBuffer{};
  };
  // An int8 weight's f32 scale [N, 1]: placed as it lies.
  ops.fill_unservable = [this](const std::string& nm,
                               const SharedBuffer& dst) {
    const auto* info = _ws->src().info(nm);
    return info != nullptr && info->dtype == "F32" &&
           info->nbytes == dst.byte_size() &&
           _ws->stream_into(nm, dst.contents(), dst.byte_size());
  };
  ops.build = [this](int i, Block& b) { return build_slot_(i, b); };
  ops.clone = [this](const Block& src, Block& dst, bool copy) {
    return clone_block_(src, dst, copy);
  };
  ops.bytes = [](const Block& b) { return slot_block_bytes(b); };
  ops.empty = [](const Block& b) { return b.qkv[0].n == 0; };
  ops.post_refill = [this](int, Block& b) { return post_refill_(b); };
  // The 3B's blocks keep separate video / text weights below mm_layers and
  // share one set above: a slot crossing that line is built afresh.
  ops.same_layout = [this](int i, const Block& slot) {
    return (i >= _cfg.mm_layers) == slot.shared;
  };
  st.slots.configure(_mc, std::move(ops), "seedvr2",
                     "VPIPE_SEEDVR2_NO_SLOTS");
  st.slots.set_weight_set(_ws.get());
}

// ---- the Neural Engine ------------------------------------------------------

bool
MetalSeedVr2Dit::ane_setup_(int tokens)
{
  if (_ane_tried) { return _ane != nullptr || _ane_qkv != nullptr; }
  _ane_tried = true;
  if (_mc->session() == nullptr) { return false; }
  const int D = _cfg.dim, F = _cfg.ffn;
  const bool prof = std::getenv("VPIPE_SEEDVR2_ANE_PROFILE") != nullptr;
  const int chunk = AneFeedForward::chunk_rows("VPIPE_SEEDVR2_ANE_CHUNK");
  if (relayvsr::held_group(D, _cfg.i8_tier) == 0 &&
      relayvsr::held_group(F, _cfg.i8_tier) == 0) {
    AneFeedForward::Options o;
    o.session = _mc->session();
    o.mc      = _mc;
    o.tag     = "seedvr2";
    o.hidden  = D;
    o.ffn     = F;
    o.seq     = tokens;
    o.rows    = _cfg.ane_rows;
    o.chunk   = chunk;
    o.profile = prof;
    if (!_cfg.swiglu) {
      // The 7B: GELU (tanh) with biases on both projections.
      o.gelu   = true;
      o.biases = true;
    }
    _ane = AneFeedForward::create(o);
  } else {
    _mc->session()->info(
        fmt("seedvr2: the int8 tier holds the feed-forward, which the ANE "
            "cannot stage; it stays on the GPU"));
  }
  if (_cfg.ane_qkv && relayvsr::held_group(D, _cfg.i8_tier) == 0) {
    AneFeedForward::Options o;
    o.session    = _mc->session();
    o.mc         = _mc;
    o.tag        = "seedvr2-qkv";
    o.hidden     = D;
    o.ffn        = 3 * D;      // the matmul's output width
    o.seq        = tokens;
    o.rows       = _cfg.ane_rows;
    o.chunk      = chunk;
    o.matmul     = true;
    o.int8       = _cfg.ane_int8;
    o.int8_plain = _cfg.ane_int8_plain;
    o.profile    = prof;
    _ane_qkv = AneFeedForward::create(o);
  }
  return _ane != nullptr || _ane_qkv != nullptr;
}

bool
MetalSeedVr2Dit::ane_ffn_eligible_(const Block& b) const
{
  if (_ane == nullptr) { return false; }
  const int k = b.br(0);
  return !b.f1[k].held() && !b.f2[k].held() &&
         (!_cfg.swiglu || !b.f3[k].held());
}

bool
MetalSeedVr2Dit::ane_qkv_eligible_(const Block& b) const
{
  return _ane_qkv != nullptr && !b.qkv[b.br(0)].held();
}

namespace {

// A projection as the ANE stages it: the bf16 weight, or ComfyUI's int8 as
// stored (staged as the GPU's widening holds it), with its bias where the
// module takes biases.
AneFfnSource
ane_src(const Proj& p, bool bias)
{
  AneFfnSource s;
  if (p.stored()) {
    s.w      = &p.i8;
    s.scales = &p.i8s;
    s.bits   = AneFfnSource::kInt8;
    s.rot    = p.rot;
  } else {
    s.w = &p.w;
  }
  if (bias && !p.b.empty()) { s.bias = &p.b; }
  return s;
}

}  // namespace

void
MetalSeedVr2Dit::ane_ffn_stage_(int bi, const Block& b)
{
  const int k = b.br(0);
  if (_cfg.swiglu) {
    _ane->stage(bi, ane_src(b.f1[k], false), ane_src(b.f3[k], false),
                ane_src(b.f2[k], false), 0);
  } else {
    _ane->stage(bi, std::vector<AneFfnSource>{ane_src(b.f1[k], true),
                                              ane_src(b.f2[k], true)},
                0);
  }
}

void
MetalSeedVr2Dit::ane_qkv_stage_(int bi, const Block& b)
{
  _ane_qkv->stage(bi, ane_src(b.qkv[b.br(0)], false), 0);
}

void
MetalSeedVr2Dit::ane_join_()
{
  if (_ane) { _ane->join(); }
  if (_ane_qkv) { _ane_qkv->join(); }
}

bool
MetalSeedVr2Dit::uses_matrix_cores() const noexcept
{
  return _ops && _ops->matrix_cores();
}

bool
MetalSeedVr2Dit::config_from_weights(const MetalLlamaWeights& w, Config* out,
                                     std::string* err)
{
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = m; }
    return false;
  };
  auto shape = [&](const std::string& n) -> std::vector<std::int64_t> {
    const auto* i = w.info(n);
    return i != nullptr ? i->shape : std::vector<std::int64_t>{};
  };
  Config c;
  const std::vector<std::int64_t> vin = shape("vid_in.proj.weight");
  const std::vector<std::int64_t> pc = shape("positive_conditioning");
  if (vin.size() != 2 || pc.size() != 2) {
    return fail("seedvr2: not a SeedVR2 transformer (no vid_in.proj or "
                "positive_conditioning)");
  }
  if (vin[1] != kPatch) {
    return fail(fmt("seedvr2: vid_in takes {} features, not the {} of a "
                    "(1, 2, 2) patch of 33 channels", vin[1], kPatch)());
  }
  c.dim = (int)vin[0];
  c.text_len = (int)pc[0];
  c.text_dim = (int)pc[1];
  int blocks = 0;
  while (w.info(fmt("blocks.{}.attn.proj_qkv.vid.weight", blocks)()) !=
             nullptr ||
         w.info(fmt("blocks.{}.attn.proj_qkv.all.weight", blocks)()) !=
             nullptr) {
    ++blocks;
  }
  c.blocks = blocks;
  int mm = 0;
  while (mm < blocks &&
         w.info(fmt("blocks.{}.attn.proj_qkv.vid.weight", mm)()) != nullptr) {
    ++mm;
  }
  c.mm_layers = mm;
  for (int i = mm; i < blocks; ++i) {
    if (w.info(fmt("blocks.{}.attn.proj_qkv.all.weight", i)()) == nullptr) {
      return fail(fmt("seedvr2: block {} mixes separate and shared weights",
                      i)());
    }
  }
  c.head_dim = 128;
  c.heads = c.dim / 128;
  if (c.dim % 128 != 0) {
    return fail(fmt("seedvr2: width {} is not a whole number of 128-wide "
                    "heads", c.dim)());
  }
  auto blk = [&](int i, const char* tail) {
    const char* b = i < mm ? "vid" : "all";
    return fmt("blocks.{}.{}", i, fmt(tail, b)())();
  };
  if (c.dim == 2560 && blocks == 32 && mm == 10 &&
      w.info(blk(0, "mlp.{}.proj_in_gate.weight")) != nullptr &&
      w.info("vid_out_norm.weight") != nullptr) {
    c.swiglu = true;
    c.out_norm = true;
    c.pixel_rope = false;
    c.ffn = (int)shape(blk(0, "mlp.{}.proj_in_gate.weight"))[0];
  } else if (c.dim == 3072 && blocks == 36 && mm == 36 &&
             w.info(blk(0, "mlp.{}.proj_in.bias")) != nullptr &&
             w.info(blk(0, "mlp.{}.proj_in_gate.weight")) == nullptr) {
    c.swiglu = false;
    c.out_norm = false;
    c.pixel_rope = true;
    c.ffn = (int)shape(blk(0, "mlp.{}.proj_in.weight"))[0];
  } else {
    return fail(fmt("seedvr2: an architecture this port does not run "
                    "(width {}, {} blocks, {} with separate weights): it "
                    "takes the 3B (2560, 32, 10, SwiGLU) and the 7B (3072, "
                    "36, 36, GELU)", c.dim, blocks, mm)());
  }
  // The storage: fp16 / bf16 / f32, or ComfyUI's int8 ConvRot (I8 codes);
  // the other repacks in the repo (fp8, MXFP8, NVFP4) refused here by
  // name, before anything is read.
  if (const auto* q = w.info(blk(0, "attn.proj_qkv.{}.weight"))) {
    if (q->dtype == "I8") {
      c.int8 = true;
    } else if (q->dtype != "F16" && q->dtype != "BF16" &&
               q->dtype != "F32") {
      return fail(fmt("seedvr2: block projections stored {} (an fp8 / "
                      "MXFP8 / NVFP4 repack) -- this port reads the fp16 "
                      "and int8 ConvRot files", q->dtype)());
    }
  }
  if (out != nullptr) { *out = c; }
  return true;
}

namespace {

// A block projection as a RESIDENT load holds it: its weight at the tier's
// layout and its bias, paged together (one derived entry or tensor).
std::uint64_t
proj_resident(const MetalSeedVr2Dit::Config& c, int n, int k, bool bias)
{
  return pages(relayvsr::proj_bytes(n, k, c.i8_tier, c.int8) +
               (bias ? (std::uint64_t)n * 2 : 0));
}

// ...and in a STREAMED slot, each buffer paged on its own: the bytes the
// file stores (bf16, or the int8 codes and an f32 scale a row), the bias,
// and -- where the tier holds a layout of its own, not the stored codes
// run as the token layout -- that layout beside them.
std::uint64_t
proj_slot(const MetalSeedVr2Dit::Config& c, int n, int k, bool bias)
{
  const std::uint64_t nk = (std::uint64_t)n * (std::uint64_t)k;
  std::uint64_t b = c.int8 ? pages(nk) + pages((std::uint64_t)n * 4)
                           : pages(nk * 2);
  if (bias) { b += pages((std::uint64_t)n * 2); }
  const int gc = relayvsr::held_group(k, c.i8_tier);
  const bool cr = c.int8 && gc == I8GemmContext::kTokenGroup &&
                  relayvsr::convrot_native(k, c.i8_tier, 256);
  if (gc != 0 && !cr) {
    b += pages(nk) + pages(I8GemmContext::fast_scale_bytes(n, k, gc));
  }
  return b;
}

// One branch's projections and norms, by either rule.
template <class F>
std::uint64_t
branch_bytes(const MetalSeedVr2Dit::Config& c, F proj)
{
  const int D = c.dim, Fw = c.ffn;
  // q|k|v without a bias, the output projection with one; the 7B's GELU
  // feed-forward biased, the 3B's SwiGLU not.
  std::uint64_t b = proj(c, 3 * D, D, false) + proj(c, D, D, true);
  b += c.swiglu ? 2 * proj(c, Fw, D, false) + proj(c, D, Fw, false)
                : proj(c, Fw, D, true) + proj(c, D, Fw, true);
  return b + 2 * pages(256);  // the q / k norms
}

}  // namespace

std::uint64_t
MetalSeedVr2Dit::trunk_bytes(const Config& c)
{
  // vid_in, txt_in, vid_out (kept bf16, biased), the text, the output norm
  // and the rope frequencies.
  const std::uint64_t D = (std::uint64_t)c.dim;
  auto dense = [](std::uint64_t n, std::uint64_t k) {
    return pages(n * k * 2 + n * 2);
  };
  std::uint64_t tot = dense(D, kPatch) + dense(D, (std::uint64_t)c.text_dim) +
                      dense((std::uint64_t)kOut, D);
  tot += pages((std::uint64_t)c.text_len * c.text_dim * 2);
  if (c.out_norm) { tot += pages(D * 2); }
  tot += pages((std::uint64_t)c.blocks * 21 * 4);
  return tot;
}

std::uint64_t
MetalSeedVr2Dit::block_bytes(const Config& c, int i)
{
  return (i < c.mm_layers ? 2 : 1) * branch_bytes(c, proj_resident);
}

std::uint64_t
MetalSeedVr2Dit::slot_bytes(const Config& c)
{
  // The widest block a slot is built for: a separate-weights one where
  // the model has any (the 3B's slots are rebuilt across the boundary).
  return (c.mm_layers > 0 ? 2 : 1) * branch_bytes(c, proj_slot);
}

std::uint64_t
MetalSeedVr2Dit::floor_bytes(const Config& c)
{
  return trunk_bytes(c) + 2 * slot_bytes(c);
}

std::uint64_t
MetalSeedVr2Dit::weight_bytes(const Config& c)
{
  // As held_bytes() counts what a load holds. The run's blocks in their
  // order: the first resident_blocks held, the rest streamed.
  std::vector<int> order = c.only_blocks;
  if (order.empty()) {
    for (int i = 0; i < c.blocks; ++i) { order.push_back(i); }
  }
  const int K = c.resident_blocks;
  const bool streams = K >= 0 && K < (int)order.size();
  std::uint64_t tot = trunk_bytes(c);
  bool slot_mm = false;
  for (std::size_t p = 0; p < order.size(); ++p) {
    if (!streams || (int)p < K) {
      tot += block_bytes(c, order[p]);
    } else if (order[p] < c.mm_layers) {
      slot_mm = true;
    }
  }
  if (streams) {
    // The slots at the widest block they serve.
    Config one = c;
    one.mm_layers = slot_mm ? c.mm_layers : 0;
    tot += 2 * slot_bytes(one);
  }
  return tot;
}

std::uint64_t
MetalSeedVr2Dit::ane_runtime_bytes(const Config& c, int tokens)
{
  if (!c.ane_ffn) { return 0; }
  const int chunk = AneFeedForward::chunk_rows("VPIPE_SEEDVR2_ANE_CHUNK");
  const int D = c.dim, F = c.ffn;
  std::uint64_t b = 0;
  if (relayvsr::held_group(D, c.i8_tier) == 0 &&
      relayvsr::held_group(F, c.i8_tier) == 0) {
    b += c.swiglu ? AneFeedForward::runtime_bytes(D, F, tokens, chunk)
                  : AneFeedForward::gelu_runtime_bytes(D, F, chunk);
  }
  if (c.ane_qkv && relayvsr::held_group(D, c.i8_tier) == 0) {
    b += AneFeedForward::matmul_runtime_bytes(D, 3 * D, tokens, chunk);
  }
  return b;
}

std::uint64_t
MetalSeedVr2Dit::ane_held_bytes() const
{
  std::uint64_t b = 0;
  const int D = _cfg.dim, F = _cfg.ffn;
  const int n = _sc ? _sc->n : 0;
  if (_ane) {
    b += _cfg.swiglu
             ? AneFeedForward::runtime_bytes(D, F, n, _ane->chunk())
             : AneFeedForward::gelu_runtime_bytes(D, F, _ane->chunk());
  }
  if (_ane_qkv) {
    b += AneFeedForward::matmul_runtime_bytes(D, 3 * D, n,
                                              _ane_qkv->chunk());
  }
  return b;
}

std::uint64_t
MetalSeedVr2Dit::load_transient_bytes(const Config& c)
{
  // The widest tensor read raw (f16) and converted beside it.
  const std::uint64_t w = (std::uint64_t)std::max(3 * c.dim, c.ffn) * c.dim;
  return pages(w * 2) * 2;
}

std::uint64_t
MetalSeedVr2Dit::held_bytes() const
{
  std::uint64_t tot = 0;
  auto add = [&](const Proj& p) { tot += pages(p.bytes()); };
  for (std::size_t i = 0; i < _blocks.size(); ++i) {
    const Block& b = _blocks[i];
    // A block residency kept: its own buffers, each paged.
    if (_streaming && _streaming->kept[i]) {
      tot += kept_bytes(b);
      continue;
    }
    const int nb = b.shared ? 1 : 2;
    for (int k = 0; k < nb; ++k) {
      add(b.qkv[k]); add(b.out[k]); add(b.f1[k]); add(b.f2[k]);
      if (_cfg.swiglu) { add(b.f3[k]); }
      tot += pages(b.nq[k].byte_size()) + pages(b.nk[k].byte_size());
    }
  }
  for (const auto* p : {_vid_in.get(), _txt_in.get(), _vid_out.get()}) {
    if (p != nullptr) { add(*p); }
  }
  tot += pages(_text.byte_size()) + pages(_out_norm_w.byte_size()) +
         pages(_freqs.byte_size());
  // A streamed block's placeholder holds nothing (counted above as empty);
  // the slots hold what they were built at.
  if (_streaming) {
    tot += _streaming->slots.held_bytes() +
           slot_block_bytes(_streaming->spare);
  }
  return tot;
}

std::uint64_t
MetalSeedVr2Dit::scratch_bytes(const Config& c, const Grid& g)
{
  const std::uint64_t n = (std::uint64_t)g.tokens();
  const std::uint64_t D = (std::uint64_t)c.dim, F = (std::uint64_t)c.ffn;
  const std::uint64_t L = (std::uint64_t)c.text_len;
  std::uint64_t rmax = 0, tab = 0;
  const int gt = g.t, gh = g.h / 2, gw = g.w / 2;
  for (int k = 0; k < 2; ++k) {
    const std::vector<seedvr2::Window> wins =
        k == 0 ? seedvr2::plain_windows(gt, gh, gw)
               : seedvr2::shifted_windows(gt, gh, gw);
    std::uint64_t r = 0;
    for (const seedvr2::Window& wd : wins) {
      r += ((std::uint64_t)wd.tokens() + L + kAlign - 1) / kAlign * kAlign;
    }
    rmax = std::max(rmax, r);
    // meta, pos, row_of, seg0, mask, the span lists (rows / 32 + 1 query
    // blocks x a segment's key blocks at most).
    tab += pages(r * 4) + pages(r * 16) + pages(n * 4) +
           pages(wins.size() * 4) + pages(r * 2) + pages((r / 32 + 2) * 4) +
           pages((r / 32 + 1) * (r / 16 + 1) * 4 / std::max<std::uint64_t>(
                                                       wins.size(), 1) +
                 r);
  }
  const std::uint64_t band = std::min<std::uint64_t>(n, kBand);
  std::uint64_t s = tab;
  s += pages(n * kPatch * 2) + 2 * pages(n * D * 2) + pages(n * 3 * D * 2);
  s += 4 * pages(rmax * D * 2);                    // q, k, v, o
  s += pages(n * kOut * 2);
  s += 3 * pages(L * D * 2) + pages(L * 3 * D * 2);
  s += 2 * pages(std::max(band, L) * F * 2) + pages(band * D * 2);
  s += pages(((std::uint64_t)c.blocks * 12 + 2) * D * 4);
  if (c.i8_tier >= 0) {
    std::vector<relayvsr::Ops::ProjShape> ps = {
        {3 * c.dim, c.dim}, {c.dim, c.dim}, {c.ffn, c.dim}, {c.dim, c.ffn}};
    s += relayvsr::Ops::i8_scratch_bytes(c.i8_tier, c.autotune,
                                         (int)std::max(band, n), ps);
  }
  if (c.sage_attn) {
    // The window attention's own SageAttention, at every packed row (its
    // query and key blocks the NAX kernel's, which is where it runs).
    s += pages(MetalSageAttention::scratch_bytes(
        c.heads, c.heads, (int)rmax, (int)rmax, 128, 64, 32,
        c.sage_mode() == 2));
  }
  return s;
}

std::unique_ptr<MetalSeedVr2Dit>
MetalSeedVr2Dit::load(std::shared_ptr<WeightSet> ws, MetalCompute* mc,
                      const Config& cfg, std::string* err)
{
  auto fail = [&](const std::string& m) -> std::unique_ptr<MetalSeedVr2Dit> {
    if (err != nullptr) { *err = m; }
    return nullptr;
  };
  if (!ws || mc == nullptr) { return fail("no weights or backend"); }
  auto m = std::unique_ptr<MetalSeedVr2Dit>(new MetalSeedVr2Dit());
  m->_cfg = cfg;
  m->_mc = mc;
  m->_ws = std::move(ws);
  m->_ops = std::make_unique<relayvsr::Ops>();
  if (!m->_ops->load(mc, /*bf16=*/true, err)) { return nullptr; }
  m->_lib = mc->load_library("seedvr2_bf16");
  m->_lib_elt = mc->load_library("llm_elementwise_bf16");
  const std::pair<metal_compute::ComputeFunction*, const char*> fns[] = {
      {&m->_fn_patch, "sv2_patch_rows"}, {&m->_fn_rmsmod, "sv2_rms_mod"},
      {&m->_fn_gated, "sv2_gated_add"},  {&m->_fn_pack, "sv2_pack"},
      {&m->_fn_unpack_v, "sv2_unpack_vid"},
      {&m->_fn_unpack_t, "sv2_unpack_txt"},
      {&m->_fn_unpatch, "sv2_unpatch"}};
  for (const auto& [fn, nm] : fns) {
    *fn = m->_lib.function(nm);
    if (!fn->valid()) {
      return fail(fmt("seedvr2: kernel '{}' did not load", nm)());
    }
  }
  m->_fn_swiglu = m->_lib_elt.function("swiglu_f16");
  m->_fn_gelu = m->_lib_elt.function("gelu_tanh_ff_f16");
  if (!m->_fn_swiglu.valid() || !m->_fn_gelu.valid()) {
    return fail("seedvr2: the SwiGLU / GELU kernels did not load");
  }
  // THE WINDOW ATTENTION: block-sparse spans (303) and one broadcast mask
  // row (300) for the padding keys. Segments are whole tiles, so every
  // query and key block is aligned.
  FunctionConstants fc;
  fc.set_bool(200, true).set_bool(201, true).set_bool(300, true)
      .set_bool(301, false).set_bool(302, false).set_bool(303, true);
  if (mc->supports_matrix_cores() &&
      std::getenv("VPIPE_SEEDVR2_NO_NAX_ATTN") == nullptr) {
    m->_lib_nax = mc->load_library("attn_steel_nax");
    m->_fn_attn = m->_lib_nax.function("attn_steel_nax_h_bd128_bf16", fc);
    m->_nax = m->_fn_attn.valid();
  }
  if (!m->_nax) {
    m->_lib_attn = mc->load_library("attn_steel");
    m->_fn_attn = m->_lib_attn.function("attn_steel_h_bd128_bf16", fc);
    if (!m->_fn_attn.valid()) {
      return fail("seedvr2: the block-sparse steel attention did not load");
    }
  }
  if (cfg.sage_attn && m->_nax && !m->load_sage_(err)) { return nullptr; }
  if (!m->_nax) { m->_cfg.sage_attn = m->_cfg.sage_pv8 = false; }

  (void)m->_ops->set_i8(cfg.i8_tier, cfg.autotune);
  m->_cfg.i8_tier = m->_ops->i8_tier();
  WeightSet& w = *m->_ws;
  {
    std::string le;
    if (!fp8::scan(w.src(), &m->_f8, &le, /*int8=*/true)) {
      return fail("seedvr2: " + le);
    }
    for (const auto& [nm, q] : m->_f8.weights) {
      if (q.format != fp8::Format::kI8) {
        return fail(fmt("seedvr2: '{}' is stored in a format this port does "
                        "not read yet (fp8 / mxfp8 / nvfp4); use the fp16 or "
                        "int8_convrot file", nm)());
      }
    }
    m->_cfg.int8 = m->_f8.any();
  }
  const int D = cfg.dim, F = cfg.ffn, NB = cfg.blocks;
  auto proj = [&](const std::string& wn, const std::string& bn, int N, int K,
                  bool hold, Proj* out) {
    std::string pe;
    *out = m->_ops->load_proj(w, wn, bn, N, K, kKey, hold, m->_f8.find(wn),
                              true, &pe);
    if (!out->valid()) {
      if (err != nullptr) {
        *err = pe.empty() ? fmt("seedvr2: '{}' did not load ({} x {})", wn,
                                N, K)()
                          : pe;
      }
      return false;
    }
    return true;
  };
  auto has = [&](const std::string& n) { return w.src().info(n) != nullptr; };
  auto elt = [&](const std::string& n) {
    return relayvsr::tensor_elt(w, mc, n, true, kKey);
  };
  auto host = [&](const std::string& n, std::size_t want,
                  std::vector<float>* v) {
    if (!relayvsr::read_f32(w, mc, n, v) || v->size() != want) {
      if (err != nullptr) {
        *err = fmt("seedvr2: '{}' is missing or not {} values", n, want)();
      }
      return false;
    }
    return true;
  };

  m->_vid_in = std::make_unique<Proj>();
  m->_txt_in = std::make_unique<Proj>();
  m->_vid_out = std::make_unique<Proj>();
  if (!proj("vid_in.proj.weight", "vid_in.proj.bias", D, kPatch, false,
            m->_vid_in.get()) ||
      !proj("txt_in.weight", "txt_in.bias", D, cfg.text_dim, false,
            m->_txt_in.get()) ||
      !proj("vid_out.proj.weight", "vid_out.proj.bias", kOut, D, false,
            m->_vid_out.get())) {
    return nullptr;
  }
  m->_text = elt("positive_conditioning");
  if (m->_text.empty()) { return fail("seedvr2: no positive_conditioning"); }
  if (cfg.out_norm) {
    m->_out_norm_w = elt("vid_out_norm.weight");
    std::vector<float> sh, sc;
    if (m->_out_norm_w.empty() ||
        !host("vid_out_ada.out_shift", (std::size_t)D, &sh) ||
        !host("vid_out_ada.out_scale", (std::size_t)D, &sc)) {
      return fail("seedvr2: the output norm / modulation is missing");
    }
    m->_out_ada = sh;
    m->_out_ada.insert(m->_out_ada.end(), sc.begin(), sc.end());
  }
  // The timestep MLP, host f32.
  if (!host("emb_in.proj_in.weight", (std::size_t)D * 256, &m->_t_in_w) ||
      !host("emb_in.proj_in.bias", (std::size_t)D, &m->_t_in_b) ||
      !host("emb_in.proj_hid.weight", (std::size_t)D * D, &m->_t_hid_w) ||
      !host("emb_in.proj_hid.bias", (std::size_t)D, &m->_t_hid_b) ||
      !host("emb_in.proj_out.weight", (std::size_t)6 * D * D,
            &m->_t_out_w) ||
      !host("emb_in.proj_out.bias", (std::size_t)6 * D, &m->_t_out_b)) {
    return nullptr;
  }
  // The rotary frequencies. The 3B's: each block's stored buffer (the
  // reference loads it from the file, rounded to the file's dtype); the
  // 7B's: computed, linspace(1, 128, 10) pi in f32, as the reference's
  // get_freqs builds a fresh table.
  {
    std::vector<float> fr;
    if (cfg.pixel_rope) {
      for (int i = 0; i < 10; ++i) {
        const float step = (128.0f - 1.0f) / 9.0f;
        const float v = i < 5 ? std::fma(step, (float)i, 1.0f)
                              : std::fma(-step, (float)(9 - i), 128.0f);
        fr.push_back(v * (float)M_PI);
      }
    } else {
      for (int i = 0; i < NB; ++i) {
        std::vector<float> f;
        if (!host(fmt("blocks.{}.attn.rope.rope.freqs", i)(), 21, &f)) {
          return nullptr;
        }
        fr.insert(fr.end(), f.begin(), f.end());
      }
    }
    m->_freqs = relayvsr::upload_f32(mc, fr);
  }
  // The blocks.
  std::vector<int> order = cfg.only_blocks;
  if (order.empty()) {
    for (int i = 0; i < NB; ++i) { order.push_back(i); }
  }
  m->_blocks.resize(order.size());
  const bool streams = cfg.resident_blocks >= 0 &&
                       cfg.resident_blocks < (int)order.size();
  m->_ada_b.assign((std::size_t)NB * 2 * 6 * D, 0.0f);
  const char* kAda[6] = {"attn_shift", "attn_scale", "attn_gate",
                         "mlp_shift",  "mlp_scale",  "mlp_gate"};
  for (std::size_t bpos = 0; bpos < order.size(); ++bpos) {
    const int i = order[bpos];
    if (i < 0 || i >= NB) { return fail("seedvr2: no such block"); }
    Block& b = m->_blocks[bpos];
    b.idx = i;
    b.shared = i >= cfg.mm_layers;
    const int nb = b.shared ? 1 : 2;
    // A streamed block's weights come through the slots at its turn: its
    // entry here is a placeholder (index and sharing alone).
    const bool streamed = streams && (int)bpos >= cfg.resident_blocks;
    for (int k = 0; k < (streamed ? 0 : nb); ++k) {
      const std::string br = b.shared ? "all" : (k == 0 ? "vid" : "txt");
      const std::string a = fmt("blocks.{}.attn.", i)();
      const std::string p = fmt("blocks.{}.mlp.{}.", i, br)();
      if (!proj(a + "proj_qkv." + br + ".weight", "", 3 * D, D, true,
                &b.qkv[k]) ||
          !proj(a + "proj_out." + br + ".weight",
                a + "proj_out." + br + ".bias", D, D, true, &b.out[k])) {
        return nullptr;
      }
      if (cfg.swiglu) {
        if (!proj(p + "proj_in_gate.weight", "", F, D, true, &b.f1[k]) ||
            !proj(p + "proj_in.weight", "", F, D, true, &b.f3[k]) ||
            !proj(p + "proj_out.weight", "", D, F, true, &b.f2[k])) {
          return nullptr;
        }
      } else if (!proj(p + "proj_in.weight", p + "proj_in.bias", F, D, true,
                       &b.f1[k]) ||
                 !proj(p + "proj_out.weight", p + "proj_out.bias", D, F,
                       true, &b.f2[k])) {
        return nullptr;
      }
      b.nq[k] = elt(a + "norm_q." + br + ".weight");
      b.nk[k] = elt(a + "norm_k." + br + ".weight");
      if (b.nq[k].empty() || b.nk[k].empty()) {
        return fail(fmt("seedvr2: block {}'s q / k norms are missing", i)());
      }
    }
    for (int k = 0; k < 2; ++k) {
      const std::string br =
          b.shared ? "all" : (k == 0 ? "vid" : "txt");
      const bool last_txt = k == 1 && i == NB - 1 && cfg.out_norm;
      for (int j = 0; j < 6; ++j) {
        const std::string nm =
            fmt("blocks.{}.ada.{}.{}", i, br, kAda[j])();
        float* dst = m->_ada_b.data() + (((std::size_t)i * 2 + k) * 6 + j) * D;
        if (last_txt) { continue; }   // the 3B's last text: no modulation
        if (!has(nm)) {
          return fail(fmt("seedvr2: '{}' is missing", nm)());
        }
        std::vector<float> v;
        if (!host(nm, (std::size_t)D, &v)) { return nullptr; }
        std::copy(v.begin(), v.end(), dst);
      }
    }
  }
  if (streams) {
    m->_streaming = std::make_unique<Streaming>();
    m->_streaming->resident = cfg.resident_blocks;
    m->_streaming->kept.assign(m->_blocks.size(), 0);
    for (std::size_t p = (std::size_t)cfg.resident_blocks;
         p < m->_blocks.size(); ++p) {
      m->_streaming->blk_hint = std::max<std::size_t>(
          m->_streaming->blk_hint,
          (std::size_t)block_bytes(cfg, m->_blocks[p].idx));
    }
    m->_streaming->wire.open(mc);
    m->_streaming->keep_inline =
        std::getenv("VPIPE_SEEDVR2_PROMOTE_INLINE") != nullptr;
    m->_streaming->keep_move =
        std::getenv("VPIPE_SEEDVR2_KEEP_MOVE") != nullptr;
    m->_streaming->ane_ahead =
        std::getenv("VPIPE_SEEDVR2_ANE_NO_AHEAD") == nullptr;
    m->configure_streaming_();
    // The slot pair built now, at the first streamed block: the load holds
    // what it declares (a forward then refills in place).
    const int first = m->_blocks[(std::size_t)cfg.resident_blocks].idx;
    if (m->_streaming->slots.acquire(first) == nullptr) {
      if (err != nullptr) {
        *err = fmt("seedvr2: block {} could not be read", first)();
      }
      return nullptr;
    }
    m->_streaming->slots.join();
  }
  return m;
}

bool
MetalSeedVr2Dit::load_sage_(std::string* err)
{
  sage::Config sc;
  sc.enabled = true;
  sc.pv8 = _cfg.sage_pv8;
  bool fatal = false;
  _sage = MetalSageAttention::load_for_model(_mc, /*bf16=*/true, sc,
                                             "seedvr2", &fatal);
  if (fatal) {
    if (err != nullptr) { *err = "seedvr2: SageAttention did not load"; }
    return false;
  }
  if (!_sage) { return true; }   // said, and the model runs without it
  _sage->reserve_pv8(_sage->pv8_for(sc));
  for (int pv = 0; pv < 2; ++pv) {
    FunctionConstants fc;
    fc.set_bool(200, true).set_bool(201, true).set_bool(300, true)
        .set_bool(301, false).set_bool(302, false).set_bool(303, true);
    fc.set_bool(sage::kQkInt8Constant, true);
    MetalSageAttention::pv8_constants(fc, pv == 1);
    _fn_attn_sage[pv] =
        _lib_nax.function("attn_steel_nax_h_bd128_bf16", fc);
    if (pv == 1 && !_sage->pv8_for(sc)) { continue; }
    if (!_fn_attn_sage[pv].valid()) {
      if (err != nullptr) {
        *err = "seedvr2: the int8 window attention did not load";
      }
      return false;
    }
  }
  if (!_sage->pv8_for(sc)) { _cfg.sage_pv8 = false; }
  return true;
}

bool
MetalSeedVr2Dit::set_timestep_(float t, std::string* err)
{
  (void)err;
  if (_mod_t == t && _sc && !_sc->mod.empty()) { return true; }
  const int D = _cfg.dim;
  // The sinusoid: [sin, cos] of t exp(-ln(1e4) i / 128), i < 128.
  std::vector<float> e(256);
  for (int i = 0; i < 128; ++i) {
    const float f = std::exp((float)i * -(std::log(10000.0f) / 128.0f));
    e[(std::size_t)i] = std::sin(t * f);
    e[(std::size_t)i + 128] = std::cos(t * f);
  }
  auto linear = [](const std::vector<float>& x, const std::vector<float>& W,
                   const std::vector<float>& b, int n, int k) {
    std::vector<float> y((std::size_t)n);
    for (int r = 0; r < n; ++r) {
      double s = b[(std::size_t)r];
      const float* wr = W.data() + (std::size_t)r * k;
      for (int j = 0; j < k; ++j) { s += (double)wr[j] * x[(std::size_t)j]; }
      y[(std::size_t)r] = (float)s;
    }
    return y;
  };
  auto silu = [](std::vector<float> v) {
    for (float& a : v) { a = a / (1.0f + std::exp(-a)); }
    return v;
  };
  std::vector<float> h = silu(linear(e, _t_in_w, _t_in_b, D, 256));
  h = silu(linear(h, _t_hid_w, _t_hid_b, D, D));
  const std::vector<float> emb = linear(h, _t_out_w, _t_out_b, 6 * D, D);
  // [blocks, 2, 6, D]: A (emb[c * 6 + k]) + B; then the output's shift and
  // scale (the blocks' attention slot of the embedding + its own).
  const int NB = _cfg.blocks;
  std::vector<float> mod((std::size_t)NB * 12 * D + 2 * D);
  for (int i = 0; i < NB; ++i) {
    for (int k = 0; k < 2; ++k) {
      const bool last_txt = k == 1 && i == NB - 1 && _cfg.out_norm;
      for (int j = 0; j < 6; ++j) {
        const std::size_t o = (((std::size_t)i * 2 + k) * 6 + j) * D;
        for (int c = 0; c < D; ++c) {
          float v;
          if (last_txt) {
            v = (j % 3 == 0) ? 0.0f : 1.0f;   // shift 0, scale 1, gate 1
          } else {
            v = emb[(std::size_t)c * 6 + j] + _ada_b[o + c];
          }
          mod[o + c] = v;
        }
      }
    }
  }
  if (_cfg.out_norm) {
    const std::size_t o = (std::size_t)NB * 12 * D;
    for (int c = 0; c < D; ++c) {
      mod[o + c] = emb[(std::size_t)c * 6 + 0] + _out_ada[(std::size_t)c];
      mod[o + D + c] =
          emb[(std::size_t)c * 6 + 1] + _out_ada[(std::size_t)D + c];
    }
  }
  std::memcpy(_sc->mod.contents(), mod.data(), mod.size() * 4);
  _mod_t = t;
  return true;
}

bool
MetalSeedVr2Dit::ensure_scratch_(const Grid& g, std::string* err)
{
  if (_sc && _sc->g.t == g.t && _sc->g.h == g.h && _sc->g.w == g.w) {
    return true;
  }
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = m; }
    return false;
  };
  if (g.h % 2 != 0 || g.w % 2 != 0 || g.t < 1 || g.h < 2 || g.w < 2) {
    return fail("seedvr2: the latent grid is not even");
  }
  // Drop the old set first: two at once would be both their sizes.
  _sc.reset();
  _mod_t = -1.0f;
  auto s = std::make_unique<Scratch>();
  s->g = g;
  const int gt = g.t, gh = g.h / 2, gw = g.w / 2;
  s->n = g.tokens();
  const int D = _cfg.dim, F = _cfg.ffn, L = _cfg.text_len;
  const int bq = _nax ? 64 : 32, bk = _nax ? 32 : 16;
  auto mk = [&](SharedBuffer& b, std::uint64_t bytes) {
    b = _mc->make_shared_buffer(std::max<std::uint64_t>(bytes, 16));
    return !b.empty();
  };
  auto up = [&](SharedBuffer& b, const void* p, std::uint64_t bytes) {
    if (!mk(b, bytes)) { return false; }
    if (bytes > 0) { std::memcpy(b.contents(), p, bytes); }
    return true;
  };
  for (int k = 0; k < 2; ++k) {
    Layout& lay = s->lay[k];
    const std::vector<seedvr2::Window> wins =
        k == 0 ? seedvr2::plain_windows(gt, gh, gw)
               : seedvr2::shifted_windows(gt, gh, gw);
    lay.p = seedvr2::pack(wins, gt, gh, gw, L, _cfg.pixel_rope, kAlign);
    std::vector<int> qo, qbk;
    seedvr2::spans(lay.p, bq, bk, &qo, &qbk);
    const auto& p = lay.p;
    if (!up(lay.meta, p.meta.data(), p.meta.size() * 4) ||
        !up(lay.pos, p.pos.data(), p.pos.size() * 4) ||
        !up(lay.row_of, p.row_of.data(), p.row_of.size() * 4) ||
        !up(lay.seg0, p.seg0.data(), p.seg0.size() * 4) ||
        !up(lay.mask, p.mask.data(), p.mask.size() * 2) ||
        !up(lay.qb_off, qo.data(), qo.size() * 4) ||
        !up(lay.qb_blocks, qbk.data(), qbk.size() * 4)) {
      return fail("seedvr2: the window tables did not allocate");
    }
    s->rmax = std::max(s->rmax, p.rows);
  }
  const std::uint64_t n = (std::uint64_t)s->n, R = (std::uint64_t)s->rmax;
  const std::uint64_t band = std::min<std::uint64_t>(n, kBand);
  const std::uint64_t fr = std::max<std::uint64_t>(band, (std::uint64_t)L);
  if (!mk(s->rows, n * kPatch * 2) || !mk(s->x, n * D * 2) ||
      !mk(s->y, n * D * 2) || !mk(s->qkv, n * 3 * D * 2) ||
      !mk(s->qp, R * D * 2) || !mk(s->kp, R * D * 2) ||
      !mk(s->vp, R * D * 2) || !mk(s->o, R * D * 2) ||
      !mk(s->hrows, n * kOut * 2) || !mk(s->tx, (std::uint64_t)L * D * 2) ||
      !mk(s->ty, (std::uint64_t)L * D * 2) ||
      !mk(s->tqkv, (std::uint64_t)L * 3 * D * 2) ||
      !mk(s->to, (std::uint64_t)L * D * 2) || !mk(s->ffg, fr * F * 2) ||
      !mk(s->ffu, fr * F * 2) || !mk(s->ffo, band * D * 2) ||
      !mk(s->mod, ((std::uint64_t)_cfg.blocks * 12 + 2) * D * 4)) {
    return fail("seedvr2: the transformer's scratch did not allocate");
  }
  if (_cfg.i8_tier >= 0) {
    // As i8_scratch_bytes books it: the activation at the deepest int8
    // projection, and a per-call weight only for one on the accurate route
    // (a held layout needs none) -- the largest such weight, not a shape
    // made of two projections' maxima.
    const std::pair<int, int> ps[] = {{3 * D, D}, {D, D}, {F, D}, {D, F}};
    int ka = 0, nw = 0, kw = 0;
    for (const auto& [pn, pk] : ps) {
      const bool held = relayvsr::held_group(pk, _cfg.i8_tier) != 0;
      if (!held && pk < 1024) { continue; }
      ka = std::max(ka, pk);
      if (!held && (std::int64_t)pn * pk > (std::int64_t)nw * kw) {
        nw = pn;
        kw = pk;
      }
    }
    (void)_ops->reserve_i8((int)std::max(band, n), ka, nw, kw);
  }
  _sc = std::move(s);
  return true;
}

bool
MetalSeedVr2Dit::forward(const SharedBuffer& noise, const SharedBuffer& cond,
                         const Grid& g, float timestep, bool x0,
                         SharedBuffer* out, std::string* err,
                         const std::function<bool(int, int)>& after)
{
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = m; }
    return false;
  };
  const std::uint64_t cells = (std::uint64_t)g.cells();
  if (noise.byte_size() < cells * 16 * 4 || cond.byte_size() < cells * 16 * 4) {
    return fail("seedvr2: the noise / condition is not f32 [16, T, H, W]");
  }
  if (!ensure_scratch_(g, err)) { return false; }
  if (out->empty() || out->byte_size() < cells * 16 * 4) {
    *out = _mc->make_shared_buffer(cells * 16 * 4);
    if (out->empty()) { return fail("seedvr2: the output did not allocate"); }
  }
  Scratch& s = *_sc;
  if (!set_timestep_(timestep, err)) { return false; }
  _ops->tune_pending();
  const relayvsr::Ops& op = *_ops;
  // The model-level linears (patch in, text in, head out) stay in the
  // element type: kept dense, and the text's 58 rows are far too few for
  // an int8 route to pay -- on a holding tier proj() would quantize their
  // weight per call into a scratch the plan does not book.
  auto dense = [&](ComputeEncoder& enc, const Proj& p,
                   const SharedBuffer& x, const SharedBuffer& y, int M) {
    op.gemm(enc, x, 0, p.w, p.b.empty() ? nullptr : &p.b, y, 0, M, p.n,
            p.k);
  };
  const long i8_0 = op.i8_gemms(), dense_0 = op.dense_gemms();
  const int n = s.n, D = _cfg.dim, F = _cfg.ffn, NH = _cfg.heads,
            L = _cfg.text_len, NB = _cfg.blocks;
  if (!_have_stream) {
    _stream = _mc->make_command_stream();
    _have_stream = true;
  }
  _flops.begin();
  _taps.clear();
  auto commit = [&](const char* what) {
    _flops.flush(_stream);
    std::string ge;
    if (!_stream.commit().wait_ok(&ge)) {
      return fail(fmt("seedvr2: {} failed: {}", what, ge)());
    }
    return true;
  };
  const std::size_t modb = (std::size_t)6 * D * 4;
  auto mod_off = [&](int bi, int k, int j) {
    return (((std::size_t)bi * 2 + k) * 6 + j) * (std::size_t)D * 4;
  };
  (void)modb;
  auto rms_mod = [&](ComputeEncoder& enc, const SharedBuffer& x,
                     const SharedBuffer& y, int rows, std::size_t sc_off,
                     std::size_t sh_off, const SharedBuffer* w) {
    enc.set_function(_fn_rmsmod);
    enc.set_buffer(0, x);
    enc.set_buffer(1, y);
    enc.set_buffer(2, s.mod, sc_off);
    enc.set_buffer(3, s.mod, sh_off);
    enc.set_buffer(4, w != nullptr ? *w : s.mod);
    enc.set_constant(5, D);
    enc.set_constant(6, _cfg.eps);
    enc.set_constant(7, w != nullptr ? 1 : 0);
    enc.dispatch({(unsigned)(256 * rows), 1, 1}, {256, 1, 1});
  };
  auto gated = [&](ComputeEncoder& enc, const SharedBuffer& x,
                   std::size_t x_off, const SharedBuffer& sub,
                   std::size_t sub_off, int rows, std::size_t g_off) {
    if (rows <= 0) { return; }
    enc.set_function(_fn_gated);
    enc.set_buffer(0, x, x_off);
    enc.set_buffer(1, sub, sub_off);
    enc.set_buffer(2, s.mod, g_off);
    enc.set_constant(3, D);
    const unsigned tot = (unsigned)((std::size_t)rows * D);
    enc.set_constant(4, tot);
    enc.dispatch({tot, 1, 1}, {256, 1, 1});
  };

  // ---- the embedding: the video's patch rows, the text --------------------
  {
    ComputeEncoder enc = _stream.begin_compute();
    enc.set_function(_fn_patch);
    enc.set_buffer(0, noise);
    enc.set_buffer(1, cond);
    enc.set_buffer(2, s.rows);
    enc.set_constant(3, g.t);
    enc.set_constant(4, g.h);
    enc.set_constant(5, g.w);
    enc.dispatch({(unsigned)kPatch, (unsigned)n, 1}, {128, 1, 1});
    dense(enc, *_vid_in, s.rows, s.x, n);
    _flops.gemm(n, D, kPatch);
    dense(enc, *_txt_in, _text, s.tx, L);
    _flops.gemm(L, D, _cfg.text_dim);
    enc.end();
    if (!commit("the embedding")) { return false; }
  }

  // The attention's parameters for one layer kind.
  auto attn_params = [&](int rows) {
    SteelAttnParams pp{};
    const int bq = _nax ? 64 : 32, bk = _nax ? 32 : 16;
    pp.B = 1; pp.H = NH; pp.D = 128;
    pp.qL = rows; pp.kL = rows;
    pp.gqa_factor = 1;
    pp.scale = 1.0f / std::sqrt(128.0f);
    pp.NQ = (rows + bq - 1) / bq;
    pp.NK = (rows + bk - 1) / bk;
    pp.NQ_aligned = rows / bq;
    pp.NK_aligned = rows / bk;
    pp.qL_rem = rows - pp.NQ_aligned * bq;
    pp.kL_rem = rows - pp.NK_aligned * bk;
    pp.qL_off = 0;
    for (std::int64_t* st :
         {pp.Q_strides, pp.K_strides, pp.V_strides, pp.O_strides}) {
      st[0] = (std::int64_t)rows * D;
      st[1] = 128;
      st[2] = D;
    }
    return pp;
  };

  const int nrun = (int)_blocks.size();
  using Clk = std::chrono::steady_clock;
  auto ms_since = [](Clk::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clk::now() - t0)
        .count();
  };
  // STREAMING: blocks past the resident ones come through the slots, the
  // next one's read issued under this one's GPU work.
  Streaming* st = _streaming.get();
  if (st != nullptr) {
    residency_begin_();
    st->slots.begin_forward();
  }
  // A placeholder is a streamed block: residency fills them as it keeps.
  auto is_streamed = [&](int p) {
    return st != nullptr && _blocks[(std::size_t)p].qkv[0].n == 0;
  };
  // THE NEURAL ENGINE, where asked: built at the first forward; what was
  // staged ahead forgotten at every forward's start, and block 0's q|k|v
  // staged now, under the embedding's commit just made (a resident block
  // only: a streamed one's weights arrive at its turn).
  const bool ane_on = (_cfg.ane_ffn || _cfg.ane_qkv) && ane_setup_(n);
  _ane_rows = _ane_qkv_rows = 0;
  if (ane_on) {
    if (_ane) { _ane->forget_staged(); }
    if (_ane_qkv) {
      _ane_qkv->forget_staged();
      if (nrun > 0 && !is_streamed(0) && _ane_qkv->may_split_next() &&
          ane_qkv_eligible_(_blocks[0])) {
        ane_qkv_stage_(_blocks[0].idx, _blocks[0]);
      }
    }
  }
  auto bail = [&](const std::string& m) {
    ane_join_();
    if (st != nullptr) {
      st->slots.join();
      st->pend = -1;   // not kept: the spare simply holds it
    }
    return fail(m);
  };
  for (int bpos = 0; bpos < nrun; ++bpos) {
    const Block& ph = _blocks[(std::size_t)bpos];
    const int bi = ph.idx;
    const Block* bp = &ph;
    const bool streamed = is_streamed(bpos);
    if (streamed) {
      bp = st->slots.acquire(bi);
      if (bp == nullptr) {
        return bail(fmt("seedvr2: block {} could not be read", bi)());
      }
    }
    // The next streamed block's read issued NOW, into the slot the last
    // one left (its GPU work done, a kept block already out of it): the
    // whole of this block's GPU work to hide under, and its weights in
    // memory before this block ends -- for the ANE to stage them ahead.
    if (st != nullptr) {
      for (int q = bpos + 1; q < nrun; ++q) {
        if (is_streamed(q)) {
          st->slots.prefetch(_blocks[(std::size_t)q].idx);
          break;
        }
      }
    }
    const Block& b = *bp;
    const bool last3b = bi == NB - 1 && _cfg.out_norm;
    const Layout& lay = s.lay[bi % 2];
    const int R = lay.p.rows;
    // Each sublayer's split, asked at the block's start, before staging.
    // Every block commits at its end, so no barrier is owed here.
    using Plan = AneFeedForward::Plan;
    const Plan qp = ane_on && ane_qkv_eligible_(b) ? _ane_qkv->plan_block()
                                                   : Plan::kGpu;
    const Plan fp = ane_on && ane_ffn_eligible_(b) ? _ane->plan_block()
                                                   : Plan::kGpu;
    if (qp == Plan::kSplit && !_ane_qkv->queued(bi)) {
      ane_qkv_stage_(bi, b);
    }
    // The feed-forward's weights on their own queue, under the attention.
    if (fp == Plan::kSplit) { ane_ffn_stage_(bi, b); }
    ComputeEncoder enc = _stream.begin_compute();
    // ---- attention ------------------------------------------------------
    rms_mod(enc, s.x, s.y, n, mod_off(bi, 0, 1), mod_off(bi, 0, 0), nullptr);
    rms_mod(enc, s.tx, s.ty, L, mod_off(bi, 1, 1), mod_off(bi, 1, 0),
            nullptr);
    // The video's q|k|v: split, the norm is drained, the ANE started on
    // the tail rows (straight into theirs of s.qkv), and only then the
    // GPU's head rows encoded.
    auto gpu_qkv = [&](int r0, int m) {
      if (m <= 0) { return; }
      op.proj(enc, s.y, (std::size_t)r0 * D * 2, b.qkv[b.br(0)], s.qkv,
              (std::size_t)r0 * 3 * D * 2, m);
      _flops.gemm(m, 3 * D, D);
    };
    int q_rows = 0;
    double q_drain = 0.0;
    if (qp != Plan::kGpu) {
      const auto t0 = Clk::now();
      enc.end();
      _flops.flush(_stream);
      std::string ge;
      if (!_stream.commit().wait_ok(&ge)) {
        return bail("seedvr2: a block failed: " + ge);
      }
      q_drain = ms_since(t0);
      if (qp == Plan::kSplit && _ane_qkv->join_stage(bi)) {
        q_rows = _ane_qkv->begin(
            s.y, std::vector<AneFeedForward::OutSeg>{{&s.qkv, 3 * D, 0}},
            n);
      } else if (qp == Plan::kSplit) {
        _mc->session()->warn(fmt("seedvr2: staging block {}'s q|k|v for "
                                 "the ANE failed; it keeps the GPU", bi));
      }
      enc = _stream.begin_compute();
    }
    const auto tq0 = Clk::now();
    gpu_qkv(0, n - q_rows);
    op.proj(enc, s.ty, 0, b.qkv[b.br(1)], s.tqkv, 0, L);
    _flops.gemm(L, 3 * D, D);
    if (qp != Plan::kGpu) {
      _flops.flush(_stream);
      std::string ge;
      if (!metal_compute::CommandStream::sync_and_reopen(enc, &ge)) {
        return bail("seedvr2: a block failed: " + ge);
      }
      const double gpu_ms = ms_since(tq0);
      if (q_rows > 0) {
        const bool ok = _ane_qkv->finish(bi, n, gpu_ms, q_drain);
        _ane_qkv_rows += q_rows;
        // Rows the ANE did not write are the GPU's again.
        const int lost = ok ? -1 : _ane_qkv->lost_row0();
        if (lost >= 0 && lost < n) { gpu_qkv(lost, n - lost); }
      } else {
        _ane_qkv->note_probe(q_drain, gpu_ms);
      }
    }
    // The NEXT block's q|k|v staged ahead, under this block's attention
    // and feed-forward, where it is resident (a streamed block's weights
    // are not read yet).
    if (ane_on && _ane_qkv && bpos + 1 < nrun && !is_streamed(bpos + 1) &&
        _ane_qkv->may_split_next() &&
        ane_qkv_eligible_(_blocks[(std::size_t)bpos + 1])) {
      ane_qkv_stage_(_blocks[(std::size_t)bpos + 1].idx,
                     _blocks[(std::size_t)bpos + 1]);
    }
    enc.set_function(_fn_pack);
    enc.set_buffer(0, s.qkv);
    enc.set_buffer(1, s.tqkv);
    enc.set_buffer(2, lay.meta);
    enc.set_buffer(3, lay.pos);
    enc.set_buffer(4, b.nq[b.br(0)]);
    enc.set_buffer(5, b.nk[b.br(0)]);
    enc.set_buffer(6, b.nq[b.br(1)]);
    enc.set_buffer(7, b.nk[b.br(1)]);
    enc.set_buffer(8, _freqs,
                   _cfg.pixel_rope ? 0 : (std::size_t)bi * 21 * 4);
    enc.set_buffer(9, s.qp);
    enc.set_buffer(10, s.kp);
    enc.set_buffer(11, s.vp);
    enc.set_constant(12, D);
    enc.set_constant(13, _cfg.pixel_rope ? 10 : 21);
    enc.set_constant(14, _cfg.pixel_rope ? 0 : 1);
    enc.set_constant(15, _cfg.eps);
    enc.dispatch({32, (unsigned)R, (unsigned)NH}, {32, 1, 1});
    {
      const SteelAttnParams pp = attn_params(R);
      const AttnMaskParams mp{{0, 0, 0}};
      const AttnSpanParams sp{0, 0, 0, 0, 0};
      const int bound[2] = {0, 0};
      const int sm = _sage ? _cfg.sage_mode() : 0;
      if (sm > 0) {
        using Op = MetalSageAttention::Operand;
        const Op qo{&s.qp, 0, D, 128}, ko{&s.kp, 0, D, 128},
            vo{&s.vp, 0, D, 128};
        sage::Config sc;
        sc.enabled = true;
        sc.pv8 = sm == 2;
        std::string se;
        if (!_sage->prepare(enc, qo, ko, NH, NH, R, R, 128, 64, 32, sc, &se,
                            sm == 2 ? &vo : nullptr)) {
          enc.end();
          (void)_stream.commit().wait();
          return fail("seedvr2: SageAttention: " + se);
        }
        ++_n_sage;
      }
      enc.set_function(sm > 0 ? _fn_attn_sage[sm == 2 ? 1 : 0] : _fn_attn);
      enc.set_buffer(0, s.qp);
      enc.set_buffer(1, s.kp);
      enc.set_buffer(2, s.vp);
      enc.set_buffer(3, s.o);
      enc.set_constant_bytes(4, &pp, sizeof pp);
      enc.set_constant_bytes(5, &mp, sizeof mp);
      enc.set_buffer(6, lay.mask);
      enc.set_buffer(8, lay.qb_off);
      enc.set_buffer(9, lay.qb_blocks);
      enc.set_constant_bytes(10, &sp, sizeof sp);
      enc.set_constant_bytes(11, bound, sizeof bound);
      if (sm > 0) { _sage->bind(enc); }
      enc.dispatch({32u * (unsigned)pp.NQ, 4u * (unsigned)NH, 1},
                   {32, 4, 1});
      _flops.attention(NH, lay.p.pairs, 128);
    }
    enc.set_function(_fn_unpack_v);
    enc.set_buffer(0, s.o);
    enc.set_buffer(1, s.y);
    enc.set_buffer(2, lay.row_of);
    enc.set_constant(3, D);
    enc.set_constant(4, n);
    enc.dispatch({(unsigned)(D / 4), (unsigned)n, 1}, {64, 1, 1});
    if (!last3b) {
      enc.set_function(_fn_unpack_t);
      enc.set_buffer(0, s.o);
      enc.set_buffer(1, s.ty);
      enc.set_buffer(2, lay.seg0);
      enc.set_constant(3, D);
      enc.set_constant(4, L);
      enc.set_constant(5, lay.p.nwin);
      enc.dispatch({(unsigned)D, (unsigned)L, 1}, {256, 1, 1});
    }
    // proj_out into qkv's space (free now), the gated residual.
    op.proj(enc, s.y, 0, b.out[b.br(0)], s.qkv, 0, n);
    _flops.gemm(n, D, D);
    gated(enc, s.x, 0, s.qkv, 0, n, mod_off(bi, 0, 2));
    if (!last3b) {
      op.proj(enc, s.ty, 0, b.out[b.br(1)], s.to, 0, L);
      _flops.gemm(L, D, D);
      gated(enc, s.tx, 0, s.to, 0, L, mod_off(bi, 1, 2));
    }
    // ---- the feed-forward -------------------------------------------------
    rms_mod(enc, s.x, s.y, n, mod_off(bi, 0, 4), mod_off(bi, 0, 3), nullptr);
    auto ff = [&](const SharedBuffer& in, std::size_t in_off, int rows,
                  int k, const SharedBuffer& dst) {
      if (_cfg.swiglu) {
        op.proj_shared(enc, in, in_off, rows,
                       {{&b.f1[b.br(k)], &s.ffg, 0},
                        {&b.f3[b.br(k)], &s.ffu, 0}});
        enc.set_function(_fn_swiglu);
        enc.set_buffer(0, s.ffg);
        enc.set_buffer(1, s.ffu);
        enc.set_buffer(2, s.ffg);
        enc.set_constant(3, rows * F);
        enc.dispatch({(unsigned)(rows * F), 1, 1}, {256, 1, 1});
        _flops.gemm(rows, 2 * F, D);
      } else {
        op.proj(enc, in, in_off, b.f1[b.br(k)], s.ffg, 0, rows);
        enc.set_function(_fn_gelu);
        enc.set_buffer(0, s.ffg);
        enc.set_buffer(1, s.ffg);
        enc.set_constant(2, rows * F);
        enc.dispatch({(unsigned)(rows * F), 1, 1}, {256, 1, 1});
        _flops.gemm(rows, F, D);
      }
      op.proj(enc, s.ffg, 0, b.f2[b.br(k)], dst, 0, rows);
      _flops.gemm(rows, D, F);
    };
    // The video's feed-forward in bands over rows [ra, rb).
    auto gpu_ff = [&](int ra, int rb) {
      for (int r0 = ra; r0 < rb; r0 += kBand) {
        const int rows = std::min(kBand, rb - r0);
        ff(s.y, (std::size_t)r0 * D * 2, rows, 0, s.ffo);
        gated(enc, s.x, (std::size_t)r0 * D * 2, s.ffo, 0, rows,
              mod_off(bi, 0, 5));
      }
    };
    // Split the same way: the ANE takes the tail rows of y into the same
    // rows of s.qkv (free since the attention's gated residual), read
    // back as [n, D].
    int f_rows = 0;
    double f_drain = 0.0;
    if (fp != Plan::kGpu) {
      const auto t0 = Clk::now();
      enc.end();
      _flops.flush(_stream);
      std::string ge;
      if (!_stream.commit().wait_ok(&ge)) {
        return bail("seedvr2: a block failed: " + ge);
      }
      f_drain = ms_since(t0);
      if (fp == Plan::kSplit && _ane->join_stage(bi)) {
        f_rows = _ane->begin(s.y, s.qkv, n);
      } else if (fp == Plan::kSplit) {
        _mc->session()->warn(fmt("seedvr2: staging block {}'s feed-forward "
                                 "for the ANE failed; it keeps the GPU",
                                 bi));
      }
      enc = _stream.begin_compute();
    }
    const auto tf0 = Clk::now();
    gpu_ff(0, n - f_rows);
    if (fp != Plan::kGpu) {
      _flops.flush(_stream);
      std::string ge;
      if (!metal_compute::CommandStream::sync_and_reopen(enc, &ge)) {
        return bail("seedvr2: a block failed: " + ge);
      }
      const double gpu_ms = ms_since(tf0);
      if (f_rows > 0) {
        const bool ok = _ane->finish(bi, n, gpu_ms, f_drain);
        _ane_rows += f_rows;
        const int lost = ok ? -1 : _ane->lost_row0();
        const int a0 = n - f_rows;
        const int r1 = lost >= 0 && lost < n ? std::max(lost, a0) : n;
        gated(enc, s.x, (std::size_t)a0 * D * 2, s.qkv,
              (std::size_t)a0 * D * 2, r1 - a0, mod_off(bi, 0, 5));
        if (r1 < n) { gpu_ff(r1, n); }
      } else {
        _ane->note_probe(f_drain, gpu_ms);
      }
    }
    if (!last3b) {
      rms_mod(enc, s.tx, s.ty, L, mod_off(bi, 1, 4), mod_off(bi, 1, 3),
              nullptr);
      ff(s.ty, 0, L, 1, s.to);
      gated(enc, s.tx, 0, s.to, 0, L, mod_off(bi, 1, 5));
    }
    enc.end();
    {
      _flops.flush(_stream);
      auto fence = _stream.commit();
      if (st != nullptr) {
        // The next streamed block's read, under this block's GPU work,
        // where the block's start could not issue it (a read still out).
        int nxt = -1;
        for (int q = bpos + 1; q < nrun; ++q) {
          if (is_streamed(q)) {
            nxt = q;
            break;
          }
        }
        if (nxt >= 0) {
          st->slots.prefetch(_blocks[(std::size_t)nxt].idx);
        }
        // The block kept at the last wait, finished under this one.
        keep_finish_();
        // A STREAMED next block's q|k|v staged for the ANE ahead, as a
        // resident one is: its read landed (issued at this block's start),
        // the staging on the module's own queue beside this block's tail.
        if (ane_on && _ane_qkv && nxt == bpos + 1 && st->ane_ahead &&
            _ane_qkv->may_split_next()) {
          const Block* nb = st->slots.landed(_blocks[(std::size_t)nxt].idx);
          if (nb != nullptr && ane_qkv_eligible_(*nb)) {
            ane_qkv_stage_(_blocks[(std::size_t)nxt].idx, *nb);
            ++st->staged_ahead;
          }
        }
      }
      std::string ge;
      if (!fence.wait_ok(&ge)) {
        return bail("seedvr2: a block failed: " + ge);
      }
    }
    // Its GPU work done: kept where residency admits it.
    if (streamed) { (void)keep_block_(bpos, *bp); }
    if (_keep_taps) {
      std::vector<float> t((std::size_t)n * D);
      const std::uint16_t* p = (const std::uint16_t*)s.x.contents();
      for (std::size_t i = 0; i < t.size(); ++i) {
        t[i] = relayvsr::from_bf16(p[i]);
      }
      _taps.push_back(std::move(t));
    }
    if (after && !after(bpos + 1, nrun)) {
      ane_join_();
      if (st != nullptr) {
        st->slots.join();
        st->pend = -1;
      }
      return false;
    }
  }
  if (st != nullptr) {
    st->slots.join();
    keep_finish_();   // the last block's, nothing left to hide under
  }

  // ---- the head -------------------------------------------------------------
  {
    ComputeEncoder enc = _stream.begin_compute();
    const SharedBuffer* src = &s.x;
    if (_cfg.out_norm) {
      const std::size_t o = (std::size_t)NB * 12 * D * 4;
      rms_mod(enc, s.x, s.y, n, o + (std::size_t)D * 4, o, &_out_norm_w);
      src = &s.y;
    }
    dense(enc, *_vid_out, *src, s.hrows, n);
    _flops.gemm(n, kOut, D);
    enc.set_function(_fn_unpatch);
    enc.set_buffer(0, s.hrows);
    enc.set_buffer(1, *out);
    enc.set_buffer(2, noise);
    enc.set_constant(3, g.t);
    enc.set_constant(4, g.h);
    enc.set_constant(5, g.w);
    enc.set_constant(6, timestep / 1000.0f);
    enc.set_constant(7, x0 ? 1 : 0);
    enc.dispatch({(unsigned)g.w, (unsigned)g.h, (unsigned)(16 * g.t)},
                 {16, 16, 1});
    enc.end();
    if (!commit("the head")) { return false; }
  }
  _i8_gemms = op.i8_gemms() - i8_0;
  _dense_gemms = op.dense_gemms() - dense_0;
  return true;
}

}  // namespace genai
}  // namespace vpipe
