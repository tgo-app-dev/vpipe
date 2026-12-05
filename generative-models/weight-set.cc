#include "generative-models/weight-set.h"

#include "apple-silicon/metal-compute/metal-compute.h"
#include "common/memory-owner.h"
#include "common/vpipe-format.h"
#include "generative-models/generative-model-manager.h"
#include "interfaces/session-context-intf.h"
#include "interfaces/session-services-intf.h"

#include <condition_variable>
#include <mutex>
#include <vector>
#include <chrono>
#include <cstdlib>

#include <thread>
#include <utility>

using namespace std;

namespace vpipe::genai {

namespace {

// Read once at open: whether this build run verifies that cached
// tensors are never written after load. See the header.
bool
integrity_from_env_()
{
  const char* e = std::getenv("VPIPE_WEIGHT_INTEGRITY");
  return e != nullptr && *e != '\0' && *e != '0';
}

// How deep this thread holds each set's _mu (recursive): tensor() reads
// outside the lock only where its own hold is the only one -- a caller
// already inside (a derived() builder, a restore) keeps the read under
// it, since it could not let go to wait for another thread's read.
thread_local std::vector<std::pair<const void*, int>> t_held;

int&
held_(const void* set)
{
  for (auto& p : t_held) {
    if (p.first == set) { return p.second; }
  }
  t_held.emplace_back(set, 0);
  return t_held.back().second;
}

// _mu, counted.
class SetLock {
public:
  SetLock(std::recursive_mutex& mu, const void* set) : _mu(mu), _set(set)
  {
    _mu.lock();
    ++held_(_set);
  }
  ~SetLock()
  {
    --held_(_set);
    _mu.unlock();
  }
  SetLock(const SetLock&)            = delete;
  SetLock& operator=(const SetLock&) = delete;
  int depth() const { return held_(_set); }

private:
  std::recursive_mutex& _mu;
  const void*           _set;
};

// A Copied tensor read outside the set's lock -- TENSOR() HELD _MU
// ACROSS ITS READ, so every other read of the set (each takes _mu on its
// way in) queued behind it: MEASURED on an M5 Ultra, a Qwen4 MLX pack's
// vision tower loading beside its layers cost the layers 0.24 s, the
// tower's 0.9 GB read a tensor at a time under the lock.
// VPIPE_WEIGHT_TENSOR_UNLOCKED=0 keeps it under the lock (an A/B).
bool
tensor_unlocked_()
{
  static const bool on = [] {
    const char* e = std::getenv("VPIPE_WEIGHT_TENSOR_UNLOCKED");
    return e == nullptr || std::atoi(e) != 0;
  }();
  return on;
}

}  // namespace

struct WeightSet::Inflight {
  std::mutex              mu;
  std::condition_variable cv;
  bool                    done = false;
  std::thread::id         mine;   // the thread reading / building it
};

WeightSet::WeightSet(string dir, MetalLlamaWeights wts,
                     const SessionContextIntf* session)
  : _session(session)
  , _integrity(integrity_from_env_())
  , _dir(std::move(dir))
  , _wts(std::move(wts))
{
}

uint64_t
WeightSet::hash_(const metal_compute::SharedBuffer& b) const
{
  if (!_integrity || b.empty() || b.contents() == nullptr) { return 0; }
  // FNV-1a over 8-byte words plus the tail. Not cryptographic and does
  // not need to be: it is catching an accidental write, not an attack.
  const auto* p    = static_cast<const unsigned char*>(b.contents());
  const size_t n   = b.byte_size();
  uint64_t     h   = 1469598103934665603ull;
  const size_t w   = n / 8;
  const auto*  q   = reinterpret_cast<const uint64_t*>(p);
  for (size_t i = 0; i < w; ++i) {
    h = (h ^ q[i]) * 1099511628211ull;
  }
  for (size_t i = w * 8; i < n; ++i) {
    h = (h ^ p[i]) * 1099511628211ull;
  }
  // Fold the length in so a truncation cannot collide with the whole.
  return (h ^ n) * 1099511628211ull;
}

const std::string&
WeightSet::dir() const noexcept
{
  return _dir;
}

const MetalLlamaWeights&
WeightSet::src() const noexcept
{
  return *_wts;
}

WeightSet::~WeightSet() = default;

shared_ptr<WeightSet>
WeightSet::open(const string& dir, const SessionContextIntf* session)
{
  auto wts = MetalLlamaWeights::open_model(dir);
  if (!wts) {
    if (session != nullptr) {
      session->log_debug(fmt(
          "WeightSet: no readable checkpoint under '{}'", dir));
    }
    return nullptr;
  }
  // A MISALIGNED PACK IS A NOTE NOW, NOT A WARNING.
  //
  // It used to be one, and the finding behind it was real: F_NOCACHE
  // only bypasses the buffer cache on a page-aligned offset, so a
  // checkpoint whose data section sits off-boundary had every streamed
  // read silently fall back to buffered I/O and grow file-backed pages
  // one-for-one with what it read -- tens of gigabytes competing with
  // the wired pool. MEASURED at the time: 4 GB read with F_NOCACHE set
  // grew file pages by 0 MB at a page-aligned offset and 1813 MB at
  // offset+8.
  //
  // THAT IS FIXED IN THE READER. pread_into() now reads on the 4 KB
  // grid into staging buffers and copies the wanted bytes out, so the
  // cache stays clean whatever the offset. What is left of the cost is
  // one extra memcpy per uncached read, at memory bandwidth, and with
  // four pieces in flight it hides under the other pieces' reads.
  //
  // So the warning had outlived its cause twice over. It fired at
  // OPEN, before anything knew whether this checkpoint would ever be
  // streamed, and it fired on every stock VAE -- which is read Copied
  // through mmap+memcpy and never touches F_NOCACHE at all. Worse, its
  // remedy (re-run vpipe's quantizer, which lays the same weights down
  // aligned) is no remedy for a published checkpoint nobody quantized:
  // an operator reading it could do nothing but wonder.
  //
  // The fact is still recorded, because it still explains a throughput
  // question when one is being asked. It is recorded where a fact goes.
  if (session != nullptr) {
    const auto a = wts->alignment();
    if (a.misaligned > 0 || a.bad_shards > 0) {
      session->log_debug(fmt(
          "weights: '{}' is not aligned ({}). Costs one extra copy per "
          "STREAMED read (pread_into stages on 4 KB boundaries so the "
          "buffer cache stays clean); nothing on the mmap+memcpy path "
          "every preloaded model takes",
          dir,
          a.bad_shards > 0
              ? fmt("{} of {} shard data sections start off-boundary, "
                    "which shifts every tensor in them",
                    a.bad_shards, a.shards)()
              : fmt("{} of {} tensors start off-boundary",
                    a.misaligned, a.tensors)()));
    }
  }
  // make_shared is not usable: the constructor is private.
  return shared_ptr<WeightSet>(
      new WeightSet(dir, std::move(*wts), session));
}

void
WeightSet::note_parked(bool on)
{
  _parked.store(on, std::memory_order_relaxed);
}

bool
WeightSet::recyclable() const noexcept
{
  return _recyclable.load(std::memory_order_relaxed);
}

void
WeightSet::set_not_recyclable(string why)
{
  _recyclable.store(false, std::memory_order_relaxed);
  // FIRST reason wins: it is the one that made the set unrecyclable, and
  // a later caller overwriting it would report the symptom rather than
  // the cause.
  if (_unrecyclable_why.empty()) { _unrecyclable_why = std::move(why); }
}

const string&
WeightSet::unrecyclable_reason() const noexcept
{
  return _unrecyclable_why;
}

bool
WeightSet::parked() const noexcept
{
  return _parked.load(std::memory_order_relaxed);
}

void
WeightSet::note_borrowed() noexcept
{
  _borrow_epoch.fetch_add(1, std::memory_order_relaxed);
}

uint64_t
WeightSet::borrow_epoch() const noexcept
{
  return _borrow_epoch.load(std::memory_order_relaxed);
}

size_t
WeightSet::park_unless_borrowed_since(uint64_t epoch)
{
  // _mu BEFORE the registry's lock: the order ensure_active_() already
  // takes into reactivate(), so a park and a reactivation of this set
  // cannot wait on each other. The registry's walk re-takes _mu, which
  // is recursive.
  //
  // Relaxed loads are enough. A borrower that read a tensor did so under
  // _mu AFTER its hand-out was counted, so taking _mu here makes that
  // count visible; one that has not read yet may or may not be seen, and
  // either way is safe -- abandoned here, or reactivating on its first
  // read once the park is done.
  SetLock lk(_mu, this);
  if (_registry == nullptr ||
      _borrow_epoch.load(std::memory_order_relaxed) != epoch) {
    return 0;
  }
  return _registry->park(this);
}

uint64_t
WeightSet::last_use() const noexcept
{
  return _last_use.load(std::memory_order_relaxed);
}

void
WeightSet::ensure_active_()
{
  // One monotonic tick per access, shared across every set in the
  // process, so "least recently used" is comparable between them.
  static std::atomic<uint64_t> tick{0};
  _last_use.store(tick.fetch_add(1, std::memory_order_relaxed) + 1,
                  std::memory_order_relaxed);
  if (!_parked.load(std::memory_order_relaxed)) { return; }

  // Parked: take the pages back BEFORE handing any bytes out. Their
  // contents survive whenever nothing else needed the RAM, in which
  // case this is a state flip with no I/O; if the kernel did take
  // them, reactivate() drives reload_weights() and the bytes are
  // re-read from disk. Either way what the caller gets is valid.
  //
  // Safe to call with _mu already held (every caller holds it): the
  // mutex is recursive, and the begin_restore()/end_restore() bracket
  // reactivate() runs just nests one level deeper.
  //
  // Cleared HERE, before reactivate() -- which clears it again through
  // note_parked(false), and that repetition is deliberate. reload_weights()
  // reads through these same accessors, so a flag still set at that point
  // would recurse.
  _parked.store(false, std::memory_order_relaxed);
  if (_registry != nullptr) {
    bool reloaded = false;
    if (!_registry->reactivate(this, &reloaded) && !reloaded &&
        _session != nullptr) {
      _session->warn(fmt(
          "WeightSet('{}'): parked weights were reclaimed and could not be "
          "re-read; models built from this set are unusable", _dir));
    }
  }
}

void
WeightSet::set_registration(WeightRegistry::Registration reg,
                            WeightRegistry*              registry)
{
  // The OLD registration is released after _mu is dropped. Releasing it
  // takes the registry's lock, and the registry takes _mu (via
  // for_each_weight / begin_restore) while holding its own -- doing
  // both under _mu here would be the opposite order, i.e. a deadlock.
  // Today _reg is always empty at this point so the release is a no-op,
  // but the ordering should not depend on that.
  WeightRegistry::Registration old;
  {
    SetLock lk(_mu, this);
    old = std::move(_reg);
    _reg = std::move(reg);
    _registry = registry;
  }
}

bool
WeightSet::has(const string& name) const
{
  SetLock lk(_mu, this);
  return _wts->has(name);
}

namespace {

// Whose what a set reads is (common/memory-owner.h): its checkpoint's,
// whichever model asked -- kept, its weights; read as a model streams,
// its blocks. A plain read() is a language model's weights read into its
// own members as much as a DiT's block: blocks only where its caller is
// loading one (stream_tensor, a model's block loader).
struct OwnedRead {
  MemoryOwnerScope owner;
  MemoryUseScope   use;
  OwnedRead(const string& dir, MemoryUse u) : owner(dir, "weights"), use(u)
  {}
};

}  // namespace

metal_compute::SharedBuffer
WeightSet::alias_(const Entry& e) const
{
  // A whole-buffer subview: same bytes, same GPU offset, +1 on the
  // MTL refcount, and NOT accounted -- so the footprint counters and
  // the residency policy both keep treating the cached handle as the
  // one true owner of these bytes.
  if (e.buf.empty()) { return {}; }
  return e.buf.subview(0, e.buf.byte_size());
}

metal_compute::SharedBuffer
WeightSet::tensor(const string& name, metal_compute::MetalCompute* mc,
                  Residency res, const string& part)
{
  if (mc == nullptr) { return {}; }
  // The load and the cache insert, under _mu (held by the caller).
  auto locked = [&]() -> metal_compute::SharedBuffer {
    OwnedRead own(_dir, MemoryUse::kWeights);
    metal_compute::SharedBuffer buf =
        res == Residency::Mapped ? _wts->load_mapped(name, mc)
                                 : _wts->load(name, mc);
    if (buf.empty()) { return {}; }
    Entry e;
    e.src_name = name;
    e.part     = part;
    // Record what we actually GOT, not what was asked for: load_mapped
    // falls back to a copy for GGUF-backed tensors and for file offsets
    // that are not GPU-bindable. An owned buffer is parkable and
    // reloadable; filing it as "mapped" would exclude it from both.
    e.res = buf.is_owned() ? Residency::Copied : Residency::Mapped;
    e.buf = std::move(buf);
    // Copied only: a Mapped tensor is already immutable (the shard is
    // mapped PROT_READ, so a write faults), and hashing one would
    // fault every page of it in -- the opposite of what mapping is for.
    e.hash = e.res == Residency::Copied ? hash_(e.buf) : 0;
    auto ins = _cache.emplace(name, std::move(e));
    return alias_(ins.first->second);
  };
  std::shared_ptr<Inflight> fl;
  bool mine = false;
  {
    SetLock lk(_mu, this);
    if (_mc == nullptr) { _mc = mc; }
    ensure_active_();
    auto it = _cache.find(name);
    if (it != _cache.end()) { return alias_(it->second); }
    // Under the lock: a mapped tensor (load_mapped wraps a whole shard
    // lazily), a GGUF one (its converter is not re-entrant), and any read
    // by a thread already inside the lock.
    if (res != Residency::Copied || _wts->is_gguf() || lk.depth() > 1 ||
        !tensor_unlocked_()) {
      return locked();
    }
    std::shared_ptr<Inflight>& slot = _inflight[name];
    if (!slot) {
      slot = std::make_shared<Inflight>();
      slot->mine = std::this_thread::get_id();
      mine = true;
    } else if (slot->mine == std::this_thread::get_id()) {
      // this thread's own read, re-entered: under the lock, as before
      return locked();
    }
    fl = slot;
  }
  if (!mine) {
    // Another thread is reading it: its read, not a second one.
    {
      std::unique_lock<std::mutex> w(fl->mu);
      fl->cv.wait(w, [&] { return fl->done; });
    }
    return tensor(name, mc, res, part);
  }
  // Read outside the lock, as read() does.
  Entry e;
  {
    OwnedRead own(_dir, MemoryUse::kWeights);
    e.buf = _wts->load(name, mc);
  }
  if (!e.buf.empty()) {
    e.src_name = name;
    e.part     = part;
    e.res      = e.buf.is_owned() ? Residency::Copied : Residency::Mapped;
    e.hash     = e.res == Residency::Copied ? hash_(e.buf) : 0;
  }
  metal_compute::SharedBuffer out;
  {
    SetLock lk(_mu, this);
    _inflight.erase(name);
    auto it = _cache.find(name);   // a reader under the lock got there
    if (it != _cache.end()) {
      out = alias_(it->second);
    } else if (!e.buf.empty()) {
      auto ins = _cache.emplace(name, std::move(e));
      out = alias_(ins.first->second);
    }
  }
  {
    std::lock_guard<std::mutex> g(fl->mu);
    fl->done = true;
  }
  fl->cv.notify_all();
  return out;
}

metal_compute::SharedBuffer
WeightSet::read(const string& name, metal_compute::MetalCompute* mc,
                Residency res)
{
  if (mc == nullptr) { return {}; }
  OwnedRead own(_dir, memory_use_now() == MemoryUse::kBlocks
                          ? MemoryUse::kBlocks
                          : MemoryUse::kWeights);
  {
    SetLock lk(_mu, this);
    if (_mc == nullptr) { _mc = mc; }
    ensure_active_();
    // Two kinds of load mutate state shared through this set and so
    // have to stay serialised:
    //   Mapped -- load_mapped lazily wraps a whole shard.
    //   GGUF   -- the on-demand converter is not re-entrant.
    // is_gguf() is a whole-checkpoint property, so this costs nothing
    // per read -- an info() lookup here would be paid on every streamed
    // block for a fact that cannot change.
    if (res == Residency::Mapped) { return _wts->load_mapped(name, mc); }
    if (_wts->is_gguf()) { return _wts->load(name, mc); }
  }
  // Plain safetensors copy: a fresh allocation plus a memcpy out of a
  // read-only mmap, touching nothing this set owns. Deliberately done
  // OUTSIDE the lock -- which is also why the cost split below is
  // accumulated with relaxed atomics rather than under it.
  //
  // This is the block-streaming path, and streaming implies Copied (a
  // model that streams turns mmap OFF -- see the DiTs' _mmap_weights).
  // Holding the lock across the memcpy would make two pipelines sharing
  // one checkpoint take turns on every block read, which is exactly the
  // concurrency the sharing exists to enable.
  MetalLlamaWeights::LoadCost cost;
  metal_compute::SharedBuffer out = _wts->load(name, mc, &cost);
  _streamed_alloc_us.fetch_add((std::uint64_t)(cost.alloc_ms * 1000.0),
                               std::memory_order_relaxed);
  _streamed_fetch_us.fetch_add((std::uint64_t)(cost.fetch_ms * 1000.0),
                               std::memory_order_relaxed);
  return out;
}

metal_compute::SharedBuffer
WeightSet::stream_tensor(const string& name, metal_compute::MetalCompute* mc,
                         Residency res)
{
  MemoryUseScope use(MemoryUse::kBlocks);
  metal_compute::SharedBuffer buf = read(name, mc, res);
  if (!buf.empty()) {
    _streamed_reads.fetch_add(1, std::memory_order_relaxed);
    _streamed_bytes.fetch_add(buf.byte_size(), std::memory_order_relaxed);
  }
  return buf;
}

bool
WeightSet::stream_into(const string& name, void* dst, std::size_t cap)
{
  if (dst == nullptr) { return false; }
  std::size_t nbytes = 0;
  {
    SetLock lk(_mu, this);
    if (!_wts) { return false; }
    ensure_active_();
    // GGUF converts on the way out, so there are no raw bytes to place.
    // Asked here rather than inside pread_into so the answer is taken
    // under the same lock that guards a reactivating set.
    if (_wts->is_gguf()) { return false; }
    const auto* ti = _wts->info(name);
    if (ti == nullptr) { return false; }
    nbytes = ti->nbytes;
  }
  // Outside the lock, for the reason read() spells out: this is the block
  // stream, and holding the lock across it makes two pipelines sharing one
  // checkpoint take turns on every block.
  const auto t0 = std::chrono::steady_clock::now();
  if (!_wts->pread_into(name, dst, cap)) { return false; }
  // All FETCH and no alloc, which is the whole point -- and it has to be
  // charged so the streaming profile keeps meaning what it says. Left
  // uncounted, a run that took this path would report its reads as free
  // and the alloc/fetch split would describe only whichever blocks
  // happened to go the other way.
  const double ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - t0).count();
  _streamed_fetch_us.fetch_add((std::uint64_t)(ms * 1000.0),
                               std::memory_order_relaxed);
  _streamed_reads.fetch_add(1, std::memory_order_relaxed);
  _streamed_bytes.fetch_add(nbytes, std::memory_order_relaxed);
  return true;
}

metal_compute::SharedBuffer
WeightSet::stream_derived(
    const function<metal_compute::SharedBuffer()>& build)
{
  if (!build) { return {}; }
  OwnedRead own(_dir, MemoryUse::kBlocks);
  metal_compute::SharedBuffer buf = build();
  if (buf.empty()) { return buf; }
  _streamed_reads.fetch_add(1, std::memory_order_relaxed);
  _streamed_bytes.fetch_add(buf.byte_size(), std::memory_order_relaxed);
  return buf;
}

metal_compute::SharedBuffer
WeightSet::derived(const string&                                  key,
                   const function<metal_compute::SharedBuffer()>& build,
                   const string&                                  part)
{
  // The build runs outside the lock, as tensor()'s read does (a tower
  // converting its weights here held every other read of the set behind
  // it), with the same in-flight marker: a second caller of one key waits
  // for the first's build. A thread already inside the lock builds under
  // it, as before.
  std::shared_ptr<Inflight> fl;
  {
    SetLock lk(_mu, this);
    ensure_active_();
    auto it = _cache.find(key);
    if (it != _cache.end()) { return alias_(it->second); }
    if (!build) { return {}; }
    const auto fit = _inflight.find(key);
    const bool reentered = fit != _inflight.end() &&
                           fit->second->mine == std::this_thread::get_id();
    if (lk.depth() > 1 || reentered || !tensor_unlocked_()) {
      OwnedRead own(_dir, MemoryUse::kWeights);
      metal_compute::SharedBuffer buf = build();
      if (buf.empty()) { return {}; }
      Entry e;
      e.src_name = {};                 // no name to re-read: never parked
      e.part     = part;
      e.res      = Residency::Copied;
      e.buf      = std::move(buf);
      e.hash     = hash_(e.buf);
      auto ins = _cache.emplace(key, std::move(e));
      return alias_(ins.first->second);
    }
    std::shared_ptr<Inflight>& slot = _inflight[key];
    if (slot) {
      fl = slot;
    } else {
      slot = std::make_shared<Inflight>();
      fl = slot;
      fl->mine = std::this_thread::get_id();
    }
  }
  if (fl->mine != std::this_thread::get_id()) {
    {
      std::unique_lock<std::mutex> w(fl->mu);
      fl->cv.wait(w, [&] { return fl->done; });
    }
    return derived(key, build, part);
  }
  Entry e;
  {
    OwnedRead own(_dir, MemoryUse::kWeights);
    e.buf = build();
  }
  if (!e.buf.empty()) {
    e.src_name = {};                 // no name to re-read: never parked
    e.part     = part;
    e.res      = Residency::Copied;
    e.hash     = hash_(e.buf);
  }
  metal_compute::SharedBuffer out;
  {
    SetLock lk(_mu, this);
    _inflight.erase(key);
    auto it = _cache.find(key);   // a builder under the lock got there
    if (it != _cache.end()) {
      out = alias_(it->second);
    } else if (!e.buf.empty()) {
      auto ins = _cache.emplace(key, std::move(e));
      out = alias_(ins.first->second);
    }
  }
  {
    std::lock_guard<std::mutex> g(fl->mu);
    fl->done = true;
  }
  fl->cv.notify_all();
  return out;
}

bool
WeightSet::part_ready(const string& part) const
{
  SetLock lk(_mu, this);
  auto it = _parts.find(part);
  return it != _parts.end() && it->second;
}

bool
WeightSet::ensure_part(const string& part, const function<bool()>& load)
{
  SetLock lk(_mu, this);
  auto it = _parts.find(part);
  if (it != _parts.end()) { return it->second; }
  const bool ok = load ? load() : false;
  _parts[part] = ok;
  if (_session != nullptr) {
    _session->log_debug(fmt(
        "WeightSet('{}'): part '{}' {}", _dir, part,
        ok ? "loaded" : "FAILED to load"));
  }
  return ok;
}

size_t
WeightSet::release_part(const string& part)
{
  SetLock lk(_mu, this);
  size_t freed = 0;
  for (auto it = _cache.begin(); it != _cache.end();) {
    if (it->second.part == part) {
      freed += it->second.buf.byte_size();
      it = _cache.erase(it);
    } else {
      ++it;
    }
  }
  _parts.erase(part);
  if (_session != nullptr && freed > 0) {
    _session->log_debug(fmt(
        "WeightSet('{}'): released part '{}' ({} MB; bytes come back only "
        "once every model holding an alias has dropped it)",
        _dir, part, freed >> 20));
  }
  return freed;
}

void
WeightSet::for_each_weight(
    const function<void(metal_compute::SharedBuffer&)>& cb)
{
  SetLock lk(_mu, this);
  for (auto& [k, e] : _cache) {
    (void)k;
    // Only tensors we can put back: an owned buffer whose source name we
    // still know. Mapped views decline to park anyway (they are subviews
    // of the shard wrap), and a derived tensor has no retained transform
    // to rebuild it with, so parking one would be unrecoverable.
    if (e.res == Residency::Copied && !e.src_name.empty()) { cb(e.buf); }
  }
}

bool
WeightSet::reload_weights()
{
  SetLock lk(_mu, this);
  if (!_wts || _mc == nullptr) { return false; }
  bool all_ok = true;
  size_t n = 0;
  for (auto& [k, e] : _cache) {
    (void)k;
    if (e.res != Residency::Copied || e.src_name.empty()) { continue; }
    // IN PLACE. The allocation survives a purge (only its contents are
    // discarded), so re-reading into the existing pointer keeps every
    // alias a live model is holding pointing at the right bytes.
    // Reloading into a fresh buffer would silently strand them.
    if (!_wts->read_into(e.src_name, e.buf.contents(), e.buf.byte_size())) {
      all_ok = false;
    } else {
      // Re-arm here, under the same lock that guards the write. This is
      // the whole disarm/re-arm story: because the registry is the ONLY
      // caller and this is the ONLY writer, nothing outside needs to
      // know the hash was ever stale.
      e.hash = hash_(e.buf);
      ++n;
    }
  }
  if (_session != nullptr) {
    _session->log_debug(fmt(
        "WeightSet('{}'): re-read {} reclaimed tensor(s) in place{}",
        _dir, n, all_ok ? "" : " (some FAILED)"));
  }
  return all_ok;
}

void
WeightSet::begin_restore()
{
  // Deliberately an UNSCOPED lock: it is released by end_restore(),
  // after the registry has finished reloading. That is the point --
  // every reader goes through _mu, so holding it here makes a
  // concurrent tensor() block until the bytes are valid again instead
  // of being handed a buffer whose pages the kernel took.
  //
  // _mu is recursive, so reload_weights() re-locking on this same
  // thread is fine.
  _mu.lock();
  ++held_(this);
  _restoring.store(true, std::memory_order_relaxed);
}

void
WeightSet::end_restore(bool ok)
{
  // Defensive: an unmatched end_restore() must not unlock a mutex this
  // thread never took.
  if (!_restoring.exchange(false, std::memory_order_relaxed)) { return; }
  if (!ok && _session != nullptr) {
    _session->warn(fmt(
        "WeightSet('{}'): restore FAILED; cached tensors hold undefined "
        "contents and every model built from this set must be rebuilt",
        _dir));
  }
  --held_(this);
  _mu.unlock();
}

size_t
WeightSet::verify_integrity() const
{
  SetLock lk(_mu, this);
  if (!_integrity) { return 0; }
  size_t bad = 0;
  for (const auto& [k, e] : _cache) {
    if (e.hash == 0) { continue; }         // nothing recorded
    if (hash_(e.buf) == e.hash) { continue; }
    ++bad;
    if (_session != nullptr) {
      _session->warn(fmt(
          "WeightSet('{}'): tensor '{}' was MODIFIED after load. Cached "
          "tensors are shared between models, so this corrupts every "
          "other holder of it", _dir, k));
    }
  }
  return bad;
}

string
WeightSet::weight_label() const
{
  return _dir;
}

WeightSet::Stats
WeightSet::stats() const
{
  SetLock lk(_mu, this);
  Stats s;
  s.entries = _cache.size();
  for (const auto& [k, e] : _cache) {
    (void)k;
    const size_t b = e.buf.byte_size();
    s.bytes += b;
    if (e.res == Residency::Mapped) { s.mapped_bytes += b; }
    else                            { s.copied_bytes += b; }
  }
  for (const auto& [p, ok] : _parts) {
    (void)p;
    if (ok) { ++s.parts; }
  }
  s.streamed_reads = _streamed_reads.load(std::memory_order_relaxed);
  s.streamed_bytes = _streamed_bytes.load(std::memory_order_relaxed);
  s.streamed_alloc_ms =
      (double)_streamed_alloc_us.load(std::memory_order_relaxed) / 1000.0;
  s.streamed_fetch_ms =
      (double)_streamed_fetch_us.load(std::memory_order_relaxed) / 1000.0;
  return s;
}

shared_ptr<WeightSet>
open_weight_set(const string& dir, const SessionContextIntf* session,
                const string& variant)
{
  if (session != nullptr) {
    if (auto* mgr = session->services()->generative_model_manager()) {
      return mgr->weight_set(dir, variant);
    }
  }
  return WeightSet::open(dir, session);
}

}  // namespace vpipe::genai
