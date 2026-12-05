#ifndef VPIPE_APPLE_SILICON_METAL_COMPUTE_WIRE_ON_ALLOC_H
#define VPIPE_APPLE_SILICON_METAL_COMPUTE_WIRE_ON_ALLOC_H

// Buffers WIRED AS THEY ARE MADE, on this thread, while a scope is open:
// MetalCompute::make_shared_buffer mlock's every buffer of at least 64 KB it
// allocates from the device (not the small-allocation heap), before anything
// is written to it.
//
// WHY. A model whose weights are read into fresh anonymous memory on a box
// without that much free has them COMPRESSED as they land: they are the
// largest cold anonymous pages on the system, and the compressor takes them
// while the read is still going. The first command buffer then has to make
// them resident, and the box thrashes between decompressing them and
// compressing them again. MEASURED on a 24 GB M5 Pro, Qwen3.8-27B 4-bit
// (16 GB) with 2.5 GB held by another process: the compressor grew to
// 12.5 GB in two seconds, and the first forward took 32 s of ~35K
// decompressions, ~30K compressions and ~17K swap-ins a second; wired as
// read, 1.8 s. The GPU wires every one of these pages at first use anyway,
// so wiring them earlier costs no memory the model would not hold -- the
// kernel reclaims file cache and other processes' cold pages instead of the
// model's.
//
// A refused mlock (the box at its user-wire limit) leaves that buffer as it
// was: unwired, exactly as without a scope. Freeing a wired buffer unwires
// it in the kernel, so a temporary made inside the scope costs nothing past
// its life. Whoever opens a scope accounts for what it wired (the
// generative model manager charges it to the wired pool), and live_bytes()
// is the figure to charge: what THIS THREAD's scope wired and has not
// freed. Not the process's wired size before and after -- every stage
// initializes concurrently, so that delta also takes in whatever a peer
// wires or unwires meanwhile (a DiT's residency, an arena) -- and not
// wired_bytes() either, which still counts the load's temporaries
// (MEASURED 1.6-2.2 GB of them on a Qwen3.5-4B load).
//
// A scope has a ROOM: what it may hold wired at once, from what it held at
// its start. A buffer that would take it past is left unwired, as a refused
// one is, and counted (held_back_bytes()) -- the wired pool's free room, so
// a language model's load is held to the pool's ceiling as every other
// model is. Live bytes, so a temporary freed gives its room back. Nested,
// the smaller room is the one in force.
//
// INTERNAL: not installed and not exported (libvpipe is hidden by default).
// It is a host's load-time policy, not something a plugin calls.

#include <cstddef>
#include <limits>

namespace vpipe::metal_compute {

class WireOnAlloc {
public:
  explicit WireOnAlloc(
      std::size_t room = std::numeric_limits<std::size_t>::max()) noexcept;
  ~WireOnAlloc();
  WireOnAlloc(const WireOnAlloc&)            = delete;
  WireOnAlloc& operator=(const WireOnAlloc&) = delete;

  // A scope is open on this thread (they nest).
  static bool active() noexcept;
  // Would `bytes` more stay within this thread's room? Asked before the
  // mlock; false is noted as held back. True RESERVES them (joined
  // workers ask at once): note_wired takes the reservation as live,
  // unreserve gives it back where the mlock was refused.
  static bool may_wire(std::size_t bytes) noexcept;
  static void unreserve(std::size_t bytes) noexcept;
  // What this thread's open scopes hold wired now, not yet charged to
  // anyone: what a pool asked mid-load must count as in use. 0 outside.
  static std::size_t live_now() noexcept;
  // make_shared_buffer's report of a buffer it wired, by its contents.
  static void note_wired(const void* contents, std::size_t bytes) noexcept;
  // A wired buffer's teardown, where it unlocks: one an open scope on this
  // thread wired stops counting as live.
  static void note_unwired(const void* contents) noexcept;
  // A WORKER THREAD IN THIS THREAD'S SCOPE: a load that builds on several
  // threads (a model's layers, its vision tower beside its weights) opens
  // a Join on each worker with the loading thread's share(), and the
  // worker's buffers are then wired and counted as the loading thread's --
  // the same room, live total and held-back figure (under a lock). A
  // null share (no scope open there) joins nothing. Every Join must close
  // before the scope it joined does, and before that scope's thread opens
  // or closes another.
  struct State;
  using Share = State*;
  static Share share() noexcept;
  class Join {
  public:
    explicit Join(Share s) noexcept;
    ~Join();
    Join(const Join&)            = delete;
    Join& operator=(const Join&) = delete;
  private:
    State* _prev;
  };
  // A LOAD'S TEMPORARIES, NOT WIRED: while a Pause lives on this thread
  // (joined or not), nothing it allocates is wired or counted -- not as
  // live, not as held back. For bytes a loader reads only to transform
  // and free (raw stacks it interleaves, scales it re-encodes): wiring
  // them is a zero-fill and an mlock for nothing, and mlock does not
  // scale across threads (MEASURED on an M5 Ultra: one thread 36 GB/s,
  // eight 12). Nested Pauses count.
  class Pause {
  public:
    Pause() noexcept;
    ~Pause();
    Pause(const Pause&)            = delete;
    Pause& operator=(const Pause&) = delete;
  };
  // What this scope wired, freed buffers included.
  std::size_t wired_bytes() const noexcept;
  // What this scope wired that is still alive: what a load leaves held.
  std::size_t live_bytes() const noexcept;
  // What its room left unwired, freed buffers included.
  std::size_t held_back_bytes() const noexcept;

  // The smallest buffer worth a syscall: the wired pool's own minimum.
  static constexpr std::size_t kMinBytes = 64 * 1024;

private:
  std::size_t _start;
  std::size_t _start_live;
  std::size_t _start_held;
  std::size_t _outer_end;   // the room in force before this scope
};

}  // namespace vpipe::metal_compute

#endif
