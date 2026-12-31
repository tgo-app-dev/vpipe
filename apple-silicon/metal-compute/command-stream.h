#ifndef VPIPE_APPLE_SILICON_METAL_COMPUTE_COMMAND_STREAM_H
#define VPIPE_APPLE_SILICON_METAL_COMPUTE_COMMAND_STREAM_H

#include "apple-silicon/metal-compute/compute-encoder.h"

#include <atomic>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "common/vpipe-api.h"

// OPTIONAL TO A PLUGIN: on_completion_timed() and open_buffer() came after
// plugin ABI 8 began (command-stream-buffers/1). Outside libvpipe they are
// WEAK imports, null on a host built before them, so a plugin calling them
// -- the toolkit's GpuFlopsTally, inline in every plugin that uses it --
// still loads there; buffer_timing_available() says whether they resolved
// (the tally falls back to its per-flush credits where not). A strong
// import would be a missing symbol, refused by dyld at dlopen before any
// version or feature is read.
#if defined(VPIPE_BUILDING_LIBRARY)
#define VPIPE_STREAM_BUFFERS_IMPORT
#else
#define VPIPE_STREAM_BUFFERS_IMPORT __attribute__((weak_import))
#endif

VPIPE_API_BEGIN

namespace MTL {
class CommandBuffer;
class CommandQueue;
}

namespace vpipe::metal_compute {

class Event;
class MetalCompute;

// One independently-ordered stream of GPU work, analogous to a CUDA
// stream. Wraps an MTL::CommandQueue. Commands accumulate into a
// command buffer that begin_compute() / encode_signal() / encode_wait()
// open on demand; commit() submits it and returns a Fence the caller
// can wait on.
//
// Move-only. Default-constructed instances are empty no-ops.
class CommandStream {
public:
  CommandStream() noexcept = default;
  CommandStream(CommandStream&&) noexcept;
  CommandStream& operator=(CommandStream&&) noexcept;
  CommandStream(const CommandStream&)            = delete;
  CommandStream& operator=(const CommandStream&) = delete;
  ~CommandStream();

  bool valid() const noexcept { return _queue != nullptr; }

  // Open the current command buffer (auto-creates one if none is
  // in flight) and return an RAII encoder. The encoder must be
  // ended (drop it, or call end()) before the next encoder is
  // started on the same stream or before commit() submits the
  // buffer.
  //
  // `dispatch_type` controls whether Metal inserts implicit
  // barriers between successive dispatches on the returned
  // encoder. Concurrent + Untracked-hazard buffers + explicit
  // memory_barrier() is the explicit-control path; Serial (the
  // default) matches Tracked-hazard buffers.
  ComputeEncoder
  begin_compute(DispatchType dispatch_type = DispatchType::Serial);

  // Internal (called by ComputeEncoder::dispatch when an op reached it
  // with no valid kernel bound): latch `why` so the Fence the caller
  // waits on reports it. Same latch the fire-and-forget commits use --
  // see Failure. First failure wins.
  void note_encode_failure_(const char* why);

  // Internal (called by ComputeEncoder::dispatch for the auto command-buffer
  // split): commit the current command buffer fire-and-forget and reopen a
  // fresh one, retargeting `enc` at it (same dispatch type). Not for direct
  // use. Any encode_signal/on_completion the caller adds after encoding lands
  // on the final buffer; an encode_wait added before encoding gated the first.
  void split_encoder_(ComputeEncoder& enc);

  // Append a GPU-side signal/wait of `value` on `ev` to the
  // current command buffer (auto-opened if needed). The op is
  // encoded immediately but executes only when commit() submits
  // the buffer. No-op if the stream or event is empty.
  void encode_signal(const Event& ev, std::uint64_t value);
  void encode_wait  (const Event& ev, std::uint64_t value);

  // Attach a completion callback to the currently-open command
  // buffer (auto-opens one if none is open). MUST be called
  // before commit(); Metal asserts if a handler is added to an
  // already-committed buffer. Multiple calls chain in
  // registration order. The callback runs on a Metal-internal
  // thread, not the caller's, so synchronize access to anything
  // it captures.
  void on_completion(std::function<void()> handler);

  // The same, handed the buffer's GPUStartTime and GPUEndTime (seconds
  // on host_seconds()'s clock; 0 where Metal reports none): what the GPU
  // spent on THIS buffer -- the achieved-FLOP/s meter's interval
  // (generative-models/shared/dit-flops.h), which a handler's own clock
  // places wrongly when several are hung on one buffer.
  VPIPE_STREAM_BUFFERS_IMPORT void on_completion_timed(
      std::function<void(double gpu_start_s, double gpu_end_s)> handler);

  // Which command buffer is open: a number counting the buffers this
  // stream opened, the open one's (opening one if none is). Two calls
  // with no commit or auto-split between answer the same; a buffer
  // committed (or split off) between them, a larger one. 0 on an empty
  // stream.
  VPIPE_STREAM_BUFFERS_IMPORT std::uint64_t open_buffer();

  // Whether the two above resolved: always inside libvpipe; in a plugin,
  // whether its host has command-stream-buffers/1 (the weak imports are
  // null on one before it). Not trusting open_buffer() without it: an
  // older host never counts its buffers.
  static bool
  buffer_timing_available() noexcept
  {
#if defined(VPIPE_BUILDING_LIBRARY)
    return true;
#else
    // A non-virtual member's pointer is its address (Itanium ABI): null
    // where the weak import did not resolve.
    auto addr = [](auto pm) {
      void* p = nullptr;
      std::memcpy(&p, &pm, sizeof p);
      return p;
    };
    return addr(&CommandStream::open_buffer) != nullptr &&
           addr(&CommandStream::on_completion_timed) != nullptr;
#endif
  }

  // Commit what is encoded so far fire-and-forget -- as the auto-split
  // does, its failure latched for the next Fence -- and carry on in a
  // fresh buffer, `enc` retargeted at it. For a caller about to wait on
  // the CPU (a weight read) with work the GPU could be running.
  void submit(ComputeEncoder& enc) { split_encoder_(enc); }

  // The failure latch shared by a stream and the Fence it hands out.
  //
  // split_encoder_ commits INTERMEDIATE command buffers fire-and-forget
  // -- that is the whole point, it is what lets the CPU encode the next
  // chunk while the GPU runs this one -- and nothing waits on them, so
  // nothing was in a position to notice one FAIL. A long stream commits
  // a dozen of these before the one the caller actually waits on, and an
  // intermediate out-of-memory therefore skipped its work silently and
  // reported success: exactly the shape of a corrupted result from a
  // run that was merely too big.
  //
  // So each fire-and-forget buffer carries a completion handler that
  // records the first failure here, and Fence::wait_ok() reports it
  // alongside its own buffer's. The handler runs on a Metal thread,
  // hence the atomic and the mutex.
  struct Failure {
    std::atomic<bool> failed{false};
    std::mutex        mu;
    std::string       reason;
  };

  // How many fire-and-forget buffers have COMPLETED process-wide, and how
  // many of those ended in error.
  //
  // The latch above reports a failure, and a latch that never fires is
  // indistinguishable from nothing ever failing -- which is exactly the
  // reading a silent run invites. The completed count settles that: it is
  // incremented by the same handler, so a nonzero value proves the
  // handler runs and therefore that a zero error count means something.
  //
  // Process-wide and monotonic on purpose. A stream is opened and
  // discarded many times per forward, so per-stream counters would be
  // reset before anyone could read them.
  static void fire_and_forget_stats(unsigned long long* completed,
                                    unsigned long long* errored);

  // With VPIPE_MC_GPU_TIME=1: the GPU time of every command buffer the
  // process committed through a stream (GPUEndTime - GPUStartTime,
  // summed), and how many. A loop's GPU busy time against its wall time
  // is the GPU's idle between -- what a dispatch-bound loop loses.
  // Process-wide and monotonic, as above; zero when off.
  static void gpu_time_stats(double* busy_ms, unsigned long long* buffers);
  // VPIPE_MC_GPU_TIME=2 also keeps each buffer's commit, GPU start and
  // GPU end (seconds on the host's clock, CACurrentMediaTime's):
  // taken (and cleared) here, for a profile of the gaps. Untaken, the
  // newest 32768-65536 are kept.
  // kstart / kend: the kernel driver's own processing of the buffer.
  struct GpuSpan { double commit, kstart, kend, start, end; };
  static std::vector<GpuSpan> take_gpu_spans();
  // The same clock, for a caller's own marks against those spans.
  static double host_seconds();

  // RAII handle on a committed MTL::CommandBuffer. Lets the caller
  // poll status, wait, or attach a completion callback.
  class Fence {
  public:
    Fence() noexcept = default;
    Fence(Fence&&) noexcept;
    Fence& operator=(Fence&&) noexcept;
    Fence(const Fence&)            = delete;
    Fence& operator=(const Fence&) = delete;
    ~Fence();

    bool valid() const noexcept { return _cb != nullptr; }

    // Block until the command buffer has completed. No-op on an
    // empty Fence.
    void wait();

    // Block until complete, then report success. Returns true iff the
    // GPU command finished without error; false if the buffer faulted
    // (status Error) -- most importantly an out-of-memory or page-fault
    // from over-committing GPU memory, which otherwise leaves the output
    // buffer silently corrupt. When it returns false and `reason` is
    // non-null, `*reason` gets a human-readable description. An empty
    // Fence returns true (nothing ran, nothing failed).
    bool wait_ok(std::string* reason = nullptr);

    // Non-blocking poll. Returns true iff status() == Completed.
    bool completed() const noexcept;

    // True iff the command buffer ended in the Error status (query after
    // wait()/completed()). false on an empty Fence.
    bool errored() const noexcept;

    // True when the error is a memory fault -- MTLCommandBufferError
    // OutOfMemory or PageFault (the GPU touched non-resident memory);
    // i.e. an over-commit. false if there was no error / a non-memory
    // error / an empty Fence.
    bool out_of_memory() const noexcept;

    // Raw MTLCommandBufferError code (0 == no error), and a human
    // message ("" when no error). Valid after the buffer completes.
    long        error_code() const noexcept;
    std::string error_message() const noexcept;

    // GPU execution window of this command buffer, in seconds. `gpu_s` is
    // Metal's GPUStartTime..GPUEndTime (schedule+execute), `kernel_s` is
    // kernelStartTime..kernelEndTime (kernel execution only). Valid only
    // after the buffer completes; {0,0} on an empty Fence. Diagnostic use:
    // compare against the CPU commit..wait wall time to split GPU-active
    // from CPU/scheduling overhead.
    struct GpuTimes { double gpu_s; double kernel_s; };
    GpuTimes gpu_times() const noexcept;

    MTL::CommandBuffer* mtl_command_buffer() const noexcept
    {
      return _cb;
    }

  private:
    friend class CommandStream;
    explicit Fence(MTL::CommandBuffer* cb) noexcept;
    Fence(MTL::CommandBuffer* cb, std::shared_ptr<Failure> f) noexcept;
    // The stream's latch, so wait_ok() also answers for the buffers
    // committed and released before this one.
    std::shared_ptr<Failure> _earlier;

    MTL::CommandBuffer* _cb = nullptr;
  };

  // Submit the current command buffer (if any) and return a Fence
  // wrapping it. After commit() the next begin_compute() /
  // encode_signal() / encode_wait() opens a fresh buffer. Returns
  // an empty Fence if no buffer was open.
  Fence commit();

  // Commit everything `enc` has encoded so far, WAIT for the GPU to finish
  // it, and reopen `enc` on a fresh command buffer of the same stream (same
  // dispatch type), in place -- so a decision the host makes mid-forward
  // (which weights to load next) can read what the GPU just wrote. Call it
  // at a clean op boundary. Composes end / commit / wait_ok / begin_compute,
  // inline. False, with nothing committed, on an encoder with no stream or
  // inside a concurrent_scope; else Fence::wait_ok's answer (`why` set).
  static bool sync_and_reopen(ComputeEncoder& enc, std::string* why = nullptr)
  {
    CommandStream* s = enc._stream;
    if (s == nullptr || enc._scope_depth != 0) { return false; }
    const DispatchType dt = enc._dt;
    enc.end();
    const bool ok = s->commit().wait_ok(why);
    enc = s->begin_compute(dt);
    return ok;
  }

  // The same WITHOUT the wait: commit what `enc` has encoded so far and
  // reopen it in place, so the GPU runs it while the host encodes on (a
  // turn of a mid-buffer handshake the host answers later). A failure
  // latches into the stream (a later Fence::wait_ok reports it). Inline;
  // false, with nothing committed, on an encoder with no stream or inside
  // a concurrent_scope.
  static bool commit_and_reopen(ComputeEncoder& enc)
  {
    CommandStream* s = enc._stream;
    if (s == nullptr || enc._scope_depth != 0) { return false; }
    const DispatchType dt = enc._dt;
    enc.end();
    (void)s->commit();
    enc = s->begin_compute(dt);
    return true;
  }

  MTL::CommandQueue* mtl_queue() const noexcept { return _queue; }

private:
  friend class MetalCompute;
  friend class ComputeEncoder;
  explicit CommandStream(MTL::CommandQueue* queue) noexcept;

  // Open the lazy command buffer if none is in flight, returning
  // the current cb (or nullptr if the stream is invalid).
  MTL::CommandBuffer* ensure_cb_();

  MTL::CommandQueue*  _queue = nullptr;
  MTL::CommandBuffer* _cb    = nullptr;
  // Created lazily on the first fire-and-forget commit; shared with every
  // Fence this stream returns. See Failure.
  std::shared_ptr<Failure> _fail;
  // RESERVED for the next field (plugin ABI): a plugin holds this type BY
  // VALUE, so its size is compiled into every plugin in the support
  // window. A new member takes a reserved slot instead of growing it.
  // [0] holds the buffers this stream opened (open_buffer(); kOpened),
  // kept under its reserved name so the layout reads as before: only
  // libvpipe's own code -- the move, ensure_cb_ -- touches it.
  std::uintptr_t _reserved[2] = {};
  static constexpr int kOpened = 0;
};

}  // namespace vpipe::metal_compute

VPIPE_API_END

#endif
