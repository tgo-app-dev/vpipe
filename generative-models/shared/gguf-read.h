#ifndef VPIPE_GENERATIVE_MODELS_SHARED_GGUF_READ_H
#define VPIPE_GENERATIVE_MODELS_SHARED_GGUF_READ_H

// A GGUF CONVERTER'S READS, UNCACHED. A converter that takes a tensor's
// blocks from GgufFile's mapping (Tensor::data) faults every block in --
// a mapped read takes a cluster at a time: Qwen3.8-Flash-Next's ~80 GB of
// experts came in at ~4 GB/s cold from a drive that reads 13 -- and leaves
// every page it touched in the page cache beside the converted copy. Here
// the bytes are READ: by pread on an F_NOCACHE descriptor a file, into
// staging that is MAPPED (anonymous) and unmapped once used, so nothing a
// load staged stays dirty in the process's footprint after it (a freed
// heap block of that size does, on macOS).
//
// A read that falls short -- the descriptor did not open, an I/O error --
// is served from the mapping instead, the same bytes; counted, and said
// once, so a filesystem that refuses F_NOCACHE does not slow a load back
// down without a word.
//
// In the tree only: not installed.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

#include "generative-models/shared/gguf-file.h"

namespace vpipe::genai {

// Anonymous mapped bytes, grown on demand, unmapped when it goes.
class MappedBytes {
public:
  MappedBytes() = default;
  ~MappedBytes();
  MappedBytes(const MappedBytes&) = delete;
  MappedBytes& operator=(const MappedBytes&) = delete;
  MappedBytes(MappedBytes&& o) noexcept;
  MappedBytes& operator=(MappedBytes&& o) noexcept;

  // At least `n` bytes (page-aligned), the contents not kept; nullptr
  // where the mapping failed.
  std::uint8_t* reserve(std::size_t n);
  void release();
  std::uint8_t* data() const { return _p; }
  std::size_t size() const { return _n; }   // as last reserved
  std::size_t capacity() const { return _cap; }   // mapped

private:
  std::uint8_t* _p = nullptr;
  std::size_t _cap = 0, _n = 0;
};

class GgufReader {
public:
  explicit GgufReader(const GgufFile* g);
  ~GgufReader();
  GgufReader(const GgufReader&) = delete;
  GgufReader& operator=(const GgufReader&) = delete;

  // What one read stages at most (a caller walking a tensor reads it a
  // piece at a time).
  static constexpr std::size_t kPiece = (std::size_t)8 << 20;

  // A staging buffer taken from the reader's POOL for as long as it is
  // held, given back when it goes: a buffer's pages are faulted in once
  // for a load, not once a piece, and nothing of it outlives the load
  // (trim()) -- as a thread_local buffer on the global queue's long-lived
  // workers did.
  class Lease {
  public:
    explicit Lease(GgufReader& r) : _r(r) {}
    ~Lease();
    Lease(const Lease&) = delete;
    Lease& operator=(const Lease&) = delete;

  private:
    friend class GgufReader;
    GgufReader& _r;
    std::uint8_t* _p = nullptr;
  };

  // Bytes [off, off + n) of `t`'s data, n at most kPiece, read uncached
  // into the lease's buffer (the window widened to the 4 KB grid); where
  // they start, valid while the lease is held and until its next read.
  // Falls back to the mapping (t.data + off) where the read fell short.
  // Thread-safe: each caller its own lease.
  const std::uint8_t* read(const GgufFile::Tensor& t, std::uint64_t off,
                           std::size_t n, Lease& lease);

  // The pool's idle buffers past `keep` unmapped. A converter trims to 0
  // once its last tensor read this way is done, and the reader at its
  // end; copy() sheds to kShedIdle itself, so a load that never asks for
  // some tensor (an MTP head left out) holds at most that many.
  void trim(std::size_t keep = 0);
  static constexpr std::size_t kShedIdle = 8;

  // What this reader holds mapped: the pool's idle buffers and the
  // tensors whole() holds.
  std::size_t staged_bytes() const;

  // `t`'s data into `dst` -- its first `n` bytes (t.nbytes where n is
  // 0) -- in pieces read in parallel.
  bool copy(const GgufFile::Tensor& t, std::uint8_t* dst,
            std::size_t n = 0);

  // `t`'s whole data, staged (read in parallel) and HELD until a tensor
  // not in `keep` is asked for: the parts of one tensor (its codes, its
  // scales, its biases) read it once, and at most the tensors one request
  // names are ever held. drop() lets them all go.
  const std::uint8_t* whole(const GgufFile::Tensor& t,
                            const std::vector<std::string>& keep);
  void drop();

  std::uint64_t fallbacks() const { return _fallbacks.load(); }

  // What gguf_read_shed_all() calls before trimming this reader's pool:
  // its converter letting go of what it keeps for parts not yet asked.
  // It TRIES the converter's lock and returns false where it is busy
  // converting -- mid-load by definition, and that load's own end sheds
  // it -- and the reader's pool is then left alone: a shed never waits
  // behind another load's convert() (seconds for a Gemma embedding),
  // with every reader's constructor and destructor in the process
  // waiting behind it. Set in the converter's constructor; CLEARED first
  // thing in its destructor, before the state the hook touches goes (it
  // waits for a shed under way). A hook must never create or destroy a
  // reader, nor call set_shed: the registry's lock, held across every
  // hook, is not recursive.
  void set_shed(std::function<bool()> f);

private:
  void fell_back_(const GgufFile::Tensor& t, const char* why);
  std::uint8_t* take_();
  void give_(std::uint8_t* b);
  // Load-time memory, not booked by any plan: a window a converting
  // worker (8 MB; the pool keeps at most kKeptIdle idle while a load
  // runs) and whole()'s held tensors (a projection's sources at most --
  // ~0.5 GB for Flash-Next's lm_head).
  static constexpr std::size_t kStage = kPiece + 2 * 4096;   // a window
  static constexpr std::size_t kKeptIdle = 64;  // a load's workers, at most

  const GgufFile* _g;
  std::vector<int> _fd;            // a file each, F_NOCACHE; -1 unopened
  struct Held {
    std::string name;
    MappedBytes bytes;
    std::size_t at = 0;            // the data's offset in `bytes`
  };
  std::vector<Held> _held;
  mutable std::mutex _pool_mu;
  std::vector<std::uint8_t*> _idle;
  std::atomic<std::uint64_t> _fallbacks{0};
  std::atomic<bool> _said{false};
  std::function<bool()> _shed;      // under the registry's lock
  friend void gguf_read_shed_all();
};

// Every live reader's converter told to let go of what it keeps, then
// its pool trimmed to 0 -- a converter busy converting skipped, pool and
// all: GenerativeModelManager::load calls it as a load ends, so nothing
// a load staged outlives it, whether or not each converter's own
// countdown reached its end (a tensor never asked). A load under way on
// another thread that is not converting just then only reconverts what
// it lost. This holds for every load that ends in
// GenerativeModelManager::load (the language models, their drafters);
// a converter over a WeightSet opened elsewhere -- a stage opening a
// GGUF itself, tests, tools -- keeps its own countdown's bound only.
void gguf_read_shed_all();

// Reads served from the mapping, by every reader of the process: a load
// that compares it before and after says so where a host can see it
// (a reader has no session to say it to).
std::uint64_t gguf_read_fallbacks();

}  // namespace vpipe::genai

#endif
