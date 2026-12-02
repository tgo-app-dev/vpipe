#include "generative-models/shared/gguf-read.h"

#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <unordered_set>
#include <utility>

namespace vpipe::genai {

namespace {

constexpr std::uint64_t kGrid = 4096;   // what an uncached read goes into

std::atomic<std::uint64_t> g_fallbacks{0};

// The live readers (gguf_read_shed_all), and their shed hooks: under one
// lock. Never destroyed: a reader going during exit must find it.
struct Registry {
  std::mutex mu;
  std::unordered_set<GgufReader*> live;
};
Registry&
registry_()
{
  static Registry* r = new Registry;
  return *r;
}

std::size_t
page_round_(std::size_t n)
{
  const std::size_t pg = (std::size_t)::getpagesize();
  return (n + pg - 1) / pg * pg;
}

}  // namespace

// ---- MappedBytes ---------------------------------------------------------

MappedBytes::~MappedBytes() { release(); }

MappedBytes::MappedBytes(MappedBytes&& o) noexcept
  : _p(std::exchange(o._p, nullptr)),
    _cap(std::exchange(o._cap, 0)),
    _n(std::exchange(o._n, 0))
{
}

MappedBytes&
MappedBytes::operator=(MappedBytes&& o) noexcept
{
  if (this != &o) {
    release();
    _p = std::exchange(o._p, nullptr);
    _cap = std::exchange(o._cap, 0);
    _n = std::exchange(o._n, 0);
  }
  return *this;
}

std::uint8_t*
MappedBytes::reserve(std::size_t n)
{
  if (n <= _cap) {
    _n = n;
    return _p;
  }
  release();
  const std::size_t cap = page_round_(std::max<std::size_t>(n, 1));
  void* p = ::mmap(nullptr, cap, PROT_READ | PROT_WRITE,
                   MAP_ANON | MAP_PRIVATE, -1, 0);
  if (p == MAP_FAILED) { return nullptr; }
  _p = static_cast<std::uint8_t*>(p);
  _cap = cap;
  _n = n;
  return _p;
}

void
MappedBytes::release()
{
  if (_p != nullptr) { ::munmap(_p, _cap); }
  _p = nullptr;
  _cap = _n = 0;
}

// ---- GgufReader ----------------------------------------------------------

GgufReader::GgufReader(const GgufFile* g) : _g(g)
{
  {
    Registry& r = registry_();
    std::lock_guard<std::mutex> lk(r.mu);
    r.live.insert(this);
  }
  for (std::size_t i = 0; i < _g->file_count(); ++i) {
    const int fd = ::open(_g->file_path((int)i).c_str(), O_RDONLY);
    if (fd >= 0) { ::fcntl(fd, F_NOCACHE, 1); }
    _fd.push_back(fd);
  }
}

GgufReader::~GgufReader()
{
  {
    Registry& r = registry_();
    std::lock_guard<std::mutex> lk(r.mu);
    r.live.erase(this);
  }
  drop();
  trim();
  for (int fd : _fd) {
    if (fd >= 0) { ::close(fd); }
  }
  if (const std::uint64_t n = _fallbacks.load(); n > 0) {
    std::fprintf(stderr,
                 "[gguf] %s: %llu reads went through the mapping, not "
                 "uncached\n",
                 _g->file_path(0).c_str(), (unsigned long long)n);
  }
}

std::uint64_t
gguf_read_fallbacks()
{
  return g_fallbacks.load();
}

void
GgufReader::set_shed(std::function<bool()> f)
{
  Registry& r = registry_();
  std::lock_guard<std::mutex> lk(r.mu);
  _shed = std::move(f);
}

void
gguf_read_shed_all()
{
  Registry& r = registry_();
  std::lock_guard<std::mutex> lk(r.mu);
  for (GgufReader* rd : r.live) {
    // a converter busy converting: left as it is, pool and all
    if (rd->_shed && !rd->_shed()) { continue; }
    rd->trim(0);
  }
}

void
GgufReader::fell_back_(const GgufFile::Tensor& t, const char* why)
{
  _fallbacks.fetch_add(1);
  g_fallbacks.fetch_add(1);
  bool expected = false;
  if (_said.compare_exchange_strong(expected, true)) {
    std::fprintf(stderr,
                 "[gguf] %s: %s: an uncached read %s; reading through the "
                 "mapping (slower cold, and kept in the page cache)\n",
                 _g->file_path(t.file).c_str(), t.name.c_str(), why);
  }
}

GgufReader::Lease::~Lease() { _r.give_(_p); }

std::uint8_t*
GgufReader::take_()
{
  {
    std::lock_guard<std::mutex> lk(_pool_mu);
    if (!_idle.empty()) {
      std::uint8_t* b = _idle.back();
      _idle.pop_back();
      return b;
    }
  }
  void* b = ::mmap(nullptr, kStage, PROT_READ | PROT_WRITE,
                   MAP_ANON | MAP_PRIVATE, -1, 0);
  return b == MAP_FAILED ? nullptr : static_cast<std::uint8_t*>(b);
}

void
GgufReader::give_(std::uint8_t* b)
{
  if (b == nullptr) { return; }
  {
    std::lock_guard<std::mutex> lk(_pool_mu);
    if (_idle.size() < kKeptIdle) {
      _idle.push_back(b);
      return;
    }
  }
  ::munmap(b, kStage);
}

void
GgufReader::trim(std::size_t keep)
{
  std::vector<std::uint8_t*> gone;
  {
    std::lock_guard<std::mutex> lk(_pool_mu);
    while (_idle.size() > keep) {
      gone.push_back(_idle.back());
      _idle.pop_back();
    }
  }
  for (std::uint8_t* b : gone) { ::munmap(b, kStage); }
}

std::size_t
GgufReader::staged_bytes() const
{
  std::size_t n = 0;
  {
    std::lock_guard<std::mutex> lk(_pool_mu);
    n = _idle.size() * kStage;
  }
  for (const Held& h : _held) { n += h.bytes.capacity(); }
  return n;
}

const std::uint8_t*
GgufReader::read(const GgufFile::Tensor& t, std::uint64_t off, std::size_t n,
                 Lease& lease)
{
  const int fd = t.file >= 0 && (std::size_t)t.file < _fd.size()
                     ? _fd[(std::size_t)t.file]
                     : -1;
  if (fd < 0) {
    fell_back_(t, "has no descriptor");
    return t.data + off;
  }
  const std::uint64_t at = t.file_offset + off;
  const std::uint64_t a0 = at & ~(kGrid - 1);
  // The window to the grid, past the file's end only where it ends: a
  // read there comes back short of the rounded length, not of the bytes.
  const std::size_t len =
      (std::size_t)(((at + n - a0) + kGrid - 1) & ~(kGrid - 1));
  if (n > kPiece || len > kStage) {
    fell_back_(t, "was asked past a piece");
    return t.data + off;
  }
  if (lease._p == nullptr) { lease._p = take_(); }
  std::uint8_t* b = lease._p;
  if (b == nullptr) {
    fell_back_(t, "had no staging");
    return t.data + off;
  }
  std::size_t got = 0;
  while (got < len) {
    const ssize_t k = ::pread(fd, b + got, len - got, (off_t)(a0 + got));
    if (k < 0 && errno == EINTR) { continue; }
    if (k <= 0) { break; }
    got += (std::size_t)k;
  }
  if (got < (std::size_t)(at - a0) + n) {
    fell_back_(t, "fell short");
    return t.data + off;
  }
  return b + (at - a0);
}

bool
GgufReader::copy(const GgufFile::Tensor& t, std::uint8_t* dst,
                 std::size_t want)
{
  const std::size_t n = want != 0 ? want : (std::size_t)t.nbytes;
  const std::size_t pieces = (n + kPiece - 1) / kPiece;
  if (pieces == 0) { return true; }
  dispatch_apply(pieces, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                 ^(std::size_t i) {
    const std::size_t lo = i * kPiece, len = std::min(kPiece, n - lo);
    Lease lease(*this);
    const std::uint8_t* src = read(t, lo, len, lease);
    std::memcpy(dst + lo, src, len);
  });
  // a copy's burst of workers leaves no more than a few buffers behind,
  // whether or not the converter's countdown ever reaches its end
  trim(kShedIdle);
  return true;
}

const std::uint8_t*
GgufReader::whole(const GgufFile::Tensor& t,
                  const std::vector<std::string>& keep)
{
  for (const Held& h : _held) {
    if (h.name == t.name) { return h.bytes.data() + h.at; }
  }
  // Another request's tensors go first: at most one request's held.
  _held.erase(std::remove_if(_held.begin(), _held.end(),
                             [&](const Held& h) {
                               return std::find(keep.begin(), keep.end(),
                                                h.name) == keep.end();
                             }),
              _held.end());
  const int fd = t.file >= 0 && (std::size_t)t.file < _fd.size()
                     ? _fd[(std::size_t)t.file]
                     : -1;
  if (fd < 0) {
    fell_back_(t, "has no descriptor");
    return t.data;
  }
  const std::uint64_t at = t.file_offset;
  const std::uint64_t a0 = at & ~(kGrid - 1);
  const std::size_t len =
      (std::size_t)(((at + t.nbytes - a0) + kGrid - 1) & ~(kGrid - 1));
  Held h;
  h.name = t.name;
  h.at = (std::size_t)(at - a0);
  std::uint8_t* b = h.bytes.reserve(len);
  if (b == nullptr) {
    fell_back_(t, "had no staging");
    return t.data;
  }
  // In pieces read at once, each straight into its place: the staging and
  // the file's offsets on the grid alike.
  const std::size_t pieces = (len + kPiece - 1) / kPiece;
  const std::size_t need = h.at + (std::size_t)t.nbytes;
  std::atomic<bool> short_read{false};
  std::atomic<bool>* sr = &short_read;
  dispatch_apply(pieces, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                 ^(std::size_t i) {
    const std::size_t lo = i * kPiece;
    const std::size_t want = std::min(kPiece, len - lo);
    std::size_t got = 0;
    while (got < want) {
      const ssize_t k =
          ::pread(fd, b + lo + got, want - got, (off_t)(a0 + lo + got));
      if (k < 0 && errno == EINTR) { continue; }
      if (k <= 0) { break; }
      got += (std::size_t)k;
    }
    // short only where the bytes it held were needed (the file's end)
    if (lo + got < std::min(lo + want, need)) { sr->store(true); }
  });
  if (short_read.load()) {
    fell_back_(t, "fell short");
    return t.data;
  }
  _held.push_back(std::move(h));
  return _held.back().bytes.data() + _held.back().at;
}

void
GgufReader::drop()
{
  _held.clear();
}

}  // namespace vpipe::genai
