// metal-qwen-hc.cc -- Qwen3.8-Flash-Next (model_type qwen4_exp) on
// MetalQwenModel: the Qwen3.5-MoE backbone (gated-DeltaNet + gated full
// attention, 512 routed experts) with three things the Qwen3.5 code has
// none of. Reference: transformers' models/qwen4_exp.
//
// HYPER-CONNECTIONS. No pre-norms and no residual adds: the residual is
// hc_count streams of hidden ([rows, S*H]), the embedding copied into each.
// Every sublayer reads a learned mix of the normed streams and writes its
// output into each stream at a learned injection weight
// (Qwen4ExpTextGatedResidual; kernels in qwen4_hc.metal); a final mixer
// (the same block without injection) collapses the streams for the head,
// and there is no final norm.
//
// THE N-GRAM PLE (one linear layer). Each token's 2- and 3-gram (over an
// EOS-delimited history) is hashed into 16 heads of ~20M-row prime tables
// -- a 51B-parameter embedding, 38 GB at 5 bits -- whose rows are READ BY
// ROW from the checkpoint's shards through the page cache (ple_embed_):
// the table never resides. Projected to one key per stream and a shared
// value, gated by each stream's activations, plus a dilated depthwise conv
// over time whose history rides in the layer's own conv state.
//
// THE QSA INDEXER (full layers): each query attends only the top 512
// blocks of 4 keys. Attention is dense while a query sees at most budget +
// ratio - 1 = 2051 tokens, which is what this file runs; past that the
// output departs from the reference (warned once).
//
// The checkpoint's non-expert projections come in several widths and
// groups; every one is re-encoded to w8 at load, at group 64 -- or 32
// where a pack uses group 32 (Config::hc_group) -- losslessly: an affine
// code fits a byte, and a group of 64 or 128 is groups of 32 or 64 with
// the same scale. So the backbone runs the uniform-w8 kernels; a module a
// pack left unquantized runs dense. The router is dense (oQ5e) or w8 (MLX's
// packs); the routed experts stay at their stored width and group (4, 5, 6
// or 8 bits, group 32 or 64: expert_fns_); the zero-centred norms keep 1
// + w in f32, as the reference forms it.

#include "generative-models/qwen3/metal-qwen-model.h"
#include "generative-models/qwen3/copy-index.h"
#include "apple-silicon/metal-compute/wire-on-alloc.h"
#include "generative-models/shared/ggml-blocks.h"
#include "generative-models/shared/gguf-qwen4exp.h"
#include "generative-models/gpu-host-handshake.h"
#include "generative-models/shared/dflash-drafter.h"
#include "generative-models/shared/i8-gemm.h"
#include "generative-models/shared/stream-sizing.h"

#include "generative-models/llama3/metal-llama-weights.h"
#include "generative-models/model-loader.h"
#include "generative-models/moe-expert-cache.h"
#include "generative-models/safetensors-ranges.h"
#include "generative-models/weight-set.h"
#include "apple-silicon/metal-compute/command-stream.h"
#include "apple-silicon/metal-compute/compute-encoder.h"
#include "apple-silicon/metal-compute/metal-compute.h"
#include "common/vpipe-format.h"
#include "interfaces/session-context-intf.h"

#include <array>
#include <optional>
#include <dispatch/dispatch.h>
#include <Metal/Metal.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <thread>

namespace vpipe::genai {

using metal_compute::ComputeEncoder;
using metal_compute::SharedBuffer;

namespace {

// From this K a w8 projection of 1-8 rows takes the split-K GEMV: the
// mixers' 10240 (qmv 27-37 us there, split 4-8). At 6144 and below the
// qmv already runs at the memory's pace and split-K is slower.
constexpr int kHcSplitK = 8192;

float
bf16_f32_(std::uint16_t b)
{
  const std::uint32_t u = (std::uint32_t)b << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

std::uint16_t
f32_bf16_(float f)
{
  std::uint32_t b;
  std::memcpy(&b, &f, 4);
  b += 0x7fffu + ((b >> 16) & 1u);
  return (std::uint16_t)(b >> 16);
}

std::uint16_t
f32_elt_(float f, bool bf16)
{
  if (bf16) { return f32_bf16_(f); }
  const _Float16 h = (_Float16)f;
  std::uint16_t u;
  std::memcpy(&u, &h, 2);
  return u;
}

float
elt_f32_(std::uint16_t u, bool bf16)
{
  if (bf16) { return bf16_f32_(u); }
  _Float16 h;
  std::memcpy(&h, &u, 2);
  return (float)h;
}

// A stored 16- or 32-bit float at `p` (index i) as f32.
float
stored_f32_(const void* p, std::size_t i, const std::string& dtype)
{
  if (dtype == "F32") {
    float f;
    std::memcpy(&f, static_cast<const std::uint8_t*>(p) + i * 4, 4);
    return f;
  }
  std::uint16_t u;
  std::memcpy(&u, static_cast<const std::uint8_t*>(p) + i * 2, 2);
  if (dtype == "BF16") { return bf16_f32_(u); }
  _Float16 h;
  std::memcpy(&h, &u, 2);
  return (float)h;
}

// Run f(lo, hi) over [0, n) in up to 16 chunks on the system's worker
// pool. A decode step's 16 n-gram rows are 48 small reads from the drive;
// one after another (rows under 64 ran on the caller) they took 1.3-3 ms
// of every token before its GPU work began, the drive answering one at a
// time. In flight together they take one read's time or so. (It spawned
// eight threads a call above that: GCD's pool is already running.)
template <typename F>
void
parallel_rows_(std::size_t n, F&& f, std::size_t max_chunks = 16)
{
  if (n < 2) { f((std::size_t)0, n); return; }
  struct Ctx {
    F*          f;
    std::size_t n, chunks;
  } ctx{&f, n, std::min<std::size_t>(n, max_chunks)};
  dispatch_apply_f(ctx.chunks,
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   &ctx, [](void* p, std::size_t i) {
                     const Ctx& c = *static_cast<const Ctx*>(p);
                     const std::size_t lo = i * c.n / c.chunks;
                     const std::size_t hi = (i + 1) * c.n / c.chunks;
                     if (lo < hi) { (*c.f)(lo, hi); }
                   });
}

// f(lo, hi) over [0, n) for READS: a batch past a few thousand on 64
// threads of its own (the drive answers more small reads the more are in
// flight -- MEASURED on the M4 Pro, random 4 KB uncached reads 187K a
// second at 16 in flight, 316K at 64 -- and GCD runs a core's worth),
// else parallel_rows_.
template <typename F>
void
parallel_reads_(std::size_t n, F&& f)
{
  constexpr std::size_t kThreads = 64, kChunk = 64;
  if (n < 4096) {
    parallel_rows_(n, [&](std::size_t lo, std::size_t hi) { f(lo, hi); },
                   64);
    return;
  }
  std::atomic<std::size_t> next{0};
  auto work = [&] {
    for (;;) {
      const std::size_t lo = next.fetch_add(kChunk);
      if (lo >= n) { return; }
      f(lo, std::min(n, lo + kChunk));
    }
  };
  std::vector<std::thread> th;
  th.reserve(kThreads - 1);
  for (std::size_t t = 1; t < kThreads; ++t) { th.emplace_back(work); }
  work();
  for (std::thread& t : th) { t.join(); }
}

// Code j of an MLX affine row of `bits`-wide codes: a little-endian bit
// stream, code j at bits [bits * j, bits * j + bits).
inline unsigned
code_at_(const std::uint8_t* row, int bits, int j, std::size_t row_bytes)
{
  const std::size_t bit = (std::size_t)bits * (std::size_t)j;
  const std::size_t byte = bit >> 3;
  unsigned v = row[byte];
  if (byte + 1 < row_bytes) { v |= (unsigned)row[byte + 1] << 8; }
  return (v >> (bit & 7)) & ((1u << bits) - 1u);
}

}  // namespace

// ---- Loading ----------------------------------------------------------

// VPIPE_LOAD_PROFILE: the HC load's host work, summed over its workers.
std::atomic<std::int64_t> g_hc_load_ns[2] = {};   // interleave, re-encode

// A load worker's reused destinations for bytes it reads only to
// transform (the routed experts' gate and up stacks, interleaved into the
// kept stack): faulted in once a worker, not once a layer. FIRST-TOUCHING
// FRESH MEMORY IS WHAT A LOAD WAITS ON, and the VM does not scale it
// across threads: MEASURED on an M5 Ultra, an MLX 4-bit Qwen4 load read
// its 19 GB of layers at ~10 GB/s where the same reads into memory
// already touched ran 12.6-13.2 -- its 11.6 GB of gate / up stacks were
// read into fresh buffers, interleaved into fresh buffers, freed. Freed
// with the thread, and by hc_load_scratch_release() on the loading one.
thread_local SharedBuffer t_hc_scratch[6];

void
hc_load_scratch_release()
{
  for (SharedBuffer& b : t_hc_scratch) { b = {}; }
}

std::string
hc_load_profile_take()
{
  const double il = g_hc_load_ns[0].exchange(0) / 1e6;
  const double rc = g_hc_load_ns[1].exchange(0) / 1e6;
  return fmt("interleaving {:.1f} ms, re-encoding {:.1f} ms", il, rc)();
}

namespace {

struct HcLoadTimer {
  int k;
  std::chrono::steady_clock::time_point t0 =
      std::chrono::steady_clock::now();
  explicit HcLoadTimer(int k_) : k(k_) {}
  ~HcLoadTimer()
  {
    g_hc_load_ns[k] += std::chrono::duration_cast<std::chrono::nanoseconds>(
                           std::chrono::steady_clock::now() - t0)
                           .count();
  }
};

// A QSA batch's rows: as many as its block scores and picks keep within
// kQsaScratch (each row [blocks + width + 1] int32 / f32), 256 to 2048.
// One batch a 2048-row piece where they fit: its score, select and
// attention went eight 256-row dispatches a layer (~11 ms on an M5 Ultra,
// a whole piece's 8.1).
constexpr std::size_t kQsaScratch = 64u << 20;
inline int qsa_batch_rows_(std::int64_t ctx_tokens, int ratio, int sel_w)
{
  const std::size_t per = 4 * ((std::size_t)std::max<std::int64_t>(
                                   ctx_tokens, 0) / std::max(ratio, 1) +
                               (std::size_t)sel_w + 1);
  return (int)std::clamp<std::size_t>(kQsaScratch / per, 256, 2048);
}

struct HcLoad {
  WeightSet& ws;
  const MetalLlamaWeights& src;
  metal_compute::MetalCompute* mc;
  bool bf16;
  std::string* err;
  int G = 64;     // the group affine projections are re-encoded at
  // What a zero-centred norm's stored weight is offset by (1: the
  // reference's 1 + w; 0: a pack that stores 1 + w already --
  // MetalQwenModel::hc_norm_add_).
  float norm_add = 1.0f;

  bool fail(std::string m) const {
    if (err != nullptr && err->empty()) { *err = std::move(m); }
    return false;
  }

  SharedBuffer raw(const std::string& name) const {
    return ws.read(name, mc, WeightSet::Residency::Copied);
  }
  // ...read only to be transformed and freed: not wired as it loads
  // (WireOnAlloc::Pause) -- a zero-fill and an mlock for nothing.
  SharedBuffer raw_tmp(const std::string& name) const {
    metal_compute::WireOnAlloc::Pause tmp;
    return raw(name);
  }
  // Two stacks [E, rows, rowb] (gate and up) interleaved by row into
  // `out`, READ A RUN OF EXPERTS AT A TIME into this thread's scratch
  // slots 0 / 1 (kRun bytes a stack, at least one expert): a worker holds
  // two runs, not two whole stacks -- four workers each holding a w8
  // pack's two 268 MB stacks had put a load ~1 GB past what it then held.
  // False, nothing promised of `out`, where a range cannot be read
  // straight (not a plain safetensors tensor): read it whole then.
  bool interleave_read(const std::string& a, const std::string& b,
                       SharedBuffer& out, std::size_t E, std::size_t rows,
                       std::size_t rowb) const {
    constexpr std::size_t kRun = std::size_t{32} << 20;
    const auto* ta = src.info(a);
    const auto* tb = src.info(b);
    const std::size_t slab = rows * rowb;
    if (ta == nullptr || tb == nullptr || slab == 0 ||
        ta->nbytes != E * slab || tb->nbytes != E * slab ||
        out.byte_size() < 2 * E * slab) {
      return false;
    }
    const std::size_t per = std::max<std::size_t>(1, kRun / slab);
    const std::size_t cap = std::min(per, E) * slab;
    for (int k = 0; k < 2; ++k) {
      SharedBuffer& sc = t_hc_scratch[k];
      if (sc.empty() || sc.byte_size() < cap) {
        metal_compute::WireOnAlloc::Pause tmp;
        sc = {};
        sc = mc->make_shared_buffer(cap);
        if (sc.empty()) { return false; }
      }
    }
    auto* po = static_cast<std::uint8_t*>(out.contents());
    for (std::size_t e0 = 0; e0 < E; e0 += per) {
      const std::size_t n = std::min(per, E - e0);
      if (!src.pread_range_into(a, e0 * slab, n * slab,
                                t_hc_scratch[0].contents()) ||
          !src.pread_range_into(b, e0 * slab, n * slab,
                                t_hc_scratch[1].contents())) {
        return false;
      }
      interleave(static_cast<const std::uint8_t*>(
                     t_hc_scratch[0].contents()),
                 static_cast<const std::uint8_t*>(
                     t_hc_scratch[1].contents()),
                 po + e0 * 2 * slab, n, rows, rowb);
    }
    return true;
  }

  // ...or into this thread's scratch slot k (t_hc_scratch: grown to fit,
  // unwired, reused by the next layer), as stored -- or in the compute
  // dtype where `elt` and they differ, which takes a temporary as elt()
  // does. `keep` holds that temporary; the bytes are at the pointer.
  // VPIPE_QWEN_LOAD_SCRATCH=0 reads every one into a temporary (an A/B).
  const SharedBuffer* scratch(const std::string& name, int k, bool as_elt,
                              SharedBuffer& keep) const {
    static const bool kOn = [] {
      const char* e = std::getenv("VPIPE_QWEN_LOAD_SCRATCH");
      return e == nullptr || std::atoi(e) != 0;
    }();
    const auto* ti = src.info(name);
    if (ti == nullptr) { return nullptr; }
    const bool same = !as_elt || (ti->dtype == "BF16" && bf16) ||
                      (ti->dtype == "F16" && !bf16);
    if (kOn && same && k >= 0 && k < 6) {
      SharedBuffer& s = t_hc_scratch[k];
      if (s.empty() || s.byte_size() < ti->nbytes) {
        metal_compute::WireOnAlloc::Pause tmp;
        s = {};
        s = mc->make_shared_buffer(ti->nbytes);
      }
      if (!s.empty() && src.pread_into(name, s.contents(), s.byte_size())) {
        return &s;
      }
    }
    keep = as_elt ? [&] {
      metal_compute::WireOnAlloc::Pause tmp;
      return elt(name);
    }() : raw_tmp(name);
    return keep.empty() ? nullptr : &keep;
  }

  // The compute dtype, from a stored 16/32-bit tensor.
  SharedBuffer elt(const std::string& name) const {
    const auto* ti = src.info(name);
    if (ti == nullptr) { return {}; }
    if ((ti->dtype == "BF16" && bf16) || (ti->dtype == "F16" && !bf16)) {
      return raw(name);
    }
    SharedBuffer r = raw_tmp(name);
    if (r.empty()) { return {}; }
    const std::size_t n = ti->dtype == "F32" ? ti->nbytes / 4 : ti->nbytes / 2;
    SharedBuffer o = mc->make_shared_buffer(n * 2);
    auto* d = static_cast<std::uint16_t*>(o.contents());
    for (std::size_t i = 0; i < n; ++i) {
      d[i] = f32_elt_(stored_f32_(r.contents(), i, ti->dtype), bf16);
    }
    return o;
  }

  SharedBuffer f32(const std::string& name, float add = 0.0f) const {
    const auto* ti = src.info(name);
    if (ti == nullptr) { return {}; }
    SharedBuffer r = raw_tmp(name);
    if (r.empty()) { return {}; }
    const std::size_t n = ti->dtype == "F32" ? ti->nbytes / 4 : ti->nbytes / 2;
    SharedBuffer o = mc->make_shared_buffer(n * 4);
    auto* d = static_cast<float*>(o.contents());
    for (std::size_t i = 0; i < n; ++i) {
      d[i] = stored_f32_(r.contents(), i, ti->dtype) + add;
    }
    return o;
  }

  // A zero-centred norm as the reference applies it: 1 + w, in f32.
  SharedBuffer norm1(const std::string& name) const {
    return f32(name, norm_add);
  }

  // The projection `base` with input width K, as the forward runs it. An
  // AFFINE one (weight / scales / biases) is RE-ENCODED to w8 at the
  // model's group G: codes one byte each, scales and biases a group of G
  // (a stored group that is a multiple of G repeats its pair). Lossless for
  // every width up to 8 and every group G divides. A module the pack left
  // UNQUANTIZED (a weight and no scales) comes back in the compute dtype
  // with `s` and `b` empty, which `mm` runs dense.
  bool w8(const std::string& base, int K, SharedBuffer& w, SharedBuffer& s,
          SharedBuffer& b, int* rows = nullptr) const {
    const auto* wi = src.info(base + ".weight");
    const auto* si = src.info(base + ".scales");
    const auto* bi = src.info(base + ".biases");
    if (wi != nullptr && si == nullptr && bi == nullptr &&
        wi->shape.size() == 2 && wi->shape[1] == K &&
        wi->dtype != "U32") {
      if (rows != nullptr) { *rows = (int)wi->shape[0]; }
      w = elt(base + ".weight");
      s = {};
      b = {};
      return !w.empty() || fail(base + ": did not read");
    }
    if (wi == nullptr || si == nullptr || bi == nullptr ||
        wi->shape.size() != 2 || si->shape.size() != 2 || K <= 0) {
      return fail(base + ": not an affine projection");
    }
    const std::int64_t N = wi->shape[0];
    const std::int64_t cols = wi->shape[1], Gn = si->shape[1];
    if ((cols * 32) % K != 0 || K % Gn != 0) {
      return fail(fmt("{}: [{}, {}] codes do not fit {} inputs", base, N,
                      cols, K)());
    }
    const int bits = (int)(cols * 32 / K), group = (int)(K / Gn);
    if (bits < 2 || bits > 8 || group % G != 0 || K % G != 0) {
      return fail(fmt("{}: {}-bit group {} cannot be re-encoded to w8 at "
                      "group {}", base, bits, group, G)());
    }
    if (rows != nullptr) { *rows = (int)N; }
    // the codes kept as read at 8 bits; the rest re-encoded, then freed
    SharedBuffer rw = bits == 8 ? raw(base + ".weight")
                                : raw_tmp(base + ".weight");
    SharedBuffer rs = raw_tmp(base + ".scales");
    SharedBuffer rb = raw_tmp(base + ".biases");
    if (rw.empty() || rs.empty() || rb.empty()) {
      return fail(base + ": did not read");
    }
    HcLoadTimer tm(1);
    const int rep = group / G;
    const std::size_t gn = (std::size_t)K / G;
    s = mc->make_shared_buffer((std::size_t)N * gn * 2);
    b = mc->make_shared_buffer((std::size_t)N * gn * 2);
    auto* sd = static_cast<std::uint16_t*>(s.contents());
    auto* bd = static_cast<std::uint16_t*>(b.contents());
    for (std::int64_t r = 0; r < N; ++r) {
      for (std::size_t g = 0; g < gn; ++g) {
        const std::size_t src_i = (std::size_t)r * (std::size_t)Gn + g / rep;
        sd[(std::size_t)r * gn + g] =
            f32_elt_(stored_f32_(rs.contents(), src_i, si->dtype), bf16);
        bd[(std::size_t)r * gn + g] =
            f32_elt_(stored_f32_(rb.contents(), src_i, bi->dtype), bf16);
      }
    }
    if (bits == 8) {
      w = std::move(rw);
      return true;
    }
    w = mc->make_shared_buffer((std::size_t)N * (std::size_t)K);
    const auto* in = static_cast<const std::uint8_t*>(rw.contents());
    auto* out = static_cast<std::uint8_t*>(w.contents());
    const std::size_t rb_in = (std::size_t)cols * 4;
    parallel_rows_((std::size_t)N, [&](std::size_t lo, std::size_t hi) {
      for (std::size_t r = lo; r < hi; ++r) {
        const std::uint8_t* row = in + r * rb_in;
        std::uint8_t* o = out + r * (std::size_t)K;
        for (int j = 0; j < K; ++j) {
          o[j] = (std::uint8_t)code_at_(row, bits, j, rb_in);
        }
      }
    });
    return true;
  }

  // A w8 [rows, K] projection at group G dequantized into the compute
  // dtype: scale * q + bias in f32, rounded once -- what the reference's
  // bf16 run holds for an affine weight.
  SharedBuffer dense_of(const SharedBuffer& w, const SharedBuffer& s,
                        const SharedBuffer& b, int rows, int K) const {
    SharedBuffer o = mc->make_shared_buffer((std::size_t)rows * K * 2);
    const auto* q = static_cast<const std::uint8_t*>(w.contents());
    const auto* sp = static_cast<const std::uint16_t*>(s.contents());
    const auto* bp = static_cast<const std::uint16_t*>(b.contents());
    auto* d = static_cast<std::uint16_t*>(o.contents());
    const std::size_t gn = (std::size_t)K / G;
    for (std::size_t r = 0; r < (std::size_t)rows; ++r) {
      for (std::size_t j = 0; j < (std::size_t)K; ++j) {
        const std::size_t g = r * gn + j / G;
        const float v = elt_f32_(sp[g], bf16) * (float)q[r * K + j] +
                        elt_f32_(bp[g], bf16);
        d[r * K + j] = f32_elt_(v, bf16);
      }
    }
    return o;
  }

  // Several projections sharing input K, row-concatenated: w8 at group G
  // where every one is affine, the compute dtype where every one is dense,
  // and dense -- the affine ones dequantized -- where a pack mixes the two.
  bool fused(const std::vector<std::string>& bases, int K, SharedBuffer& w,
             SharedBuffer& s, SharedBuffer& b) const {
    std::vector<SharedBuffer> ws_, ss_, bs_;
    std::vector<int> rows_;
    bool any_dense = false, any_affine = false;
    // several pieces are concatenated below and freed: not wired
    std::optional<metal_compute::WireOnAlloc::Pause> tmp;
    if (bases.size() > 1) { tmp.emplace(); }
    for (const auto& nm : bases) {
      SharedBuffer a, c, d;
      int r = 0;
      if (!w8(nm, K, a, c, d, &r)) { return false; }
      (c.empty() ? any_dense : any_affine) = true;
      ws_.push_back(std::move(a));
      ss_.push_back(std::move(c));
      bs_.push_back(std::move(d));
      rows_.push_back(r);
    }
    if (any_dense && any_affine) {
      for (std::size_t i = 0; i < ws_.size(); ++i) {
        if (ss_[i].empty()) { continue; }
        ws_[i] = dense_of(ws_[i], ss_[i], bs_[i], rows_[i], K);
        ss_[i] = {};
        bs_[i] = {};
      }
    }
    std::size_t nw = 0, ng = 0;
    for (std::size_t i = 0; i < ws_.size(); ++i) {
      nw += ws_[i].byte_size();
      ng += ss_[i].byte_size();
    }
    tmp.reset();   // the products are kept
    w = mc->make_shared_buffer(nw);
    if (ng > 0) {
      s = mc->make_shared_buffer(ng);
      b = mc->make_shared_buffer(ng);
    } else {
      s = {};
      b = {};
    }
    std::size_t ow = 0, og = 0;
    for (std::size_t i = 0; i < ws_.size(); ++i) {
      std::memcpy((std::uint8_t*)w.contents() + ow, ws_[i].contents(),
                  ws_[i].byte_size());
      ow += ws_[i].byte_size();
      if (ng == 0) { continue; }
      std::memcpy((std::uint8_t*)s.contents() + og, ss_[i].contents(),
                  ss_[i].byte_size());
      std::memcpy((std::uint8_t*)b.contents() + og, bs_[i].contents(),
                  bs_[i].byte_size());
      og += ss_[i].byte_size();
    }
    return true;
  }

  // Projections a 4-bit group-64 pack keeps AS STORED (every one of
  // `bases` 4-bit at 64: MetalQwenModel::hc_w4_set_), row-concatenated:
  // the pack's code words, scales and biases in the compute dtype -- what
  // affine_qmv_w4g64 and its twins read.
  bool fused4(const std::vector<std::string>& bases, int K, SharedBuffer& w,
              SharedBuffer& s, SharedBuffer& b) const {
    std::vector<SharedBuffer> ws_, ss_, bs_;
    std::size_t nw = 0, ng = 0;
    // several pieces are concatenated below and freed: not wired
    std::optional<metal_compute::WireOnAlloc::Pause> tmp;
    if (bases.size() > 1) { tmp.emplace(); }
    for (const auto& nm : bases) {
      const auto* si = src.info(nm + ".scales");
      const auto* bi = src.info(nm + ".biases");
      SharedBuffer rw = raw(nm + ".weight");
      SharedBuffer rs = raw_tmp(nm + ".scales");
      SharedBuffer rb = raw_tmp(nm + ".biases");
      if (si == nullptr || bi == nullptr || rw.empty() || rs.empty() ||
          rb.empty()) {
        return fail(nm + ": did not read");
      }
      const std::size_t n = (std::size_t)si->shape[0] * si->shape[1];
      SharedBuffer cs = mc->make_shared_buffer(n * 2);
      SharedBuffer cb = mc->make_shared_buffer(n * 2);
      auto* sd = static_cast<std::uint16_t*>(cs.contents());
      auto* bd = static_cast<std::uint16_t*>(cb.contents());
      for (std::size_t i = 0; i < n; ++i) {
        sd[i] = f32_elt_(stored_f32_(rs.contents(), i, si->dtype), bf16);
        bd[i] = f32_elt_(stored_f32_(rb.contents(), i, bi->dtype), bf16);
      }
      nw += rw.byte_size();
      ng += n * 2;
      ws_.push_back(std::move(rw));
      ss_.push_back(std::move(cs));
      bs_.push_back(std::move(cb));
    }
    (void)K;
    if (ws_.size() == 1) {
      w = std::move(ws_[0]);
      s = std::move(ss_[0]);
      b = std::move(bs_[0]);
      return true;
    }
    tmp.reset();   // the products are kept
    w = mc->make_shared_buffer(nw);
    s = mc->make_shared_buffer(ng);
    b = mc->make_shared_buffer(ng);
    std::size_t ow = 0, og = 0;
    for (std::size_t i = 0; i < ws_.size(); ++i) {
      std::memcpy((std::uint8_t*)w.contents() + ow, ws_[i].contents(),
                  ws_[i].byte_size());
      ow += ws_[i].byte_size();
      std::memcpy((std::uint8_t*)s.contents() + og, ss_[i].contents(),
                  ss_[i].byte_size());
      std::memcpy((std::uint8_t*)b.contents() + og, bs_[i].contents(),
                  bs_[i].byte_size());
      og += ss_[i].byte_size();
    }
    return true;
  }

  // Two [rows, K] projections interleaved by row (row 2g = a's g, 2g + 1 =
  // b's g), as the fused SwiGLU kernels read gate|up. `wrow` / `grow` are
  // a row's code / scale bytes; `stacks` experts one after the other.
  static void interleave(const SharedBuffer& a, const SharedBuffer& b,
                         SharedBuffer& out, std::size_t stacks,
                         std::size_t rows, std::size_t rowb) {
    interleave(static_cast<const std::uint8_t*>(a.contents()),
               static_cast<const std::uint8_t*>(b.contents()),
               static_cast<std::uint8_t*>(out.contents()), stacks, rows,
               rowb);
  }
  static void interleave(const std::uint8_t* pa, const std::uint8_t* pb,
                         std::uint8_t* po, std::size_t stacks,
                         std::size_t rows, std::size_t rowb) {
    HcLoadTimer tm(0);
    for (std::size_t e = 0; e < stacks; ++e) {
      const std::size_t ib = e * rows * rowb, ob = e * 2 * rows * rowb;
      for (std::size_t g = 0; g < rows; ++g) {
        std::memcpy(po + ob + (2 * g) * rowb, pa + ib + g * rowb, rowb);
        std::memcpy(po + ob + (2 * g + 1) * rowb, pb + ib + g * rowb, rowb);
      }
    }
  }

  // (A template: the block type is the model's private HcBlock, named at
  // the call site, which has the access.)
  template <typename Block>
  bool hc_block(const std::string& p, int S, int H, int R, bool inject,
                Block& o) const {
    o.norm = norm1(p + "hc_norm.weight");
    if (o.norm.empty()) { return fail(p + "hc_norm: missing"); }
    // down and inject read the same normed streams: one matrix -- already
    // one in MLX's packs of Qwen4 (input_mix_weight_down's R + S rows, the
    // inject rows after the down rows, and no block_inject_weight).
    const auto* di = src.info(p + "input_mix_weight_down.weight");
    const bool one = inject &&
                     src.info(p + "block_inject_weight.weight") == nullptr &&
                     di != nullptr && !di->shape.empty() &&
                     di->shape[0] == R + S;
    const bool ok = inject && !one
        ? fused({p + "input_mix_weight_down", p + "block_inject_weight"},
                S * H, o.dw, o.ds, o.db)
        : w8(p + "input_mix_weight_down", S * H, o.dw, o.ds, o.db);
    if (!ok || !w8(p + "input_mix_weight_up", R, o.uw, o.us, o.ub)) {
      return false;
    }
    o.inject = inject;
    return true;
  }
};

}  // namespace

bool
MetalQwenModel::build_layer_hc_(int L, std::string* err)
{
  const Config& c = _cfg;
  return build_hc_layer_(
      c.weight_prefix + c.model_seg + "layers." + std::to_string(L) + ".",
      c.layer_is_full(L), _layers[(std::size_t)L], err);
}

bool
MetalQwenModel::build_hc_layer_(const std::string& p, bool full, Layer& ly,
                                std::string* err)
{
  const Config& c = _cfg;
  const int H = c.hidden, S = c.hc_count, R = c.hc_lowrank;
  HcLoad ld{*_ws, _ws->src(), _mc, c.use_bf16, err, c.hc_group};
  ld.norm_add = hc_norm_add_();
  ly.is_full = full;
  if (!ld.hc_block(p + "attn_hyper_connection.", S, H, R, true, ly.hc_attn) ||
      !ld.hc_block(p + "mlp_hyper_connection.", S, H, R, true, ly.hc_mlp)) {
    return false;
  }
  // The projections only the generic GEMV runs (`mm`): a 4-bit group-64
  // pack's kept as stored (hc_w4_set_), else w8 at the group.
  auto proj = [&](const std::vector<std::string>& bases, int K,
                  SharedBuffer& w, SharedBuffer& s, SharedBuffer& b) {
    if (hc_w4_set_(_ws->src(), bases, K, c.hc_group)) {
      ly.hc_p4 = true;
      return ld.fused4(bases, K, w, s, b);
    }
    return bases.size() == 1 ? ld.w8(bases[0], K, w, s, b)
                             : ld.fused(bases, K, w, s, b);
  };
  if (ly.is_full) {
    if (!proj({p + "self_attn.q_proj", p + "self_attn.k_proj",
               p + "self_attn.v_proj"}, H, ly.qw, ly.qs, ly.qb) ||
        !proj({p + "self_attn.o_proj"}, c.qd(), ly.ow, ly.os, ly.ob)) {
      return false;
    }
    ly.q_norm = ld.norm1(p + "self_attn.q_norm.weight");
    ly.k_norm = ld.norm1(p + "self_attn.k_norm.weight");
    if (ly.q_norm.empty() || ly.k_norm.empty()) {
      return ld.fail(p + "q/k norm: missing");
    }
    if (c.qsa_heads > 0) {
      if (!proj({p + "self_attn.indexer.index_qk_proj"}, H, ly.ixw,
                ly.ixs, ly.ixb)) {
        return false;
      }
      ly.ix_qn = ld.norm1(p + "self_attn.indexer.q_layernorm.weight");
      ly.ix_kn = ld.norm1(p + "self_attn.indexer.k_layernorm.weight");
    }
  } else {
    if (!proj({p + "linear_attn.in_proj_qkv", p + "linear_attn.in_proj_z",
               p + "linear_attn.in_proj_a", p + "linear_attn.in_proj_b"},
              H, ly.iqw, ly.iqs, ly.iqb) ||
        !proj({p + "linear_attn.out_proj"}, c.value_dim(), ly.gow, ly.gos,
              ly.gob)) {
      return false;
    }
    ly.conv_w = ld.elt(p + "linear_attn.conv1d.weight");   // [Cd, K, 1]
    ly.A_log = ld.f32(p + "linear_attn.A_log");
    ly.dt_bias = ld.f32(p + "linear_attn.dt_bias");
    ly.gdn_norm = ld.elt(p + "linear_attn.norm.weight");   // plain weight
    if (ly.conv_w.empty() || ly.A_log.empty() || ly.dt_bias.empty() ||
        ly.gdn_norm.empty()) {
      return ld.fail(p + "linear_attn: a tensor is missing");
    }
  }
  // MoE. The router: dense where the pack keeps mlp.gate unquantized
  // (oQ5e), else w8 at the model's group (MLX's packs store it 8-bit); the
  // experts at their stored width and group; the shared expert and its
  // gate w8 at the model's group, or dense where the pack left them so
  // (the 4-bit pack's MTP head).
  const int E = c.n_experts, I = c.moe_inner, Sh = c.moe_shared_inner;
  const int G = c.hc_group;
  if (_ws->src().info(p + "mlp.gate.scales") != nullptr) {
    if (!ld.w8(p + "mlp.gate", H, ly.rgw, ly.rgs, ly.rgb)) { return false; }
    ly.r_bits = 8;
  } else {
    ly.rgw = ld.elt(p + "mlp.gate.weight");
    ly.rgs = {};
    ly.rgb = {};
    ly.r_bits = 0;     // dense
    if (ly.rgw.empty()) { return ld.fail(p + "mlp.gate: missing"); }
  }
  // UNQUANTIZED routed experts (Qwen4's release): Hugging Face's stacked
  // tensors read as stored -- experts.gate_up_proj [E, 2I, H], the gate
  // rows then the up rows, and experts.down_proj [E, H, I] -- by the
  // kernels that take the split gate|up (ExpertFns at width 16, group 0).
  // Resident: in the compute dtype. Cached: setup_expert_cache_ reads
  // each expert's two slabs into its slot.
  const std::string xp = p + "mlp.experts.";
  const auto* xgi = _ws->src().info(xp + "gate_up_proj");
  if (xgi != nullptr) {
    const auto* xdi = _ws->src().info(xp + "down_proj");
    auto fl = [](const std::string& d) {
      return d == "BF16" || d == "F16" || d == "F32";
    };
    const std::vector<std::int64_t> gs{E, 2 * (std::int64_t)I, H};
    const std::vector<std::int64_t> ds{E, H, I};
    if (xdi == nullptr || !fl(xgi->dtype) || !fl(xdi->dtype) ||
        std::vector<std::int64_t>(xgi->shape.begin(), xgi->shape.end()) !=
            gs ||
        std::vector<std::int64_t>(xdi->shape.begin(), xdi->shape.end()) !=
            ds) {
      return ld.fail(fmt("{}: unquantized routed experts not stacked as "
                         "gate_up_proj [{}, {}, {}] / down_proj [{}, {}, "
                         "{}] floats", xp, E, 2 * I, H, E, H, I)());
    }
    if (!ensure_expert_fns_(16, 0)) {
      return ld.fail(xp + ": the unquantized expert kernels did not load");
    }
    ly.e_dense = true;
    ly.eg_bits = ly.eu_bits = ly.ed_bits = 16;
    ly.e_group = 0;
    ly.moe_split = false;
    if (!_xstream) {
      ly.eguw = ld.elt(xp + "gate_up_proj");
      ly.edw = ld.elt(xp + "down_proj");
      if (ly.eguw.empty() || ly.edw.empty()) {
        return ld.fail(xp + ": the expert stacks did not read");
      }
    }
  } else {
    const std::string sw = p + "mlp.switch_mlp.";
    const int gb = affine_bits_of_(sw + "gate_proj", H);
    const int ub = affine_bits_of_(sw + "up_proj", H);
    const int db = affine_bits_of_(sw + "down_proj", I);
    const int gg = affine_group_of_(sw + "gate_proj", H);
    const int ug = affine_group_of_(sw + "up_proj", H);
    const int dg = affine_group_of_(sw + "down_proj", I);
    if (gb != ub || gg != ug || gg != dg || !ensure_expert_fns_(gb, gg) ||
        !ensure_expert_fns_(db, dg)) {
      return ld.fail(fmt("{}: routed experts {}/{}/{}-bit, groups {}/{}/{} "
                         "(this build takes 4, 5, 6 or 8 bits at group 32 or "
                         "64, gate and up alike, one group)", sw, gb, ub, db,
                         gg, ug, dg)());
    }
    ly.eg_bits = ly.eu_bits = gb;
    ly.ed_bits = db;
    ly.e_group = gg;
    ly.moe_split = false;
    if (!_xstream) {
      // Resident: gate|up interleaved per expert, as the gathers read it.
      // read to be interleaved below: the codes a run of experts at a
      // time (interleave_read), the scales and biases whole, into this
      // worker's scratch
      const std::size_t wrow = (std::size_t)H * gb / 8;
      const std::size_t grow = (std::size_t)(H / gg) * 2;
      ly.eguw = _mc->make_shared_buffer((std::size_t)E * 2 * I * wrow);
      const bool runs = !ly.eguw.empty() &&
                        ld.interleave_read(sw + "gate_proj.weight",
                                           sw + "up_proj.weight", ly.eguw,
                                           E, I, wrow);
      SharedBuffer t[6];
      const SharedBuffer* gw =
          runs ? &ly.eguw
               : ld.scratch(sw + "gate_proj.weight", 0, false, t[0]);
      const SharedBuffer* uw =
          runs ? &ly.eguw
               : ld.scratch(sw + "up_proj.weight", 1, false, t[1]);
      const SharedBuffer* gs = ld.scratch(sw + "gate_proj.scales", 2, true,
                                          t[2]);
      const SharedBuffer* us = ld.scratch(sw + "up_proj.scales", 3, true,
                                          t[3]);
      const SharedBuffer* gbb = ld.scratch(sw + "gate_proj.biases", 4, true,
                                           t[4]);
      const SharedBuffer* ubb = ld.scratch(sw + "up_proj.biases", 5, true,
                                           t[5]);
      if (gw == nullptr || uw == nullptr || gs == nullptr || us == nullptr ||
          gbb == nullptr || ubb == nullptr) {
        return ld.fail(sw + ": the gate / up stacks did not read");
      }
      ly.egus = _mc->make_shared_buffer((std::size_t)E * 2 * I * grow);
      ly.egub = _mc->make_shared_buffer((std::size_t)E * 2 * I * grow);
      if (!runs) { HcLoad::interleave(*gw, *uw, ly.eguw, E, I, wrow); }
      HcLoad::interleave(*gs, *us, ly.egus, E, I, grow);
      HcLoad::interleave(*gbb, *ubb, ly.egub, E, I, grow);
      ly.edw = ld.raw(sw + "down_proj.weight");
      ly.eds = ld.elt(sw + "down_proj.scales");
      ly.edb = ld.elt(sw + "down_proj.biases");
      if (ly.edw.empty() || ly.eds.empty() || ly.edb.empty()) {
        return ld.fail(sw + "down_proj: did not read");
      }
    }
  }
  {
    // gate | up interleaved by row, as the SwiGLU kernels read it (dense
    // rows when the pack left them unquantized -- both, or the affine one
    // dequantized beside a dense other).
    SharedBuffer gw, gs, gbb, uw, us, ubb;
    // read and converted to be interleaved below, then freed: not wired
    std::optional<metal_compute::WireOnAlloc::Pause> tmp;
    tmp.emplace();
    if (!ld.w8(p + "mlp.shared_expert.gate_proj", H, gw, gs, gbb) ||
        !ld.w8(p + "mlp.shared_expert.up_proj", H, uw, us, ubb)) {
      return false;
    }
    if (gs.empty() != us.empty()) {
      if (!gs.empty()) { gw = ld.dense_of(gw, gs, gbb, Sh, H); }
      if (!us.empty()) { uw = ld.dense_of(uw, us, ubb, Sh, H); }
      gs = {};
      us = {};
      gbb = {};
      ubb = {};
    }
    const bool dense = gs.empty();
    const std::size_t wrow = (std::size_t)H * (dense ? 2 : 1);
    tmp.reset();   // the interleaved products are kept
    ly.sguw = _mc->make_shared_buffer(gw.byte_size() * 2);
    HcLoad::interleave(gw, uw, ly.sguw, 1, Sh, wrow);
    if (dense) {
      ly.sgus = {};
      ly.sgub = {};
    } else {
      const std::size_t grow = (std::size_t)(H / G) * 2;
      ly.sgus = _mc->make_shared_buffer(gs.byte_size() * 2);
      ly.sgub = _mc->make_shared_buffer(gbb.byte_size() * 2);
      HcLoad::interleave(gs, us, ly.sgus, 1, Sh, grow);
      HcLoad::interleave(gbb, ubb, ly.sgub, 1, Sh, grow);
    }
    ly.se_bits = dense ? 0 : 8;
  }
  if (!ld.w8(p + "mlp.shared_expert.down_proj", Sh, ly.sdw, ly.sds,
             ly.sdb) ||
      !ld.w8(p + "mlp.shared_expert_gate", H, ly.segw, ly.segs, ly.segb)) {
    return false;
  }
  ly.sd_bits = ly.sds.empty() ? 0 : 8;
  // The forward reads the shared expert and its gate one way or the other
  // (dense, or w8), the three together.
  if ((ly.se_bits == 0) != (ly.sd_bits == 0) ||
      (ly.se_bits == 0) != ly.segs.empty()) {
    return ld.fail(p + "mlp.shared_expert: its gate | up, down and gate are "
                       "not all quantized or all dense");
  }
  return true;
}

bool
MetalQwenModel::load_hc_mtp_(std::string* err)
{
  const Config& c = _cfg;
  const int H = c.hidden, S = c.hc_count, R = c.hc_lowrank;
  HcLoad ld{*_ws, _ws->src(), _mc, c.use_bf16, err, c.hc_group};
  ld.norm_add = hc_norm_add_();
  auto M = std::make_unique<HcMtp>();
  if (!ld.w8("mtp.fc_embedding", H, M->few, M->fes, M->feb) ||
      !ld.w8("mtp.fc_hidden", H, M->fhw, M->fhs, M->fhb)) {
    return false;
  }
  M->ne = ld.norm1("mtp.pre_fc_norm_embedding.weight");
  M->nh = ld.norm1("mtp.pre_fc_norm_hidden.weight");
  if (M->ne.empty() || M->nh.empty()) {
    return ld.fail("mtp: a pre-fc norm is missing");
  }
  if (!ld.hc_block("mtp.hyper_connection_mixer.", S, H, R, false, M->mix)) {
    return false;
  }
  // The layer: built before the expert cache exists, which then takes its
  // experts as its last layer (or, with every expert resident, here).
  if (!build_hc_layer_("mtp.layers.0.", true, M->ly, err)) { return false; }
  // Its KV: one full layer, and its QSA keys on a pseudo layer as the
  // model's (ContextManager spec as load()'s, without linear layers).
  ContextManager::Spec cs;
  cs.metal = _mc;
  cs.n_layers = c.qsa_heads > 0 ? 2 : 1;
  cs.n_kv_heads = c.n_kv_heads;
  cs.head_dim = c.head_dim;
  cs.max_seq = c.max_seq;
  cs.page_tokens = c.page_tokens;
  cs.max_pages = c.max_pages;
  cs.is_linear_layer.assign((std::size_t)cs.n_layers, false);
  M->ctx = std::make_unique<ContextManager>(cs, nullptr);
  _hc_mtp = std::move(M);
  return true;
}

MetalQwenModel::HcMtp::Seq&
MetalQwenModel::hc_mtp_seq_(ContextId cid, int main_len)
{
  HcMtp& M = *_hc_mtp;
  HcMtp::Seq& q = M.seqs[cid.v];
  if (!q.cid.valid()) {
    q.cid = M.ctx->acquire_root();
    q.main_len = -1;
  }
  if (q.main_len != main_len) {
    // Out of step with the main context (a fresh one, a turn decoded
    // without the head, a rollback): start the head over, empty.
    const int len = M.ctx->seq_len_of(q.cid);
    if (len > 0) { M.ctx->kv_rollback(q.cid, len); }
    q.main_len = -1;
  }
  if (q.pending.empty()) {
    q.pending = _mc->make_shared_buffer(
        (std::size_t)_cfg.hc_count * _cfg.hidden * 2);
  }
  return q;
}

bool
MetalQwenModel::hc_mtp_prime_(ContextId cid, const SharedBuffer& resid,
                              std::span<const std::int32_t> ids,
                              int main_len, std::vector<float>* logits)
{
  const int n = (int)ids.size();
  if (_hc_mtp == nullptr || n <= 0) { return true; }
  const std::size_t row = (std::size_t)_cfg.hc_count * _cfg.hidden * 2;
  HcMtp::Seq& q = hc_mtp_seq_(cid, main_len - n);
  const bool pend = q.main_len >= 0 && main_len - n > 0;
  // The pairs: (the pending residual, ids[0]) when one waits, then (row t,
  // ids[t + 1]); the last row waits in turn.
  const int m = n - 1 + (pend ? 1 : 0);
  if (m > 0) {
    SharedBuffer in = _mc->make_shared_buffer((std::size_t)m * row);
    if (in.empty()) { return false; }
    auto* d = static_cast<std::uint8_t*>(in.contents());
    if (pend) { std::memcpy(d, q.pending.contents(), row); }
    std::memcpy(d + (pend ? row : 0), resid.contents(),
                (std::size_t)(n - 1) * row);
    HcRun r;
    r.mtp_in = &in;
    r.no_head = logits == nullptr;
    if (forward_hc_(q.cid, ids.subspan(pend ? 0 : 1, (std::size_t)m),
                    nullptr, nullptr, nullptr, -1, logits, &r).empty()) {
      q.main_len = -1;
      return false;
    }
  }
  std::memcpy(q.pending.contents(),
              static_cast<const std::uint8_t*>(resid.contents()) +
                  (std::size_t)(n - 1) * row, row);
  q.main_len = main_len;
  return true;
}

std::size_t
MetalQwenModel::hc_forward_bytes(const Config& c, std::size_t n)
{
  if (!c.hc()) { return 0; }
  // forward_hc_'s allocations at `n` rows, element by element: two bytes
  // each but the f32 / int32 ones, marked.
  const std::size_t H = c.hidden, S = c.hc_count, R = c.hc_lowrank;
  const std::size_t SH = S * H, D = c.head_dim, qd = c.qd(), kd = c.kd();
  const std::size_t Nfq = 2 * qd + 2 * kd;
  const std::size_t Cd = c.gdn_conv_dim, vald = c.value_dim();
  const std::size_t Hv = c.gdn_v_heads, Nf = Cd + vald + 2 * Hv;
  const std::size_t E = c.n_experts, K = c.top_k, I = c.moe_inner;
  const std::size_t np = n * K;
  // the grouped tiers' tiles (a steel tile 32 rows, the grouped GEMV's 2;
  // only the GEMV keeps a down-projection buffer of its own)
  const bool grouped = n >= 64, steel = np >= 4 * E;
  const std::size_t maxm = steel ? 32 : 2;
  const std::size_t maxtiles =
      grouped ? (np + maxm - 1) / maxm + std::min(E, np) : 0;
  const std::size_t npad = maxtiles * maxm;
  const std::size_t qW = (std::size_t)(c.qsa_heads + 1) * c.qsa_head_dim;
  std::size_t e2 = 0, e4 = 0;
  e2 += n * (4 * SH + 2 * R + S + 3 * H);         // X, hcn, hcu, resid ...
  e2 += n * (Nfq + 4 * kd + 6 * qd) + 32 * D;     // attention
  e2 += n * (Nf + 3 * vald + 2 * Hv + Cd);        // gated DeltaNet
  if (c.ple_layer >= 0) {
    e2 += n * ((SH + H) + 2 * SH + c.ple_dim);    // the n-gram rows
  }
  e2 += n * (E + 3 * H + c.moe_shared_inner + 1) + np * (1 + I + H);
  e2 += npad * (I + (steel ? 0 : H));             // the grouped GEMMs
  e2 += n * (qW + (std::size_t)c.qsa_heads * c.qsa_head_dim);
  e4 += n * (S + 2 * Hv + 3) + np + 3 * E + 2 * npad + maxtiles;
  e4 += steel ? maxtiles : 0;                     // the NAX twins' items
  e4 += n > 8 ? n * (S * S + S) : 0;              // the fused blocks' (hcp)
  return 2 * e2 + 4 * e4;
}

int
MetalQwenModel::hc_piece_rows(const Config& c)
{
  const std::size_t ram = stream_physical_ram();
  for (const int rows : {8192, 4096}) {
    if (ram == 0 || hc_forward_bytes(c, (std::size_t)rows) <= ram / 12) {
      return rows;
    }
  }
  return 2048;
}

std::size_t
MetalQwenModel::hc_run_bytes(const Config& c, std::int64_t ctx_tokens)
{
  if (!c.hc()) { return 0; }
  // One forward's activations at a prefill piece (hc_piece_rows, or the
  // prompt's rows when fewer), the last row's logits and a sparse batch's
  // QSA picks.
  const std::size_t n = (std::size_t)std::clamp<std::int64_t>(
      ctx_tokens, 1, hc_piece_rows(c));
  const std::size_t D = c.head_dim, Cd = c.gdn_conv_dim;
  const std::size_t Hv = c.gdn_v_heads;
  const std::size_t SH = (std::size_t)c.hc_count * c.hidden;
  const std::size_t ratio = std::max(1, c.qsa_ratio);
  const std::size_t sel_w = (std::size_t)c.qsa_budget + ratio - 1;
  const std::size_t picks =
      (std::size_t)qsa_batch_rows_(ctx_tokens, (int)ratio, (int)sel_w) *
      ((std::size_t)std::max<std::int64_t>(ctx_tokens, 0) / ratio + sel_w +
       1);
  const std::size_t fwd =
      hc_forward_bytes(c, n) + 2 * (std::size_t)c.vocab + 4 * picks;
  // K/V a token: the full layers, the QSA key layers (four full layers a
  // pseudo layer), the MTP head's layer and its key layer.
  int full = 0;
  for (int L = 0; L < c.n_layers; ++L) { full += c.layer_is_full(L); }
  const int qsa = c.qsa_heads > 0 ? (full + 3) / 4 : 0;
  const std::size_t kv_tok =
      (std::size_t)(full + qsa + 1 + (c.qsa_heads > 0 ? 1 : 0)) *
      c.n_kv_heads * D * 2 * 2;
  // A context's recurrent state, every linear layer, in three slots: the
  // SSM in f32, the conv tail (enlarged to carry the PLE's history).
  const std::size_t linear = (std::size_t)(c.n_layers - full);
  std::size_t conv = (std::size_t)(c.gdn_conv_kernel - 1) * Cd * 2;
  if (c.ple_layer >= 0) {
    conv += (std::size_t)(c.ple_conv_kernel - 1) * c.ple_ngram * SH * 2 + 8;
  }
  const std::size_t state =
      linear * (Hv * c.gdn_v_dim * c.gdn_k_dim * 4 + conv) * 3;
  // A decode step's and a verify's rows through the GQA decode set (head
  // dim 256): their partials, a decode row's in the set and a verify's
  // (at most 8 rows) beside it.
  const std::size_t set_rows =
      c.head_dim == 256
          ? (std::size_t)kSetRows * c.n_heads * DecodeGqaAttnSet::kMaxSplit *
                (c.head_dim + 2) * 4
          : 0;
  return fwd + kv_tok * (std::size_t)std::max<std::int64_t>(ctx_tokens, 0) +
         state + set_rows;
}

std::size_t
MetalQwenModel::handshake_bytes(const Config& c)
{
  if (!c.is_moe()) { return 0; }
  // setup_handshake_'s buffers
  const std::size_t np = (std::size_t)kXhsRows * c.top_k;
  const std::size_t na = ((std::size_t)kXhsRows * c.n_experts + 1) / 2;
  return host_handshake::kControlBytes + (np + na + 1) * 4 + (np + 1) * 4 +
         (std::size_t)kXhsRows * c.hidden * 2;
}

std::size_t
MetalQwenModel::i8_prefill_bytes(int rows, std::size_t k_act,
                                 std::size_t n_w, std::size_t k_w,
                                 int i8_tier)
{
  if (i8_tier == 0) {
    return I8GemmContext::forward_bytes_bound(rows, (int)k_act, (int)n_w,
                                              (int)k_w, true);
  }
  // the fast tier's scales at its finest group (256), the token tier's a
  // float a row
  const std::size_t sc =
      i8_tier == 1 ? I8GemmContext::fast_scale_bytes((int)n_w, (int)k_w, 256)
                   : I8GemmContext::fast_scale_bytes(
                         (int)n_w, (int)k_w, I8GemmContext::kTokenGroup);
  return I8GemmContext::forward_bytes_bound(rows, (int)k_act, 0, 0, false) +
         n_w * k_w + sc;
}

std::size_t
MetalQwenModel::hc_i8_bytes(const Config& c, int i8_tier)
{
  if (!c.hc()) { return 0; }
  const std::size_t H = (std::size_t)c.hidden, S = (std::size_t)c.hc_count;
  const std::size_t R = (std::size_t)c.hc_lowrank;
  // [N, K] of every dense projection a prefill runs through the GEMM
  const std::size_t gdn = (std::size_t)c.gdn_conv_dim + c.value_dim() +
                          2 * (std::size_t)c.gdn_v_heads;
  const std::size_t qkv = 2 * (std::size_t)c.qd() + 2 * (std::size_t)c.kd();
  const std::size_t sh = 2 * (std::size_t)c.moe_shared_inner;
  const std::pair<std::size_t, std::size_t> wts[] = {
      {gdn, H}, {qkv, H}, {H, (std::size_t)c.qd()},
      {H, (std::size_t)c.value_dim()}, {sh, H},
      {H, (std::size_t)c.moe_shared_inner}, {R + S, S * H}, {S * H, R},
      {(std::size_t)c.ple_dim * S, H}};
  std::size_t nw = 0, kw = 0;
  for (const auto& [n, k] : wts) {
    if (n * k > nw * kw) {
      nw = n;
      kw = k;
    }
  }
  return i8_prefill_bytes(hc_piece_rows(c), S * H, nw, kw, i8_tier);
}

std::size_t
MetalQwenModel::run_bytes(const Config& c, std::int64_t kv_tokens,
                          int contexts, bool one_pass, bool plain_mlp,
                          bool matrix_cores, std::int64_t prompt_rows,
                          bool dense, bool i8, int i8_tier,
                          int ring_contexts)
{
  const std::size_t ctxs = (std::size_t)std::max(contexts, 1);
  // a context's recurrent state: every linear layer's conv tail (f16) and
  // DeltaNet state (f32)
  // (a looped stack's: every VISIT keeps its own)
  int full = 0;
  const int nv = c.n_visits();
  for (int V = 0; V < nv; ++V) { full += c.layer_is_full(c.visit_layer(V)); }
  const std::size_t linear = (std::size_t)(nv - full);
  const std::size_t Cd = c.gdn_conv_dim;
  const std::size_t state =
      linear * ((std::size_t)std::max(c.gdn_conv_kernel - 1, 0) * Cd * 2 +
                (std::size_t)c.gdn_v_heads * c.gdn_v_dim * c.gdn_k_dim * 4);
  // A cached MoE's step takes the expert cache's handshake (encode_moe_
  // mlp_'s turns), which keeps a context's linear-layer state out of place
  // -- the GDN ring, three slots -- and its control words, mailboxes and
  // a turn's input rows. Booked for every MoE: a resident one takes none,
  // and the plan cannot tell the two apart.
  const std::size_t xhs = handshake_bytes(c);
  if (c.hc()) {
    // its own figure books one context (and its slots)
    // a batched verify's DRAFT TREES (forward_hc_): a tree a verifying
    // context (at most 8), four DeltaNet state snapshots each, and the
    // rows' tables
    const std::size_t trees =
        ring_contexts > 0
            ? (std::size_t)std::min(ring_contexts, 8) * 4 *
                      (std::size_t)c.gdn_v_heads * c.gdn_v_dim *
                      c.gdn_k_dim * 4 +
                  (std::size_t)kHcBatchRows * (17 + 12) * 4
            : 0;
    // Every other context's state; the ring's two more slots only while
    // a context is in a forward -- a cached step's handshake rings its
    // one context, a batched round its contexts (at most kHcBatchRows
    // segments) -- given back to the manager's pool once it waited
    // (gdn_ring_free). ring_contexts < 0: a caller that does not give
    // them back (every context holds its ring); 0: no speculative rounds
    // (the handshake's one).
    const std::size_t rings =
        ring_contexts < 0
            ? ctxs
            : std::min(ctxs, (std::size_t)std::clamp(ring_contexts, 1,
                                                     kHcBatchRows));
    return hc_run_bytes(c, kv_tokens) + xhs + trees +
           (ctxs - 1) * state + (rings - 1) * state * 2 +
           (i8 && matrix_cores ? hc_i8_bytes(c, i8_tier) : 0);
  }
  // the prompt, and the rows a forward takes of it (balanced pieces of at
  // most prefill_piece_())
  const std::int64_t prompt = std::max<std::int64_t>(
      1, std::min<std::int64_t>(prompt_rows > 0 ? prompt_rows : kv_tokens,
                                c.max_seq));
  const std::size_t n = (std::size_t)(
      one_pass ? prompt
               : std::min<std::int64_t>(prompt, prefill_piece_()));
  const std::size_t H = c.hidden, D = c.head_dim, qd = c.qd(), kd = c.kd();
  const std::size_t keyd = c.key_dim(), vald = c.value_dim();
  const std::size_t Hv = c.gdn_v_heads, ffn = c.ffn_inner;
  const std::size_t Nfq = 2 * qd + 2 * kd, Nf = Cd + vald + 2 * Hv;
  // forward_chunk_'s buffers, two bytes an element but the f32 / int32
  // ones (e4)
  std::size_t e2 = 0, e4 = 0;
  e2 += n * (H + Nfq + 2 * kd + 2 * qd + qd + 2 * kd + 2 * qd + H) + 32 * D;
  e2 += n * (Nf + vald + 2 * Hv + Cd + 2 * keyd + vald + 2 * vald);
  e4 += n * 2 * Hv;
  e2 += n * ffn + (std::size_t)c.vocab;            // sg, the logits row
  if (plain_mlp) { e2 += n * ffn; }                // its MLP's up
  if (matrix_cores) {
    e2 += n * 2 * ffn;                             // gate|up
    // the matrix-core prefill attention's K/V, the context gathered from
    // the pool (PrefillGqaAttnSet::encode_nax)
    e2 += 2 * (std::size_t)c.n_kv_heads * (std::size_t)prompt * D;
  }
  if (c.is_moe()) {
    const std::size_t E = c.n_experts, K = c.top_k, I = c.moe_inner;
    const std::size_t np = n * K;
    e2 += n * E + np + np * I + np * H + n * H + n * c.moe_shared_inner +
          n * H + n;
    e4 += np;
    if (n >= 64) {
      // the grouped tiers: steel's 32-row tiles from moe_steel_'s line,
      // the grouped GEMV's 2-row ones (and its sorted down output) below
      const bool steel = np >= 4 * E;
      const std::size_t M = steel ? 32 : 2;
      const std::size_t tiles = (np + M - 1) / M + std::min(E, np);
      const std::size_t npad = tiles * M;
      e2 += npad * I + (steel ? 0 : npad * H);
      e4 += 3 * E + tiles + 1 + 2 * npad + (steel ? tiles : 0);
    }
  }
  // the dequantized weight a GEMM of many rows reads, by the stack's
  // route. A k-quant or mixed stack unpacks every projection on any GPU
  // (kqmm_ / aqmm_ / the fused dequants): its fused q|k|v and GDN
  // in-projection, and each MLP projection alone; an affine one on
  // matrix cores, its gate|up fused. A DENSE stack reads its weights
  // where they lie (dense_gemm_): only the band tuner's probe borrows the
  // scratch, its q|k|v weight, on matrix cores past kMmaBand rows.
  // MEASURED (MiniMax-H3's bf16 encoder, a 24-token prompt): 8 MB grown,
  // the whole booking 227 -> 47 MB on the M4 Pro and 550 -> 50 on the M5
  // Ultra once the stack's route was asked rather than assumed quantized.
  if (dense) {
    if (matrix_cores && n > (std::size_t)kMmaBand) {
      e2 += ((c.attn_output_gate ? 2 : 1) * qd + 2 * kd) * H;
    }
  } else if (plain_mlp || matrix_cores) {
    std::size_t wdeq = std::max(Nfq, Nf) * H;
    // kqmm_ / aqmm_ take an MLP projection whole: [ffn, H] (gate, up)
    // and [H, ffn] (down) -- wider than the fused q|k|v on most shapes.
    if (plain_mlp && !c.is_moe()) { wdeq = std::max(wdeq, ffn * H); }
    if (matrix_cores && !c.is_moe()) { wdeq = std::max(wdeq, 2 * ffn * H); }
    e2 += wdeq;
  }
  // the prompt's embeddings: the muxer's rows, the copy, a piece's rows
  e2 += 2 * (std::size_t)prompt * H + n * H;
  // (tune_mma_band_'s probe needs nothing here: its weight is the dequant
  // scratch above, and its rows and output are freed before the forward
  // that called it grows its own, which at those rows is far larger --
  // MEASURED on the 27B, an M5 Ultra, the peak the same tuned or pinned.)
  // the decode scratch: a step's buffers and the GQA partials
  e2 += 2 * (std::size_t)c.vocab + 2 * Nfq + 2 * Nf + 4 * ffn + 8 * H;
  e4 += (std::size_t)c.n_heads * 64 * (D + 2);
  std::size_t b = 2 * e2 + 4 * e4;
  // the split-K matmul2d's f32 partial planes (MmaSplitK, kept with the
  // model): a down projection deep enough to split, from its row floor on,
  // in row blocks inside its plane budget. MEASURED, the 27B's at 8192
  // rows on an M5 Ultra: 8 planes of 3200 rows, 500 MB -- the run's peak.
  if (matrix_cores && n >= (std::size_t)MmaSplitK::kMinSplitM &&
      ffn >= (std::size_t)MmaSplitK::kMinSplitK) {
    b += std::min(MmaSplitK::budget_bytes(),
                  n * H * 4 * (std::size_t)MmaSplitK::kMaxS);
  }
  // the int8 prefill's context at a piece (i8: VPIPE_I8_GEMM wins) --
  // its activation codes at the widest K it reads, one weight requantized
  // per call, the tuner's output and split planes -- and the fast / token
  // tiers' layout of the widest weight, converted per call (i8_fast_*_)
  if (i8 && matrix_cores) {
    std::size_t wn = Nfq, wk = H;
    auto wider = [&](std::size_t nn, std::size_t kk) {
      if (nn * kk > wn * wk) { wn = nn; wk = kk; }
    };
    wider(Nf, H);
    wider(ffn, H);
    wider(H, ffn);
    if (!c.is_moe()) { wider(2 * ffn, H); }
    const std::size_t ka = std::max({H, ffn, qd, vald});
    b += i8_prefill_bytes((int)n, ka, wn, wk, i8_tier);
  }
  // the paged K/V: the pool doubles toward max_pages as pages are claimed
  // (each step at least what is needed), so it can reach twice the pages
  // `kv_tokens` fill; while it grows, one layer's old pool beside the new
  const std::size_t pt = (std::size_t)std::max(c.page_tokens, 1);
  const std::size_t pages =
      ((std::size_t)std::max<std::int64_t>(kv_tokens, 1) + pt - 1) / pt;
  std::size_t cap = pages > 1 ? 2 * pages - 2 : 1;
  cap = std::max(cap, pages);
  if (c.max_pages > 0) { cap = std::min(cap, (std::size_t)c.max_pages); }
  const std::size_t page = (std::size_t)c.n_kv_heads * pt * D * 2;
  b += ((std::size_t)full + 1) * 2 * cap * page;
  b += (std::size_t)std::max(c.max_pages, 0) * 3 * 4;   // the page table
  // A speculative decode (one_pass: an MTP head or a drafter) arms the GDN
  // ring of the context it decodes, and the context keeps its shadow
  // slots until it goes: the dense MTP at its deepest (verify rows + 1
  // slots, the cursor's own among them) -- DFlash's double buffer fewer.
  // And an MTP head's own context, one page of K/V.
  // (The handshake's ring, above, is two of those slots.)
  const std::size_t ring =
      one_pass ? (std::size_t)MtpDepthChoice::kMax + 1
               : c.is_moe() ? 2 : 0;
  if (one_pass) {
    b += (std::size_t)MtpHead::kCtxTokens * c.n_kv_heads * D * 2 * 2;
  }
  // (the ring's slots: every context, or the ones decoding at once where
  // the caller gives them back when a turn ends)
  const std::size_t rc =
      ring_contexts < 0 ? ctxs
                        : std::min(ctxs, (std::size_t)ring_contexts);
  return b + xhs + ctxs * state + rc * state * ring;
}

bool
MetalQwenModel::dense_checkpoint(const MetalLlamaWeights& wts,
                                 const std::string& layers_stem)
{
  // load()'s dense probe (one layer stands for the stack: every layer of
  // a dense checkpoint is dense), on plain float weights only -- a
  // k-quant or NVFP4 `.weight` has no `.scales` either, and the loader
  // tells those apart by dtype before it asks.
  auto plain = [&](const std::string& name) {
    const auto* wi = wts.info(name);
    return wi != nullptr && (wi->dtype == "BF16" || wi->dtype == "F16" ||
                             wi->dtype == "F32");
  };
  const std::string base = layers_stem + "0.";
  const std::string dp = base + "mlp.down_proj";
  if (wts.has(dp + ".weight") || wts.has(dp + ".scales")) {
    return plain(dp + ".weight") && !wts.has(dp + ".scales");
  }
  const std::string ep = base + "mlp.experts.down_proj";
  return plain(ep) && !wts.has(ep + ".scales");
}

void
MetalQwenModel::forget_context(ContextId cid)
{
  if (_hc_mtp == nullptr) { return; }
  auto it = _hc_mtp->seqs.find(cid.v);
  if (it == _hc_mtp->seqs.end()) { return; }
  if (it->second.cid.valid()) { _hc_mtp->ctx->release(it->second.cid); }
  _hc_mtp->seqs.erase(it);
}

int
MetalQwenModel::affine_bits_of_(const std::string& base, int K) const
{
  const auto* wi = _ws->src().info(base + ".weight");
  if (wi == nullptr || wi->shape.empty() || K <= 0) { return 0; }
  return (int)((wi->shape.back() * 32) / K);
}

int
MetalQwenModel::affine_group_of_(const std::string& base, int K) const
{
  const auto* si = _ws->src().info(base + ".scales");
  if (si == nullptr || si->shape.empty() || si->shape.back() <= 0) {
    return 0;
  }
  return (int)(K / si->shape.back());
}

// A w4g64 projection's rows (hc_w4_set_), as `mm` runs a w8 one: a row
// or up to VPIPE_QWEN_QMV_ROWS rows of a weight under 128 MB through the
// one-row GEMV, a row a threadgroup column (each row the decode's sums);
// a larger weight's few rows (the head's) the batched GEMV, four rows a
// simdgroup with each row's sums the one-row GEMV's (affine_qmv.metal);
// a prefill's on the matrix cores over a dequantized copy (or the int8
// tier), else the steel GEMM.
void
MetalQwenModel::hc_mm4_(ComputeEncoder& enc, const SharedBuffer& w,
                        const SharedBuffer& s, const SharedBuffer& b,
                        const SharedBuffer& xin, const SharedBuffer& yo,
                        int K, int N, int rows)
{
  static const int kQmvRows = [] {
    const char* e = std::getenv("VPIPE_QWEN_QMV_ROWS");
    return e == nullptr ? 8 : std::clamp(std::atoi(e), 0, 8);
  }();
  if (hc_nax_rows_(enc, w, s, b, xin, yo, K, N, rows)) { return; }
  const std::size_t wb = (std::size_t)N * (std::size_t)K / 2;
  if (rows == 1 || (rows <= kQmvRows && wb <= (128u << 20))) {
    enc.set_function(_fn_hc_qmv4);
    enc.set_buffer(0, w); enc.set_buffer(1, s); enc.set_buffer(2, b);
    enc.set_buffer(3, xin); enc.set_buffer(4, yo);
    enc.set_constant(5, K); enc.set_constant(6, N);
    enc.dispatch({32u * (unsigned)rows, (unsigned)((N + 3) / 4), 1},
                 {32, 2, 1});
    return;
  }
  if (rows <= 8) {
    enc.set_function(_fn_hc_qmv4_b4);
    enc.set_buffer(0, w); enc.set_buffer(1, s); enc.set_buffer(2, b);
    enc.set_buffer(3, xin); enc.set_buffer(4, yo);
    enc.set_constant(5, K); enc.set_constant(6, N);
    enc.set_constant(7, rows);
    enc.dispatch({32, (unsigned)((N + 3) / 4), (unsigned)((rows + 3) / 4)},
                 {32, 2, 1});
    return;
  }
  if (_use_mma && rows >= _mma_min_m && _fn_hc_dequant4.valid()) {
    if (_i8 && (i8_fast_affine_(enc, w, s, b, 4, xin, yo, K, N, rows) ||
                _i8->gemm_affine(enc, xin, 0, w, s, b, 4, yo, 0, rows, N,
                                 K))) {
      ++_i8_count;
      return;
    }
    const std::size_t need = (std::size_t)N * K * 2;
    if (_w_deq.empty() || _w_deq.byte_size() < need) {
      _w_deq = _mc->make_shared_buffer(need);
    }
    enc.set_function(_fn_hc_dequant4);
    enc.set_buffer(0, w); enc.set_buffer(1, s); enc.set_buffer(2, b);
    enc.set_buffer(3, _w_deq);
    enc.set_constant(4, K); enc.set_constant(5, N);
    enc.dispatch({(unsigned)(K / 8), (unsigned)N, 1}, {64, 1, 1});
    dense_gemm_(enc, _w_deq, xin, yo, K, N, rows);
    return;
  }
  enc.set_function(_fn_hc_qmm4);
  enc.set_buffer(0, w); enc.set_buffer(1, s); enc.set_buffer(2, b);
  enc.set_buffer(3, xin); enc.set_buffer(4, yo);
  enc.set_constant(5, K); enc.set_constant(6, N);
  enc.set_constant(7, rows);
  enc.dispatch({(unsigned)(((N + 31) / 32) * 32),
                (unsigned)(((rows + 31) / 32) * 2), 2}, {32, 2, 2});
}

// A decode's and a verify's few rows on the matrix units (the header's
// note): the format told by the weight's bytes, K split over K / 512
// simdgroups (8 steps of 64 each; at most 8) -- a choice of the shape
// alone, so a row's sums are the same at every row count.
bool
MetalQwenModel::hc_nax_rows_(ComputeEncoder& enc, const SharedBuffer& w,
                             const SharedBuffer& s, const SharedBuffer& b,
                             const SharedBuffer& xin, const SharedBuffer& yo,
                             int K, int N, int rows, int dense)
{
  const std::size_t nk = (std::size_t)N * (std::size_t)K;
  if (rows > kHcBatchRows) { return false; }   // (a prefill's GEMMs)
  static const bool kR32 = [] {
    const char* e = std::getenv("VPIPE_QWEN_NAX_R32");
    return e == nullptr || std::atoi(e) != 0;
  }();
  if (rows > 16 && (!kR32 || rows > 32)) {
    // a batched forward's rows 16 at a time (a row's sums its own)
    for (int r0 = 0; r0 < rows; r0 += 16) {
      const int m = std::min(16, rows - r0);
      if (!hc_nax_rows_(enc, w, s, b,
                        xin.subview((std::size_t)r0 * K * 2,
                                    (std::size_t)m * K * 2),
                        yo.subview((std::size_t)r0 * N * 2,
                                   (std::size_t)m * N * 2),
                        K, N, m, dense)) {
        return false;   // (the first, as every chunk takes one shape)
      }
    }
    return true;
  }
  if (!_nax_rows || rows < 1 || N % 16 != 0 || K < 64 ||
      nk >= (std::size_t{1} << 31)) {
    return false;
  }
  // A DENSE weight keeps the ALU GEMVs unless VPIPE_QWEN_NAX_DENSE=1: in
  // a decode's long command buffers its rows here ran ~88 tok/s against
  // the 32-wide GEMVs' 101 (the release on an M5 Ultra; any K split, 16 or
  // 32 values a thread; profiled a section at a time the two tie), which
  // costs its plain decode and MTP more than a DFlash verify gains (141
  // against 112).
  static const bool kDense = [] {
    const char* e = std::getenv("VPIPE_QWEN_NAX_DENSE");
    return e != nullptr && std::atoi(e) != 0;
  }();
  const bool dense_ok = dense < 0 ? kDense : dense != 0;
  // (a looped stack's packs are at the checkpoint's group)
  const int grp = _cfg.hc() ? _cfg.hc_group : _cfg.quant_group;
  int f = -1, G = 64;
  if (s.empty()) {
    f = dense_ok && w.byte_size() == nk * 2 ? 3 : -1;
  } else if (w.byte_size() == nk / 2) {
    f = _cfg.hc() || grp == 64 ? 0 : -1;
  } else if (w.byte_size() == nk) {
    G = grp;
    f = G == 64 ? 1 : G == 32 ? 2 : -1;
  }
  if (f == 3) { G = 128; }          // (the dense step; see the header)
  if (f < 0 || K % G != 0) { return false; }
  const std::size_t sb = (std::size_t)N * (std::size_t)(K / G) * 2;
  if (f != 3 && (s.byte_size() != sb || b.byte_size() != sb)) {
    return false;
  }
  // A dense weight is read at the drive's rate already: its split stops
  // where the tiles alone fill the GPU (the LM head: 1135 -> 906 us on an
  // M5 Ultra at one split against four); an affine one's codes keep the
  // K rule (its head 259 at four against 335 at one).
  int sk = std::clamp(K / 512, 1, 8);
  if (f == 3) { sk = std::clamp(std::min(sk, 4096 / ((N + 31) / 32)), 1, 8); }

  const int ki = sk >= 8 ? 3 : sk >= 4 ? 2 : sk >= 2 ? 1 : 0;
  const unsigned tg = 32u << ki;
  if (rows > 16) {
    // 17..32 rows: two fragments over one weight load, where built
    if (!_fn_nax_rows32[f][ki].valid()) {
      bool ok = true;
      for (int r0 = 0; r0 < rows && ok; r0 += 16) {
        const int m = std::min(16, rows - r0);
        ok = hc_nax_rows_(enc, w, s, b,
                          xin.subview((std::size_t)r0 * K * 2,
                                      (std::size_t)m * K * 2),
                          yo.subview((std::size_t)r0 * N * 2,
                                     (std::size_t)m * N * 2),
                          K, N, m, dense);
      }
      return ok;
    }
    enc.set_function(_fn_nax_rows32[f][ki]);
  } else {
    enc.set_function(_fn_nax_rows[f][ki][rows > 8 ? 1 : 0]);
  }
  enc.set_buffer(0, w);
  enc.set_buffer(1, f == 3 ? w : s);   // (unread when dense)
  enc.set_buffer(2, f == 3 ? w : b);
  enc.set_buffer(3, xin); enc.set_buffer(4, yo);
  enc.set_constant(5, K); enc.set_constant(6, N);
  enc.set_constant(7, rows);
  enc.dispatch({tg, (unsigned)((N + 31) / 32), 1}, {tg, 1, 1});
  ++_nax_rows_count;
  return true;
}

bool
MetalQwenModel::encode_nax_rows(ComputeEncoder& enc, int bits, int group,
                                const SharedBuffer& w, std::size_t woff,
                                const SharedBuffer& s, const SharedBuffer& b,
                                std::size_t sboff, const SharedBuffer& xin,
                                std::size_t xoff, const SharedBuffer& yo,
                                std::size_t yoff, int K, int N, int rows)
{
  if (!_nax_rows || rows < 1 || rows > 16 || N % 16 != 0 || K < 64 ||
      (std::size_t)N * (std::size_t)K >= (std::size_t{1} << 31)) {
    return false;
  }
  int f = bits == 4 && group == 64 ? 0
        : bits == 8 && group == 64 ? 1
        : bits == 8 && group == 32 ? 2
        : bits == 0 ? 3 : -1;
  const int G = f == 3 ? 128 : group;
  if (f < 0 || K % G != 0) { return false; }
  int sk = std::clamp(K / 512, 1, 8);
  if (f == 3) { sk = std::clamp(std::min(sk, 4096 / ((N + 31) / 32)), 1, 8); }
  const int ki = sk >= 8 ? 3 : sk >= 4 ? 2 : sk >= 2 ? 1 : 0;
  const unsigned tg = 32u << ki;
  enc.set_function(_fn_nax_rows[f][ki][rows > 8 ? 1 : 0]);
  enc.set_buffer(0, w, woff);
  enc.set_buffer(1, f == 3 ? w : s, f == 3 ? woff : sboff);
  enc.set_buffer(2, f == 3 ? w : b, f == 3 ? woff : sboff);
  enc.set_buffer(3, xin, xoff); enc.set_buffer(4, yo, yoff);
  enc.set_constant(5, K); enc.set_constant(6, N);
  enc.set_constant(7, rows);
  enc.dispatch({tg, (unsigned)((N + 31) / 32), 1}, {tg, 1, 1});
  ++_nax_rows_count;
  return true;
}

bool
MetalQwenModel::load_hc_table_(const std::string& base, SharedBuffer& w,
                               SharedBuffer& s, SharedBuffer& b,
                               std::string* err, bool head)
{
  const Config& c = _cfg;
  HcLoad ld{*_ws, _ws->src(), _mc, c.use_bf16, err, c.hc_group};
  ld.norm_add = hc_norm_add_();
  if (head && hc_w4_set_(_ws->src(), {base}, c.hidden, c.hc_group)) {
    _hc_head_p4 = true;
    return ld.fused4({base}, c.hidden, w, s, b);
  }
  return ld.w8(base, c.hidden, w, s, b);
}

// WHETHER A PACK STORES ITS ZERO-CENTRED NORMS AS 1 + w. The reference
// (and the release, its GGUFs, the MLX packs of Flash-Next) stores w and
// applies 1 + w; MLX's packs of Qwen4 store 1 + w -- every norm the
// reference offsets (hyper-connections, q / k, the indexer's, the PLE's,
// the MTP head's) one more, nothing else -- and say so nowhere. Told by
// the weights: the full-attention layers' q and k norms average 0.29-0.51
// stored as w on Qwen4 (1.29-1.51 as 1 + w), so a mean past 0.75 reads as
// offset already. VPIPE_QWEN_HC_NORM_PLUS1=0 | 1 says (an override).
float
MetalQwenModel::hc_norm_add_()
{
  std::call_once(_hc_norm_once, [this] {
    if (const char* e = std::getenv("VPIPE_QWEN_HC_NORM_PLUS1")) {
      _hc_norm_add = std::atoi(e) != 0 ? 1.0f : 0.0f;
      return;
    }
    const Config& c = _cfg;
    double sum = 0.0;
    std::size_t n = 0;
    for (int L = 0; L < c.n_layers; ++L) {
      if (!c.layer_is_full(L)) { continue; }
      const std::string p = c.weight_prefix + c.model_seg + "layers." +
                            std::to_string(L) + ".self_attn.";
      for (const char* t : {"q_norm.weight", "k_norm.weight"}) {
        const auto* ti = _ws->src().info(p + t);
        if (ti == nullptr) { continue; }
        const SharedBuffer r =
            _ws->read(p + t, _mc, WeightSet::Residency::Copied);
        if (r.empty()) { continue; }
        const std::size_t k =
            ti->dtype == "F32" ? ti->nbytes / 4 : ti->nbytes / 2;
        for (std::size_t i = 0; i < k; ++i) {
          sum += stored_f32_(r.contents(), i, ti->dtype);
        }
        n += k;
      }
    }
    const double mean = n > 0 ? sum / (double)n : 0.0;
    _hc_norm_add = n > 0 && mean > 0.75 ? 0.0f : 1.0f;
    if (_hc_norm_add == 0.0f) {
      if (const SessionContextIntf* s = _mc->session()) {
        s->info(fmt("[qwen] the pack stores its zero-centred norms as 1 + "
                    "w (its q / k norms average {:.2f}): read as stored",
                    mean));
      }
    }
  });
  return _hc_norm_add;
}

// A 4-bit group-64 pack's projections kept as stored: a set of them fused
// (q|k|v, the GDN in-projection) only whole, each [N, K] 4-bit at group 64
// (the w4g64 GEMVs' layout) with float scales and biases, and the model's
// own group 64. VPIPE_QWEN_HC_W4=0 re-encodes them to w8 (the A/B).
bool
MetalQwenModel::hc_w4_set_(const MetalLlamaWeights& src,
                           const std::vector<std::string>& bases, int K,
                           int G)
{
  static const bool kOn = [] {
    const char* e = std::getenv("VPIPE_QWEN_HC_W4");
    return e == nullptr || std::atoi(e) != 0;
  }();
  if (!kOn || G != 64 || K <= 0 || K % 64 != 0 || bases.empty()) {
    return false;
  }
  for (const std::string& nm : bases) {
    const auto* wi = src.info(nm + ".weight");
    const auto* si = src.info(nm + ".scales");
    const auto* bi = src.info(nm + ".biases");
    if (wi == nullptr || si == nullptr || bi == nullptr ||
        wi->shape.size() != 2 || si->shape.size() != 2 ||
        bi->shape != si->shape || wi->shape[0] != si->shape[0] ||
        wi->shape[1] * 8 != K || si->shape[1] * 64 != K ||
        wi->nbytes != (std::size_t)wi->shape[0] * (K / 2)) {
      return false;
    }
    for (const auto* t : {si, bi}) {
      if (t->dtype != "BF16" && t->dtype != "F16" && t->dtype != "F32") {
        return false;
      }
    }
  }
  return true;
}

std::string
MetalQwenModel::hc_layout() const
{
  if (!_cfg.hc() || _layers.empty()) { return {}; }
  const int G = _cfg.hc_group;
  auto moe = [&](const Layer& l) {
    const bool fz = l.eg_bits == l.ed_bits &&
                    fused_moe_fns_(l.eg_bits, l.e_group, G) != nullptr &&
                    l.se_bits == 8 && l.sd_bits == 8;
    return fmt("router {}, experts {}, shared expert {}{}",
               l.r_bits == 0 ? std::string("dense")
                             : fmt("w8g{}", G)(),
               l.e_dense ? std::string("unquantized")
                         : fmt("w{}g{}", l.eg_bits, l.e_group)(),
               l.se_bits == 0 ? std::string("dense")
                              : fmt("w8g{}", G)(),
               fz ? " (fused decode)" : "")();
  };
  const Layer& l0 = _layers[0];
  // (A projection a pack left unquantized runs dense: Qwen4's release
  // leaves them all so.)
  const bool pdense = l0.is_full ? l0.qs.empty() : l0.iqs.empty();
  // (a 4-bit pack's projections kept as stored: hc_w4_set_)
  const bool p4 = !pdense && l0.hc_p4;
  const bool h4 = _hc_head_p4;
  std::string s =
      pdense ? fmt("projections dense{}; {}",
                   l0.hc_attn.ds.empty() ? "" : " (hyper-connections w8)",
                   moe(l0))()
      : p4   ? fmt("projections w4g64 as stored{} (hyper-connections "
                   "w8g{}); {}", h4 ? ", head too" : "", G, moe(l0))()
             : fmt("projections w8g{}{}; {}", G,
                   l0.hc_attn.ds.empty() ? " (hyper-connections dense)"
                                         : "",
                   moe(l0))();
  if (_hc_mtp != nullptr) {
    const HcMtp& M = *_hc_mtp;
    s += fmt("; MTP head: fc {}, attention {}, {}",
             M.fhs.empty() ? "dense" : "w8",
             M.ly.qs.empty() ? "dense" : M.ly.hc_p4 ? "w4" : "w8",
             moe(M.ly))();
  }
  return s;
}

const MetalQwenModel::ExpertFns*
MetalQwenModel::expert_fns_(int bits, int group) const
{
  const auto it = _xfns.find(bits * 1000 + group);
  return it == _xfns.end() ? nullptr : &it->second;
}

// The 64-row items' twins of a format's NAX GEMMs (group 64): at the
// format's first use, or -- for the formats every MoE model registers
// before the NAX library loads -- once it has.
void
MetalQwenModel::attach_nax64_fns_(int bits, int group, ExpertFns& f)
{
  if (group != 64 || !_lib_moe_nax.valid()) { return; }
  const std::string g = "w" + std::to_string(bits) + "g64";
  _xfn_own.push_back(
      _lib_moe_nax.function("affine_qmm_grouped_swiglu_nax64_" + g));
  f.nax64_swiglu = _xfn_own.back().valid() ? &_xfn_own.back() : nullptr;
  _xfn_own.push_back(_lib_moe_nax.function("affine_qmm_grouped_nax64_" + g));
  f.nax64_down = _xfn_own.back().valid() ? &_xfn_own.back() : nullptr;
}

bool
MetalQwenModel::ensure_expert_fns_(int bits, int group)
{
  // Layers are built on several threads (load()): one at a time here.
  std::lock_guard<std::recursive_mutex> lk(_xfns_mu);
  const int key = bits * 1000 + group;
  if (_xfns.count(key) != 0) { return true; }
  using metal_compute::ComputeFunction;
  ExpertFns f;
  if (bits == 16 && group == 0) {
    // UNQUANTIZED experts read where they lie (Layer::e_dense): the pair
    // gathers and the steel / matrix-core grouped GEMMs over the split
    // gate|up. No grouped-GEMV tier: a dense model's grouped prefill takes
    // the 32-row tiles (forward_hc_), and encode_moe_mlp_ sends a
    // GEMV-grouped plan to the pairs.
    if (!_lib_dense.valid()) {
      _lib_dense = _mc->load_library(std::string("dense_gemm") +
                                     (_cfg.use_bf16 ? "_bf16" : ""));
    }
    auto own = [&](const metal_compute::ComputeLibrary& lib,
                   const char* name) -> const ComputeFunction* {
      if (!lib.valid()) { return nullptr; }
      _xfn_own.push_back(lib.function(name));
      return _xfn_own.back().valid() ? &_xfn_own.back() : nullptr;
    };
    f.gather_swiglu = own(_lib_dense, "dense_moe_gather_swiglu_split");
    f.gather_down = own(_lib_dense, "dense_moe_gather_down_x");
    if (!_lib_dense_decode.valid()) {
      _lib_dense_decode = _mc->load_library(
          std::string("dense_decode") + (_cfg.use_bf16 ? "_bf16" : ""));
    }
    f.fused_up = own(_lib_dense_decode, "dense_moe_up_fused");
    f.fused_down = own(_lib_dense_decode, "dense_moe_down_fused");
    f.qmm_swiglu = own(_lib_qmm, "dense_grouped_swiglu_split");
    f.qmm_down = own(_lib_qmm, "dense_grouped_down");
    if (_lib_moe_nax.valid()) {
      f.nax_swiglu = own(_lib_moe_nax, "dense_grouped_swiglu_split_nax");
      f.nax_down = own(_lib_moe_nax, "dense_grouped_down_nax");
    }
    if (f.gather_swiglu == nullptr || f.gather_down == nullptr ||
        f.qmm_swiglu == nullptr || f.qmm_down == nullptr) {
      return false;
    }
    _xfns.emplace(key, f);
    return true;
  }
  if (group == 64 && (bits == 4 || bits == 5 || bits == 8)) {
    // The handles every MoE model has dispatched by width.
    const bool w8 = bits == 8, w5 = bits == 5;
    f.gather_swiglu = w8 ? &_fn_moe_gather_swiglu_w8
                    : w5 ? &_fn_moe_gather_swiglu_w5 : &_fn_moe_gather_swiglu;
    f.gather_down = w8 ? &_fn_moe_gather_down_w8
                  : w5 ? &_fn_moe_gather_down_w5 : &_fn_moe_gather_down;
    f.grouped_swiglu = w8 ? &_fn_moe_grouped_swiglu_w8
                     : w5 ? &_fn_moe_grouped_swiglu_w5
                          : &_fn_moe_grouped_swiglu;
    f.grouped_down = w8 ? &_fn_moe_grouped_down_w8
                   : w5 ? &_fn_moe_grouped_down_w5 : &_fn_moe_grouped_down;
    f.qmm_swiglu = w8 ? &_fn_moe_qmm_grouped_swiglu_w8
                 : w5 ? &_fn_moe_qmm_grouped_swiglu_w5
                      : &_fn_moe_qmm_grouped_swiglu;
    f.qmm_down = w8 ? &_fn_moe_qmm_grouped_w8
               : w5 ? &_fn_moe_qmm_grouped_w5 : &_fn_moe_qmm_grouped;
    f.nax_swiglu = w8 ? &_fn_moe_nax_swiglu_w8
                 : w5 ? &_fn_moe_nax_swiglu_w5 : &_fn_moe_nax_swiglu_w4;
    f.nax_down = w8 ? &_fn_moe_nax_down_w8
               : w5 ? &_fn_moe_nax_down_w5 : &_fn_moe_nax_down_w4;
  } else if ((bits != 4 && bits != 5 && bits != 6 && bits != 8) ||
             (group != 32 && group != 64)) {
    return false;
  }
  const std::string g =
      "w" + std::to_string(bits) + "g" + std::to_string(group);
  auto own = [&](const metal_compute::ComputeLibrary& lib,
                 const std::string& name) -> const ComputeFunction* {
    if (!lib.valid()) { return nullptr; }
    _xfn_own.push_back(lib.function(name));
    return _xfn_own.back().valid() ? &_xfn_own.back() : nullptr;
  };
  if (f.gather_swiglu == nullptr) {
    f.gather_swiglu = own(_lib_qmv, "affine_gather_qmv_swiglu_" + g);
    f.gather_down = own(_lib_qmv, "affine_gather_down_qmv_" + g);
    f.grouped_swiglu = own(_lib_qmv, "affine_grouped_swiglu_" + g);
    f.grouped_down = own(_lib_qmv, "affine_grouped_down_" + g);
    f.qmm_swiglu = own(_lib_qmm, "affine_qmm_grouped_swiglu_" + g);
    f.qmm_down = own(_lib_qmm, "affine_qmm_grouped_" + g);
    // NAX steps one group of 64 a K step: a group of 32 takes steel.
    if (group == 64) {
      f.nax_swiglu =
          own(_lib_moe_nax, "affine_qmm_grouped_swiglu_nax_" + g);
      f.nax_down = own(_lib_moe_nax, "affine_qmm_grouped_nax_" + g);
    }
  }
  attach_nax64_fns_(bits, group, f);
  if (f.gather_swiglu == nullptr || f.gather_down == nullptr ||
      f.grouped_swiglu == nullptr || f.grouped_down == nullptr ||
      f.qmm_swiglu == nullptr || f.qmm_down == nullptr) {
    return false;
  }
  _xfns.emplace(key, f);
  // The hyper-connection decode's fused launch at this format, with the
  // shared expert at the model's group (where an instantiation exists;
  // w5g64 is the handle the oQ5e pack has always taken).
  if (_cfg.hc()) {
    const int sg = _cfg.hc_group;
    FusedMoeFns z;
    if (bits == 5 && group == 64 && sg == 64) {
      z.up = _fn_moe_up_fused.valid() ? &_fn_moe_up_fused : nullptr;
      z.down = _fn_moe_down_fused.valid() ? &_fn_moe_down_fused : nullptr;
      z.down_units =
          _fn_moe_down_units.valid() ? &_fn_moe_down_units : nullptr;
    } else {
      const std::string sfx =
          g + (sg == 64 ? "" : "_sg" + std::to_string(sg));
      z.up = own(_lib_qmv, "affine_moe_up_fused_" + sfx);
      z.down = own(_lib_qmv, "affine_moe_down_fused_" + sfx);
      z.down_units = own(_lib_qmv, "affine_moe_down_units_" + sfx);
    }
    if (z.up != nullptr && z.down != nullptr) {
      _xfused.emplace((bits * 1000 + group) * 1000 + sg, z);
    }
  }
  return true;
}

const MetalQwenModel::FusedMoeFns*
MetalQwenModel::fused_moe_fns_(int bits, int group, int sgroup) const
{
  const auto it = _xfused.find((bits * 1000 + group) * 1000 + sgroup);
  return it == _xfused.end() ? nullptr : &it->second;
}

bool
MetalQwenModel::load_hc_globals_(std::string* err)
{
  const Config& c = _cfg;
  const int H = c.hidden, S = c.hc_count, R = c.hc_lowrank;
  HcLoad ld{*_ws, _ws->src(), _mc, c.use_bf16, err, c.hc_group};
  ld.norm_add = hc_norm_add_();
  const std::string root = c.weight_prefix + c.model_seg;
  if (!ld.hc_block(root + "hyper_connection_mixer.", S, H, R, false,
                   _hc_mix)) {
    return false;
  }
  if (c.ple_layer < 0) { return true; }
  auto P = std::make_unique<Ple>();
  const std::string p =
      root + "layers." + std::to_string(c.ple_layer) + ".ple.";
  if (!ld.fused({p + "key_proj", p + "value_proj"}, c.ple_dim, P->kvw,
                P->kvs, P->kvb)) {
    return false;
  }
  P->nk = ld.norm1(p + "norm_key.weight");
  P->nq = ld.norm1(p + "norm_query.weight");
  P->nc = ld.norm1(p + "norm_conv.weight");
  P->conv = ld.elt(p + "conv1d.weight");                 // [S*H, K, 1]
  if (P->nk.empty() || P->nq.empty() || P->nc.empty() || P->conv.empty()) {
    return ld.fail(p + ": a norm or the conv is missing");
  }
  // The hash: the checkpoint's own multipliers and per-head tables.
  auto i64 = [&](const std::string& nm, std::vector<std::int64_t>& out) {
    const auto* ti = _ws->src().info(nm);
    if (ti == nullptr || ti->dtype != "I64") { return false; }
    out.resize(ti->nbytes / 8);
    if (_ws->src().is_gguf()) {
      // Converted on the way out (the GGUF's metadata): read, not preads.
      SharedBuffer b = ld.raw(nm);
      if (b.byte_size() != ti->nbytes) { return false; }
      std::memcpy(out.data(), b.contents(), ti->nbytes);
      return true;
    }
    return _ws->src().pread_into(nm, out.data(), ti->nbytes, false);
  };
  const std::string e = p + "ple_embedding.";
  const int heads = (c.ple_ngram - 1) * c.ple_heads_per_ngram;
  if (_ws->src().info(e + "layer_multipliers") == nullptr &&
      _ws->src().info(e + "ngram_heads_vocab_sizes") == nullptr) {
    // Not stored (MLX's packs of Qwen4): built as the reference builds
    // them (Qwen4ExpTextNGramEmbedding), off the config.
    ple_hash_tables(c, P->mult, P->sizes, P->offsets);
  } else if (!i64(e + "layer_multipliers", P->mult) ||
             !i64(e + "ngram_heads_vocab_sizes", P->sizes) ||
             !i64(e + "ngram_heads_offsets", P->offsets)) {
    return ld.fail(e + ": the n-gram hash tables are missing or malformed");
  }
  if ((int)P->mult.size() < c.ple_ngram || (int)P->sizes.size() != heads ||
      (int)P->offsets.size() != heads) {
    return ld.fail(e + ": the n-gram hash tables are missing or malformed");
  }
  {
    SharedBuffer ws_ = ld.f32(e + "ngram_embedding.weight_scale");
    P->scale = ws_.empty() ? 1.0f
                           : static_cast<const float*>(ws_.contents())[0];
  }
  P->head_dim = c.ple_dim / heads;
  if (_ws->src().is_gguf()) {
    // llama.cpp's table: one tensor, per_layer_token_embd [head_dim, rows]
    // of a block-32 format, its rows read by pread and decoded each --
    // from memory where it is held there (ngram_resident: ple_fill_gguf_);
    // never gathered on the GPU (ple_rows_gpu_f16 reads affine rows).
    GgufSrc* gs = gguf_src_(err);
    if (gs == nullptr) { return false; }
    const GgufFile::Tensor* t = gs->g->tensor("per_layer_token_embd.weight");
    const ggml::Geom geo = t != nullptr ? ggml::geom(t->type) : ggml::Geom{};
    if (t == nullptr || t->dims.size() != 2 || t->dims[0] != P->head_dim ||
        geo.elems == 0 || P->head_dim % geo.elems != 0) {
      return ld.fail("per_layer_token_embd: missing, or not a table of " +
                     std::to_string(P->head_dim) + "-value rows");
    }
    P->g_type = (int)t->type;
    P->g_fd = gs->fd[(std::size_t)t->file];
    P->g_fd_nc = gs->fd_nc[(std::size_t)t->file];
    P->g_off = t->file_offset;
    P->row_w = (std::size_t)(P->head_dim / geo.elems * geo.bytes);
    P->shard_rows = t->dims[1];
    P->res_even = false;
    const int Cd = c.gdn_conv_dim, Kc = c.gdn_conv_kernel;
    P->hist = (c.ple_conv_kernel - 1) * c.ple_ngram;
    P->hist_off = (std::size_t)(Kc - 1) * Cd * 2;
    P->ids_off = P->hist_off + (std::size_t)P->hist * S * H * 2;
    P->g_res_rows = 0;
    if (c.ple_resident && P->row_w > 0) {
      // Chunks of 1 GB, as many as the table needs: a chunk's rows are
      // served from memory as soon as it is in.
      constexpr std::size_t kChunk = (std::size_t)1 << 30;
      P->g_res_rows = (std::int64_t)std::max<std::size_t>(
          1, kChunk / P->row_w);
      const std::size_t nc = (std::size_t)(
          (P->shard_rows + P->g_res_rows - 1) / P->g_res_rows);
      P->res_w.resize(nc);
      P->g_res_lead.assign(nc, 0);
    }
    _ple = std::move(P);
    if (c.ple_resident && !_ple->res_w.empty()) {
      _ple->res_fill = std::thread([this] { ple_fill_(); });
    }
    return true;
  }
  // The shards: "shards.<i>" in MLX's packs of Flash-Next, "shard_<i>" in
  // Hugging Face's release (Qwen4's), "<i>" in MLX's packs of Qwen4.
  P->shard = e + "ngram_embedding.shards.";
  for (const char* sp : {"ngram_embedding.shard_", "ngram_embedding."}) {
    if (_ws->src().info(P->shard + "0.weight") != nullptr) { break; }
    if (_ws->src().info(e + sp + "0.weight") != nullptr) { P->shard = e + sp; }
  }
  const auto* w0 = _ws->src().info(P->shard + "0.weight");
  const auto* s0 = _ws->src().info(P->shard + "0.scales");
  if (w0 == nullptr || w0->shape.size() != 2 || P->head_dim <= 0) {
    return ld.fail(e + ": the n-gram table shards are missing");
  }
  P->shard_rows = w0->shape[0];
  if (s0 == nullptr) {
    // Left unquantized (a pack whose group does not divide the rows' 160
    // values -- MLX skips such a table): the row as stored.
    P->bits = 0;
    P->dense_dtype = w0->dtype;
    const std::size_t esz = w0->dtype == "F32" ? 4 : 2;
    P->row_w = (std::size_t)w0->shape[1] * esz;
    if (w0->shape[1] != P->head_dim ||
        (w0->dtype != "BF16" && w0->dtype != "F16" && w0->dtype != "F32")) {
      return ld.fail(e + ": an n-gram table layout this reader does not "
                         "take");
    }
  } else {
    P->bits = (int)(w0->shape[1] * 32 / P->head_dim);
    P->group = s0->shape.size() == 2 ? (int)(P->head_dim / s0->shape[1]) : 0;
    P->row_w = (std::size_t)w0->shape[1] * 4;
    P->row_s = s0->shape.size() == 2 ? (std::size_t)s0->shape[1] * 2 : 0;
    P->scales_bf16 = s0->dtype == "BF16";
    if (P->bits < 2 || P->bits > 8 || P->group <= 0 ||
        (s0->dtype != "BF16" && s0->dtype != "F16")) {
      return ld.fail(e + ": an n-gram table layout this reader does not "
                         "take");
    }
  }
  P->rows = SafetensorsRanges::open(_ws->dir(), _ws->src(), err, true);
  if (!P->rows) { return false; }
  // The table's own reader, uncached (ple_embed_), its shards alone.
  const std::string tb = P->shard;
  P->rows_nc = SafetensorsRanges::open(
      _ws->dir(), _ws->src(), err, false,
      [tb](std::string_view nm) { return nm.substr(0, tb.size()) == tb; });
  if (!P->rows_nc) { return false; }
  P->rows_nc->set_alignment(4096);
  bool uneven = false;
  std::int64_t at_row = 0;
  for (std::int64_t i = 0;; ++i) {
    const std::string b = P->shard + std::to_string(i) + ".";
    const auto* wi = _ws->src().info(b + "weight");
    if (wi == nullptr) { break; }
    P->wname.push_back(b + "weight");
    P->sname.push_back(b + "scales");
    P->bname.push_back(b + "biases");
    P->shard_start.push_back(at_row);
    // (a short last shard is the even layout's; any other is uneven)
    if (i > 0 && P->shard_start[(std::size_t)i - 1] + P->shard_rows !=
                     at_row) {
      uneven = true;
    }
    at_row += wi->shape.empty() ? 0 : wi->shape[0];
  }
  if (!uneven) { P->shard_start.clear(); }
  const int Cd = c.gdn_conv_dim, Kc = c.gdn_conv_kernel;
  P->hist = (c.ple_conv_kernel - 1) * c.ple_ngram;
  P->hist_off = (std::size_t)(Kc - 1) * Cd * 2;
  P->ids_off = P->hist_off + (std::size_t)P->hist * S * H * 2;
  // The table in memory: chunks of whole shards (the row's shard is r /
  // shard_rows), as few as a buffer holds; the GPU's gather binds them all
  // where they are kResChunks* or fewer. Shards of unequal sizes (a short
  // last one) go one a chunk.
  {
    const std::size_t ns = P->wname.size();
    P->shard_wb = (std::size_t)P->shard_rows * P->row_w;
    P->shard_sb = (std::size_t)P->shard_rows * P->row_s;
    auto sized = [&](const std::string& nm, std::size_t sb) {
      const auto* ti = _ws->src().info(nm);
      return ti != nullptr && (std::size_t)ti->nbytes == sb;
    };
    for (std::size_t i = 0; i < ns && P->res_even; ++i) {
      P->res_even = sized(P->wname[i], P->shard_wb) &&
                    (P->bits == 0 || (sized(P->sname[i], P->shard_sb) &&
                                      sized(P->bname[i], P->shard_sb)));
    }
    std::size_t cap = _mc->max_buffer_length();
    if (cap == 0) { cap = (std::size_t)4 << 30; }
    // As few chunks as a buffer allows (one a kind on the M5 Ultra; 8
    // of 4 GB measured the same).
    auto spc = [&](std::size_t sb) {
      if (!P->res_even) { return 1; }
      if (sb == 0) { return (int)ns; }
      return (int)std::clamp<std::size_t>(cap / sb, 1, ns);
    };
    P->res_spc_w = spc(P->shard_wb);
    P->res_spc_s = spc(P->shard_sb);
  }
  _ple = std::move(P);
  if (c.ple_resident) {
    const std::size_t ns = _ple->wname.size();
    auto chunks = [&](int k) { return (ns + (std::size_t)k - 1) / k; };
    _ple->res_w.resize(chunks(_ple->res_spc_w));
    if (_ple->bits != 0) {
      _ple->res_s.resize(chunks(_ple->res_spc_s));
      _ple->res_b.resize(chunks(_ple->res_spc_s));
    }
    _ple->res_fill = std::thread([this] { ple_fill_(); });
  }
  return true;
}

MetalQwenModel::Ple::~Ple()
{
  res_stop.store(true);
  if (res_fill.joinable()) { res_fill.join(); }
}

// THE TABLE INTO MEMORY, in chunks of whole shards (Ple::res_*): each
// chunk its own derived entry of the weight set (the manager sees what the
// model holds), its shards read by pread into it UNCACHED -- through the
// shards' mmap the pages would sit in the page cache beside the copy,
// tens of GB at once. The scales and biases first (a tenth of the bytes),
// then the codes; a shard's rows are served from memory once its chunk of
// codes is in.
void
MetalQwenModel::ple_fill_()
{
  Ple& P = *_ple;
  const auto t0 = std::chrono::steady_clock::now();
  if (P.g_type >= 0) {
    std::size_t bytes = 0;
    const bool ok = ple_fill_gguf_(&bytes);
    if (P.res_stop.load()) { return; }
    if (const SessionContextIntf* s = _mc->session()) {
      const double sec = std::chrono::duration<double>(
                             std::chrono::steady_clock::now() - t0).count();
      if (ok) {
        s->info(fmt("[qwen] the GGUF's n-gram table is in memory ({} MB in "
                    "{} chunks, {:.1f} s); its rows are read from there",
                    bytes >> 20, P.res_w.size(), sec));
      } else {
        s->warn(fmt("[qwen] the GGUF's n-gram table did not read into "
                    "memory past chunk {} of {}; the rest of its rows are "
                    "read from its file", P.res_ready.load(),
                    P.res_w.size()));
      }
    }
    return;
  }
  const std::size_t ns = P.wname.size();
  std::size_t bytes = 0;
  bool ok = true;
  // Shards [first, first + cnt) of `names` back to back in one buffer
  // (`sb` bytes each where there are several: res_even).
  auto chunk = [&](const std::vector<std::string>& names, std::size_t first,
                   std::size_t cnt, std::size_t sb) {
    const std::string key = "qwen4exp-ple-table/" + names[first] + "+" +
                            std::to_string(cnt);
    std::size_t nb = cnt * sb;
    if (cnt == 1) {
      const auto* ti = _ws->src().info(names[first]);
      nb = ti != nullptr ? (std::size_t)ti->nbytes : 0;
    }
    SharedBuffer b = _ws->derived(
        key,
        [&] {
          if (nb == 0) { return SharedBuffer{}; }
          SharedBuffer o = _mc->make_shared_buffer(nb);
          if (o.empty()) { return SharedBuffer{}; }
          auto* d = static_cast<std::uint8_t*>(o.contents());
          for (std::size_t i = 0; i < cnt; ++i) {
            if (P.res_stop.load() ||
                !_ws->src().pread_into(names[first + i], d + i * sb,
                                       nb / cnt, true)) {
              return SharedBuffer{};
            }
          }
          return o;
        },
        "qwen4exp-ple-table");
    bytes += b.empty() ? 0 : nb;
    P.res_bytes.store(bytes, std::memory_order_release);
    return b;
  };
  if (P.bits != 0) {
    const std::size_t k = (std::size_t)P.res_spc_s;
    for (std::size_t c = 0; c < P.res_s.size() && ok; ++c) {
      const std::size_t cnt = std::min(k, ns - c * k);
      P.res_s[c] = chunk(P.sname, c * k, cnt, P.shard_sb);
      P.res_b[c] = chunk(P.bname, c * k, cnt, P.shard_sb);
      ok = !P.res_s[c].empty() && !P.res_b[c].empty();
    }
  }
  const std::size_t kw = (std::size_t)P.res_spc_w;
  for (std::size_t c = 0; c < P.res_w.size() && ok; ++c) {
    const std::size_t cnt = std::min(kw, ns - c * kw);
    P.res_w[c] = chunk(P.wname, c * kw, cnt, P.shard_wb);
    ok = !P.res_w[c].empty();
    if (ok) {
      P.res_ready.store((int)(c * kw + cnt), std::memory_order_release);
    }
  }
  if (P.res_stop.load()) { return; }
  if (const SessionContextIntf* s = _mc->session()) {
    const double sec = std::chrono::duration<double>(
                           std::chrono::steady_clock::now() - t0).count();
    if (ok) {
      s->info(fmt("[qwen] Qwen3.8-Flash-Next: the n-gram table is in "
                  "memory ({} MB, {} shards in {} + {} chunks, {:.1f} s; a "
                  "buffer at most {} MB); its rows are read from there",
                  bytes >> 20, ns, P.res_w.size(), 2 * P.res_s.size(), sec,
                  _mc->max_buffer_length() >> 20));
    } else {
      s->warn(fmt("[qwen] Qwen3.8-Flash-Next: the n-gram table did not "
                  "read into memory past shard {} of {}; the rest of its "
                  "rows are read from disk", P.res_ready.load(), ns));
    }
  }
}

// A GGUF's table (one tensor) into memory, 1 GB chunks in row order. Each
// chunk is read on the file's 4 KB grid straight into its buffer, page-
// aligned (an uncached read off that grid silently takes the page cache:
// MetalLlamaWeights::pread_into), so the chunk's first row sits
// g_res_lead[c] bytes in; 8 MB pieces, a few at once.
bool
MetalQwenModel::ple_fill_gguf_(std::size_t* bytes)
{
  Ple& P = *_ple;
  constexpr std::uint64_t kGrid = 4096;
  constexpr std::size_t kPiece = (std::size_t)8 << 20;
  const std::size_t nc = P.res_w.size();
  for (std::size_t c = 0; c < nc; ++c) {
    const std::int64_t r0 = (std::int64_t)c * P.g_res_rows;
    const std::int64_t nr = std::min(P.g_res_rows, P.shard_rows - r0);
    const std::uint64_t lo = P.g_off + (std::uint64_t)r0 * P.row_w;
    const std::uint64_t hi = lo + (std::uint64_t)nr * P.row_w;
    const std::uint64_t a0 = lo & ~(kGrid - 1);
    const std::size_t nb =
        (std::size_t)(((hi - a0) + kGrid - 1) & ~(kGrid - 1));
    const std::string key = fmt("qwen4exp-ple-table/gguf/{}", c)();
    SharedBuffer b = _ws->derived(
        key,
        [&] {
          SharedBuffer o = _mc->make_shared_buffer(nb);
          if (o.empty()) { return SharedBuffer{}; }
          auto* d = static_cast<std::uint8_t*>(o.contents());
          const std::size_t np = (nb + kPiece - 1) / kPiece;
          std::atomic<bool> good{true};
          // pieces; the last may run past the file's end (a short read
          // there is fine once the table's own bytes are in)
          auto piece = [&](std::size_t k) {
            const std::uint64_t p0 = a0 + (std::uint64_t)k * kPiece;
            const std::size_t want =
                std::min<std::size_t>(kPiece, nb - k * kPiece);
            const std::uint64_t need_end = std::min<std::uint64_t>(
                p0 + want, hi);
            std::size_t done = 0;
            while (done < want && !P.res_stop.load()) {
              const ssize_t r = ::pread(P.g_fd_nc, d + k * kPiece + done,
                                        want - done, (off_t)(p0 + done));
              if (r < 0 && errno == EINTR) { continue; }
              if (r <= 0) { break; }
              done += (std::size_t)r;
            }
            if (p0 + done < need_end) { good = false; }
          };
          auto* pp = &piece;
          dispatch_apply(np,
                         dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,
                                                   0),
                         ^(std::size_t k) { (*pp)(k); });
          if (!good.load() || P.res_stop.load()) { return SharedBuffer{}; }
          return o;
        },
        "qwen4exp-ple-table");
    if (b.empty()) { return false; }
    P.res_w[c] = std::move(b);
    P.g_res_lead[c] = (std::size_t)(lo - a0);
    *bytes += nb;
    P.res_bytes.store(*bytes, std::memory_order_release);
    P.res_ready.store((int)(c + 1), std::memory_order_release);
  }
  return true;
}

std::size_t
MetalQwenModel::ple_resident_bytes() const
{
  return _ple ? _ple->res_bytes.load(std::memory_order_acquire) : 0;
}

std::size_t
MetalQwenModel::ple_table_bytes() const
{
  if (!_ple || _ple->res_w.empty()) { return 0; }
  const Ple& P = *_ple;
  if (P.g_type >= 0) {
    // the chunks as held (each on the 4 KB grid: up to two pages more)
    constexpr std::uint64_t kGrid = 4096;
    std::size_t n = 0;
    for (std::size_t c = 0; c < P.res_w.size(); ++c) {
      const std::int64_t r0 = (std::int64_t)c * P.g_res_rows;
      const std::int64_t nr = std::min(P.g_res_rows, P.shard_rows - r0);
      const std::uint64_t lo = P.g_off + (std::uint64_t)r0 * P.row_w;
      const std::uint64_t hi = lo + (std::uint64_t)nr * P.row_w;
      const std::uint64_t a0 = lo & ~(kGrid - 1);
      n += (std::size_t)(((hi - a0) + kGrid - 1) & ~(kGrid - 1));
    }
    return n;
  }
  std::size_t n = 0;
  auto add = [&](const std::string& nm) {
    if (const auto* ti = _ws->src().info(nm)) { n += (std::size_t)ti->nbytes; }
  };
  for (std::size_t i = 0; i < P.wname.size(); ++i) {
    add(P.wname[i]);
    if (P.bits != 0) {
      add(P.sname[i]);
      add(P.bname[i]);
    }
  }
  return n;
}

// The n-gram hash tables as the reference builds them
// (Qwen4ExpTextNGramEmbedding.__init__, transformers' qwen4_exp): a
// multiplier an n-gram position off splitmix64 of the seed, odd and under
// half of int64's max over the vocabulary; head h's vocabulary the
// (h + 1)-th prime past the base less one, the offsets their running sum.
// The one PLE layer is index 0 of the config's PLE layers.
void
MetalQwenModel::ple_hash_tables(const Config& c,
                                std::vector<std::int64_t>& mult,
                                std::vector<std::int64_t>& sizes,
                                std::vector<std::int64_t>& offsets)
{
  constexpr std::uint64_t kGamma = 0x9E3779B97F4A7C15ull;
  constexpr std::uint64_t kM1 = 0xBF58476D1CE4E5B9ull;
  constexpr std::uint64_t kM2 = 0x94D049BB133111EBull;
  constexpr std::int64_t kPrime1 = 10007;
  constexpr int ple_index = 0;
  auto splitmix = [&](std::uint64_t v) {
    v += kGamma;
    v = (v ^ (v >> 30)) * kM1;
    v = (v ^ (v >> 27)) * kM2;
    return v ^ (v >> 31);
  };
  const std::int64_t mmax = std::numeric_limits<std::int64_t>::max() /
                            std::max<std::int64_t>(c.vocab, 1);
  const std::uint64_t half = (std::uint64_t)std::max<std::int64_t>(
      1, mmax / 2);
  const std::uint64_t base =
      (std::uint64_t)(c.ple_seed + kPrime1 * ple_index);
  mult.clear();
  for (int i = 0; i < c.ple_ngram; ++i) {
    const std::uint64_t v = base + kGamma * (std::uint64_t)(i + 1);
    mult.push_back((std::int64_t)(2 * (splitmix(v) % half) + 1));
  }
  auto prime = [](std::int64_t v) {
    if (v < 2) { return false; }
    if (v % 2 == 0) { return v == 2; }
    for (std::int64_t d = 3; d * d <= v; d += 2) {
      if (v % d == 0) { return false; }
    }
    return true;
  };
  const int heads = (c.ple_ngram - 1) * c.ple_heads_per_ngram;
  sizes.clear();
  offsets.clear();
  std::int64_t p = c.ple_vocab_base - 1, total = 0;
  for (int g = 0; g < (ple_index + 1) * heads; ++g) {
    ++p;
    while (!prime(p)) { ++p; }
    if (g < ple_index * heads) { continue; }
    sizes.push_back(p);
    offsets.push_back(total);
    total += p;
  }
}

bool
MetalQwenModel::ple_resident_done() const
{
  return _ple && !_ple->res_w.empty() &&
         _ple->res_ready.load(std::memory_order_acquire) ==
             (int)(_ple->g_type >= 0 ? _ple->res_w.size()
                                     : _ple->wname.size());
}

// ---- The n-gram PLE rows ----------------------------------------------

bool
MetalQwenModel::hc_ple_ahead_()
{
  static const bool on = [] {
    const char* e = std::getenv("VPIPE_QWEN_PLE_AHEAD");
    return e == nullptr || std::atoi(e) != 0;
  }();
  return on;
}

void
MetalQwenModel::HcPleAhead::wait()
{
  if (group == nullptr) { return; }
  auto* g = static_cast<dispatch_group_t>(group);
  dispatch_group_wait(g, DISPATCH_TIME_FOREVER);
  dispatch_release(g);
  group = nullptr;
}

bool
MetalQwenModel::ple_embed_(const SharedBuffer* state_in,
                           const SharedBuffer* state_out,
                           std::span<const std::int32_t> ids,
                           SharedBuffer& out, std::string* err)
{
  std::int64_t h0 = 0, h1 = 0;
  if (!ple_prev_(state_in, state_out, &h0, &h1, err) ||
      !ple_rows_(h0, h1, ids, out, err)) {
    return false;
  }
  ple_note_(state_out, h0, h1, ids);
  return true;
}

bool
MetalQwenModel::ple_prev_(const SharedBuffer* state_in,
                          const SharedBuffer* state_out, std::int64_t* h0,
                          std::int64_t* h1, std::string* err) const
{
  const Ple& P = *_ple;
  // The context's last two tokens (stored + 1; 0 = none, which is EOS --
  // a fresh context's history is two EOS, as the reference pads it).
  if (state_in == nullptr || state_out == nullptr ||
      state_in->byte_size() < P.ids_off + 8 ||
      state_out->byte_size() < P.ids_off + 8) {
    if (err != nullptr) { *err = "no PLE state for this context"; }
    return false;
  }
  const auto* st = reinterpret_cast<const std::int32_t*>(
      static_cast<const std::uint8_t*>(state_in->contents()) + P.ids_off);
  *h0 = st[0] > 0 ? st[0] - 1 : _cfg.ple_eos;
  *h1 = st[1] > 0 ? st[1] - 1 : _cfg.ple_eos;
  return true;
}

void
MetalQwenModel::ple_note_(const SharedBuffer* state_out, std::int64_t h0,
                          std::int64_t h1,
                          std::span<const std::int32_t> ids) const
{
  // the last two tokens after `ids`, as ple_prev_ reads them
  const std::size_t n = ids.size();
  const std::int64_t a = n >= 2 ? ids[n - 2] : n == 1 ? h1 : h0;
  const std::int64_t b = n >= 1 ? ids[n - 1] : h1;
  auto* st_out = reinterpret_cast<std::int32_t*>(
      static_cast<std::uint8_t*>(state_out->contents()) + _ple->ids_off);
  st_out[0] = (std::int32_t)a + 1;
  st_out[1] = (std::int32_t)b + 1;
}

bool
MetalQwenModel::ple_rows_(std::int64_t h0, std::int64_t h1,
                          std::span<const std::int32_t> ids,
                          SharedBuffer& out, std::string* err,
                          std::span<const int> parent)
{
  const Config& c = _cfg;
  const Ple& P = *_ple;
  const int n = (int)ids.size();
  const int heads = (int)P.sizes.size(), G = c.ple_ngram;
  const std::int64_t eos = c.ple_eos;
  std::vector<std::int64_t> h((std::size_t)n + 2);
  h[0] = h0;
  h[1] = h1;
  for (int t = 0; t < n; ++t) { h[(std::size_t)t + 2] = ids[(std::size_t)t]; }
  // Row ids [n, heads]: the reference's _shift_right_ignore_eos -- the
  // token `s` back is EOS when an EOS lies strictly between it and this
  // one -- then each order's mix of the shifted tokens, hashed per head.
  std::vector<std::int64_t> rows((std::size_t)n * heads);
  const bool tree = !parent.empty() && (int)parent.size() == n;
  for (int t = 0; t < n; ++t) {
    const int pos = t + 2;
    std::int64_t sh[8];
    if (tree) {
      // the token s back along t's path (then the history's two)
      std::int64_t loc[8];
      int x = t, past = 0;
      for (int s = 0; s < G; ++s) {
        if (x >= 0) {
          loc[s] = ids[(std::size_t)x];
          x = parent[(std::size_t)x];
        } else {
          loc[s] = past++ == 0 ? h1 : h0;
        }
      }
      for (int s = 0; s < G; ++s) {
        bool cut = false;
        for (int q = 1; q <= s - 1; ++q) {
          if (loc[q] == eos) { cut = true; }
        }
        sh[s] = cut ? eos : loc[s];
      }
    } else {
    for (int s = 0; s < G; ++s) {
      bool cut = false;
      for (int q = pos - s + 1; q <= pos - 1; ++q) {
        if (h[(std::size_t)q] == eos) { cut = true; }
      }
      sh[s] = cut ? eos : h[(std::size_t)(pos - s)];
    }
    }
    for (int g = 2; g <= G; ++g) {
      std::int64_t mix = sh[0] * P.mult[0];
      for (int k = 1; k < g; ++k) { mix ^= sh[k] * P.mult[(std::size_t)k]; }
      for (int j = 0; j < c.ple_heads_per_ngram; ++j) {
        const int hh = (g - 2) * c.ple_heads_per_ngram + j;
        const std::int64_t m = mix % P.sizes[(std::size_t)hh];
        rows[(std::size_t)t * heads + hh] =
            (m < 0 ? m + P.sizes[(std::size_t)hh] : m) +
            P.offsets[(std::size_t)hh];
      }
    }
  }
  // The rows, dequantized: [n, heads * head_dim] in the compute dtype.
  // EACH DISTINCT ROW READ ONCE (a lookup's row repeats wherever its
  // n-gram does): the lookups ordered by row, the first of each run read
  // into its own place and the run's others copied from there. The reads
  // go UNCACHED: a lookup is three small reads of a 32 GB table, and
  // concurrent preads of cached pages serialize -- MEASURED on the M4 Pro,
  // a cold 8192-token prefill's 393K reads took 4.9 s through the page
  // cache. VPIPE_QWEN_PLE_DEDUP=0 reads every lookup,
  // VPIPE_QWEN_PLE_CACHED=1 through the page cache (A/Bs).
  static const bool kDedup = [] {
    const char* e = std::getenv("VPIPE_QWEN_PLE_DEDUP");
    return e == nullptr || std::atoi(e) != 0;
  }();
  static const bool kCached = [] {
    const char* e = std::getenv("VPIPE_QWEN_PLE_CACHED");
    return e != nullptr && std::atoi(e) != 0;
  }();
  const bool gguf = P.g_type >= 0;
  const SafetensorsRanges* rr =
      gguf ? nullptr
           : (kCached || !P.rows_nc ? P.rows.get() : P.rows_nc.get());
  const int gfd = kCached ? P.g_fd : P.g_fd_nc;
  const int D = P.head_dim;
  out = _mc->make_shared_buffer((std::size_t)n * heads * D * 2);
  if (out.empty()) { return false; }
  auto* o = static_cast<std::uint16_t*>(out.contents());
  const std::size_t NL = rows.size();
  std::vector<std::uint32_t> ord(NL);
  for (std::size_t i = 0; i < NL; ++i) { ord[i] = (std::uint32_t)i; }
  std::vector<std::uint32_t> run0;              // each run's start in ord
  if (kDedup) {
    std::sort(ord.begin(), ord.end(), [&](std::uint32_t a, std::uint32_t b) {
      return rows[a] != rows[b] ? rows[a] < rows[b] : a < b;
    });
    for (std::size_t k = 0; k < NL; ++k) {
      if (k == 0 || rows[ord[k]] != rows[ord[k - 1]]) {
        run0.push_back((std::uint32_t)k);
      }
    }
  } else {
    run0.resize(NL);
    for (std::size_t k = 0; k < NL; ++k) { run0[k] = (std::uint32_t)k; }
  }
  run0.push_back((std::uint32_t)NL);
  const std::size_t runs = run0.size() - 1;
  _ple->lookups = NL;
  _ple->distinct = runs;
  std::atomic<bool> ok{true};
  const bool bf16 = c.use_bf16;
  const std::size_t rowb = (std::size_t)D * 2;
  // The shards in memory so far (Config::ple_resident): their rows are
  // read from there, the same bytes the file holds.
  const std::size_t ready =
      (std::size_t)P.res_ready.load(std::memory_order_acquire);
  parallel_reads_(runs, [&](std::size_t lo, std::size_t hi) {
    std::vector<std::uint8_t> w(P.row_w), s(P.row_s), b(P.row_s);
    for (std::size_t u = lo; u < hi && ok.load(); ++u) {
      const std::size_t i = ord[run0[u]];
      const std::int64_t r = rows[i];
      if (gguf) {
        // A GGUF's row: its blocks, decoded (the table holds no
        // weight_scale but 1) -- from its chunk in memory where that is
        // in, else from the file.
        std::uint16_t* d = o + i * (std::size_t)D;
        if (r < 0 || r >= P.shard_rows) {
          ok = false;
          return;
        }
        const std::size_t ci =
            P.g_res_rows > 0 ? (std::size_t)(r / P.g_res_rows) : ready;
        const std::uint8_t* src = w.data();
        if (ci < ready) {
          src = static_cast<const std::uint8_t*>(P.res_w[ci].contents()) +
                P.g_res_lead[ci] +
                (std::size_t)(r % P.g_res_rows) * P.row_w;
        } else {
          const std::uint64_t at = P.g_off + (std::uint64_t)r * P.row_w;
          if (::pread(gfd, w.data(), P.row_w, (off_t)at) !=
              (ssize_t)P.row_w) {
            ok = false;
            return;
          }
        }
        if (!qwen4exp_rows((std::uint32_t)P.g_type, src, 1, D, bf16, d)) {
          ok = false;
          return;
        }
        for (std::uint32_t k = run0[u] + 1; k < run0[u + 1]; ++k) {
          std::memcpy(o + (std::size_t)ord[k] * D, d, rowb);
        }
        continue;
      }
      std::size_t sh = (std::size_t)(r / P.shard_rows);
      std::size_t lr = (std::size_t)(r % P.shard_rows);
      if (!P.shard_start.empty()) {
        // shards of unequal sizes: the last that starts at or before r
        const auto it = std::upper_bound(P.shard_start.begin(),
                                         P.shard_start.end(), r);
        sh = (std::size_t)(it - P.shard_start.begin()) - 1;
        lr = (std::size_t)(r - P.shard_start[sh]);
      }
      const bool mem = sh < ready;
      // A row in memory: its shard's place in its chunk.
      auto at = [&](const std::vector<SharedBuffer>& t, int spc,
                    std::size_t sb, std::size_t rb) {
        return static_cast<const std::uint8_t*>(
                   t[sh / (std::size_t)spc].contents()) +
               (sh % (std::size_t)spc) * sb + lr * rb;
      };
      const std::uint8_t* wp =
          mem ? at(P.res_w, P.res_spc_w, P.shard_wb, P.row_w) : w.data();
      if (sh >= P.wname.size() ||
          (!mem && !rr->read(P.wname[sh], lr * P.row_w, P.row_w, w.data()))) {
        ok = false;
        return;
      }
      std::uint16_t* d = o + i * (std::size_t)D;
      if (P.bits == 0) {
        // Unquantized: the stored value, as the reference's table holds
        // it, by weight_scale.
        for (int j = 0; j < D; ++j) {
          const float v = stored_f32_(wp, (std::size_t)j,
                                      P.dense_dtype) * P.scale;
          d[j] = f32_elt_(v, bf16);
        }
      } else {
        const std::uint8_t* sp =
            mem ? at(P.res_s, P.res_spc_s, P.shard_sb, P.row_s) : s.data();
        const std::uint8_t* bp =
            mem ? at(P.res_b, P.res_spc_s, P.shard_sb, P.row_s) : b.data();
        if (!mem &&
            (!rr->read(P.sname[sh], lr * P.row_s, P.row_s, s.data()) ||
             !rr->read(P.bname[sh], lr * P.row_s, P.row_s, b.data()))) {
          ok = false;
          return;
        }
        const std::string dt = P.scales_bf16 ? "BF16" : "F16";
        for (int j = 0; j < D; ++j) {
          const float sc = stored_f32_(sp, (std::size_t)(j / P.group), dt);
          const float bi = stored_f32_(bp, (std::size_t)(j / P.group), dt);
          const unsigned q = code_at_(wp, P.bits, j, P.row_w);
          // The reference's table holds the dequantized value in bf16 and
          // multiplies the gathered row by weight_scale; an f16 run rounds
          // once (a bf16 table is coarser than the f16 compute).
          const float dq = sc * (float)q + bi;
          const float v = (bf16 ? bf16_f32_(f32_bf16_(dq)) : dq) * P.scale;
          d[j] = f32_elt_(v, bf16);
        }
      }
      for (std::uint32_t k = run0[u] + 1; k < run0[u + 1]; ++k) {
        std::memcpy(o + (std::size_t)ord[k] * D, d, rowb);
      }
    }
  });
  if (!ok) {
    if (err != nullptr) { *err = "an n-gram table row did not read"; }
    return false;
  }
  return true;
}

// ---- The n-gram rows on the GPU ----------------------------------------

namespace {

// ple_rows_gpu_f16's arguments (qwen4_hc.metal PleGpuArgs: the same
// layout, the 8-byte fields first).
struct PleGpuArgs {
  std::int64_t mult[8];
  std::int64_t sizes[32];
  std::int64_t offsets[32];
  std::int64_t shard_rows, eos;
  std::uint64_t shard_wb, shard_sb;
  std::int32_t heads, hpn, G, D, bits, group, spc_w, spc_s;
  std::int32_t row_w, row_s, n, note, scales_bf16, elt_bf16;
  std::uint32_t ids_off;
  float scale;
};
static_assert(sizeof(PleGpuArgs) == 672, "PleGpuArgs: the kernel's layout");

}  // namespace

bool
MetalQwenModel::hc_dev_ids_ok_() const
{
  static const bool kOn = [] {
    const char* e = std::getenv("VPIPE_QWEN_PLE_GPU");
    return e != nullptr && std::atoi(e) != 0;
  }();
  if (!kOn || !_cfg.hc() || !embed_in_stream_ok_()) { return false; }
  if (_ple == nullptr) { return true; }
  const Ple& P = *_ple;
  return _fn_ple_rows_gpu.valid() && _fn_ple_ids_note.valid() &&
         P.bits >= 2 && P.bits <= 8 && P.group > 0 && P.head_dim > 0 &&
         _cfg.ple_ngram >= 2 && _cfg.ple_ngram <= 3 &&
         (int)P.mult.size() >= _cfg.ple_ngram && P.sizes.size() <= 32 &&
         P.res_even && ple_resident_done() && !P.res_w.empty() &&
         P.res_w.size() <= (std::size_t)Ple::kResChunksW &&
         !P.res_s.empty() &&
         P.res_s.size() <= (std::size_t)Ple::kResChunksS;
}

void
MetalQwenModel::encode_ple_rows_gpu_(ComputeEncoder& enc,
                                     const SharedBuffer& ids, int n,
                                     const SharedBuffer& st_in,
                                     const SharedBuffer& st_out,
                                     const SharedBuffer& out)
{
  const Config& c = _cfg;
  const Ple& P = *_ple;
  PleGpuArgs a{};
  for (int k = 0; k < c.ple_ngram; ++k) { a.mult[k] = P.mult[(std::size_t)k]; }
  const int heads = (int)P.sizes.size();
  for (int h = 0; h < heads; ++h) {
    a.sizes[h] = P.sizes[(std::size_t)h];
    a.offsets[h] = P.offsets[(std::size_t)h];
  }
  a.shard_rows = P.shard_rows;
  a.eos = c.ple_eos;
  a.shard_wb = P.shard_wb;
  a.shard_sb = P.shard_sb;
  a.heads = heads;
  a.hpn = c.ple_heads_per_ngram;
  a.G = c.ple_ngram;
  a.D = P.head_dim;
  a.bits = P.bits;
  a.group = P.group;
  a.spc_w = P.res_spc_w;
  a.spc_s = P.res_spc_s;
  a.row_w = (std::int32_t)P.row_w;
  a.row_s = (std::int32_t)P.row_s;
  a.n = n;
  // In place, the last two ids go after every row has read the two before.
  const bool apart = st_in.contents() != st_out.contents();
  a.note = apart ? 1 : 0;
  a.scales_bf16 = P.scales_bf16 ? 1 : 0;
  a.elt_bf16 = c.use_bf16 ? 1 : 0;
  a.ids_off = (std::uint32_t)P.ids_off;
  a.scale = P.scale;
  enc.set_function(_fn_ple_rows_gpu);
  enc.set_buffer(0, ids);
  enc.set_buffer(1, st_in);
  enc.set_buffer(2, st_out);
  enc.set_buffer(3, out);
  enc.set_constant(4, a);
  for (int k = 0; k < Ple::kResChunksW; ++k) {
    enc.set_buffer(5 + k, P.res_w[std::min<std::size_t>(
                              (std::size_t)k, P.res_w.size() - 1)]);
  }
  for (int k = 0; k < Ple::kResChunksS; ++k) {
    const std::size_t i = std::min<std::size_t>((std::size_t)k,
                                                P.res_s.size() - 1);
    enc.set_buffer(13 + k, P.res_s[i]);
    enc.set_buffer(17 + k, P.res_b[i]);
  }
  enc.dispatch({32u * (unsigned)heads, (unsigned)n, 1u}, {32, 1, 1});
  if (!apart) {
    enc.set_function(_fn_ple_ids_note);
    enc.set_buffer(0, ids);
    enc.set_buffer(1, st_in);
    enc.set_buffer(2, st_out);
    enc.set_constant(4, a);
    enc.dispatch({1, 1, 1}, {1, 1, 1});
  }
}

// ---- The forward ------------------------------------------------------

std::vector<float>
MetalQwenModel::prefill_hc_spliced(
    ContextId cid, const std::vector<float>& emb,
    const std::vector<std::int32_t>& ids,
    const std::vector<std::int32_t>& position_ids, int n,
    std::vector<float>* all_logits)
{
  const Config& c = _cfg;
  const int H = c.hidden;
  if (!c.hc() || n <= 0 || (int)ids.size() != n ||
      emb.size() < (std::size_t)n * H ||
      (!position_ids.empty() && position_ids.size() < (std::size_t)3 * n)) {
    return {};
  }
  const bool mrope = !position_ids.empty();
  const bool bf16 = c.use_bf16;
  auto store = [&](float f) -> std::uint16_t { return f32_elt_(f, bf16); };
  // In pieces, as prefill(): a piece's rows, and its mROPE tables
  // [rows, rotary_dim] (cat([f, f]) layout, each pair's axis by the
  // interleaved sections) -- the head primed piece by piece the same way.
  static const bool no_seed = std::getenv("VPIPE_MTP_NO_SEED") != nullptr;
  const bool prime = _hc_mtp != nullptr && _mtp_seed_enabled && !no_seed &&
                     _dflash == nullptr;
  const int rd = c.rotary_dim, half = rd / 2;
  const auto* invf = static_cast<const float*>(_inv_freq.contents());
  const int piece = hc_piece_(n);
  std::vector<float> r;
  SharedBuffer resid;
  HcRun run;
  if (prime) { run.resid = &resid; }
  if (all_logits != nullptr) { all_logits->clear(); }
  const HcTaps taps = hc_taps_begin_(cid, n, piece);
  HcPleAhead ple_ahead;
  run.ple_ahead = hc_ple_ahead_() ? &ple_ahead : nullptr;
  for (int i0 = 0; i0 < n; i0 += piece) {
    const int m = std::min(piece, n - i0);
    hc_taps_piece_(taps, i0, m, run);
    run.ple_next = i0 + m < n
                       ? std::span<const std::int32_t>(
                             ids.data() + i0 + m,
                             (std::size_t)std::min(piece, n - i0 - m))
                       : std::span<const std::int32_t>();
    SharedBuffer x = _mc->make_shared_buffer((std::size_t)m * H * 2);
    if (x.empty()) { return {}; }
    auto* xp = static_cast<std::uint16_t*>(x.contents());
    for (std::size_t k = 0; k < (std::size_t)m * H; ++k) {
      xp[k] = store(emb[(std::size_t)i0 * H + k]);
    }
    SharedBuffer cosb, sinb;
    if (mrope) {
      cosb = _mc->make_shared_buffer((std::size_t)m * rd * 2);
      sinb = _mc->make_shared_buffer((std::size_t)m * rd * 2);
      if (cosb.empty() || sinb.empty()) { return {}; }
      auto* cp = static_cast<std::uint16_t*>(cosb.contents());
      auto* sp = static_cast<std::uint16_t*>(sinb.contents());
      for (int t = 0; t < m; ++t) {
        for (int d = 0; d < half; ++d) {
          const int axis = d < (int)_mrope_axis.size() ? _mrope_axis[d] : 0;
          const float pos =
              (float)position_ids[(std::size_t)axis * n + i0 + t];
          const float ang = pos * invf[d];
          const std::uint16_t cc = store(std::cos(ang));
          const std::uint16_t ss = store(std::sin(ang));
          cp[(std::size_t)t * rd + d] = cc;
          cp[(std::size_t)t * rd + half + d] = cc;
          sp[(std::size_t)t * rd + d] = ss;
          sp[(std::size_t)t * rd + half + d] = ss;
        }
      }
    }
    std::vector<std::int32_t> ppos;
    if (mrope) {
      ppos.resize((std::size_t)3 * m);
      for (int a = 0; a < 3; ++a) {
        for (int t = 0; t < m; ++t) {
          ppos[(std::size_t)a * m + t] =
              position_ids[(std::size_t)a * n + i0 + t];
        }
      }
      run.mrope_pos = ppos.data();
    }
    const std::span<const std::int32_t> part(ids.data() + i0, (std::size_t)m);
    std::vector<float> rows;
    r = forward_hc_(cid, part, &x, mrope ? &cosb : nullptr,
                    mrope ? &sinb : nullptr, -1,
                    all_logits != nullptr ? &rows : nullptr, &run);
    run.mrope_pos = nullptr;
    if (all_logits != nullptr) {
      all_logits->insert(all_logits->end(), rows.begin(), rows.end());
    }
    if (r.empty() || !hc_taps_ingest_(taps, i0, m, run)) { return {}; }
    if (prime && !hc_mtp_prime_(cid, resid, part, _ctx->seq_len_of(cid),
                                nullptr)) {
      if (const SessionContextIntf* s = _mc->session()) {
        s->warn(fmt("[qwen] the MTP head's prompt priming failed; it "
                    "drafts from what it holds"));
      }
    }
  }
  return r;
}

bool
MetalQwenModel::hc_refuse_embeddings_()
{
  if (!_hc_embed_warned) {
    _hc_embed_warned = true;
    if (const SessionContextIntf* s = _mc->session()) {
      s->warn(fmt("[qwen] Qwen3.8-Flash-Next takes token ids (its n-gram "
                  "embedding hashes them): a prefill from embeddings alone "
                  "is refused -- an image or video turn goes through "
                  "prefill_hc_spliced, which carries them"));
    }
  }
  return false;
}

std::vector<float>
MetalQwenModel::prefill_all_logits(ContextId cid,
                                   const std::vector<std::int32_t>& ids,
                                   std::vector<float>* mtp_logits)
{
  if (!_cfg.hc() || ids.empty()) { return {}; }
  std::vector<float> all;
  SharedBuffer resid;
  HcRun r;
  const bool prime = _hc_mtp != nullptr && mtp_logits != nullptr;
  if (prime) { r.resid = &resid; }
  if (forward_hc_(cid, std::span<const std::int32_t>(ids), nullptr, nullptr,
                  nullptr, -1, &all, &r).empty()) {
    return {};
  }
  if (prime && !hc_mtp_prime_(cid, resid, ids, _ctx->seq_len_of(cid),
                              mtp_logits)) {
    return {};
  }
  return all;
}

std::vector<float>
MetalQwenModel::forward_hc_(ContextId cid, std::span<const std::int32_t> ids,
                            const SharedBuffer* embeds,
                            const SharedBuffer* mrope_cos,
                            const SharedBuffer* mrope_sin, int rope_pos,
                            std::vector<float>* all_logits,
                            const HcRun* run_in)
{
  static const HcRun kPlain;
  const HcRun& run = run_in != nullptr ? *run_in : kPlain;
  const Config& c = _cfg;
  const int n = (int)ids.size();
  if (n <= 0) { return {}; }
  // A batched decode step: a context a row (HcRun::seg_cids).
  const bool bat = !run.seg_cids.empty();
  // Every row a DECODE row -- a decode step's, a verify's few, a batched
  // forward's up to kHcBatchRows (kernels limited to 8 rows take them in
  // runs of 8): the prefill's kernels never run.
  const bool drows = n <= 8 || bat;
  // VPIPE_QWEN_HC_BATCH_SKIP=<letters> (TIMING ONLY, wrong answers): the
  // per-context work skipped for every context but the first -- g the
  // linear layers, a the attention, q the QSA keys -- to price each.
  static const std::string kBatSkip = [] {
    const char* e = std::getenv("VPIPE_QWEN_HC_BATCH_SKIP");
    return std::string(e != nullptr ? e : "");
  }();
  auto bskip = [&](char k, int t) {
    return t > 0 && kBatSkip.find(k) != std::string::npos;
  };
  // Its segments: a context's rows each (a row apiece unless seg_rows).
  const int nseg = (int)run.seg_cids.size();
  bool seg_ok = !bat || (run.seg_rows.empty() ? nseg == n
                         : (int)run.seg_rows.size() == nseg);
  if (bat && seg_ok && !run.seg_rows.empty()) {
    int tot = 0;
    for (const int r : run.seg_rows) {
      // (a context's rows at most 8: the GDN prework keeps a row's conv
      // outputs and norm partials in 8-deep arrays)
      seg_ok = seg_ok && r >= 1 && r <= 8;
      tot += r;
    }
    seg_ok = seg_ok && tot == n;
  }
  if (bat && !run.seg_verify.empty() &&
      (int)run.seg_verify.size() != nseg) {
    seg_ok = false;
  }
  if (bat &&
      (!seg_ok || n > kHcBatchRows ||
       (!run.seg_rope.empty() && (int)run.seg_rope.size() != n) ||
       run.verify != nullptr || run.mtp_in != nullptr ||
       run.dev_ids != nullptr || run.ple_ahead != nullptr ||
       (run.tap_layers != nullptr && run.tap_row0 != 0) ||
       run.resid != nullptr ||
       run.mrope_pos != nullptr || run.pick != nullptr || run.no_head ||
       embeds != nullptr || mrope_cos != nullptr ||
       (all_logits == nullptr && !run.all_rows) ||
       !_decode_set.ready() || _cfg.head_dim != 256 ||
       _cfg.rotary_dim > _cfg.head_dim ||
       !_fn_hc_attn_prework.valid() || !_fn_hc_attn_post.valid() ||
       // the fused linear layers' kernels (a context a dispatch)
       _cfg.gdn_k_dim != 128 || _cfg.gdn_v_dim != 128 ||
       _cfg.gdn_conv_kernel > 9 || _cfg.key_dim() % 128 != 0 ||
       _cfg.gdn_v_heads * _cfg.gdn_v_dim != _cfg.value_dim() ||
       !_cfg.gdn_gate_sigmoid || !_fn_gdn_prework.valid() ||
       !_fn_gdn_step_ng.valid())) {
    return {};
  }
  // The ids on the GPU: `ids` is their count; nothing here reads them.
  const SharedBuffer* const dev = run.dev_ids;
  if (dev != nullptr &&
      (!hc_dev_ids_ok_() || run.mtp_in != nullptr ||
       run.ple_ahead != nullptr || dev->byte_size() < (std::size_t)n * 4)) {
    return {};
  }
  if (run.tap_layers != nullptr &&
      (run.taps == nullptr || !_fn_hc_stream_mean.valid() ||
       run.tap_row0 < 0 || run.tap_row0 >= n ||
       run.taps->byte_size() < run.tap_layers->size() *
                                   (std::size_t)(n - run.tap_row0) *
                                   c.hidden * 2)) {
    return {};
  }
  // The stack: the model's own, or the MTP head's one layer over its own
  // context, its streams fused from the main model's (no PLE there).
  HcVerify* const verify = run.verify;
  const bool mtp = run.mtp_in != nullptr;
  if (mtp && _hc_mtp == nullptr) { return {}; }
  ContextManager& cx = mtp ? *_hc_mtp->ctx : *_ctx;
  Layer* const lys = mtp ? &_hc_mtp->ly : _layers.data();
  const int nL = mtp ? 1 : c.n_layers;
  // The int8 prefill's split, for shapes an earlier piece recorded (as
  // forward_chunk_: its own command streams, no encoder open here; a
  // decode step's few rows never reach the int8 gate).
  if (_i8 && !drows && !mtp) { _i8->tune_pending(_mc); }
  if (!mtp) { tune_gdn_ndv_(n); }   // the DeltaNet step's dv rows
  const HcBlock& mixer = mtp ? _hc_mtp->mix : _hc_mix;
  const bool ple_on = _ple != nullptr && !mtp;
  const int H = c.hidden, S = c.hc_count, R = c.hc_lowrank, SH = S * H;
  const int D = c.head_dim, Hq = c.n_heads, Hkv = c.n_kv_heads;
  const int qd = c.qd(), kd = c.kd(), qdo = 2 * qd, Nfqkv = qdo + 2 * kd;
  const int Cd = c.gdn_conv_dim, keyd = c.key_dim(), vald = c.value_dim();
  const int Hv = c.gdn_v_heads, Dv = c.gdn_v_dim, Dk = c.gdn_k_dim;
  const int Hk = c.gdn_k_heads, Kc = c.gdn_conv_kernel;
  const int Nf = Cd + vald + 2 * Hv;
  const float eps = c.rms_eps;
  const float scale = 1.0f / std::sqrt((float)D);
  const SessionContextIntf* sess = _mc->session();
  ensure_decode_scratch_();
  tune_prefill_set_(n);
  // A linear layer's state in and out: ring slots 0 and 1 for a verify
  // that keeps its intermediate state, else the read / write slots (the
  // canonical buffer for both when the ring is off -- in place).
  const bool ring = verify != nullptr && verify->ring;
  auto conv_in = [&](int L) {
    return ring ? cx.conv_slot(cid, L, 0) : cx.conv_read(cid, L);
  };
  auto conv_out = [&](int L) {
    return ring ? cx.conv_slot(cid, L, 1) : cx.conv_write(cid, L);
  };
  auto ssm_in = [&](int L) {
    return ring ? cx.ssm_slot(cid, L, 0) : cx.ssm_read(cid, L);
  };
  auto ssm_out = [&](int L) {
    return ring ? cx.ssm_slot(cid, L, 1) : cx.ssm_write(cid, L);
  };

  // The PLE rows (CPU, from the table on disk) READ WHILE THE FIRST LAYER
  // RUNS: on a worker from here, waited for where the PLE's own kernels
  // are encoded (layer ple_layer) -- before that, the GPU runs layer 0 and
  // the cache reads its experts. A read that fails then fails the forward
  // and gives its K/V rows back (layer 0's recurrent state, rewritten in
  // place, cannot be). VPIPE_QWEN_PLE_ASYNC=0 reads them first, before
  // anything is encoded (an A/B).
  // VPIPE_QWEN_HC_PROFILE: a one-row step's time split -- the PLE rows
  // (host reads), the encode loop (which waits on the GPU at every expert
  // cache sync), and the last commit's wait.
  // =2: a prefill piece's GPU time by section, each committed and waited
  // for on its own (run with VPIPE_MC_CMDBUF_SPLIT=0, so a section is one
  // buffer): the sum is the piece's GPU time less what committing them in
  // turn gives up.
  static const int kProfLevel = [] {
    const char* e = std::getenv("VPIPE_QWEN_HC_PROFILE");
    return e != nullptr ? std::max(1, std::atoi(e)) : 0;
  }();
  static const bool kProf = kProfLevel > 0;
  static const bool kPleAsync = [] {
    const char* e = std::getenv("VPIPE_QWEN_PLE_ASYNC");
    return e == nullptr || std::atoi(e) != 0;
  }();
  using Clock = std::chrono::steady_clock;
  const auto tp0 = Clock::now();
  SharedBuffer ple_emb;
  // (The read's closure is the job's own: destroyed after the job waits
  // for it, whichever way the forward returns.)
  struct PleJob {
    dispatch_group_t group = nullptr;
    std::function<void()> fn;
    bool ok = true;
    std::string err;
    double wait_ms = 0.0;
    void join() {
      if (group == nullptr) { return; }
      const auto t = Clock::now();
      dispatch_group_wait(group, DISPATCH_TIME_FOREVER);
      dispatch_release(group);
      group = nullptr;
      wait_ms +=
          std::chrono::duration<double, std::milli>(Clock::now() - t).count();
    }
    ~PleJob() { join(); }
  } pj;
  // A cached MoE's few rows take the handshake (encode_moe_mlp_'s turns,
  // XhsRun): the linear layers' state out of place -- the caller's verify
  // ring, else the ring turned on here -- so a forward the GPU gave up a
  // wait in is redone from the state it found, its K/V rows given back.
  // Before the PLE's state is bound: its last two ids and its history ride
  // in its layer's conv state, read from the read slot, written to the
  // write slot. Not under a section profile (its marks wait anyway; the
  // same rule as `sprof`, below) or a prefill's n-gram read-ahead (a redo
  // would read the next piece's rows twice).
  const bool xprof = kProfLevel >= 2 && (n > 8 || kProfLevel >= 4) && !mtp;
  XhsRun xr;
  int xring = 0;
  const bool xhs = !bat && _xhs_ok && _xc != nullptr && !_xhs_redo &&
                   n <= kXhsRows && !xprof && run.ple_ahead == nullptr &&
                   (xring = xhs_ring_(cx, cid)) >= 0 && xhs_begin_(xr, n);
  // the ring turned on here goes at every way out, keeping what the
  // forward wrote only once it succeeded
  struct XRing {
    MetalQwenModel* m;
    ContextManager& cx;
    ContextId cid;
    bool on, keep = false;
    ~XRing() {
      if (!on) { return; }
      m->xhs_ring_off_(cx, cid, keep);
      // a forward that kept its state has waited for its GPU work: the
      // slots back to the pool, so a context between steps holds only
      // its state (a failed one keeps them -- work may be in flight; and
      // not in xhs_ring_off_, whose decode-step callers have only
      // encoded)
      if (keep) { cx.gdn_ring_free(cid); }
    }
  } xring_off{this, cx, cid, xring > 0};
  std::int64_t ple_h0 = 0, ple_h1 = 0;
  // A segment's first row and count (a batched forward's).
  std::vector<int> seg_r0((std::size_t)std::max(nseg, 0) + 1, 0);
  for (int g = 0; g < nseg; ++g) {
    seg_r0[(std::size_t)g + 1] =
        seg_r0[(std::size_t)g] +
        (run.seg_rows.empty() ? 1 : run.seg_rows[(std::size_t)g]);
  }
  auto seg_nr = [&](int g) {
    return seg_r0[(std::size_t)g + 1] - seg_r0[(std::size_t)g];
  };
  // DRAFT TREES (HcRun::seg_parent): a row's depth and its ancestors (its
  // own last) within its segment; a segment whose rows are not a chain is
  // TREED, and runs every per-row kernel's _tree twin.
  std::vector<int> t_depth((std::size_t)n, 0);
  std::vector<std::array<int, 8>> t_anc((std::size_t)n);
  std::vector<char> seg_treed((std::size_t)std::max(nseg, 0), 0);
  if (bat && !run.seg_parent.empty()) {
    if ((int)run.seg_parent.size() != n || !run.seg_rope.empty() ||
        !hc_tree_ready()) {
      return {};
    }
    for (int g = 0; g < nseg; ++g) {
      const int r0 = seg_r0[(std::size_t)g], nr = seg_nr(g);
      for (int j = 0; j < nr; ++j) {
        const int p = run.seg_parent[(std::size_t)(r0 + j)];
        if (j == 0 ? p != -1 : (p < 0 || p >= j)) { return {}; }
        auto& a = t_anc[(std::size_t)(r0 + j)];
        if (j == 0) {
          a[0] = 0;
          continue;
        }
        const int d = t_depth[(std::size_t)(r0 + p)] + 1;
        if (d >= 8) { return {}; }
        a = t_anc[(std::size_t)(r0 + p)];
        a[(std::size_t)d] = j;
        t_depth[(std::size_t)(r0 + j)] = d;
        if (p != j - 1) { seg_treed[(std::size_t)g] = 1; }
      }
    }
  }
  const bool any_treed =
      std::find(seg_treed.begin(), seg_treed.end(), 1) != seg_treed.end();
  // A segment's linear-layer state in and out: ring slots 0 and 1 where
  // its verify keeps them, else the read / write slots.
  auto seg_ring = [&](int g) {
    return !run.seg_verify.empty() && run.seg_verify[(std::size_t)g] &&
           run.seg_verify[(std::size_t)g]->ring;
  };
  auto sconv_in = [&](int g, int L) {
    const ContextId ci = run.seg_cids[(std::size_t)g];
    return seg_ring(g) ? cx.conv_slot(ci, L, 0) : cx.conv_read(ci, L);
  };
  auto sconv_out = [&](int g, int L) {
    const ContextId ci = run.seg_cids[(std::size_t)g];
    return seg_ring(g) ? cx.conv_slot(ci, L, 1) : cx.conv_write(ci, L);
  };
  auto sssm_in = [&](int g, int L) {
    const ContextId ci = run.seg_cids[(std::size_t)g];
    return seg_ring(g) ? cx.ssm_slot(ci, L, 0) : cx.ssm_read(ci, L);
  };
  auto sssm_out = [&](int g, int L) {
    const ContextId ci = run.seg_cids[(std::size_t)g];
    return seg_ring(g) ? cx.ssm_slot(ci, L, 1) : cx.ssm_write(ci, L);
  };
  if (ple_on && bat) {
    // Each segment after ITS context's last two tokens, into one buffer.
    std::vector<std::int64_t> h0s((std::size_t)nseg), h1s((std::size_t)nseg);
    std::vector<const SharedBuffer*> souts((std::size_t)nseg);
    for (int g = 0; g < nseg; ++g) {
      souts[(std::size_t)g] = sconv_out(g, c.ple_layer);
      if (!ple_prev_(sconv_in(g, c.ple_layer), souts[(std::size_t)g],
                     &h0s[(std::size_t)g], &h1s[(std::size_t)g], &pj.err)) {
        if (sess != nullptr) { sess->warn(fmt("[qwen] PLE: {}", pj.err)); }
        return {};
      }
    }
    // (a tree's rows: each after its own path -- its parents)
    std::vector<int> ple_par;
    if (any_treed) {
      ple_par.assign(run.seg_parent.begin(), run.seg_parent.end());
    }
    std::vector<char> ple_treed = seg_treed;
    pj.fn = [this, h0s, h1s, souts, seg_r0, nseg, ids, n, ple_par, ple_treed,
             &ple_emb, &pj] {
      const std::size_t rb = (std::size_t)_cfg.ple_dim * 2;
      ple_emb = _mc->make_shared_buffer((std::size_t)n * rb);
      if (ple_emb.empty()) {
        pj.ok = false;
        pj.err = "no memory for the n-gram rows";
        return;
      }
      for (int g = 0; g < nseg && pj.ok; ++g) {
        SharedBuffer rows;
        const int r0 = seg_r0[(std::size_t)g];
        const int nr = seg_r0[(std::size_t)g + 1] - r0;
        const auto part = ids.subspan((std::size_t)r0, (std::size_t)nr);
        pj.ok = ple_rows_(h0s[(std::size_t)g], h1s[(std::size_t)g], part,
                          rows, &pj.err,
                          ple_treed[(std::size_t)g]
                              ? std::span<const int>(ple_par.data() + r0,
                                                     (std::size_t)nr)
                              : std::span<const int>{});
        if (!pj.ok) { break; }
        std::memcpy(static_cast<std::uint8_t*>(ple_emb.contents()) +
                        (std::size_t)r0 * rb,
                    rows.contents(), (std::size_t)nr * rb);
      }
      if (!pj.ok) { return; }
      for (int g = 0; g < nseg; ++g) {
        const int r0 = seg_r0[(std::size_t)g];
        const int nr = seg_r0[(std::size_t)g + 1] - r0;
        ple_note_(souts[(std::size_t)g], h0s[(std::size_t)g],
                  h1s[(std::size_t)g],
                  ids.subspan((std::size_t)r0, (std::size_t)nr));
      }
    };
    if (kPleAsync) {
      pj.group = dispatch_group_create();
      std::function<void()>* const job = &pj.fn;
      dispatch_group_async(
          pj.group, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
          ^{ (*job)(); });
    } else {
      pj.fn();
      if (!pj.ok) {
        if (sess != nullptr) { sess->warn(fmt("[qwen] PLE: {}", pj.err)); }
        return {};
      }
    }
  } else if (ple_on && dev == nullptr) {
    const SharedBuffer* si = conv_in(c.ple_layer);
    const SharedBuffer* so = conv_out(c.ple_layer);
    if (!ple_prev_(si, so, &ple_h0, &ple_h1, &pj.err)) {
      if (sess != nullptr) { sess->warn(fmt("[qwen] PLE: {}", pj.err)); }
      return {};
    }
    // This piece's rows read ahead, if they are: the same ids after the
    // same two tokens.
    HcPleAhead* const ah = run.ple_ahead;
    const bool ahead =
        ah != nullptr && ah->group != nullptr && ah->h0 == ple_h0 &&
        ah->h1 == ple_h1 && ah->ids.size() == ids.size() &&
        std::equal(ids.begin(), ids.end(), ah->ids.begin());
    const std::int64_t h0 = ple_h0, h1 = ple_h1;
    pj.fn = [this, so, h0, h1, ids, ah, ahead, &ple_emb, &pj] {
      if (ahead) {
        ah->wait();
        pj.ok = ah->ok;
        pj.err = ah->err;
        ple_emb = std::move(ah->rows);
        ah->rows = {};
      } else {
        pj.ok = ple_rows_(h0, h1, ids, ple_emb, &pj.err);
      }
      if (pj.ok) { ple_note_(so, h0, h1, ids); }
    };
    if (kPleAsync) {
      pj.group = dispatch_group_create();
      std::function<void()>* const job = &pj.fn;
      dispatch_group_async(
          pj.group, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
          ^{ (*job)(); });
    } else {
      pj.fn();
      if (!pj.ok) {
        if (sess != nullptr) { sess->warn(fmt("[qwen] PLE: {}", pj.err)); }
        return {};
      }
    }
  }
  bool ple_failed = false;
  // KV slots for the n rows.
  struct Chunk { std::size_t page_off; int slot, src_off, cnt; };
  std::vector<Chunk> chunks;
  int q_offset = -1;
  // A batched forward's rows, a segment of a context each: each row's KV
  // slot and position, its segment's page table (a region of _hc_bpgt)
  // and whether that context's keys lie in page order.
  struct Seg {
    ContextId cid;
    int row0 = 0, nrows = 1, pos0 = 0, n_pages = 0, pt_uniform = 0;
    std::size_t pgt_off = 0;
  };
  struct Row {
    int seg = 0, pos = 0, rpos = 0;
    std::size_t page_off = 0;
    int slot = 0;
  };
  std::vector<Seg> segs;
  std::vector<Row> rows_of;
  const std::size_t bpgt_stride = (std::size_t)cx.max_pages() * 3;
  auto seg_rollback = [&] {
    for (const Seg& done : segs) { cx.kv_rollback(done.cid, done.nrows); }
  };
  if (bat) {
    if (_hc_bpgt.empty() ||
        _hc_bpgt.byte_size() < (std::size_t)kHcBatchRows * bpgt_stride * 4) {
      _hc_bpgt = _mc->make_shared_buffer((std::size_t)kHcBatchRows *
                                         bpgt_stride * 4);
      if (_hc_bpgt.empty()) { return {}; }
    }
    const int ptk = cx.page_tokens();
    rows_of.resize((std::size_t)n);
    for (int g = 0; g < nseg; ++g) {
      Seg sg;
      sg.cid = run.seg_cids[(std::size_t)g];
      sg.row0 = seg_r0[(std::size_t)g];
      sg.nrows = seg_nr(g);
      for (int j = 0; j < sg.nrows; ++j) {
        ContextManager::AppendSlot s = cx.append(sg.cid, 1);
        if (!s.valid()) {
          if (j > 0) { cx.kv_rollback(sg.cid, j); }
          seg_rollback();
          return {};
        }
        if (j == 0) { sg.pos0 = s.position; }
        const int t = sg.row0 + j;
        Row& rw = rows_of[(std::size_t)t];
        rw.seg = g;
        rw.page_off = (std::size_t)s.page_id.v * cx.page_stride_bytes();
        rw.slot = s.slot_offset;
        // (a tree's row: its LOGICAL position, the pos0 + its depth a
        // decode of its path would have it at; its K/V at its own slot)
        rw.pos = seg_treed[(std::size_t)g]
                     ? sg.pos0 + t_depth[(std::size_t)t] : s.position;
        // (a negative position: the KV slot's, as decode_batched_step's)
        rw.rpos = run.seg_rope.empty() || run.seg_rope[(std::size_t)t] < 0
                      ? rw.pos : run.seg_rope[(std::size_t)t];
      }
      sg.pgt_off = (std::size_t)g * bpgt_stride * 4;
      auto* pt = reinterpret_cast<std::int32_t*>(
          static_cast<std::uint8_t*>(_hc_bpgt.contents()) + sg.pgt_off);
      sg.n_pages = cx.fill_page_table(sg.cid, pt);
      sg.pt_uniform = 1;
      for (int p = 0; p < sg.n_pages && sg.pt_uniform != 0; ++p) {
        if (pt[p * 3 + 2] != p * ptk ||
            (p + 1 < sg.n_pages && pt[p * 3 + 1] != ptk)) {
          sg.pt_uniform = 0;
        }
      }
      segs.push_back(sg);
    }
  }
  // A tree's tables: [n][17] the attention's (depth, each ancestor's
  // element offset in a pool at kv head 0 -- its page's start and slot),
  // [n][12] the linear layers' and the n-gram conv's (depth, each
  // ancestor's row within its segment, the state snapshot to keep after
  // the row and to start it from). A row with a later child that is not
  // the next row keeps its state (a branch: at most 3 in 8 rows, each with
  // two children or more); a row whose parent is not the row before
  // starts from its parent's. Snapshots: 4 a treed segment, in its order.
  const std::size_t snap_n = (std::size_t)c.gdn_v_heads * c.gdn_v_dim *
                             c.gdn_k_dim;
  std::vector<int> seg_snap((std::size_t)std::max(nseg, 0), -1);
  if (any_treed) {
    auto grow = [&](SharedBuffer& b, std::size_t bytes) {
      if (b.empty() || b.byte_size() < bytes) {
        b = _mc->make_shared_buffer(bytes);
      }
      return !b.empty();
    };
    int ntree = 0;
    for (int g = 0; g < nseg; ++g) {
      if (seg_treed[(std::size_t)g]) { seg_snap[(std::size_t)g] = ntree++; }
    }
    if (!grow(_hc_ttab, (std::size_t)n * 17 * 4) ||
        !grow(_hc_gtab, (std::size_t)n * 12 * 4) ||
        !grow(_hc_snap, (std::size_t)ntree * 4 * snap_n * 4)) {
      seg_rollback();
      return {};
    }
    auto* tt = static_cast<std::int32_t*>(_hc_ttab.contents());
    auto* gt = static_cast<std::int32_t*>(_hc_gtab.contents());
    const int D0 = c.head_dim;
    for (int g = 0; g < nseg; ++g) {
      const int r0 = seg_r0[(std::size_t)g], nr = seg_nr(g);
      std::array<int, 8> slot;
      slot.fill(-1);
      int ns = 0;
      for (int j = 0; j < nr && seg_treed[(std::size_t)g]; ++j) {
        for (int q = j + 2; q < nr; ++q) {
          if (run.seg_parent[(std::size_t)(r0 + q)] == j) {
            slot[(std::size_t)j] = ns++;
            break;
          }
        }
      }
      if (ns > 4) {
        seg_rollback();
        return {};
      }
      for (int j = 0; j < nr; ++j) {
        const int t = r0 + j;
        const int d = t_depth[(std::size_t)t];
        std::int32_t* e = tt + (std::size_t)t * 17;
        std::int32_t* f = gt + (std::size_t)t * 12;
        e[0] = d;
        f[0] = d;
        for (int k = 0; k <= d; ++k) {
          const Row& ra = rows_of[(std::size_t)(r0 + t_anc[(std::size_t)t]
                                                           [(std::size_t)k])];
          e[1 + k] = (std::int32_t)(ra.page_off / 2 + (std::size_t)ra.slot *
                                    D0);
          f[1 + k] = t_anc[(std::size_t)t][(std::size_t)k];
        }
        const int p = run.seg_parent.empty()
                          ? j - 1 : run.seg_parent[(std::size_t)t];
        f[9] = slot[(std::size_t)j];
        f[10] = j > 0 && p != j - 1 ? slot[(std::size_t)p] : -1;
        if (f[10] < 0 && j > 0 && p != j - 1) {
          seg_rollback();
          return {};
        }
      }
    }
  }
  for (int written = bat ? n : 0; written < n;) {
    const int cap = cx.next_append_capacity(cid);
    const int cnt = std::min(n - written, cap);
    ContextManager::AppendSlot s = cx.append(cid, cnt);
    if (!s.valid()) { return {}; }
    if (q_offset < 0) { q_offset = s.position; }
    chunks.push_back({(std::size_t)s.page_id.v * cx.page_stride_bytes(),
                      s.slot_offset, written, cnt});
    written += cnt;
  }
  const int rpos0 = rope_pos >= 0 ? rope_pos : q_offset;
  const int page_tokens = cx.page_tokens();
  const int n_pages =
      cx.fill_page_table(cid, static_cast<std::int32_t*>(_pgtab.contents()));
  // Every page full and in position order but the last: the QSA attention
  // finds a key's page by division (else it searches the table).
  int pt_uniform = 1;
  {
    const auto* pt = static_cast<const std::int32_t*>(_pgtab.contents());
    for (int i = 0; i < n_pages && pt_uniform != 0; ++i) {
      if (pt[i * 3 + 2] != i * page_tokens ||
          (i + 1 < n_pages && pt[i * 3 + 1] != page_tokens)) {
        pt_uniform = 0;
      }
    }
  }
  // The indexer ropes its queries and its blocks' keys at the rows' RoPE
  // positions (qpos, below): an image's 3-axis ones when the caller passes
  // them with its mROPE tables, else text positions.
  if (c.qsa_heads > 0 && mrope_cos != nullptr && run.mrope_pos == nullptr &&
      !_hc_qsa_warned) {
    _hc_qsa_warned = true;
    if (sess != nullptr) {
      sess->warn(fmt("[qwen] Qwen3.8-Flash-Next: the QSA indexer places "
                     "image tokens' blocks at text positions; past {} "
                     "tokens an image's keys rank approximately",
                     c.qsa_budget + c.qsa_ratio - 1));
    }
  }

  SharedBuffer xg;
  // The host's ids gathered IN THE STREAM too (encode_embed_ids_: the
  // muxer's kernel and table, the same rows): fetch_text made a queue of
  // its own a call and waited for it -- ~0.5 ms of every decode step on
  // an M5 Ultra before its first dispatch was encoded.
  // VPIPE_QWEN_HC_EMBED_QUEUE=1 keeps fetch_text (an A/B).
  static const bool kEmbedQueue =
      std::getenv("VPIPE_QWEN_HC_EMBED_QUEUE") != nullptr;
  SharedBuffer host_ids;
  if (embeds == nullptr && dev == nullptr && !kEmbedQueue &&
      embed_in_stream_ok_()) {
    host_ids = _mc->make_shared_buffer((std::size_t)n * 4);
    if (!host_ids.empty()) {
      std::memcpy(host_ids.contents(), ids.data(), (std::size_t)n * 4);
    }
  }
  if (embeds == nullptr && (dev != nullptr || !host_ids.empty())) {
    // gathered from the ids in the stream, below
    xg = _mc->make_shared_buffer((std::size_t)n * c.hidden * 2);
  } else if (embeds == nullptr) {
    xg = _muxer->fetch_text(ids);
  }
  const SharedBuffer& x0 = embeds != nullptr ? *embeds : xg;
  if (x0.empty()) { return {}; }

  auto buf = [&](std::size_t e) { return _mc->make_shared_buffer(e * 2); };
  auto f32b = [&](std::size_t e) { return _mc->make_shared_buffer(e * 4); };
  // The forward's own scratch: kept between forwards, a slot a call in
  // order (each forward waits for its GPU work before it returns, so the
  // next finds them free) -- fifty allocations took ~0.3 ms of the CPU
  // before a step's first dispatch. VPIPE_QWEN_HC_SCRATCH=0 allocates
  // them anew. What outlives the forward (a verify's replay rows, the
  // residual handed out, members) is allocated as before.
  static const bool kKeep = [] {
    const char* e = std::getenv("VPIPE_QWEN_HC_SCRATCH");
    return e == nullptr || std::atoi(e) != 0;
  }();
  std::size_t slot = 0;
  auto scratch = [&](std::size_t bytes) {
    if (!kKeep) { return _mc->make_shared_buffer(bytes); }
    if (slot >= _hc_scratch.size()) { _hc_scratch.emplace_back(); }
    SharedBuffer& b = _hc_scratch[slot++];
    if (b.empty() || b.byte_size() < bytes) {
      b = _mc->make_shared_buffer(bytes);
    }
    return b.subview(0, bytes);
  };
  auto sbuf = [&](std::size_t e) { return scratch(e * 2); };
  auto sf32b = [&](std::size_t e) { return scratch(e * 4); };
  auto si32n = [&](std::size_t e) { return scratch(e * 4); };
  SharedBuffer X = sbuf((std::size_t)n * SH), hcn = sbuf((std::size_t)n * SH);
  SharedBuffer hcd = sbuf((std::size_t)n * R), hcu = sbuf((std::size_t)n * SH);
  SharedBuffer hcdi = sbuf((std::size_t)n * (R + S));
  SharedBuffer hci = sbuf((std::size_t)n * S), inj = sf32b((std::size_t)n * S);
  // A decode's and a verify's mixer blocks in two launches each (qwen4_hc
  // hcf_*: the six kernels' arithmetic, a block's injection pending into
  // the next block's norm), a verify's rows a grid slice each: four rows a
  // threadgroup normed and gathered every row of its slice -- 4x the work
  // and 20 KB of threadgroup memory -- and a verify of three ran 20.7 ms
  // a round against 18.5 so (M5 Ultra). VPIPE_QWEN_HCF_OFF=1 keeps the
  // six (an A/B); _RPS / _HPS (1, 2, 4) the down rows and up h a
  // simdgroup takes.
  static const bool kHcfOff = std::getenv("VPIPE_QWEN_HCF_OFF") != nullptr;
  auto hcf_knob = [](const char* k, int d) {
    const char* e = std::getenv(k);
    const int v = e != nullptr ? std::atoi(e) : d;
    return v == 1 ? 0 : v == 4 ? 2 : v == 2 ? 1 : (d == 1 ? 0 : 1);
  };
  static const int kHcfA = hcf_knob("VPIPE_QWEN_HCF_RPS", 1);
  static const int kHcfH = hcf_knob("VPIPE_QWEN_HCF_HPS", 1);
  // ...by half runs and row pairs (qwen4_hc hc_pre_half_* / hc_up_all_*:
  // the same bits): the norm's launch a row a slice up to two rows, then
  // two; the up launch the row kernel at one row, then pairs. A block, 1
  // / 2 / 4 / 8 rows, M5 Ultra: 18.0 / 23.3 / 37.2 / 64.4 us -> 16.5 /
  // 19.3 / 29.3 / 51.1 (qwen4_exp_kernels.hcf_bench); the M4 Pro gains
  // more (296 -> 208 us at eight). VPIPE_QWEN_HCF_PAIRS=0 keeps the rows
  // a slice each (and _RPS / _HPS apply).
  static const bool kHcfPairs = [] {
    const char* e = std::getenv("VPIPE_QWEN_HCF_PAIRS");
    return e == nullptr || std::atoi(e) != 0;
  }();
  // The fused kernels read w8 codes or the compute dtype as stored (a bf16
  // release's blocks): every block this forward runs must be the one kind
  // (a pack can leave them dense), and the choice holds for the whole
  // forward, since a block's injection is pending into the next.
  auto blk_q = [](const HcBlock& b) {
    return !b.ds.empty() && !b.us.empty();
  };
  auto blk_d = [](const HcBlock& b) {
    return b.ds.empty() && b.us.empty() && !b.dw.empty() && !b.uw.empty();
  };
  bool blocks_q = true, blocks_d = true;
  if (mtp) {
    const HcMtp& Mh = *_hc_mtp;
    blocks_q = blk_q(Mh.ly.hc_attn) && blk_q(Mh.ly.hc_mlp) && blk_q(Mh.mix);
    blocks_d = blk_d(Mh.ly.hc_attn) && blk_d(Mh.ly.hc_mlp) && blk_d(Mh.mix);
  } else {
    blocks_q = blk_q(_hc_mix);
    blocks_d = blk_d(_hc_mix);
    for (const Layer& lq : _layers) {
      blocks_q = blocks_q && blk_q(lq.hc_attn) && blk_q(lq.hc_mlp);
      blocks_d = blocks_d && blk_d(lq.hc_attn) && blk_d(lq.hc_mlp);
    }
  }
  // Dense blocks (a bf16 release's: Qwen4's) take the kernels' dense
  // twins, which read the compute dtype as stored -- the six kernels'
  // arithmetic over the same values, a row a decode's whatever the rows
  // (VPIPE_QWEN_HCF_DENSE=0 keeps the six: an A/B). At Flash-Next's width
  // (2560) and Qwen4's (2048).
  static const bool kHcfDenseOff = [] {
    const char* e = std::getenv("VPIPE_QWEN_HCF_DENSE");
    return e != nullptr && std::atoi(e) == 0;
  }();
  const bool hcf_dense = !blocks_q && blocks_d && !kHcfDenseOff;
  auto* const f_pre = hcf_dense ? _fn_hcf_pre_d : _fn_hcf_pre;
  auto* const f_up = hcf_dense ? _fn_hcf_up_d : _fn_hcf_up;
  auto* const f_ph = hcf_dense ? _fn_hcf_pre_half_d : _fn_hcf_pre_half;
  auto& f_ua = hcf_dense ? _fn_hcf_up_all_d : _fn_hcf_up_all;
  const bool hcf =
      !kHcfOff && drows && S == 4 && (H == 2560 || H == 2048) &&
      R % 64 == 0 && R <= 512 && H % (8 << kHcfH) == 0 &&
      (blocks_q || hcf_dense) && f_pre[kHcfA].valid() &&
      f_up[kHcfH].valid();
  const bool hcf_pairs = hcf && kHcfPairs && f_ph[0].valid() &&
                         f_ph[1].valid() && f_ua.valid();
  // A PREFILL's blocks on the matrix units in three launches (hc_pre's
  // `hcp`): the norm taking the last sublayer's injection and the inject
  // projection's partials, the down GEMM with silu and the injection
  // weights in its store, the up GEMM with the stream mix in its -- the
  // up output [rows, S*H] is never written, the normed rows read twice
  // rather than four times, and the residual once a block. The same
  // arithmetic and roundings as the seven passes (the normed rows and the
  // residual bit for bit; the GEMMs' tiles differ). MEASURED, M5 Ultra, a
  // block at 6667 rows: 3.06 -> 1.92 ms. VPIPE_QWEN_HCP=0 is the A/B.
  static const bool kHcpOff = [] {
    const char* e = std::getenv("VPIPE_QWEN_HCP");
    return e != nullptr && std::atoi(e) == 0;
  }();
  const bool hcp =
      !kHcpOff && !hcf && !drows && _use_mma && n >= _mma_min_m &&
      S == 4 && H % 64 == 0 && H <= 4096 && blocks_q &&
      (c.hc_group == 32 || c.hc_group == 64) && _fn_dequant8.valid() &&
      _fn_hc_rms8_pre.valid() && _fn_hc_down_silu.valid() &&
      _fn_hc_up_mix.valid();
  SharedBuffer hcf_parts, inj2;
  if (hcf) {
    hcf_parts = sf32b((std::size_t)n * 8 * (R + S));
    inj2 = sf32b((std::size_t)n * S);
  } else if (hcp) {
    hcf_parts = sf32b((std::size_t)n * S * S);
    inj2 = sf32b((std::size_t)n * S);
  }
  SharedBuffer hn = sbuf((std::size_t)n * H), y = sbuf((std::size_t)n * H);
  SharedBuffer qfull = sbuf((std::size_t)n * Nfqkv);
  SharedBuffer kbuf = sbuf((std::size_t)n * kd);
  SharedBuffer vbuf = sbuf((std::size_t)n * kd);
  SharedBuffer q3 = sbuf((std::size_t)n * qd);
  SharedBuffer gate3 = sbuf((std::size_t)n * qd);
  SharedBuffer qt = sbuf((std::size_t)n * qd + (std::size_t)32 * D);
  SharedBuffer kt = sbuf((std::size_t)n * kd), vt = sbuf((std::size_t)n * kd);
  SharedBuffer at = sbuf((std::size_t)n * qd), att = sbuf((std::size_t)n * qd);
  SharedBuffer mixqkv = sbuf((std::size_t)n * Nf);
  SharedBuffer zbuf = sbuf((std::size_t)n * vald);
  SharedBuffer abuf = sbuf((std::size_t)n * Hv);
  SharedBuffer bbuf = sbuf((std::size_t)n * Hv);
  SharedBuffer convout = sbuf((std::size_t)n * Cd);
  SharedBuffer gbuf = sf32b((std::size_t)n * Hv);
  SharedBuffer betabuf = sf32b((std::size_t)n * Hv);
  SharedBuffer ygdn = sbuf((std::size_t)n * vald);
  SharedBuffer normout = sbuf((std::size_t)n * vald);
  SharedBuffer kvp, gv, gvn_own;
  if (ple_on) {
    kvp = sbuf((std::size_t)n * (SH + H));
    gv = sbuf((std::size_t)n * SH);
    gvn_own = sbuf((std::size_t)n * SH);
    if (verify != nullptr) { verify->gvn = buf((std::size_t)n * SH); }
  }
  // A batched forward's segments keep their rows' gated n-gram streams
  // (a replay reads them): one buffer, a window of it each.
  SharedBuffer bat_gvn;
  if (ple_on && bat && !run.seg_verify.empty()) {
    bat_gvn = buf((std::size_t)n * SH);
    if (bat_gvn.empty()) { seg_rollback(); return {}; }
    for (int g = 0; g < nseg; ++g) {
      if (HcVerify* v = run.seg_verify[(std::size_t)g]) {
        v->gvn = bat_gvn.subview(
            (std::size_t)seg_r0[(std::size_t)g] * SH * 2,
            (std::size_t)seg_nr(g) * SH * 2);
      }
    }
  }
  const SharedBuffer& gvn =
      !bat_gvn.empty() ? bat_gvn
      : verify != nullptr && ple_on ? verify->gvn : gvn_own;
  if (ple_on && dev != nullptr) {
    ple_emb = sbuf((std::size_t)n * c.ple_dim);
  }
  // MoE scratch -- the shapes and tiers forward_chunk_ uses.
  const int K = c.top_k, np = n * K;
  auto i32n = [&](std::size_t e) {
    return _mc->make_shared_buffer(e * sizeof(std::int32_t));
  };
  SharedBuffer moe_logits = sbuf((std::size_t)n * c.n_experts);
  SharedBuffer moe_eid = si32n((std::size_t)np), moe_w = sbuf((std::size_t)np);
  SharedBuffer moe_act = sbuf((std::size_t)np * c.moe_inner);
  SharedBuffer moe_part = sbuf((std::size_t)np * H);
  SharedBuffer moe_out = sbuf((std::size_t)n * H);
  SharedBuffer moe_ssg = sbuf((std::size_t)n * c.moe_shared_inner);
  SharedBuffer moe_sout = sbuf((std::size_t)n * H);
  SharedBuffer moe_gate = sbuf((std::size_t)n);
  const bool grouped = [&] {
    if (const char* e = std::getenv("VPIPE_QWEN_MOE_GROUPED")) {
      return std::atoi(e) != 0;
    }
    return n >= 64;
  }();
  // Unquantized experts have no grouped-GEMV tier: their grouped rows take
  // the 32-row tiles at any count (encode_moe_mlp_ sends a GEMV grouping
  // to the pairs).
  const bool steel = grouped && [&] {
    if (const char* e = std::getenv("VPIPE_QWEN_MOE_STEEL")) {
      return std::atoi(e) != 0;
    }
    return _x_dense || moe_steel_(n);
  }();
  const int maxm = steel ? 32 : 2;
  // the counts by slot, the tiles by expert (a layer's step fills at most
  // n_experts slots; forward_chunk_'s note)
  const int moe_x = _xc && !_x_ident ? _xc->slots() : c.n_experts;
  const int maxtiles =
      grouped ? (np + maxm - 1) / maxm + std::min(c.n_experts, np) : 0;
  const int npad = maxtiles * maxm;
  auto gi = [&](std::size_t e) { return grouped ? si32n(e) : SharedBuffer{}; };
  SharedBuffer g_hist = gi((std::size_t)moe_x), g_boff = gi((std::size_t)moe_x);
  SharedBuffer g_curs = gi((std::size_t)moe_x);
  SharedBuffer g_t2e = gi((std::size_t)maxtiles), g_ntile = gi(1);
  SharedBuffer g_items = steel ? gi((std::size_t)maxtiles) : SharedBuffer{};
  SharedBuffer g_srow = gi((std::size_t)npad), g_sdst = gi((std::size_t)npad);
  SharedBuffer g_gact = grouped ? sbuf((std::size_t)npad * c.moe_inner)
                                : SharedBuffer{};
  SharedBuffer g_gdout = (grouped && !steel) ? sbuf((std::size_t)npad * H)
                                             : SharedBuffer{};
  // QSA scratch: the index projection, its normed + RoPE'd queries, and
  // per sparse-row batch the block scores and the selected tokens.
  // VPIPE_QWEN_QSA_OFF: dense attention at every length (the A/B that
  // shows what the indexer does past budget + ratio - 1 tokens).
  static const bool kQsaOff = std::getenv("VPIPE_QWEN_QSA_OFF") != nullptr;
  const bool qsa = c.qsa_heads > 0 && !kQsaOff;
  const int qh = c.qsa_heads, qdim = c.qsa_head_dim, ratio = c.qsa_ratio;
  const int qW = (qh + 1) * qdim, kblk = qsa ? c.qsa_budget / ratio : 0;
  const int thr = qsa ? c.qsa_budget + ratio - 1
                      : std::numeric_limits<int>::max();
  const int r_s = qsa ? std::clamp(thr - q_offset, 0, n) : n;
  const int sel_w = kblk * ratio + ratio - 1;
  // The dense rows of a piece that also has sparse ones, compact.
  const bool part_dense = qsa && r_s > 0 && r_s < n;
  SharedBuffer qtd, atd;
  if (part_dense) {
    qtd = sbuf((std::size_t)r_s * qd + (std::size_t)32 * D);
    atd = sbuf((std::size_t)r_s * qd);
  }
  // A batched step: a context's row at a time, so the scores are one
  // row's, at the longest context's block count.
  int bat_far = 0;                 // the furthest position among its rows
  bool bat_sparse = false;         // a row past budget + ratio - 1
  for (const Row& rw : rows_of) {
    bat_far = std::max(bat_far, rw.pos);
    bat_sparse = bat_sparse || (qsa && rw.pos >= thr);
  }
  const int nb_cap = bat ? (bat_far + 1) / std::max(ratio, 1)
                         : (q_offset + n) / std::max(ratio, 1);
  const int qrb =
      bat ? (bat_sparse ? 1 : 0)
          : std::min(qsa_batch_rows_(q_offset + n, ratio, sel_w), n - r_s);
  SharedBuffer ixb, ixq, qs_sc, qs_sel, qs_nsel, qpos, qs_part;
  // A decode step's and a verify's sparse rows: their selected keys in
  // chunks over many threadgroups, then combined (qsa_attn_part_f16).
  // VPIPE_QWEN_QSA_PART=0 keeps a threadgroup a (head, row) (an A/B).
  static const bool kQsaPart = [] {
    const char* e = std::getenv("VPIPE_QWEN_QSA_PART");
    return e == nullptr || std::atoi(e) != 0;
  }();
  constexpr int kQsaChunk = 64;            // qwen4_hc.metal's
  // A decode step's and a verify's select in two phases (qsa_topk_chunk /
  // _merge) past 8 chunks of kQsaTopkChunk blocks -- 128K tokens -- where
  // one threadgroup's walk over every block was the select's cost: 77 us
  // a layer at 32K blocks, 165 at 64K on an M4 Pro. Under 8 chunks it
  // loses (the dispatch and a chunk's selection are its floor).
  // VPIPE_QWEN_QSA_TWO=0 keeps the one select; =2 takes it from 1 chunk
  // (the tests' arm).
  constexpr int kQsaTopkChunk = 4096;      // qwen4_hc.metal's
  static const int kQsaTwo = [] {
    const char* e = std::getenv("VPIPE_QWEN_QSA_TWO");
    return e != nullptr ? std::atoi(e) : 1;
  }();
  const int qs_nch = (sel_w + kQsaChunk - 1) / kQsaChunk;
  const bool qtwo = qsa && kQsaTwo > 0 && drows && 8 * kblk <=
                    kQsaTopkChunk && _fn_qsa_topk_chunk.valid() &&
                    _fn_qsa_topk_merge.valid();
  const bool qpart = qsa && kQsaPart && drows && D <= 256 &&
                     qs_nch <= 64 && _fn_qsa_attn_part.valid() &&
                     _fn_qsa_attn_comb.valid();
  if (qsa) {
    ixb = sbuf((std::size_t)n * qW);
    // Padded by a score tile's rows: qsa_score_mma_f16 reads to its end.
    ixq = sbuf((std::size_t)(n + 32) * qh * qdim);
    // Each row's RoPE position, three axes: text rows the same on all.
    qpos = si32n((std::size_t)n * 3);
    auto* qp = static_cast<std::int32_t*>(qpos.contents());
    for (int i = 0; i < n; ++i) {
      for (int a = 0; a < 3; ++a) {
        qp[(std::size_t)i * 3 + a] =
            bat ? rows_of[(std::size_t)i].rpos
            : run.mrope_pos != nullptr
                ? run.mrope_pos[(std::size_t)a * n + i] : rpos0 + i;
      }
    }
    if (_hc_axis.empty()) {
      const int half = c.rotary_dim / 2;
      _hc_axis = i32n((std::size_t)half);
      auto* ax = static_cast<std::int32_t*>(_hc_axis.contents());
      for (int d = 0; d < half; ++d) {
        ax[d] = d < (int)_mrope_axis.size() ? _mrope_axis[(std::size_t)d] : 0;
      }
    }
    if (qrb > 0) {
      qs_sc = sf32b((std::size_t)qrb * nb_cap);
      qs_sel = si32n((std::size_t)qrb * sel_w);
      qs_nsel = si32n((std::size_t)qrb);
      if (qpart) {
        qs_part = sf32b((std::size_t)qrb * Hq * qs_nch * (2 + D));
      }
    }
  }
  std::vector<int> full_ord((std::size_t)nL, -1);
  for (int L = 0, f = 0; L < nL; ++L) {
    if (lys[L].is_full) { full_ord[(std::size_t)L] = f++; }
  }
  const int n_out = all_logits != nullptr || run.all_rows ? n : 1;
  // VPIPE_QWEN_HC_DUMP=<dir>: the residual after the layers the golden
  // keeps (0, 1, 2, 3, 7, 23, last), every row, raw f32 resid_L<l>.f32 --
  // the debugging view that finds the first layer a run departs at.
  // VPIPE_QWEN_QSA_DUMP=<file>: the last row's QSA selection per full
  // layer alone, [12][sel_w tokens + count] int32 (what the tests read).
  const char* const kDump = std::getenv("VPIPE_QWEN_HC_DUMP");
  const char* const kSelDump = std::getenv("VPIPE_QWEN_QSA_DUMP");
  std::vector<int> dump_layers;
  std::vector<SharedBuffer> dumps;
  SharedBuffer dump_sel;      // the last row's QSA tokens per full layer
  if (kDump != nullptr && !mtp) {
    dump_layers = {0, 1, 2, 3, 7, 23, c.n_layers - 1};
    for (std::size_t i = 0; i < dump_layers.size(); ++i) {
      dumps.push_back(buf((std::size_t)n * SH));
    }
  }
  if ((kDump != nullptr || kSelDump != nullptr) && !mtp && qsa &&
      r_s < n) {
    dump_sel = i32n((std::size_t)16 * (sel_w + 1));
    std::memset(dump_sel.contents(), 0xff, dump_sel.byte_size());
  }
  if (_hc_logits.empty() ||
      _hc_logits.byte_size() < (std::size_t)n_out * c.vocab * 2) {
    _hc_logits = buf((std::size_t)n_out * c.vocab);
  }

  const auto tp1 = Clock::now();
  // One stream for every pass (a fresh queue's first commit costs 1-2 ms).
  metal_compute::CommandStream& stream = spec_stream_();
  enum { kSecEmbed, kSecPle, kSecHc, kSecProj, kSecAttnPre, kSecAttnDense,
         kSecScore, kSecIndex, kSecAttn, kSecGdn, kSecGdnStep, kSecRoute,
         kSecExperts, kSecShared, kSecHead,
         // level 3: the hyper-connections' parts
         kSecHcInj, kSecHcNorm, kSecHcDown, kSecHcIp, kSecHcUp, kSecHcMix,
         kSecs };
  double sec_ms[kSecs] = {};
  // =4: a decode step's and a verify's sections too (n <= 8), averaged
  // over each row count's forwards.
  const bool sprof =
      kProfLevel >= 2 && (n > 8 || kProfLevel >= 4) && !mtp;
  // UNQUANTIZED PROJECTIONS (Qwen4's release): the decode's dense GEMVs --
  // every projection, the router, the head -- 32 values a lane in place of
  // 8 (dense_gemv_t_v32_f16, dense_decode.metal: on an M5 Ultra 898 /
  // 828 / 1149 GB/s at the GDN in-projection, q|k|v and the 1 GB head
  // against 645 / 620 / 432). The one-row GEMV and the verify's rows
  // swap together (one kernel, a row from tid.x), so a verify row is still
  // a decode row. Other sums than the 8-value kernel's: other bits.
  // VPIPE_QWEN_GEMV32=0 keeps the 8-value kernel.
  if (!_gemv32_decided) {
    _gemv32_decided = true;
    static const bool kGemv32 = [] {
      const char* e = std::getenv("VPIPE_QWEN_GEMV32");
      return e == nullptr || std::atoi(e) != 0;
    }();
    const Layer& l0 = _layers.front();
    const bool pdense = l0.is_full ? l0.qs.empty() : l0.iqs.empty();
    if (kGemv32 && pdense && (!l0.qw.empty() || !l0.iqw.empty())) {
      if (!_lib_dense_decode.valid()) {
        _lib_dense_decode = _mc->load_library(
            std::string("dense_decode") + (c.use_bf16 ? "_bf16" : ""));
      }
      auto f1 = _lib_dense_decode.function("dense_gemv_t_v32_f16");
      auto f2 = _lib_dense_decode.function("dense_gemv_t_v32_f16");
      if (f1.valid() && f2.valid()) {
        _fn_dense_gemv = std::move(f1);
        _fn_hc_dense_gemv_rows = std::move(f2);
      }
    }
  }
  {
    ComputeEncoder enc = stream.begin_compute();
    auto mark = [&](int sec) {
      if (!sprof) { return; }
      enc.end();
      auto f = stream.commit();
      (void)f.wait_ok();
      sec_ms[sec] += f.gpu_times().gpu_s * 1e3;
      enc = stream.begin_compute();
    };
    // Level 3: the hyper-connections' parts apart (their sum is kSecHc).
    auto mark3 = [&](int sec) {
      if (kProfLevel >= 3) { mark(sec); }
    };
    const std::function<void(int)> moe_mark = [&](int k) {
      mark(kSecRoute + k);
    };
    struct MoeProf {
      const std::function<void(int)>*& p;
      ~MoeProf() { p = nullptr; }
    } moe_prof{_moe_prof};
    _moe_prof = sprof ? &moe_mark : nullptr;
    // y[rows, N] = xin[rows, Kk] @ W^T: a w8 projection at the model's
    // group (qmv a row, the matrix-core dense GEMM over a dequantized copy
    // on an M5 past its floor, else the steel GEMM) or a dense one (no
    // scales; a verify's few rows each as a decode step's one, as the
    // dense router's).
    auto mm_one = [&](const SharedBuffer& w, const SharedBuffer& s,
                      const SharedBuffer& b, const SharedBuffer& xin,
                      const SharedBuffer& yo, int Kk, int N, int rows) {
      // A decode's or a verify's few rows on the matrix units, every
      // format (hc_nax_rows_): one kernel whatever the rows.
      if (hc_nax_rows_(enc, w, s, b, xin, yo, Kk, N, rows)) { return; }
      if (s.empty()) {
        if (rows == 1) {
          dense_gemv_(enc, w, xin, 0, yo, 0, Kk, N);
        } else if (rows <= 8) {
          enc.set_function(_fn_hc_dense_gemv_rows);
          enc.set_buffer(0, xin); enc.set_buffer(1, w);
          enc.set_buffer(2, yo);
          enc.set_constant(3, Kk); enc.set_constant(4, N);
          enc.dispatch({32u * (unsigned)rows,
                        (unsigned)(((N + 7) / 8) * 2), 1}, {32, 2, 1});
        } else {
          dense_gemm_(enc, w, xin, yo, Kk, N, rows);
        }
        return;
      }
      // A 4-bit pack's projection kept as stored (hc_w4_set_).
      if (hc_is_w4_(w, s, Kk, N)) {
        hc_mm4_(enc, w, s, b, xin, yo, Kk, N, rows);
        return;
      }
      // A LONG row (the mixers' 4 x 2560): K split across a threadgroup's
      // simdgroups, its runs added in order -- 3.5-8x the qmv a decode row,
      // 8-12x the batched GEMV at a verify's four, and a row the same bits
      // alone or batched, so the verify still keeps the decode's tokens.
      // ...and a prefill's injection (4 outputs: a matrix tile is 128 or
      // 256 wide), the same kernel a few rows a threadgroup.
      if (Kk >= kHcSplitK && (rows <= 8 || N <= 16)) {
        const bool few = N <= 64;
        enc.set_function(few ? _fn_hc_qmv8_sk16 : _fn_hc_qmv8_sk8);
        enc.set_buffer(0, w); enc.set_buffer(1, s); enc.set_buffer(2, b);
        enc.set_buffer(3, xin); enc.set_buffer(4, yo);
        enc.set_constant(5, Kk); enc.set_constant(6, N);
        enc.set_constant(7, rows);
        const unsigned ks = few ? 16 : 8;
        enc.dispatch({32, ks * (unsigned)N, (unsigned)((rows + 3) / 4)},
                     {32, ks, 1});
        return;
      }
      // A verify's two to four rows through the decode's own qmv, a row a
      // threadgroup column (grid.x = 32 rows): its sums the decode's by
      // construction, the rows' weight reads meeting in the cache. The
      // batched GEMV's four rows a simdgroup ran the 6144 -> 2560 output
      // projection in 41 us at two rows (qmv 22) and 52 at four (31) on an
      // M5 Ultra. Past 128 MB of weights (the 636 MB LM head) the rows'
      // reads miss the cache -- 2.2 ms at four against the batch's 0.61
      // -- and the batch stays. VPIPE_QWEN_QMV_ROWS=0 keeps it everywhere
      // (an A/B).
      // FIVE TO EIGHT ROWS (a DFlash verify at block 8) the same way: the
      // batched GEMV took them in two passes over the weights, four rows
      // a simdgroup. VPIPE_QWEN_QMV_ROWS=<n> caps the rows taking it (0
      // none; default 8).
      static const int kQmvRows = [] {
        const char* e = std::getenv("VPIPE_QWEN_QMV_ROWS");
        return e == nullptr ? 8 : std::clamp(std::atoi(e), 0, 8);
      }();
      if (rows == 1 || (rows <= kQmvRows &&
                        (std::size_t)N * (std::size_t)Kk <= (128u << 20))) {
        enc.set_function(_fn_qmv);
        enc.set_buffer(0, w); enc.set_buffer(1, s); enc.set_buffer(2, b);
        enc.set_buffer(3, xin); enc.set_buffer(4, yo);
        enc.set_constant(5, Kk); enc.set_constant(6, N);
        enc.dispatch({32u * (unsigned)rows, (unsigned)((N + 3) / 4), 1},
                     {32, 2, 1});
        return;
      }
      if (rows <= 8) {
        // A few rows (a verify): the batched GEMV, each row's sums as the
        // one-row qmv's -- the verify keeps the decode's tokens.
        enc.set_function(_fn_hc_qmv8_b4);
        enc.set_buffer(0, w); enc.set_buffer(1, s); enc.set_buffer(2, b);
        enc.set_buffer(3, xin); enc.set_buffer(4, yo);
        enc.set_constant(5, Kk); enc.set_constant(6, N);
        enc.set_constant(7, rows);
        enc.dispatch({32, (unsigned)((N + 3) / 4), (unsigned)((rows + 3) / 4)},
                     {32, 2, 1});
        return;
      }
      if (_use_mma && rows >= _mma_min_m) {
        // Dynamic-int8 (opt-in, LOSSY): the checkpoint's w8 codes straight
        // into the int8 GEMM, no dequant pass and no requant.
        // (Its kernels read scales a group of 64: at 32 the weight takes
        // the dequant below.)
        if (_i8 && c.hc_group == 64 &&
            (i8_fast_affine_(enc, w, s, b, 8, xin, yo, Kk, N, rows) ||
             _i8->gemm_affine(enc, xin, 0, w, s, b, 8, yo, 0, rows, N,
                              Kk))) {
          ++_i8_count;
          return;
        }
        const std::size_t need = (std::size_t)N * Kk * 2;
        if (_w_deq.empty() || _w_deq.byte_size() < need) {
          _w_deq = _mc->make_shared_buffer(need);
        }
        enc.set_function(_fn_dequant8);
        enc.set_buffer(0, w); enc.set_buffer(1, s); enc.set_buffer(2, b);
        enc.set_buffer(3, _w_deq);
        enc.set_constant(4, Kk); enc.set_constant(5, N);
        enc.dispatch({(unsigned)(Kk / 4), (unsigned)N, 1}, {64, 1, 1});
        dense_gemm_(enc, _w_deq, xin, yo, Kk, N, rows);
        return;
      }
      enc.set_function(_fn_qmm);
      enc.set_buffer(0, w); enc.set_buffer(1, s); enc.set_buffer(2, b);
      enc.set_buffer(3, xin); enc.set_buffer(4, yo);
      enc.set_constant(5, Kk); enc.set_constant(6, N);
      enc.set_constant(7, rows);
      enc.dispatch({(unsigned)(((N + 31) / 32) * 32),
                    (unsigned)(((rows + 31) / 32) * 2), 2}, {32, 2, 2});
    };
    // A batched forward's rows past 8 a projection the matrix-unit rows
    // do not take: in runs of 8 (each run's rows decode rows).
    auto mm = [&](const SharedBuffer& w, const SharedBuffer& s,
                  const SharedBuffer& b, const SharedBuffer& xin,
                  const SharedBuffer& yo, int Kk, int N, int rows) {
      if (rows <= 8 || !drows ||
          hc_nax_rows_(enc, w, s, b, xin, yo, Kk, N, rows)) {
        if (rows <= 8 || !drows) { mm_one(w, s, b, xin, yo, Kk, N, rows); }
        return;
      }
      for (int r0 = 0; r0 < rows; r0 += 8) {
        const int m = std::min(8, rows - r0);
        mm_one(w, s, b,
               xin.subview((std::size_t)r0 * Kk * 2, (std::size_t)m * Kk * 2),
               yo.subview((std::size_t)r0 * N * 2, (std::size_t)m * N * 2),
               Kk, N, m);
      }
    };
    // Grouped RMS with f32 (1 + w): `groups` H-wide groups a row.
    auto grms = [&](const SharedBuffer& xin, const SharedBuffer& w,
                    const SharedBuffer& yo, int Hd, int groups, int rows) {
      // A prefill's rows: 8 values a load (a decode step and a verify
      // keep the other kernel's sums).
      const bool v8 = !drows && Hd % 8 == 0 && Hd <= 4096 &&
                      _fn_hc_rms8.valid();
      enc.set_function(v8 ? _fn_hc_rms8 : _fn_hc_rms);
      enc.set_buffer(0, xin); enc.set_buffer(1, w); enc.set_buffer(2, yo);
      enc.set_constant(3, Hd); enc.set_constant(4, groups);
      enc.set_constant(5, eps);
      if (v8) {
        enc.dispatch({64, (unsigned)groups, (unsigned)rows}, {64, 1, 1});
      } else {
        enc.dispatch({256, (unsigned)groups, (unsigned)rows}, {256, 1, 1});
      }
    };
    auto rms = [&](const SharedBuffer& xin, std::size_t xoff,
                   const SharedBuffer& w, const SharedBuffer& yo,
                   std::size_t yoff, int Rr, int Hd) {
      enc.set_function(rms_fn_(Hd, xoff, yoff));
      enc.set_buffer(0, xin, xoff); enc.set_buffer(1, w);
      enc.set_buffer(2, yo, yoff);
      enc.set_constant(3, Hd); enc.set_constant(4, eps);
      enc.dispatch({256, (unsigned)Rr, 1}, {256, 1, 1});
    };
    auto hslice = [&](const SharedBuffer& in, const SharedBuffer& out,
                      int Hh, int Ss, int W, int off, int block = 0,
                      int gstride = 0) {
      enc.set_function(_fn_head_slice);
      enc.set_buffer(0, in); enc.set_buffer(1, out);
      enc.set_constant(2, Hh); enc.set_constant(3, Ss);
      enc.set_constant(4, W); enc.set_constant(5, off);
      enc.set_constant(6, block); enc.set_constant(7, gstride);
      enc.dispatch({(unsigned)(Hh * W), 1, 1}, {256, 1, 1});
    };
    auto transpose = [&](const SharedBuffer& in, const SharedBuffer& out,
                         int A, int Bd) {
      enc.set_function(_fn_transpose);
      enc.set_buffer(0, in); enc.set_buffer(1, out);
      enc.set_constant(2, A); enc.set_constant(3, Bd); enc.set_constant(4, D);
      enc.dispatch({(unsigned)D, (unsigned)Bd, (unsigned)A},
                   {(unsigned)D, 1, 1});
    };
    auto rope = [&](const SharedBuffer& xb, int heads) {
      if (mrope_cos != nullptr) {
        enc.set_function(_fn_mrope);
        enc.set_buffer(0, xb); enc.set_buffer(1, *mrope_cos);
        enc.set_buffer(2, *mrope_sin);
        enc.set_constant(3, heads); enc.set_constant(4, n);
        enc.set_constant(5, D); enc.set_constant(6, c.rotary_dim);
      } else {
        enc.set_function(_fn_rope_partial);
        enc.set_buffer(0, xb); enc.set_buffer(1, _inv_freq);
        enc.set_constant(2, heads); enc.set_constant(3, n);
        enc.set_constant(4, D); enc.set_constant(5, c.rotary_dim);
        enc.set_constant(6, rpos0);
      }
      enc.dispatch({(unsigned)(c.rotary_dim / 2), (unsigned)n, (unsigned)heads},
                   {(unsigned)(c.rotary_dim / 2), 1, 1});
    };
    auto kv_write = [&](const SharedBuffer& src, const SharedBuffer& pool) {
      for (const Chunk& ch : chunks) {
        enc.set_function(_fn_kv_write_paged);
        enc.set_buffer(0, src); enc.set_buffer(1, pool, ch.page_off);
        enc.set_constant(2, page_tokens); enc.set_constant(3, D);
        enc.set_constant(4, n); enc.set_constant(5, ch.src_off);
        enc.set_constant(6, ch.slot);
        enc.dispatch({(unsigned)D, (unsigned)ch.cnt, (unsigned)Hkv},
                     {(unsigned)D, 1, 1});
      }
    };
    // The fused blocks' pending injection: a sublayer's output and its
    // weights, added to X by the next block (or hc_flush, where anything
    // else reads X). A block writes its weights into the buffer the
    // pending one is not in.
    const SharedBuffer* pend_y = nullptr;
    const SharedBuffer* pend_inj = &inj;
    const SharedBuffer* blk_inj = &inj;
    bool inj_alt = true;
    auto hc_flush = [&]() {
      if (pend_y == nullptr) { return; }
      enc.set_function(_fn_hc_inject);
      enc.set_buffer(0, X); enc.set_buffer(1, *pend_y);
      enc.set_buffer(2, *pend_inj);
      enc.set_constant(3, H); enc.set_constant(4, S);
      enc.dispatch({(unsigned)(H / 8), (unsigned)S, (unsigned)n},
                   {64, 1, 1});
      pend_y = nullptr;
    };
    // Hyper-connection gated residual: the mixed input into `xmix` [n, H];
    // the injection weights into `inj` (when the block injects).
    auto hc_pre = [&](const HcBlock& b, const SharedBuffer& xmix) {
      if (hcf) {
        const SharedBuffer& wi = inj_alt ? inj2 : inj;
        const int N = b.inject ? R + S : R;
        const int pend = pend_y != nullptr ? 1 : 0;
        // Unread without a pending injection: any buffer binds.
        const SharedBuffer& py = pend != 0 ? *pend_y : X;
        const SharedBuffer& pi = pend != 0 ? *pend_inj : wi;
        const int zt = n;   // a row a slice
        const int rps = 1 << kHcfA, hps = 1 << kHcfH;
        const int G = (N + 4 * rps - 1) / (4 * rps);
        const bool pairs = hcf_pairs;
        const int pm = n <= 2 ? 1 : 2;   // the norm's rows a threadgroup
        enc.set_function(pairs ? f_ph[pm - 1] : f_pre[kHcfA]);
        enc.set_buffer(0, X); enc.set_buffer(1, py); enc.set_buffer(2, pi);
        enc.set_buffer(3, b.norm); enc.set_buffer(4, hcn);
        // (dense: no scales or biases -- the weights bind there, unread)
        enc.set_buffer(5, b.dw);
        enc.set_buffer(6, hcf_dense ? b.dw : b.ds);
        enc.set_buffer(7, hcf_dense ? b.dw : b.db);
        enc.set_buffer(8, hcf_parts);
        enc.set_constant(9, H); enc.set_constant(10, N);
        enc.set_constant(11, n); enc.set_constant(12, eps);
        enc.set_constant(13, pend);
        if (pairs) {
          enc.dispatch({(unsigned)(256 * ((N + 7) / 8)), 8u,
                        (unsigned)((n + pm - 1) / pm)}, {256, 1, 1});
        } else {
          enc.dispatch({(unsigned)(256 * G), (unsigned)S, (unsigned)zt},
                       {256, 1, 1});
        }
        mark3(kSecHcDown);
        const bool up_pairs = pairs && n >= 2;
        enc.set_function(up_pairs ? f_ua : f_up[kHcfH]);
        enc.set_buffer(0, hcf_parts); enc.set_buffer(1, b.uw);
        enc.set_buffer(2, hcf_dense ? b.uw : b.us);
        enc.set_buffer(3, hcf_dense ? b.uw : b.ub);
        enc.set_buffer(4, hcn); enc.set_buffer(5, xmix);
        enc.set_buffer(6, wi); enc.set_buffer(7, X);
        enc.set_buffer(8, py); enc.set_buffer(9, pi);
        enc.set_constant(10, H); enc.set_constant(11, R);
        enc.set_constant(12, N); enc.set_constant(13, n);
        enc.set_constant(14, pend);
        if (up_pairs) {
          enc.dispatch({(unsigned)(256 * (H / 8)), 1u,
                        (unsigned)((n + 1) / 2)}, {256, 1, 1});
        } else {
          enc.dispatch({(unsigned)(256 * (H / (8 * hps))), 1u,
                        (unsigned)zt}, {256, 1, 1});
        }
        mark3(kSecHcUp);
        pend_y = nullptr;
        if (b.inject) {
          blk_inj = &wi;
          inj_alt = !inj_alt;
        }
        return;
      }
      if (hcp) {
        const SharedBuffer& wi = inj_alt ? inj2 : inj;
        const int pend = pend_y != nullptr ? 1 : 0;
        const SharedBuffer& py = pend != 0 ? *pend_y : X;
        const SharedBuffer& pi = pend != 0 ? *pend_inj : wi;
        const int wi_on = b.inject ? 1 : 0, gsz = c.hc_group;
        // The inject rows past the down rows (unread without them).
        const std::size_t wr = (std::size_t)SH;
        const std::size_t gr = (std::size_t)SH / c.hc_group * 2;
        const std::size_t ro = b.inject ? (std::size_t)R : 0;
        enc.set_function(_fn_hc_rms8_pre);
        enc.set_buffer(0, X); enc.set_buffer(1, b.norm);
        enc.set_buffer(2, hcn);
        enc.set_constant(3, H); enc.set_constant(4, S);
        enc.set_constant(5, eps);
        enc.set_buffer(6, py); enc.set_buffer(7, pi);
        enc.set_constant(8, pend);
        enc.set_buffer(9, b.dw, ro * wr); enc.set_buffer(10, b.ds, ro * gr);
        enc.set_buffer(11, b.db, ro * gr);
        enc.set_buffer(12, hcf_parts); enc.set_constant(13, wi_on);
        enc.set_constant(14, gsz);
        enc.dispatch({64, (unsigned)S, (unsigned)n}, {64, 1, 1});
        pend_y = nullptr;
        mark3(kSecHcNorm);
        // Both weights dequantized into the one scratch in turn (the
        // encoder's dispatches run in order).
        auto deq8 = [&](const SharedBuffer& w, const SharedBuffer& sc,
                        const SharedBuffer& bi, int Kk, int N) {
          const std::size_t need = (std::size_t)N * Kk * 2;
          if (_w_deq.empty() || _w_deq.byte_size() < need) {
            _w_deq = _mc->make_shared_buffer(need);
          }
          enc.set_function(_fn_dequant8);
          enc.set_buffer(0, w); enc.set_buffer(1, sc); enc.set_buffer(2, bi);
          enc.set_buffer(3, _w_deq);
          enc.set_constant(4, Kk); enc.set_constant(5, N);
          enc.dispatch({(unsigned)(Kk / 4), (unsigned)N, 1}, {64, 1, 1});
        };
        deq8(b.dw, b.ds, b.db, SH, R);
        enc.set_function(_fn_hc_down_silu);
        enc.set_buffer(0, hcn); enc.set_buffer(1, _w_deq);
        enc.set_buffer(2, hcd);
        enc.set_constant(3, SH); enc.set_constant(4, R);
        enc.set_constant(5, n); enc.set_constant(6, S);
        enc.set_buffer(7, hcf_parts); enc.set_buffer(8, wi);
        enc.set_constant(9, wi_on);
        enc.dispatch({(unsigned)((R + 63) / 64) * 256u,
                      (unsigned)((n + 127) / 128), 1}, {256, 1, 1});
        mark3(kSecHcDown);
        deq8(b.uw, b.us, b.ub, R, SH);
        enc.set_function(_fn_hc_up_mix);
        enc.set_buffer(0, hcd); enc.set_buffer(1, _w_deq);
        enc.set_buffer(2, hcn); enc.set_buffer(3, xmix);
        enc.set_constant(4, R); enc.set_constant(5, H);
        enc.set_constant(6, n);
        enc.dispatch({(unsigned)(H / 64) * 128u, (unsigned)((n + 63) / 64),
                      1}, {128, 1, 1});
        mark3(kSecHcUp);
        ++_hc_fused_blocks;
        if (b.inject) {
          blk_inj = &wi;
          inj_alt = !inj_alt;
        }
        return;
      }
      mark3(kSecHcInj);
      grms(X, b.norm, hcn, H, S, n);
      mark3(kSecHcNorm);
      if (b.inject && !drows) {
        // A prefill: the matrix's down rows and its injection's as views,
        // apart -- one 324-wide GEMM pads a sixth 64-wide int8 tile, the
        // injection's GEMV is cheaper.
        // (A row: w8 codes and its group's scales, or the compute dtype.)
        const bool dq = b.ds.empty();
        const std::size_t wr = (std::size_t)SH * (dq ? 2 : 1);
        const std::size_t gr = dq ? 0 : (std::size_t)SH / c.hc_group * 2;
        auto sv = [&](const SharedBuffer& t, std::size_t o, std::size_t k) {
          return dq ? SharedBuffer{} : t.subview(o, k);
        };
        mm(b.dw.subview(0, R * wr), sv(b.ds, 0, R * gr),
           sv(b.db, 0, R * gr), hcn, hcd, SH, R, n);
        mark3(kSecHcDown);
        mm(b.dw.subview(R * wr, S * wr), sv(b.ds, R * gr, S * gr),
           sv(b.db, R * gr, S * gr), hcn, hci, SH, S, n);
        enc.set_function(_fn_hc_act);
        enc.set_buffer(0, hcd); enc.set_buffer(1, hci);
        enc.set_buffer(2, inj);
      } else if (b.inject) {
        // down | inject in one projection, then split: silu(d / S) into
        // hcd (the up projection's input), 2 sigmoid(ir / S) into inj.
        mm(b.dw, b.ds, b.db, hcn, hcdi, SH, R + S, n);
        enc.set_function(_fn_hc_act_fused);
        enc.set_buffer(0, hcdi); enc.set_buffer(1, hcd);
        enc.set_buffer(2, inj);
      } else {
        mm(b.dw, b.ds, b.db, hcn, hcd, SH, R, n);
        mark3(kSecHcDown);
        enc.set_function(_fn_hc_act);
        enc.set_buffer(0, hcd); enc.set_buffer(1, hcd);
        enc.set_buffer(2, inj);
      }
      enc.set_constant(3, R); enc.set_constant(4, S); enc.set_constant(5, n);
      enc.set_constant(6, b.inject && !drows ? 1 : 0);
      enc.dispatch({(unsigned)(n * (R + S)), 1, 1}, {256, 1, 1});
      mark3(kSecHcIp);
      mm(b.uw, b.us, b.ub, hcd, hcu, R, SH, n);
      mark3(kSecHcUp);
      enc.set_function(_fn_hc_mix);
      enc.set_buffer(0, hcu); enc.set_buffer(1, hcn); enc.set_buffer(2, xmix);
      enc.set_constant(3, H); enc.set_constant(4, S);
      enc.dispatch({(unsigned)(H / 8), (unsigned)n, 1}, {64, 1, 1});
      mark3(kSecHcMix);
    };
    auto hc_post = [&](const SharedBuffer& yo) {
      if (hcf || hcp) {
        pend_y = &yo;
        pend_inj = blk_inj;
        return;
      }
      enc.set_function(_fn_hc_inject);
      enc.set_buffer(0, X); enc.set_buffer(1, yo); enc.set_buffer(2, inj);
      enc.set_constant(3, H); enc.set_constant(4, S);
      enc.dispatch({(unsigned)(H / 8), (unsigned)S, (unsigned)n},
                   {64, 1, 1});
    };

    if (dev != nullptr && embeds == nullptr) {
      (void)encode_embed_ids_(enc, *dev, 0, xg, n);
    } else if (!host_ids.empty()) {
      (void)encode_embed_ids_(enc, host_ids, 0, xg, n);
    }
    if (mtp) {
      // The head's streams: fc_hidden of each stream of the normed main
      // residual (one norm over all hc*H), plus fc_embedding of the normed
      // embedding of the next token, added to every stream (the injection
      // with weights 1).
      const HcMtp& M = *_hc_mtp;
      grms(*run.mtp_in, M.nh, hcn, SH, 1, n);
      mm(M.fhw, M.fhs, M.fhb, hcn, X, H, H, n * S);
      grms(x0, M.ne, hn, H, 1, n);
      mm(M.few, M.fes, M.feb, hn, y, H, H, n);
      std::fill_n(static_cast<float*>(inj.contents()), (std::size_t)n * S,
                  1.0f);
      hc_post(y);
    } else {
      // The embedding into every stream.
      enc.set_function(_fn_hc_tile);
      enc.set_buffer(0, x0); enc.set_buffer(1, X);
      enc.set_constant(2, H); enc.set_constant(3, S);
      enc.dispatch({(unsigned)H, (unsigned)S, (unsigned)n}, {256, 1, 1});
    }

    const bool use_pset = prefill_set_serves_(n);
    mark(kSecEmbed);
    for (int L = 0; L < nL; ++L) {
      Layer& ly = lys[L];
      if (ple_on && L == c.ple_layer) {
        if (dev != nullptr) {
          // hashed and gathered here, from the GPU's ids
          encode_ple_rows_gpu_(enc, *dev, n, *conv_in(L), *conv_out(L),
                               ple_emb);
        } else {
          pj.join();
          if (!pj.ok) {
            ple_failed = true;
            break;
          }
        }
        // The next piece's rows, read while this one runs.
        if (HcPleAhead* ah = run.ple_ahead;
            ah != nullptr && !run.ple_next.empty()) {
          ah->wait();
          ah->ids.assign(run.ple_next.begin(), run.ple_next.end());
          ah->h0 = n >= 2 ? ids[(std::size_t)n - 2] : ple_h1;
          ah->h1 = ids[(std::size_t)n - 1];
          ah->ok = false;
          ah->err.clear();
          auto* g = dispatch_group_create();
          ah->group = g;
          dispatch_group_async(
              g, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
                ah->ok = ple_rows_(ah->h0, ah->h1, ah->ids, ah->rows,
                                   &ah->err);
              });
        }
        hc_flush();
        // X += gv + silu(conv(gvn)): the n-gram rows gated per stream.
        const SharedBuffer* csp = bat ? nullptr : conv_in(L);
        const SharedBuffer* csop = bat ? nullptr : conv_out(L);
        mm(_ple->kvw, _ple->kvs, _ple->kvb, ple_emb, kvp, c.ple_dim, SH + H,
           n);
        enc.set_function(_fn_ple_gate);
        enc.set_buffer(0, kvp); enc.set_buffer(1, X);
        enc.set_buffer(2, _ple->nk); enc.set_buffer(3, _ple->nq);
        enc.set_buffer(4, _ple->nc);
        enc.set_buffer(5, gv); enc.set_buffer(6, gvn);
        enc.set_constant(7, H); enc.set_constant(8, S);
        enc.set_constant(9, eps);
        enc.dispatch({256, (unsigned)S, (unsigned)n}, {256, 1, 1});
        if (bat) {
          // each segment over its own context's conv history
          for (int g = 0; g < nseg; ++g) {
            const int nr = seg_nr(g);
            const std::size_t ro = (std::size_t)seg_r0[(std::size_t)g] *
                                   SH * 2;
            const SharedBuffer& si = *sconv_in(g, L);
            const SharedBuffer& so = *sconv_out(g, L);
            const bool tg_ = seg_treed[(std::size_t)g] != 0;
            enc.set_function(tg_ ? _fn_ple_conv_tree : _fn_ple_conv);
            if (tg_) {
              enc.set_buffer(9, _hc_gtab,
                             (std::size_t)seg_r0[(std::size_t)g] * 12 * 4);
            }
            enc.set_buffer(0, X, ro); enc.set_buffer(1, gv, ro);
            enc.set_buffer(2, gvn, ro);
            enc.set_buffer(3, si, _ple->hist_off);
            enc.set_buffer(4, _ple->conv);
            enc.set_constant(5, SH); enc.set_constant(6, nr);
            enc.set_constant(7, c.ple_conv_kernel);
            enc.set_constant(8, c.ple_ngram);
            enc.dispatch({(unsigned)SH, (unsigned)nr, 1}, {256, 1, 1});
            enc.set_function(_fn_ple_state);
            enc.set_buffer(0, si, _ple->hist_off);
            enc.set_buffer(1, gvn, ro);
            enc.set_buffer(2, so, _ple->hist_off);
            enc.set_constant(3, SH); enc.set_constant(4, nr);
            enc.set_constant(5, _ple->hist);
            enc.dispatch({(unsigned)SH, 1, 1}, {256, 1, 1});
          }
        } else {
        enc.set_function(_fn_ple_conv);
        enc.set_buffer(0, X); enc.set_buffer(1, gv); enc.set_buffer(2, gvn);
        enc.set_buffer(3, *csp, _ple->hist_off);
        enc.set_buffer(4, _ple->conv);
        enc.set_constant(5, SH); enc.set_constant(6, n);
        enc.set_constant(7, c.ple_conv_kernel);
        enc.set_constant(8, c.ple_ngram);
        enc.dispatch({(unsigned)SH, (unsigned)n, 1}, {256, 1, 1});
        enc.set_function(_fn_ple_state);
        enc.set_buffer(0, *csp, _ple->hist_off); enc.set_buffer(1, gvn);
        enc.set_buffer(2, *csop, _ple->hist_off);
        enc.set_constant(3, SH); enc.set_constant(4, n);
        enc.set_constant(5, _ple->hist);
        enc.dispatch({(unsigned)SH, 1, 1}, {256, 1, 1});
        }
      }
      if (ple_on && L == c.ple_layer) { mark(kSecPle); }
      hc_pre(ly.hc_attn, hn);
      // The DFlash drafter's taps where it reads a MIXED ROW (attach_dflash):
      // layer `of`'s tap is the row in `hn` now.
      auto tap_hn = [&](int of) {
        if (run.tap_layers == nullptr || mtp) { return; }
        const std::vector<int>& tl = *run.tap_layers;
        const int trows = n - run.tap_row0;
        for (std::size_t i = 0; i < tl.size(); ++i) {
          if (tl[i] != of || trows <= 0) { continue; }
          enc.set_function(_fn_copy);
          enc.set_buffer(0, hn, (std::size_t)run.tap_row0 * H * 2);
          enc.set_buffer(1, *run.taps, i * (std::size_t)trows * H * 2);
          const int zero = 0, cnt = trows * H;
          enc.set_constant(2, zero); enc.set_constant(3, cnt);
          enc.dispatch({(unsigned)cnt, 1, 1}, {256, 1, 1});
        }
      };
      // layer L - 1's: what layer L's attention reads
      if (_dflash_tap_mode == 1 && L > 0) { tap_hn(L - 1); }
      if (_dflash_tap_mode == 3) { tap_hn(L); }
      mark(kSecHc);
      if (ly.is_full) {
        const SharedBuffer& kp = *cx.kpool(L);
        const SharedBuffer& vp = *cx.vpool(L);
        mm(ly.qw, ly.qs, ly.qb, hn, qfull, H, Nfqkv, n);
        mark(kSecProj);
        // A decode step's and a verify's rows: the slices, norms,
        // transposes, ropes and K / V writes in one launch, each value as
        // those compute it (VPIPE_QWEN_ATTN_FUSED=0 keeps them).
        static const bool kAttnFused = [] {
          const char* e = std::getenv("VPIPE_QWEN_ATTN_FUSED");
          return e == nullptr || std::atoi(e) != 0;
        }();
        const bool af = kAttnFused && n <= 8 && D == 256 &&
                        mrope_cos == nullptr && c.rotary_dim <= D &&
                        _fn_hc_attn_prework.valid() &&
                        _fn_hc_attn_post.valid();
        // A decode step's row and a verify's few by the GQA decode set
        // (the dense model's: a KV head's keys read once for its query
        // heads, split and merged; tuned per regime) -- where every row
        // attends densely. Its layout is row-major [n, Hq, D]: the fused
        // pre / post kernels write and read it so. A verify's rows run in
        // one dispatch at the first row's split and kernel when the last
        // row's are the same, else a row at a time: each row's arithmetic
        // a decode step's at its position. VPIPE_QWEN_HC_DECODE_SET=0
        // keeps sdpa_paged_split (an A/B).
        static const bool kHcSet = [] {
          const char* e = std::getenv("VPIPE_QWEN_HC_DECODE_SET");
          return e == nullptr || std::atoi(e) != 0;
        }();
        const bool set_attn = kHcSet && af && r_s == n && !part_dense &&
                              _decode_set.ready() && Hq == c.n_heads &&
                              Hkv == c.n_kv_heads;
        if (!bat) {
        if (af) {
          struct KvRows {
            std::uint32_t rb[8];
            std::int32_t pos[8];
          } kvr{};
          for (int t = 0; t < n; ++t) { kvr.pos[t] = rpos0 + t; }
          for (const Chunk& ch : chunks) {
            for (int t = ch.src_off; t < ch.src_off + ch.cnt; ++t) {
              kvr.rb[t] = (std::uint32_t)(ch.page_off / 2 +
                                          (std::size_t)(ch.slot + t -
                                                        ch.src_off) * D);
            }
          }
          enc.set_function(_fn_hc_attn_prework);
          enc.set_buffer(0, qfull); enc.set_buffer(1, ly.q_norm);
          enc.set_buffer(2, ly.k_norm); enc.set_buffer(3, _inv_freq);
          enc.set_buffer(4, qt); enc.set_buffer(5, kp);
          enc.set_buffer(6, vp);
          enc.set_constant(7, n); enc.set_constant(8, Nfqkv);
          enc.set_constant(9, Hq); enc.set_constant(10, Hkv);
          enc.set_constant(11, c.rotary_dim); enc.set_constant(12, rpos0);
          enc.set_constant(13, page_tokens); enc.set_constant(14, eps);
          enc.set_constant(15, kvr);
          const int qrm = set_attn ? 1 : 0;
          enc.set_constant(16, qrm);
          enc.dispatch({256, (unsigned)(Hq + 2 * Hkv), (unsigned)n},
                       {256, 1, 1});
        } else {
          hslice(qfull, q3, n * Hq, 2 * D, D, 0, Hq, Nfqkv);
          hslice(qfull, gate3, n * Hq, 2 * D, D, D, Hq, Nfqkv);
          hslice(qfull, kbuf, n, Nfqkv, kd, qdo);
          hslice(qfull, vbuf, n, Nfqkv, kd, qdo + kd);
          grms(q3, ly.q_norm, q3, D, 1, n * Hq);
          grms(kbuf, ly.k_norm, kbuf, D, 1, n * Hkv);
          transpose(q3, qt, n, Hq);
          transpose(kbuf, kt, n, Hkv);
          transpose(vbuf, vt, n, Hkv);
          rope(qt, Hq);
          rope(kt, Hkv);
          kv_write(kt, kp);
          kv_write(vt, vp);
        }
        if (qsa) {
          // This layer's index keys: raw into the pseudo K pool, the blocks
          // this chunk completes pooled into the V pool.
          const int f = full_ord[(std::size_t)L];
          const SharedBuffer& xkp = *cx.kpool(nL + f / 4);
          const SharedBuffer& xvp = *cx.vpool(nL + f / 4);
          const int xhead = (f % 4) / 2, xoff = ((f % 4) % 2) * qdim;
          mm(ly.ixw, ly.ixs, ly.ixb, hn, ixb, H, qW, n);
          enc.set_function(_fn_qsa_store);
          enc.set_buffer(0, ixb); enc.set_buffer(1, xkp);
          enc.set_buffer(2, _pgtab);
          enc.set_constant(3, n_pages); enc.set_constant(4, page_tokens);
          enc.set_constant(5, Hkv); enc.set_constant(6, D);
          enc.set_constant(7, q_offset); enc.set_constant(8, qW);
          enc.set_constant(9, qh * qdim); enc.set_constant(10, xhead);
          enc.set_constant(11, xoff); enc.set_constant(12, qdim);
          enc.set_constant(13, n);
          enc.set_buffer(14, xvp); enc.set_buffer(15, qpos);
          enc.set_constant(16, ratio);
          enc.dispatch({(unsigned)qdim, (unsigned)n, 1},
                       {(unsigned)qdim, 1, 1});
          const int b0 = q_offset / ratio, b1 = (q_offset + n) / ratio;
          if (b1 > b0) {
            enc.set_function(_fn_qsa_pool);
            enc.set_buffer(0, xkp); enc.set_buffer(1, xvp);
            enc.set_buffer(2, _pgtab); enc.set_buffer(3, ly.ix_kn);
            enc.set_buffer(4, _inv_freq);
            enc.set_constant(5, n_pages); enc.set_constant(6, page_tokens);
            enc.set_constant(7, Hkv); enc.set_constant(8, D);
            enc.set_constant(9, xhead); enc.set_constant(10, xoff);
            enc.set_constant(11, qdim); enc.set_constant(12, ratio);
            enc.set_constant(13, b0); enc.set_constant(14, c.rotary_dim);
            enc.set_buffer(15, _hc_axis); enc.set_constant(16, eps);
            enc.dispatch({(unsigned)(qdim * (b1 - b0)), 1, 1},
                         {(unsigned)qdim, 1, 1});
          }
        }
        mark(kSecAttnPre);
        // A piece crossing into the sparse rows: its first r_s rows
        // attend densely on compact copies [Hq, r_s, D], the rest by QSA
        // below (the dense pass ran over all n and QSA overwrote n - r_s:
        // 180 ms of a 2048-row piece on an M5 Ultra).
        const int nd = part_dense ? r_s : n;
        const SharedBuffer& qx = part_dense ? qtd : qt;
        const SharedBuffer& ax = part_dense ? atd : at;
        if (part_dense) { hslice(qt, qtd, Hq, n * D, r_s * D, 0); }
        if (set_attn) {
          DecodeGqaAttnSet::Attn a;
          a.q = &qt; a.q_off = 0;
          a.kpool = &kp; a.vpool = &vp;
          a.out = &at; a.out_off = 0;
          a.page_table = &_pgtab; a.pgt_off = 0;
          a.pos = q_offset; a.page_tokens = page_tokens;
          a.n_pages = n_pages; a.scale = scale;
          const int p1 = q_offset + n - 1;
          const bool one = n > 1 &&
              _decode_set.split_for(q_offset) == _decode_set.split_for(p1) &&
              _decode_set.uses_vec2(q_offset) == _decode_set.uses_vec2(p1);
          if (n == 1) {
            _decode_set.dispatch(enc, a);
          } else if (one) {
            // partials [rows, Hq, kMaxSplit splits, D] (and m / l), kept
            const std::size_t rp =
                (std::size_t)n * Hq * DecodeGqaAttnSet::kMaxSplit;
            auto grow = [&](SharedBuffer& b, std::size_t bytes) {
              if (b.empty() || b.byte_size() < bytes) {
                b = _mc->make_shared_buffer(bytes);
              }
            };
            grow(_hc_set_o, rp * D * 4);
            grow(_hc_set_m, rp * 4);
            grow(_hc_set_l, rp * 4);
            _decode_set.dispatch_rows(enc, a, n, _hc_set_o, _hc_set_m,
                                      _hc_set_l);
          } else {
            for (int t = 0; t < n; ++t) {
              a.q_off = a.out_off = (std::size_t)t * Hq * D * 2;
              a.pos = q_offset + t;
              _decode_set.dispatch(enc, a);
            }
          }
        } else if (r_s > 0 &&
                   (part_dense ? prefill_set_serves_(nd) : use_pset)) {
          PrefillGqaAttnSet::Attn pa;
          pa.qt = &qx; pa.kpool = &kp; pa.vpool = &vp; pa.out = &ax;
          pa.page_table = &_pgtab;
          pa.n = nd; pa.q_offset = q_offset; pa.page_tokens = page_tokens;
          pa.n_pages = n_pages; pa.scale = scale;
          _prefill_set.dispatch(enc, pa);
        } else if (r_s > 0) {
          const bool flash = _flash_attn && _fn_sdpa_paged_flash.valid() &&
                             nd >= 384;
          const bool qtile = !flash && nd >= 384;
          // A decode step's row, a verify's few: each row's keys split
          // across 16 simdgroups (one walked them all, ~0.8 us a key a
          // layer), the split a function of the row's key count alone.
          const bool split = !flash && !qtile && nd <= 8 && D <= 256 &&
                             _fn_sdpa_paged_split.valid();
          enc.set_function(flash ? _fn_sdpa_paged_flash
                           : qtile ? _fn_sdpa_paged_qtile
                           : split ? _fn_sdpa_paged_split : _fn_sdpa_paged);
          enc.set_buffer(0, qx); enc.set_buffer(1, kp);
          enc.set_buffer(2, vp); enc.set_buffer(3, ax);
          enc.set_constant(4, scale); enc.set_constant(5, D);
          enc.set_constant(6, Hq); enc.set_constant(7, Hkv);
          enc.set_constant(8, nd); enc.set_constant(9, q_offset);
          enc.set_constant(10, page_tokens); enc.set_constant(11, n_pages);
          enc.set_buffer(12, _pgtab);
          if (flash) {
            enc.dispatch({256, (unsigned)Hq, (unsigned)((nd + 7) / 8)},
                         {256, 1, 1});
          } else if (qtile) {
            enc.dispatch({512, (unsigned)Hq, (unsigned)((nd + 15) / 16)},
                         {512, 1, 1});
          } else if (split) {
            enc.dispatch({32, 16u * (unsigned)Hq, (unsigned)nd},
                         {32, 16, 1});
          } else {
            enc.dispatch({32, (unsigned)Hq, (unsigned)nd}, {32, 1, 1});
          }
        }
        mark(kSecAttnDense);
        if (qsa && r_s < n) {
          // The rows that see more than budget + ratio - 1 tokens attend
          // only the top blocks the indexer picks (and their tail),
          // overwriting what the dense pass wrote for them.
          const int f = full_ord[(std::size_t)L];
          const SharedBuffer& xvp = *cx.vpool(nL + f / 4);
          const int xhead = (f % 4) / 2, xoff = ((f % 4) % 2) * qdim;
          enc.set_function(_fn_qsa_query);
          enc.set_buffer(0, ixb); enc.set_buffer(1, ixq);
          enc.set_buffer(2, ly.ix_qn); enc.set_buffer(3, _inv_freq);
          enc.set_constant(4, qW); enc.set_constant(5, qdim);
          enc.set_constant(6, qh); enc.set_constant(7, c.rotary_dim);
          enc.set_buffer(8, qpos); enc.set_constant(9, eps);
          enc.set_buffer(10, _hc_axis);
          enc.dispatch({(unsigned)qdim, (unsigned)qh, (unsigned)n},
                       {(unsigned)qdim, 1, 1});
          for (int r0 = r_s; r0 < n; r0 += qrb) {
            const int rows = std::min(qrb, n - r0);
            const int nbm = (q_offset + r0 + rows) / ratio;
            // A prefill's rows: the scores as matrix tiles; a decode
            // step's and a verify's a simdgroup a (block, row), the same
            // sums for both (VPIPE_QWEN_QSA_SSIMD=0 keeps a thread each:
            // an A/B).
            static const bool kScoreSimd = [] {
              const char* e = std::getenv("VPIPE_QWEN_QSA_SSIMD");
              return e == nullptr || std::atoi(e) != 0;
            }();
            const bool smma = n > 8 && qdim <= 128 && qdim % 8 == 0 &&
                              _fn_qsa_score_mma.valid();
            const bool ssimd = !smma && kScoreSimd && n <= 8 &&
                               qdim <= 128 && qdim % 32 == 0 &&
                               _fn_qsa_score_simd.valid();
            enc.set_function(smma    ? _fn_qsa_score_mma
                             : ssimd ? _fn_qsa_score_simd
                                     : _fn_qsa_score);
            enc.set_buffer(0, ixq); enc.set_buffer(1, xvp);
            enc.set_buffer(2, _pgtab); enc.set_buffer(3, qs_sc);
            enc.set_constant(4, n_pages); enc.set_constant(5, page_tokens);
            enc.set_constant(6, Hkv); enc.set_constant(7, D);
            enc.set_constant(8, xhead); enc.set_constant(9, xoff);
            enc.set_constant(10, qdim); enc.set_constant(11, qh);
            enc.set_constant(12, ratio); enc.set_constant(13, q_offset);
            enc.set_constant(14, r0); enc.set_constant(15, nbm);
            if (smma) {
              enc.set_constant(16, rows);
              enc.dispatch({128, (unsigned)((nbm + 31) / 32),
                            (unsigned)((rows + 31) / 32)}, {128, 1, 1});
            } else if (ssimd) {
              enc.dispatch({32u * (unsigned)nbm, (unsigned)rows, 1},
                           {256, 1, 1});
            } else {
              enc.dispatch({(unsigned)nbm, (unsigned)rows, 1}, {256, 1, 1});
            }
            mark(kSecScore);
            const int nch = (nbm + kQsaTopkChunk - 1) / kQsaTopkChunk;
            if (qtwo && (kQsaTwo > 1 || nch >= 8)) {
              // A few rows past 8 chunks: each chunk its own top blocks on
              // its own core, then a row's top of theirs (the same blocks).
              const int R = std::clamp(3 * kblk / 2 / nch, 1,
                                       std::min(kblk, 3072 / nch));
              const std::size_t ck = (std::size_t)rows * nch * kblk;
              SharedBuffer tkk = si32n(ck), tkp = si32n(ck);
              SharedBuffer tkt = si32n((std::size_t)rows * nch);
              SharedBuffer tkr = si32n((std::size_t)rows * nch * R);
              enc.set_function(_fn_qsa_topk_chunk);
              enc.set_buffer(0, qs_sc); enc.set_buffer(1, tkk);
              enc.set_buffer(2, tkp); enc.set_buffer(3, tkt);
              enc.set_buffer(4, tkr);
              enc.set_constant(5, nbm); enc.set_constant(6, kblk);
              enc.set_constant(7, R); enc.set_constant(8, ratio);
              enc.set_constant(9, q_offset); enc.set_constant(10, r0);
              enc.dispatch({256u * (unsigned)nch, (unsigned)rows, 1},
                           {256, 1, 1});
              enc.set_function(_fn_qsa_topk_merge);
              enc.set_buffer(0, tkk); enc.set_buffer(1, tkp);
              enc.set_buffer(2, tkt); enc.set_buffer(3, tkr);
              enc.set_buffer(4, qs_sel); enc.set_buffer(5, qs_nsel);
              enc.set_constant(6, nbm); enc.set_constant(7, kblk);
              enc.set_constant(8, R); enc.set_constant(9, ratio);
              enc.set_constant(10, q_offset); enc.set_constant(11, r0);
              enc.dispatch({256u * (unsigned)rows, 1, 1}, {256, 1, 1});
              ++_qsa_two;
            } else {
              enc.set_function(_fn_qsa_select);
              enc.set_buffer(0, qs_sc); enc.set_buffer(1, qs_sel);
              enc.set_buffer(2, qs_nsel);
              enc.set_constant(3, nbm); enc.set_constant(4, kblk);
              enc.set_constant(5, ratio); enc.set_constant(6, q_offset);
              enc.set_constant(7, r0);
              enc.dispatch({256u * (unsigned)rows, 1, 1}, {256, 1, 1});
            }
            mark(kSecIndex);
            // A threadgroup a (head, row): one simdgroup's walk over the
            // 2051 selected keys took 5.8 ms a layer on an M5 Ultra, this
            // 0.28 (a row's sums its own: a verify's rows are a decode's).
            // A prefill's rows: a kv head's q-heads at once, as tiles --
            // the matrix units' matmul on an M5 (745 -> 113 ms a 2048-row
            // piece on the Ultra), else simdgroup MMA (-> ~240).
            const int G = Hq / Hkv;
            const bool wide = n > 8 && D == 256 && G <= 16;
            // Two simdgroups a row (qsa_attn_nax2): 64 threads and 8 KB a
            // threadgroup where the one above holds 256 and 24 KB, so a
            // core keeps several rows' key walks in flight.
            // VPIPE_QWEN_QSA_NAX2=0 is the A/B.
            static const bool kQsaNax2 = [] {
              const char* e = std::getenv("VPIPE_QWEN_QSA_NAX2");
              return e == nullptr || std::atoi(e) != 0;
            }();
            const bool qnax2 = wide && _use_mma && kQsaNax2 &&
                               _fn_qsa_attn_nax2.valid();
            const bool qnax = wide && _use_mma && _fn_qsa_attn_nax.valid();
            const bool qmma = !qnax && wide && G >= 8 &&
                              _fn_qsa_attn_mma.valid();
            const bool qsplit = !qnax && !qmma && D <= 256 &&
                                _fn_qsa_attn_split.valid();
            if (!qnax2 && !qnax && !qmma && qpart) {
              enc.set_function(_fn_qsa_attn_part);
              enc.set_buffer(0, qt); enc.set_buffer(1, kp);
              enc.set_buffer(2, vp); enc.set_buffer(3, qs_part);
              enc.set_buffer(4, _pgtab); enc.set_buffer(5, qs_sel);
              enc.set_buffer(6, qs_nsel);
              enc.set_constant(7, scale); enc.set_constant(8, D);
              enc.set_constant(9, Hq); enc.set_constant(10, Hkv);
              enc.set_constant(11, n); enc.set_constant(12, page_tokens);
              enc.set_constant(13, n_pages); enc.set_constant(14, sel_w);
              enc.set_constant(15, r0); enc.set_constant(16, qs_nch);
              enc.dispatch({128, (unsigned)Hq, (unsigned)(rows * qs_nch)},
                           {128, 1, 1});
              enc.set_function(_fn_qsa_attn_comb);
              enc.set_buffer(0, qs_part); enc.set_buffer(1, at);
              enc.set_buffer(2, qs_nsel);
              enc.set_constant(3, D); enc.set_constant(4, Hq);
              enc.set_constant(5, n); enc.set_constant(6, r0);
              enc.set_constant(7, qs_nch);
              enc.dispatch({256, (unsigned)Hq, (unsigned)rows}, {256, 1, 1});
            } else {
            enc.set_function(qnax2 ? _fn_qsa_attn_nax2
                             : qnax ? _fn_qsa_attn_nax
                             : qmma ? _fn_qsa_attn_mma
                             : qsplit ? _fn_qsa_attn_split : _fn_qsa_attn);
            enc.set_buffer(0, qt); enc.set_buffer(1, kp);
            enc.set_buffer(2, vp); enc.set_buffer(3, at);
            enc.set_buffer(4, _pgtab); enc.set_buffer(5, qs_sel);
            enc.set_buffer(6, qs_nsel);
            enc.set_constant(7, scale); enc.set_constant(8, D);
            enc.set_constant(9, Hq); enc.set_constant(10, Hkv);
            enc.set_constant(11, n); enc.set_constant(12, page_tokens);
            enc.set_constant(13, n_pages); enc.set_constant(14, sel_w);
            enc.set_constant(15, r0);
            if (qnax2) {
              ++_qsa_nax2_layers;
              enc.set_constant(16, pt_uniform);
              enc.dispatch({64, (unsigned)rows, (unsigned)Hkv}, {64, 1, 1});
            } else if (qnax || qmma) {
              enc.dispatch({256, (unsigned)Hkv, (unsigned)rows},
                           {256, 1, 1});
            } else if (qsplit) {
              enc.dispatch({32, 16u * (unsigned)Hq, (unsigned)rows},
                           {32, 16, 1});
            } else {
              enc.dispatch({32, (unsigned)Hq, (unsigned)rows}, {32, 1, 1});
            }
            }
            if (!dump_sel.empty() && r0 + rows == n) {
              // The last row's selection (+ its count) for the dump: its
              // int32s copied as pairs of 16-bit elements.
              enc.set_function(_fn_copy);
              enc.set_buffer(0, qs_sel,
                             (std::size_t)(rows - 1) * sel_w * 4);
              enc.set_buffer(1, dump_sel,
                             (std::size_t)f * (sel_w + 1) * 4);
              const int zero = 0, cnt = 2 * sel_w;
              enc.set_constant(2, zero); enc.set_constant(3, cnt);
              enc.dispatch({(unsigned)cnt, 1, 1}, {256, 1, 1});
              enc.set_buffer(0, qs_nsel, (std::size_t)(rows - 1) * 4);
              enc.set_buffer(1, dump_sel,
                             ((std::size_t)f * (sel_w + 1) + sel_w) * 4);
              const int two = 2;
              enc.set_constant(2, zero); enc.set_constant(3, two);
              enc.dispatch({2u, 1, 1}, {256, 1, 1});
            }
            mark(kSecAttn);
          }
        }
        if (af) {
          const int rd = part_dense ? r_s : 0;
          enc.set_function(_fn_hc_attn_post);
          enc.set_buffer(0, at); enc.set_buffer(1, part_dense ? atd : at);
          enc.set_buffer(2, qfull); enc.set_buffer(3, att);
          enc.set_constant(4, n); enc.set_constant(5, Hq);
          enc.set_constant(6, D); enc.set_constant(7, Nfqkv);
          enc.set_constant(8, rd);
          const int orm = set_attn ? 1 : 0;
          enc.set_constant(9, orm);
          enc.dispatch({(unsigned)(n * qd), 1, 1}, {256, 1, 1});
        } else {
          transpose(at, att, Hq, n);
          if (part_dense) { transpose(atd, att, Hq, r_s); }
          enc.set_function(_fn_mul_sigmoid);
          enc.set_buffer(0, att); enc.set_buffer(1, gate3);
          enc.set_buffer(2, att); enc.set_constant(3, n * qd);
          enc.dispatch({(unsigned)(n * qd), 1, 1}, {256, 1, 1});
        }
        } else {
          // A BATCHED STEP: every row's q / k / v in one launch, each
          // row's K / V into its own context's slot, turned at its own
          // position; then each context's keys and attention apart.
          struct KvRows {
            std::uint32_t rb[8];
            std::int32_t pos[8];
          };
          struct {
            std::uint32_t rb[kHcBatchRows];
            std::int32_t pos[kHcBatchRows];
          } kvr{};
          for (int t = 0; t < n; ++t) {
            const Row& rw = rows_of[(std::size_t)t];
            kvr.rb[t] = (std::uint32_t)(rw.page_off / 2 +
                                        (std::size_t)rw.slot * D);
            kvr.pos[t] = rw.rpos;
          }
          const int zero = 0, one = 1;
          // (in runs of 8 rows: the kernel's row table holds 8)
          for (int r0 = 0; r0 < n; r0 += 8) {
            const int m = std::min(8, n - r0);
            KvRows kv8{};
            for (int t = 0; t < m; ++t) {
              kv8.rb[t] = kvr.rb[r0 + t];
              kv8.pos[t] = kvr.pos[r0 + t];
            }
            enc.set_function(_fn_hc_attn_prework);
            enc.set_buffer(0, qfull, (std::size_t)r0 * Nfqkv * 2);
            enc.set_buffer(1, ly.q_norm);
            enc.set_buffer(2, ly.k_norm); enc.set_buffer(3, _inv_freq);
            enc.set_buffer(4, qt, (std::size_t)r0 * Hq * D * 2);
            enc.set_buffer(5, kp);
            enc.set_buffer(6, vp);
            enc.set_constant(7, m); enc.set_constant(8, Nfqkv);
            enc.set_constant(9, Hq); enc.set_constant(10, Hkv);
            enc.set_constant(11, c.rotary_dim); enc.set_constant(12, zero);
            enc.set_constant(13, page_tokens); enc.set_constant(14, eps);
            enc.set_constant(15, kv8);
            enc.set_constant(16, one);         // q row-major [n, Hq, D]
            enc.dispatch({256, (unsigned)(Hq + 2 * Hkv), (unsigned)m},
                         {256, 1, 1});
          }
          const int f = qsa ? full_ord[(std::size_t)L] : 0;
          const SharedBuffer* xkp = qsa ? cx.kpool(nL + f / 4) : nullptr;
          const SharedBuffer* xvp = qsa ? cx.vpool(nL + f / 4) : nullptr;
          const int xhead = (f % 4) / 2, xoff = ((f % 4) % 2) * qdim;
          if (qsa) {
            mm(ly.ixw, ly.ixs, ly.ixb, hn, ixb, H, qW, n);
            for (int g = 0; g < nseg; ++g) {
              if (bskip('q', g)) { continue; }
              const Seg& sg = segs[(std::size_t)g];
              const int nr = sg.nrows;
              const bool tg_ = seg_treed[(std::size_t)g] != 0;
              enc.set_function(tg_ ? _fn_qsa_store_tree : _fn_qsa_store);
              if (tg_) {
                enc.set_buffer(17, _hc_ttab, (std::size_t)sg.row0 * 17 * 4);
              }
              enc.set_buffer(0, ixb, (std::size_t)sg.row0 * qW * 2);
              enc.set_buffer(1, *xkp);
              enc.set_buffer(2, _hc_bpgt, sg.pgt_off);
              enc.set_constant(3, sg.n_pages);
              enc.set_constant(4, page_tokens);
              enc.set_constant(5, Hkv); enc.set_constant(6, D);
              enc.set_constant(7, sg.pos0); enc.set_constant(8, qW);
              enc.set_constant(9, qh * qdim); enc.set_constant(10, xhead);
              enc.set_constant(11, xoff); enc.set_constant(12, qdim);
              enc.set_constant(13, nr);
              enc.set_buffer(14, *xvp);
              enc.set_buffer(15, qpos, (std::size_t)sg.row0 * 3 * 4);
              enc.set_constant(16, ratio);
              enc.dispatch({(unsigned)qdim, (unsigned)nr, 1},
                           {(unsigned)qdim, 1, 1});
              const int b0 = sg.pos0 / ratio, b1 = (sg.pos0 + nr) / ratio;
              if (tg_) {
                // the blocks its rows end, each along its row's path, at
                // that row's slot
                enc.set_function(_fn_qsa_pool_tree);
                enc.set_buffer(0, *xkp); enc.set_buffer(1, *xvp);
                enc.set_buffer(2, _hc_bpgt, sg.pgt_off);
                enc.set_buffer(3, ly.ix_kn);
                enc.set_buffer(4, _inv_freq);
                enc.set_constant(5, sg.n_pages);
                enc.set_constant(6, page_tokens);
                enc.set_constant(7, Hkv); enc.set_constant(8, D);
                enc.set_constant(9, xhead); enc.set_constant(10, xoff);
                enc.set_constant(11, qdim); enc.set_constant(12, ratio);
                enc.set_constant(13, sg.pos0);
                enc.set_constant(14, c.rotary_dim);
                enc.set_buffer(15, _hc_axis); enc.set_constant(16, eps);
                enc.set_buffer(17, _hc_ttab, (std::size_t)sg.row0 * 17 * 4);
                enc.dispatch({(unsigned)(qdim * nr), 1, 1},
                             {(unsigned)qdim, 1, 1});
              } else if (b1 > b0) {
                enc.set_function(_fn_qsa_pool);
                enc.set_buffer(0, *xkp); enc.set_buffer(1, *xvp);
                enc.set_buffer(2, _hc_bpgt, sg.pgt_off);
                enc.set_buffer(3, ly.ix_kn);
                enc.set_buffer(4, _inv_freq);
                enc.set_constant(5, sg.n_pages);
                enc.set_constant(6, page_tokens);
                enc.set_constant(7, Hkv); enc.set_constant(8, D);
                enc.set_constant(9, xhead); enc.set_constant(10, xoff);
                enc.set_constant(11, qdim); enc.set_constant(12, ratio);
                enc.set_constant(13, b0);
                enc.set_constant(14, c.rotary_dim);
                enc.set_buffer(15, _hc_axis); enc.set_constant(16, eps);
                enc.dispatch({(unsigned)(qdim * (b1 - b0)), 1, 1},
                             {(unsigned)qdim, 1, 1});
              }
            }
          }
          mark(kSecAttnPre);
          if (bat_sparse) {
            // every row's index query (row-local), for the sparse rows
            enc.set_function(_fn_qsa_query);
            enc.set_buffer(0, ixb); enc.set_buffer(1, ixq);
            enc.set_buffer(2, ly.ix_qn); enc.set_buffer(3, _inv_freq);
            enc.set_constant(4, qW); enc.set_constant(5, qdim);
            enc.set_constant(6, qh); enc.set_constant(7, c.rotary_dim);
            enc.set_buffer(8, qpos); enc.set_constant(9, eps);
            enc.set_buffer(10, _hc_axis);
            enc.dispatch({(unsigned)qdim, (unsigned)qh, (unsigned)n},
                         {(unsigned)qdim, 1, 1});
          }
          // The rows under the budget: a decode step's attention each,
          // at its context's keys -- every row's partials, then every
          // row's merge, each set at once (dispatch_many: partials of
          // their own). VPIPE_QWEN_HC_BATCH_ATTN_SERIAL=1 runs them a row
          // after another through the set's own scratch (an A/B; the same
          // bits).
          static const bool kAttnSerial =
              std::getenv("VPIPE_QWEN_HC_BATCH_ATTN_SERIAL") != nullptr;
          std::vector<DecodeGqaAttnSet::Attn> dense_rows;
          for (int t = 0; t < n; ++t) {
            const Row& rw = rows_of[(std::size_t)t];
            const Seg& sg = segs[(std::size_t)rw.seg];
            if ((qsa && rw.pos >= thr) || bskip('a', rw.seg)) { continue; }
            const std::size_t qo = (std::size_t)t * Hq * D * 2;
            DecodeGqaAttnSet::Attn a;
            a.q = &qt; a.q_off = qo;
            a.kpool = &kp; a.vpool = &vp;
            a.out = &at; a.out_off = qo;
            a.page_table = &_hc_bpgt; a.pgt_off = sg.pgt_off;
            a.pos = rw.pos; a.page_tokens = page_tokens;
            a.n_pages = sg.n_pages; a.scale = scale;
            if (seg_treed[(std::size_t)rw.seg]) {
              a.tree = &_hc_ttab;
              a.tree_off = (std::size_t)t * 17 * 4;
              a.tree_depth = t_depth[(std::size_t)t];
            }
            dense_rows.push_back(a);
          }
          if (kAttnSerial || dense_rows.size() == 1) {
            for (const auto& a : dense_rows) { _decode_set.dispatch(enc, a); }
          } else if (!dense_rows.empty()) {
            // partials at each row's own split, in runs within what
            // hc_run_bytes books (kSetRows rows at kMaxSplit)
            const std::span<const DecodeGqaAttnSet::Attn> ds(
                dense_rows.data(), dense_rows.size());
            const std::size_t cap = std::min(
                _decode_set.splits_of(ds),
                (std::size_t)kSetRows * DecodeGqaAttnSet::kMaxSplit);
            const std::size_t rp = cap * (std::size_t)Hq;
            auto grow = [&](SharedBuffer& b, std::size_t bytes) {
              if (b.empty() || b.byte_size() < bytes) {
                b = _mc->make_shared_buffer(bytes);
              }
            };
            grow(_hc_set_o, rp * D * 4);
            grow(_hc_set_m, rp * 4);
            grow(_hc_set_l, rp * 4);
            _decode_set.dispatch_many(enc, ds, _hc_set_o, _hc_set_m,
                                      _hc_set_l, cap);
          }
          for (int t = 0; t < n; ++t) {
            const Row& rw = rows_of[(std::size_t)t];
            const Seg& sg = segs[(std::size_t)rw.seg];
            const std::size_t qo = (std::size_t)t * Hq * D * 2;
            if (!(qsa && rw.pos >= thr) || bskip('a', rw.seg)) { continue; }
            // past the budget: the blocks the indexer picks
            const int nbm = (rw.pos + 1) / ratio;
            const bool trw = seg_treed[(std::size_t)rw.seg] != 0;
            const bool ssimd = qdim <= 128 && qdim % 32 == 0 &&
                               _fn_qsa_score_simd.valid();
            if (trw) {
              // (hc_tree_ready asked for the simdgroup twin: d fits it)
              enc.set_function(_fn_qsa_score_simd_tree);
              enc.set_buffer(16, _hc_ttab, (std::size_t)t * 17 * 4);
            } else {
              enc.set_function(ssimd ? _fn_qsa_score_simd : _fn_qsa_score);
            }
            enc.set_buffer(0, ixq, (std::size_t)t * qh * qdim * 2);
            enc.set_buffer(1, *xvp);
            enc.set_buffer(2, _hc_bpgt, sg.pgt_off);
            enc.set_buffer(3, qs_sc);
            enc.set_constant(4, sg.n_pages);
            enc.set_constant(5, page_tokens);
            enc.set_constant(6, Hkv); enc.set_constant(7, D);
            enc.set_constant(8, xhead); enc.set_constant(9, xoff);
            enc.set_constant(10, qdim); enc.set_constant(11, qh);
            enc.set_constant(12, ratio); enc.set_constant(13, rw.pos);
            enc.set_constant(14, zero); enc.set_constant(15, nbm);
            if (ssimd || trw) {
              enc.dispatch({32u * (unsigned)nbm, 1, 1}, {256, 1, 1});
            } else {
              enc.dispatch({(unsigned)nbm, 1, 1}, {256, 1, 1});
            }
            const int nch = (nbm + kQsaTopkChunk - 1) / kQsaTopkChunk;
            if (qtwo && (kQsaTwo > 1 || nch >= 8)) {
              const int Rr = std::clamp(3 * kblk / 2 / nch, 1,
                                        std::min(kblk, 3072 / nch));
              const std::size_t ck = (std::size_t)nch * kblk;
              SharedBuffer tkk = si32n(ck), tkp = si32n(ck);
              SharedBuffer tkt = si32n((std::size_t)nch);
              SharedBuffer tkr = si32n((std::size_t)nch * Rr);
              enc.set_function(_fn_qsa_topk_chunk);
              enc.set_buffer(0, qs_sc); enc.set_buffer(1, tkk);
              enc.set_buffer(2, tkp); enc.set_buffer(3, tkt);
              enc.set_buffer(4, tkr);
              enc.set_constant(5, nbm); enc.set_constant(6, kblk);
              enc.set_constant(7, Rr); enc.set_constant(8, ratio);
              enc.set_constant(9, rw.pos); enc.set_constant(10, zero);
              enc.dispatch({256u * (unsigned)nch, 1, 1}, {256, 1, 1});
              enc.set_function(_fn_qsa_topk_merge);
              enc.set_buffer(0, tkk); enc.set_buffer(1, tkp);
              enc.set_buffer(2, tkt); enc.set_buffer(3, tkr);
              enc.set_buffer(4, qs_sel); enc.set_buffer(5, qs_nsel);
              enc.set_constant(6, nbm); enc.set_constant(7, kblk);
              enc.set_constant(8, Rr); enc.set_constant(9, ratio);
              enc.set_constant(10, rw.pos); enc.set_constant(11, zero);
              enc.dispatch({256u, 1, 1}, {256, 1, 1});
              ++_qsa_two;
            } else {
              enc.set_function(_fn_qsa_select);
              enc.set_buffer(0, qs_sc); enc.set_buffer(1, qs_sel);
              enc.set_buffer(2, qs_nsel);
              enc.set_constant(3, nbm); enc.set_constant(4, kblk);
              enc.set_constant(5, ratio); enc.set_constant(6, rw.pos);
              enc.set_constant(7, zero);
              enc.dispatch({256u, 1, 1}, {256, 1, 1});
            }
            if (qpart) {
              enc.set_function(trw ? _fn_qsa_attn_part_tree
                                   : _fn_qsa_attn_part);
              if (trw) {
                enc.set_buffer(17, _hc_ttab, (std::size_t)t * 17 * 4);
                enc.set_constant(18, sg.pos0);
              }
              enc.set_buffer(0, qt, qo); enc.set_buffer(1, kp);
              enc.set_buffer(2, vp); enc.set_buffer(3, qs_part);
              enc.set_buffer(4, _hc_bpgt, sg.pgt_off);
              enc.set_buffer(5, qs_sel);
              enc.set_buffer(6, qs_nsel);
              enc.set_constant(7, scale); enc.set_constant(8, D);
              enc.set_constant(9, Hq); enc.set_constant(10, Hkv);
              enc.set_constant(11, one); enc.set_constant(12, page_tokens);
              enc.set_constant(13, sg.n_pages);
              enc.set_constant(14, sel_w);
              enc.set_constant(15, zero); enc.set_constant(16, qs_nch);
              enc.dispatch({128, (unsigned)Hq, (unsigned)qs_nch},
                           {128, 1, 1});
              enc.set_function(_fn_qsa_attn_comb);
              enc.set_buffer(0, qs_part); enc.set_buffer(1, at, qo);
              enc.set_buffer(2, qs_nsel);
              enc.set_constant(3, D); enc.set_constant(4, Hq);
              enc.set_constant(5, one); enc.set_constant(6, zero);
              enc.set_constant(7, qs_nch);
              enc.dispatch({256, (unsigned)Hq, 1}, {256, 1, 1});
            } else {
              // (a tree's rows: hc_tree_ready asked for D <= 256 and the
              // split twin)
              const bool qsplit = D <= 256 && _fn_qsa_attn_split.valid();
              enc.set_function(trw ? _fn_qsa_attn_split_tree
                               : qsplit ? _fn_qsa_attn_split : _fn_qsa_attn);
              if (trw) {
                enc.set_buffer(16, _hc_ttab, (std::size_t)t * 17 * 4);
                enc.set_constant(17, sg.pos0);
              }
              enc.set_buffer(0, qt, qo); enc.set_buffer(1, kp);
              enc.set_buffer(2, vp); enc.set_buffer(3, at, qo);
              enc.set_buffer(4, _hc_bpgt, sg.pgt_off);
              enc.set_buffer(5, qs_sel);
              enc.set_buffer(6, qs_nsel);
              enc.set_constant(7, scale); enc.set_constant(8, D);
              enc.set_constant(9, Hq); enc.set_constant(10, Hkv);
              enc.set_constant(11, one); enc.set_constant(12, page_tokens);
              enc.set_constant(13, sg.n_pages);
              enc.set_constant(14, sel_w);
              enc.set_constant(15, zero);
              if (qsplit) {
                enc.dispatch({32, 16u * (unsigned)Hq, 1}, {32, 16, 1});
              } else {
                enc.dispatch({32, (unsigned)Hq, 1}, {32, 1, 1});
              }
            }
          }
          mark(kSecAttn);
          enc.set_function(_fn_hc_attn_post);
          enc.set_buffer(0, at); enc.set_buffer(1, at);
          enc.set_buffer(2, qfull); enc.set_buffer(3, att);
          enc.set_constant(4, n); enc.set_constant(5, Hq);
          enc.set_constant(6, D); enc.set_constant(7, Nfqkv);
          enc.set_constant(8, zero);
          enc.set_constant(9, one);            // `at` row-major
          enc.dispatch({(unsigned)(n * qd), 1, 1}, {256, 1, 1});
        }
        mark(kSecAttnPre);
        mm(ly.ow, ly.os, ly.ob, att, y, qd, H, n);
        mark(kSecProj);
      } else {
        const SharedBuffer* csb = conv_in(L);
        const SharedBuffer* csw = conv_out(L);
        const SharedBuffer* ssb = ssm_in(L);
        const SharedBuffer* ssw = ssm_out(L);
        mm(ly.iqw, ly.iqs, ly.iqb, hn, mixqkv, H, Nf, n);
        mark(kSecProj);
        // A decode step's and a verify's rows: the conv, the q / k norms
        // and g / beta in one launch, the step, its norm and gate in
        // another -- the arithmetic of the kernels below, z, a and b read
        // where the projection left them. VPIPE_QWEN_GDN_FUSED=0 keeps
        // those (an A/B), and is NOT bit-identical: a q / k norm reduces
        // in another order, a half-ulp apart in ~1 of 4k-50k values (M4
        // Pro, random inputs). A replay runs whichever the forward ran.
        static const bool kGdnFused = [] {
          const char* e = std::getenv("VPIPE_QWEN_GDN_FUSED");
          return e == nullptr || std::atoi(e) != 0;
        }();
        const bool gfused =
            bat ||   // (checked at the top)
            (kGdnFused && n <= 8 && Dk == 128 && Dv == 128 && Kc <= 9 &&
            keyd % 128 == 0 && Hv * Dv == vald && c.gdn_gate_sigmoid &&
            _fn_gdn_prework.valid() && _fn_gdn_step_ng.valid());
        // A verify keeps this layer's step inputs for a replay of the kept
        // prefix: the pre-conv qkv rows -- the whole in-projection rows
        // where the layer runs fused, which the replay then runs through
        // the same two kernels -- and g / beta in buffers of their own
        // (the shared ones are rewritten by the next layer).
        const SharedBuffer* lg = &gbuf;
        const SharedBuffer* lb = &betabuf;
        if (verify != nullptr) {
          GdnVerifyCache& gc = verify->gdn;
          const int W = gfused ? Nf : Cd;
          gc.layers.push_back(L);
          gc.full = gfused;
          gc.qkv.push_back(buf((std::size_t)n * W));
          gc.gbuf.push_back(f32b((std::size_t)n * Hv));
          gc.betabuf.push_back(f32b((std::size_t)n * Hv));
          hslice(mixqkv, gc.qkv.back(), n, Nf, W, 0);
          lg = &gc.gbuf.back();
          lb = &gc.betabuf.back();
        }
        if (bat) {
          // a context's row at a time over its own state; the contexts'
          // convs, then their steps, each set a concurrent scope
          // (VPIPE_QWEN_HC_BATCH_CONC=0 keeps them serial: an A/B)
          static const bool kBatConc = [] {
            const char* e = std::getenv("VPIPE_QWEN_HC_BATCH_CONC");
            return e == nullptr || std::atoi(e) != 0;
          }();
          // ONE launch a phase for every context (the _ctx twins: a row's
          // state bound at buffer 20 + its row, read and written in place
          // -- each row's values the one-row launch's). Needs every
          // context's state in place (no ring). VPIPE_QWEN_HC_BATCH_CTX=0
          // keeps a launch a context (an A/B; the same bits).
          static const bool kBatCtx = [] {
            const char* e = std::getenv("VPIPE_QWEN_HC_BATCH_CTX");
            return e == nullptr || std::atoi(e) != 0;
          }();
          bool inplace = kBatCtx && kBatSkip.empty() &&
                         run.seg_verify.empty() && nseg == n && n <= 8 &&
                         _fn_gdn_prework_ctx.valid() &&
                         _fn_gdn_step_ng_ctx.valid();
          for (int t = 0; inplace && t < n; ++t) {
            const ContextId ci = segs[(std::size_t)t].cid;
            inplace = cx.conv_read(ci, L) == cx.conv_write(ci, L) &&
                      cx.ssm_read(ci, L) == cx.ssm_write(ci, L);
          }
          // A segment's verify keeps this layer's step inputs (its rows of
          // the in-projection, its g / beta) for a replay of its kept rows.
          std::vector<const SharedBuffer*> sg_g((std::size_t)nseg, nullptr);
          std::vector<const SharedBuffer*> sg_b((std::size_t)nseg, nullptr);
          for (int g = 0; !run.seg_verify.empty() && g < nseg; ++g) {
            HcVerify* v = run.seg_verify[(std::size_t)g];
            if (v == nullptr) { continue; }
            GdnVerifyCache& gc = v->gdn;
            const int nr = seg_nr(g);
            gc.layers.push_back(L);
            gc.full = true;
            gc.qkv.push_back(buf((std::size_t)nr * Nf));
            gc.gbuf.push_back(f32b((std::size_t)nr * Hv));
            gc.betabuf.push_back(f32b((std::size_t)nr * Hv));
            enc.set_function(_fn_copy);
            enc.set_buffer(0, mixqkv,
                           (std::size_t)seg_r0[(std::size_t)g] * Nf * 2);
            enc.set_buffer(1, gc.qkv.back());
            const int zero = 0, cnt = nr * Nf;
            enc.set_constant(2, zero); enc.set_constant(3, cnt);
            enc.dispatch({(unsigned)cnt, 1, 1}, {256, 1, 1});
            sg_g[(std::size_t)g] = &gc.gbuf.back();
            sg_b[(std::size_t)g] = &gc.betabuf.back();
          }
          if (inplace) {
            enc.set_function(_fn_gdn_prework_ctx);
            enc.set_buffer(1, mixqkv);
            enc.set_buffer(2, ly.conv_w);
            enc.set_buffer(3, convout);
            enc.set_constant(5, Cd);
            enc.set_constant(6, Kc); enc.set_constant(7, Nf);
            enc.set_constant(8, keyd);
            enc.set_buffer(10, _gdn_qscale);
            enc.set_buffer(11, _gdn_kscale);
            enc.set_buffer(12, ly.A_log); enc.set_buffer(13, ly.dt_bias);
            enc.set_buffer(14, *lg);
            enc.set_buffer(15, *lb);
            enc.set_constant(16, Hv); enc.set_constant(17, eps);
            for (int t = 0; t < 8; ++t) {
              const int r = t < n ? t : 0;
              enc.set_buffer(20 + t,
                             *cx.conv_read(segs[(std::size_t)r].cid, L));
            }
            enc.dispatch({(unsigned)(128 * (2 * keyd / 128 + Hv)),
                          (unsigned)n, 1},
                         {128, 1, 1});
            enc.set_function(_fn_gdn_step_ng_ctx);
            enc.set_buffer(0, convout);
            enc.set_buffer(3, *lg);
            enc.set_buffer(4, *lb);
            enc.set_constant(9, Hk);
            enc.set_constant(10, Hv); enc.set_buffer(11, ly.gdn_norm);
            enc.set_buffer(12, mixqkv);
            enc.set_constant(13, Nf);
            enc.set_constant(14, Cd); enc.set_constant(15, eps);
            enc.set_buffer(16, normout);
            enc.set_constant(17, keyd);
            for (int t = 0; t < 8; ++t) {
              const int r = t < n ? t : 0;
              enc.set_buffer(20 + t,
                             *cx.ssm_read(segs[(std::size_t)r].cid, L));
            }
            enc.dispatch({32, 32, (unsigned)(Hv * n)}, {32, 32, 1});
          }
          if (!inplace) {
            auto _g = enc.concurrent_scope(kBatConc && nseg > 1);
            for (int g = 0; g < nseg; ++g) {
              if (bskip('g', g)) { continue; }
              const int r0 = seg_r0[(std::size_t)g], nr = seg_nr(g);
              const SharedBuffer* vg = sg_g[(std::size_t)g];
              const SharedBuffer* vb = sg_b[(std::size_t)g];
              const SharedBuffer& gg = vg != nullptr ? *vg : *lg;
              const SharedBuffer& gb = vb != nullptr ? *vb : *lb;
              const std::size_t go =
                  vg != nullptr ? 0 : (std::size_t)r0 * Hv * 4;
              const bool tg_ = seg_treed[(std::size_t)g] != 0;
              enc.set_function(tg_ ? _fn_gdn_prework_tree : _fn_gdn_prework);
              if (tg_) {
                enc.set_buffer(18, _hc_gtab, (std::size_t)r0 * 12 * 4);
              }
              enc.set_buffer(0, *sconv_in(g, L));
              enc.set_buffer(1, mixqkv, (std::size_t)r0 * Nf * 2);
              enc.set_buffer(2, ly.conv_w);
              enc.set_buffer(3, convout, (std::size_t)r0 * Cd * 2);
              enc.set_constant(4, nr); enc.set_constant(5, Cd);
              enc.set_constant(6, Kc); enc.set_constant(7, Nf);
              enc.set_constant(8, keyd);
              enc.set_buffer(9, *sconv_out(g, L));
              enc.set_buffer(10, _gdn_qscale);
              enc.set_buffer(11, _gdn_kscale);
              enc.set_buffer(12, ly.A_log); enc.set_buffer(13, ly.dt_bias);
              enc.set_buffer(14, gg, go);
              enc.set_buffer(15, gb, go);
              enc.set_constant(16, Hv); enc.set_constant(17, eps);
              enc.dispatch({(unsigned)(128 * (2 * keyd / 128 + Hv)), 1, 1},
                           {128, 1, 1});
            }
          }
          if (!inplace) {
            auto _g = enc.concurrent_scope(kBatConc && nseg > 1);
            for (int g = 0; g < nseg; ++g) {
              if (bskip('g', g)) { continue; }
              const int r0 = seg_r0[(std::size_t)g], nr = seg_nr(g);
              const SharedBuffer* vg = sg_g[(std::size_t)g];
              const SharedBuffer* vb = sg_b[(std::size_t)g];
              const SharedBuffer& gg = vg != nullptr ? *vg : *lg;
              const SharedBuffer& gb = vb != nullptr ? *vb : *lb;
              const std::size_t go =
                  vg != nullptr ? 0 : (std::size_t)r0 * Hv * 4;
              const std::size_t co = (std::size_t)r0 * Cd * 2;
              const std::size_t kb = (std::size_t)nr * keyd * 2;
              const bool tg_ = seg_treed[(std::size_t)g] != 0;
              enc.set_function(tg_ ? _fn_gdn_step_ng_tree : _fn_gdn_step_ng);
              if (tg_) {
                enc.set_buffer(17, _hc_gtab, (std::size_t)r0 * 12 * 4);
                enc.set_buffer(18, _hc_snap,
                               (std::size_t)seg_snap[(std::size_t)g] * 4 *
                                   snap_n * 4);
              }
              enc.set_buffer(0, convout, co);
              enc.set_buffer(1, convout, co + kb);
              enc.set_buffer(2, convout, co + 2 * kb);
              enc.set_buffer(3, gg, go);
              enc.set_buffer(4, gb, go);
              enc.set_buffer(5, *sssm_in(g, L));
              enc.set_buffer(7, *sssm_out(g, L));
              enc.set_constant(8, nr); enc.set_constant(9, Hk);
              enc.set_constant(10, Hv); enc.set_buffer(11, ly.gdn_norm);
              enc.set_buffer(12, mixqkv, (std::size_t)r0 * Nf * 2);
              enc.set_constant(13, Nf);
              enc.set_constant(14, Cd); enc.set_constant(15, eps);
              enc.set_buffer(16, normout, (std::size_t)r0 * vald * 2);
              enc.dispatch({32, 32, (unsigned)Hv}, {32, 32, 1});
            }
          }
          mark(kSecGdn);
          mm(ly.gow, ly.gos, ly.gob, normout, y, vald, H, n);
          mark(kSecProj);
        } else if (gfused) {
          enc.set_function(_fn_gdn_prework);
          enc.set_buffer(0, *csb); enc.set_buffer(1, mixqkv);
          enc.set_buffer(2, ly.conv_w); enc.set_buffer(3, convout);
          enc.set_constant(4, n); enc.set_constant(5, Cd);
          enc.set_constant(6, Kc); enc.set_constant(7, Nf);
          enc.set_constant(8, keyd); enc.set_buffer(9, *csw);
          enc.set_buffer(10, _gdn_qscale); enc.set_buffer(11, _gdn_kscale);
          enc.set_buffer(12, ly.A_log); enc.set_buffer(13, ly.dt_bias);
          enc.set_buffer(14, *lg); enc.set_buffer(15, *lb);
          enc.set_constant(16, Hv); enc.set_constant(17, eps);
          enc.dispatch({(unsigned)(128 * (2 * keyd / 128 + Hv)), 1, 1},
                       {128, 1, 1});
          const std::size_t kb = (std::size_t)n * keyd * 2;
          enc.set_function(_fn_gdn_step_ng);
          enc.set_buffer(0, convout, 0); enc.set_buffer(1, convout, kb);
          enc.set_buffer(2, convout, 2 * kb); enc.set_buffer(3, *lg);
          enc.set_buffer(4, *lb); enc.set_buffer(5, *ssb);
          enc.set_buffer(7, *ssw);
          enc.set_constant(8, n); enc.set_constant(9, Hk);
          enc.set_constant(10, Hv); enc.set_buffer(11, ly.gdn_norm);
          enc.set_buffer(12, mixqkv); enc.set_constant(13, Nf);
          enc.set_constant(14, Cd); enc.set_constant(15, eps);
          enc.set_buffer(16, normout);
          enc.dispatch({32, 32, (unsigned)Hv}, {32, 32, 1});
          mark(kSecGdn);
          mm(ly.gow, ly.gos, ly.gob, normout, y, vald, H, n);
          mark(kSecProj);
        } else {
          hslice(mixqkv, zbuf, n, Nf, vald, Cd);
          hslice(mixqkv, abuf, n, Nf, Hv, Cd + vald);
          hslice(mixqkv, bbuf, n, Nf, Hv, Cd + vald + Hv);
          // A prefill: a thread a (token, channel), then the state tail (the
          // kernel a channel a thread walked the n tokens alone: 54 ms of a
          // 2048-row piece). Each output the same sum, as compiled may round.
          const bool crows = n > 8 && _fn_gdn_conv1d_rows.valid() &&
                             _fn_gdn_conv1d_tail.valid();
          enc.set_function(crows ? _fn_gdn_conv1d_rows : _fn_gdn_conv1d);
          enc.set_buffer(0, *csb); enc.set_buffer(1, mixqkv);
          enc.set_buffer(2, ly.conv_w); enc.set_buffer(3, convout);
          enc.set_constant(4, n); enc.set_constant(5, Cd);
          enc.set_constant(6, Kc); enc.set_constant(7, Nf);
          enc.set_constant(8, keyd); enc.set_buffer(9, *csw);
          if (crows) {
            enc.dispatch({(unsigned)Cd, (unsigned)n, 1}, {256, 1, 1});
            // Its own bindings: a set_function may split the encoder, and a
            // fresh one carries none over (the tail then wrote no state).
            enc.set_function(_fn_gdn_conv1d_tail);
            enc.set_buffer(0, *csb); enc.set_buffer(1, mixqkv);
            enc.set_constant(4, n); enc.set_constant(5, Cd);
            enc.set_constant(6, Kc); enc.set_constant(7, Nf);
            enc.set_buffer(9, *csw);
            enc.dispatch({(unsigned)Cd, 1, 1}, {256, 1, 1});
          } else {
            enc.dispatch({(unsigned)Cd, 1, 1}, {256, 1, 1});
          }
          const std::size_t kb_off = (std::size_t)n * keyd * 2;
          const std::size_t vb_off = 2 * kb_off;
          rms(convout, 0, _gdn_qscale, convout, 0, n * Hk, Dk);
          rms(convout, kb_off, _gdn_kscale, convout, kb_off, n * Hk, Dk);
          enc.set_function(_fn_gdn_g_beta);
          enc.set_buffer(0, abuf); enc.set_buffer(1, bbuf);
          enc.set_buffer(2, ly.A_log); enc.set_buffer(3, ly.dt_bias);
          enc.set_buffer(4, *lg); enc.set_buffer(5, *lb);
          enc.set_constant(6, Hv); enc.set_constant(7, n);
          enc.dispatch({(unsigned)(n * Hv), 1, 1}, {256, 1, 1});
          const bool gdn4 = _fn_gdn_step_ndv4.valid() && (Dv % 4 == 0) &&
                            !_gdn_force_v1;
          mark(kSecGdn);
          const bool gdnc = gdn_chunked_(n);
          enc.set_function(gdnc ? _fn_gdn_chunk16 : gdn_step_fn_(gdn4));
          enc.set_buffer(0, convout, 0); enc.set_buffer(1, convout, kb_off);
          enc.set_buffer(2, convout, vb_off); enc.set_buffer(3, *lg);
          enc.set_buffer(4, *lb); enc.set_buffer(5, *ssb);
          enc.set_buffer(6, ygdn); enc.set_buffer(7, *ssw);
          enc.set_constant(8, n); enc.set_constant(9, Hk);
          enc.set_constant(10, Hv);
          enc.dispatch({32, gdnc ? (unsigned)(Dv / 16)
                                 : gdn_step_ys_(gdn4, Dv),
                        (unsigned)Hv}, {32, 4, 1});
          mark(kSecGdnStep);
          rms(ygdn, 0, ly.gdn_norm, normout, 0, n * Hv, Dv);
          // The gate: sigmoid (output_gate_type) or silu (Qwen3.5's).
          if (c.gdn_gate_sigmoid) {
            enc.set_function(_fn_mul_sigmoid);
            enc.set_buffer(0, normout); enc.set_buffer(1, zbuf);
          } else {
            enc.set_function(_fn_swiglu);
            enc.set_buffer(0, zbuf); enc.set_buffer(1, normout);
          }
          enc.set_buffer(2, normout); enc.set_constant(3, n * vald);
          enc.dispatch({(unsigned)(n * vald), 1, 1}, {256, 1, 1});
          mark(kSecGdn);
          mm(ly.gow, ly.gos, ly.gob, normout, y, vald, H, n);
          mark(kSecProj);
        }
      }
      hc_post(y);
      hc_pre(ly.hc_mlp, hn);
      if (_dflash_tap_mode == 2) { tap_hn(L); }
      mark(kSecHc);
      MoeGrouped grp;
      if (grouped) {
        grp.hist = &g_hist; grp.boff = &g_boff; grp.curs = &g_curs;
        grp.t2e = &g_t2e; grp.ntile = &g_ntile; grp.srow = &g_srow;
        grp.sdst = &g_sdst; grp.gact = &g_gact; grp.gdout = &g_gdout;
        grp.npad = npad; grp.maxtiles = maxtiles; grp.maxm = maxm;
        grp.steel = steel;
        grp.items = steel ? &g_items : nullptr;
      }
      _moe_drows = drows;
      const int mrun = drows ? moe_rows_at_once_(ly) : n;
      if (drows && n > mrun) {
        // a batched forward's rows in runs (the fused decode launches'
        // rows; each run's rows decode rows), the scratch reused in turn
        for (int r0 = 0; r0 < n; r0 += mrun) {
          const int m = std::min(mrun, n - r0);
          auto rv = [&](const SharedBuffer& bf, std::size_t per) {
            return bf.subview((std::size_t)r0 * per, (std::size_t)m * per);
          };
          encode_moe_mlp_(enc, ly, m, rv(y, (std::size_t)H * 2),
                          rv(hn, (std::size_t)H * 2), moe_logits, moe_eid,
                          moe_w, moe_act, moe_part, moe_out, moe_ssg,
                          moe_sout, moe_gate, nullptr);
        }
      } else {
        encode_moe_mlp_(enc, ly, n, y, hn, moe_logits, moe_eid, moe_w,
                        moe_act, moe_part, moe_out, moe_ssg, moe_sout,
                        moe_gate, grouped ? &grp : nullptr);
      }
      _moe_drows = false;
      hc_post(y);
      // The DFlash drafter's taps: this layer's output, stream-averaged.
      if (run.tap_layers != nullptr && !mtp && _dflash_tap_mode == 0) {
        const std::vector<int>& tl = *run.tap_layers;
        const int trows = n - run.tap_row0;
        for (std::size_t i = 0; i < tl.size(); ++i) {
          if (tl[i] != L || trows <= 0) { continue; }
          hc_flush();
          enc.set_function(_fn_hc_stream_mean);
          enc.set_buffer(0, X);
          enc.set_buffer(1, *run.taps, i * (std::size_t)trows * H * 2);
          enc.set_constant(2, H); enc.set_constant(3, S);
          enc.set_constant(4, run.tap_row0);
          enc.dispatch({(unsigned)H, (unsigned)trows, 1}, {256, 1, 1});
        }
      }
      for (std::size_t i = 0; i < dump_layers.size(); ++i) {
        if (dump_layers[i] != L) { continue; }
        hc_flush();
        enc.set_function(_fn_copy);
        enc.set_buffer(0, X); enc.set_buffer(1, dumps[i]);
        const int zero = 0, cnt = n * SH;
        enc.set_constant(2, zero); enc.set_constant(3, cnt);
        enc.dispatch({(unsigned)cnt, 1, 1}, {256, 1, 1});
      }
    }
    if (!ple_failed && (run.resid != nullptr || run.no_head)) {
      hc_flush();
    }
    if (!ple_failed && run.resid != nullptr) {
      // The residual streams the MTP head reads (before the final mixer).
      if (run.resid->empty() ||
          run.resid->byte_size() < (std::size_t)n * SH * 2) {
        *run.resid = buf((std::size_t)n * SH);
      }
      enc.set_function(_fn_copy);
      enc.set_buffer(0, X); enc.set_buffer(1, *run.resid);
      const int zero = 0, cnt = n * SH;
      enc.set_constant(2, zero); enc.set_constant(3, cnt);
      enc.dispatch({(unsigned)cnt, 1, 1}, {256, 1, 1});
    }
    if (!ple_failed && !run.no_head) {
      // The final mixer, then the head over the rows asked for.
      hc_pre(mixer, hn);
      const int row0 = n - n_out;
      if (hc_nax_rows_(enc, _lm_w, _lm_s, _lm_b,
                       hn.subview((std::size_t)row0 * H * 2,
                                  (std::size_t)n_out * H * 2),
                       _hc_logits, H, c.vocab, n_out)) {
        // the head's rows as every other projection's (a decode's one,
        // a verify's few: the same kernel)
      } else if (n_out == 1 && _lm_s.empty()) {
        // (dense_gemv_'s offsets are in elements)
        dense_gemv_(enc, _lm_w, hn, (std::size_t)row0 * H, _hc_logits, 0,
                    H, c.vocab);
      } else if (n_out == 1 && hc_is_w4_(_lm_w, _lm_s, H, c.vocab)) {
        hc_mm4_(enc, _lm_w, _lm_s, _lm_b,
                hn.subview((std::size_t)row0 * H * 2, (std::size_t)H * 2),
                _hc_logits, H, c.vocab, 1);
      } else if (n_out == 1) {
        enc.set_function(_fn_qmv);
        enc.set_buffer(0, _lm_w); enc.set_buffer(1, _lm_s);
        enc.set_buffer(2, _lm_b);
        enc.set_buffer(3, hn, (std::size_t)row0 * H * 2);
        enc.set_buffer(4, _hc_logits);
        enc.set_constant(5, H); enc.set_constant(6, c.vocab);
        enc.dispatch({32, (unsigned)(c.vocab / 4), 1}, {32, 2, 1});
      } else {
        mm(_lm_w, _lm_s, _lm_b, hn, _hc_logits, H, c.vocab, n);
      }
      if (run.pick != nullptr) {
        if (_hc_pick.empty()) { _hc_pick = i32n(1); }
        encode_argmax_(enc, _hc_logits,
                       (std::size_t)(n_out - 1) * c.vocab * 2, _hc_pick, 0,
                       c.vocab);
      }
      if (run.tail) { run.tail(enc); }
    }
    mark(kSecHead);
  }
  const auto tp2 = Clock::now();
  // the handshake's last turns, answered before the forward's wait
  const bool xok = !xhs || xhs_end_(xr);
  const bool done_ok = stream.commit().wait_ok();
  pj.join();                      // a forward with no layer ple_layer
  if (ple_on && !pj.ok) {
    if (sess != nullptr) {
      sess->error(fmt("[qwen] PLE: {} -- the forward fails (its K/V rows "
                      "given back; the first layer's state is not)",
                      pj.err));
    }
    if (bat) {
      seg_rollback();
    } else {
      cx.kv_rollback(cid, n);
    }
    return {};
  }
  if (!xok) {
    // The GPU gave up a turn, so its later layers ran on stale slots: the
    // forward again with commits, from the state it found (the linear
    // layers' read slots untouched, the K/V rows given back, a verify's
    // kept step inputs dropped).
    cx.kv_rollback(cid, n);
    if (verify != nullptr) { verify->gdn = GdnVerifyCache{}; }
    ++_xhs_redos;
    _xhs_redo = true;
    std::vector<float> out = forward_hc_(cid, ids, embeds, mrope_cos,
                                         mrope_sin, rope_pos, all_logits,
                                         run_in);
    _xhs_redo = false;
    xring_off.keep = !out.empty();
    return out;
  }
  if (sprof && drows && n <= kHcBatchRows && sess != nullptr) {
    // Few-row forwards' sections, averaged by row count (a profile only).
    static double acc[kHcBatchRows + 1][kSecs] = {};
    static int cnt[kHcBatchRows + 1] = {};
    for (int s = 0; s < kSecs; ++s) { acc[n][s] += sec_ms[s]; }
    if (++cnt[n] % 32 == 0) {
      const double k = 1.0 / cnt[n];
      double sum = 0.0;
      for (int s = 0; s < kSecs; ++s) { sum += acc[n][s]; }
      auto a = [&](int s) { return acc[n][s] * k; };
      sess->info(fmt("[qwen] hc {}-row GPU by section ({} forwards): "
                     "embed {:.2f}, ple {:.2f}, hc {:.2f}, proj {:.2f}, "
                     "attn pre {:.2f}, dense {:.2f}, score {:.2f}, select "
                     "{:.2f}, qsa {:.2f}, gdn {:.2f} (step {:.2f}), route "
                     "{:.2f}, experts {:.2f}, shared {:.2f}, head {:.2f} "
                     "-- {:.2f} ms", n, cnt[n], a(kSecEmbed), a(kSecPle),
                     a(kSecHc), a(kSecProj), a(kSecAttnPre),
                     a(kSecAttnDense), a(kSecScore), a(kSecIndex),
                     a(kSecAttn), a(kSecGdn) + a(kSecGdnStep),
                     a(kSecGdnStep), a(kSecRoute), a(kSecExperts),
                     a(kSecShared), a(kSecHead), sum * k));
      sess->info(fmt("[qwen] hc {}-row parts: hcf pre (norm, down | "
                     "inject) {:.2f}, hcf up (up, mix) {:.2f} ms; a "
                     "layer's {:.1f} pairs pick {:.1f} distinct experts",
                     n, a(kSecHcDown), a(kSecHcUp),
                     _moe_prof_pairs[n] * k / c.n_layers,
                     _moe_prof_distinct[n] * k / c.n_layers));
    }
  }
  if (kProf && n > 8 && !mtp && sess != nullptr) {
    // a prefill piece's split, piece by piece
    auto ms = [](auto a, auto b) {
      return std::chrono::duration<double, std::milli>(b - a).count();
    };
    sess->info(fmt("[qwen] hc piece profile ({} rows): ple + embed {:.1f} "
                   "ms ({} lookups, {} rows read; {:.1f} ms waited for), "
                   "encode (with the cache's GPU waits) {:.1f} ms, final "
                   "wait {:.1f} ms", n, ms(tp0, tp1),
                   ple_on ? _ple->lookups : 0, ple_on ? _ple->distinct : 0,
                   pj.wait_ms, ms(tp1, tp2), ms(tp2, Clock::now())));
    if (sprof) {
      double sum = 0.0;
      for (const double v : sec_ms) { sum += v; }
      sess->info(fmt("[qwen] hc piece GPU by section ({} rows): embed "
                     "{:.1f}, ple {:.1f}, hc {:.1f}, proj {:.1f}, attn pre "
                     "{:.1f}, dense {:.1f}, score {:.1f}, select {:.1f}, qsa "
                     "{:.1f}, gdn "
                     "{:.1f} (step {:.1f}), route {:.1f}, experts {:.1f}, "
                     "shared {:.1f}, head {:.1f} -- {:.1f} ms; {} int8 "
                     "GEMMs so far", n,
                     sec_ms[kSecEmbed], sec_ms[kSecPle], sec_ms[kSecHc],
                     sec_ms[kSecProj], sec_ms[kSecAttnPre],
                     sec_ms[kSecAttnDense], sec_ms[kSecScore],
                     sec_ms[kSecIndex],
                     sec_ms[kSecAttn],
                     sec_ms[kSecGdn] + sec_ms[kSecGdnStep],
                     sec_ms[kSecGdnStep], sec_ms[kSecRoute],
                     sec_ms[kSecExperts], sec_ms[kSecShared],
                     sec_ms[kSecHead], sum, _i8_count));
      if (kProfLevel >= 3) {
        sess->info(fmt("[qwen] hc parts: inject {:.1f}, norm {:.1f}, down "
                       "{:.1f}, inject proj + act {:.1f}, up {:.1f}, mix "
                       "{:.1f} ms", sec_ms[kSecHcInj], sec_ms[kSecHcNorm],
                       sec_ms[kSecHcDown], sec_ms[kSecHcIp],
                       sec_ms[kSecHcUp], sec_ms[kSecHcMix]));
      }
    }
  }
  if (kProf && n == 1 && !mtp) {
    const auto tp3 = Clock::now();
    auto ms = [](auto a, auto b) {
      return std::chrono::duration<double, std::milli>(b - a).count();
    };
    _hc_prof[0] += ms(tp0, tp1);
    _hc_prof[1] += ms(tp1, tp2);
    _hc_prof[2] += ms(tp2, tp3);
    _hc_prof[3] += pj.wait_ms;
    if (++_hc_prof_n % 16 == 0 && sess != nullptr) {
      const double k = 1.0 / _hc_prof_n;
      sess->info(fmt("[qwen] hc step profile ({} steps): ple + embed {:.2f} "
                     "ms (PLE rows waited for {:.2f} ms), encode (with the "
                     "cache's GPU waits) {:.2f} ms, final wait {:.2f} ms",
                     _hc_prof_n, _hc_prof[0] * k, _hc_prof[3] * k,
                     _hc_prof[1] * k, _hc_prof[2] * k));
    }
  }
  if (kProf && n > 1 && n <= 8 && !mtp) {
    // a verify's few rows, likewise
    const auto tp3 = Clock::now();
    auto ms = [](auto a, auto b) {
      return std::chrono::duration<double, std::milli>(b - a).count();
    };
    _hc_vprof[0] += ms(tp0, tp1);
    _hc_vprof[1] += ms(tp1, tp2);
    _hc_vprof[2] += ms(tp2, tp3);
    _hc_vprof[3] += pj.wait_ms;
    if (++_hc_vprof_n % 32 == 0 && sess != nullptr) {
      const double k = 1.0 / _hc_vprof_n;
      sess->info(fmt("[qwen] hc verify profile ({} forwards): ple + embed "
                     "{:.2f} ms (PLE rows waited for {:.2f} ms), encode "
                     "{:.2f} ms, final wait {:.2f} ms", _hc_vprof_n,
                     _hc_vprof[0] * k, _hc_vprof[3] * k, _hc_vprof[1] * k,
                     _hc_vprof[2] * k));
    }
  }
  if (!done_ok) {
    if (sess != nullptr) {
      sess->warn(fmt("[qwen] Qwen3.8-Flash-Next: the forward's command "
                     "buffer failed"));
    }
    seg_rollback();
    return {};
  }
  xring_off.keep = true;
  if (!dump_sel.empty()) {
    const std::string path = kSelDump != nullptr
                                 ? std::string(kSelDump)
                                 : std::string(kDump) + "/qsa_sel.i32";
    if (FILE* f = std::fopen(path.c_str(), "wb")) {
      std::fwrite(dump_sel.contents(), 1, dump_sel.byte_size(), f);
      std::fclose(f);
    }
  }
  for (std::size_t i = 0; i < dump_layers.size(); ++i) {
    const std::string path = std::string(kDump) + "/resid_L" +
                             std::to_string(dump_layers[i]) + ".f32";
    if (FILE* f = std::fopen(path.c_str(), "wb")) {
      const auto* d = static_cast<const std::uint16_t*>(dumps[i].contents());
      std::vector<float> row((std::size_t)SH);
      for (int r = 0; r < n; ++r) {
        for (int j = 0; j < SH; ++j) {
          row[(std::size_t)j] =
              elt_f32_(d[(std::size_t)r * SH + (std::size_t)j], c.use_bf16);
        }
        std::fwrite(row.data(), 4, row.size(), f);
      }
      std::fclose(f);
    }
  }
  // Nothing read back: a verify's rows stay in _hc_logits (its picks the
  // tail's) -- the last row's 248320 converted were never read.
  if (run.no_head || (run.all_rows && all_logits == nullptr)) {
    return std::vector<float>(1, 0.0f);
  }
  if (run.pick != nullptr) {
    *run.pick = static_cast<const std::int32_t*>(_hc_pick.contents())[0];
    return std::vector<float>(1, 0.0f);
  }
  // (a loop a dtype: the branch out of the 248320-element loop, which
  // the compiler then widens a vector at a time)
  auto widen = [&](const std::uint16_t* src, float* dst, std::size_t cnt) {
    if (c.use_bf16) {
      for (std::size_t i = 0; i < cnt; ++i) {
        const std::uint32_t u = (std::uint32_t)src[i] << 16;
        std::memcpy(&dst[i], &u, 4);
      }
    } else {
      const auto* h = reinterpret_cast<const _Float16*>(src);
      for (std::size_t i = 0; i < cnt; ++i) { dst[i] = (float)h[i]; }
    }
  };
  std::vector<float> last((std::size_t)c.vocab);
  const auto* lg = static_cast<const std::uint16_t*>(_hc_logits.contents());
  const std::size_t lrow = (std::size_t)(n_out - 1) * c.vocab;
  if (all_logits != nullptr) {
    all_logits->resize((std::size_t)n * c.vocab);
    widen(lg, all_logits->data(), (std::size_t)n * c.vocab);
    std::memcpy(last.data(), all_logits->data() + lrow,
                (std::size_t)c.vocab * 4);
  } else {
    widen(lg + lrow, last.data(), (std::size_t)c.vocab);
  }
  return last;
}

// ---- Lightning MTP speculative decode ------------------------------------


void
MetalQwenModel::encode_hc_replay_(ComputeEncoder& enc, ContextId cid,
                                  int keep, const HcVerify& hv,
                                  std::span<const std::int32_t> ids)
{
  if (keep <= 0) { return; }
  const Config& c = _cfg;
  const int Cd = c.gdn_conv_dim, keyd = c.key_dim(), vald = c.value_dim();
  const int Hv = c.gdn_v_heads, Dv = c.gdn_v_dim, Dk = c.gdn_k_dim;
  const int Hk = c.gdn_k_heads, Kc = c.gdn_conv_kernel;
  const float eps = c.rms_eps;
  const GdnVerifyCache& gc = hv.gdn;
  const SharedBuffer& convout =
      verify_scratch_(40, (std::size_t)keep * Cd * 2);
  const SharedBuffer& ygdn = verify_scratch_(41, (std::size_t)keep * vald * 2);
  const std::size_t kb_off = (std::size_t)keep * keyd * 2;
  const std::size_t vb_off = 2 * kb_off;
  const bool gdn4 = _fn_gdn_step_ndv4.valid() && (Dv % 4 == 0) &&
                    !_gdn_force_v1;
  auto rms = [&](std::size_t off, const SharedBuffer& w, int rows) {
    enc.set_function(rms_fn_(Dk, off, off));
    enc.set_buffer(0, convout, off); enc.set_buffer(1, w);
    enc.set_buffer(2, convout, off);
    enc.set_constant(3, Dk); enc.set_constant(4, eps);
    enc.dispatch({256, (unsigned)rows, 1}, {256, 1, 1});
  };
  for (std::size_t gi = 0; gi < gc.layers.size(); ++gi) {
    const int L = gc.layers[gi];
    const Layer& ly = _layers[(std::size_t)L];
    const SharedBuffer* cr = _ctx->conv_slot(cid, L, 0);
    const SharedBuffer* cw = _ctx->conv_slot(cid, L, 1);
    const SharedBuffer* sr = _ctx->ssm_slot(cid, L, 0);
    const SharedBuffer* sw = _ctx->ssm_slot(cid, L, 1);
    if (!cr || !cw || !sr || !sw) { continue; }
    if (gc.full) {
      // The forward ran this layer fused: the kept rows go through the
      // SAME two kernels, bound as forward_hc_ binds them, on the same
      // in-projection rows -- the decode's arithmetic by construction.
      // (conv + rms_norm_fast + ndv4 compute the same values only by
      // reading alike: on random inputs a q / k norm came out a half-ulp
      // apart about once in 10k-50k values on an M4 Pro, though none
      // showed in 20 replays of the real model.) g / beta are rewritten
      // with the values the verify wrote there, from the same a / b; the
      // gated output is not wanted and lands in `ygdn`.
      const int Nf = Cd + vald + 2 * Hv;
      enc.set_function(_fn_gdn_prework);
      enc.set_buffer(0, *cr); enc.set_buffer(1, gc.qkv[gi]);
      enc.set_buffer(2, ly.conv_w); enc.set_buffer(3, convout);
      enc.set_constant(4, keep); enc.set_constant(5, Cd);
      enc.set_constant(6, Kc); enc.set_constant(7, Nf);
      enc.set_constant(8, keyd); enc.set_buffer(9, *cw);
      enc.set_buffer(10, _gdn_qscale); enc.set_buffer(11, _gdn_kscale);
      enc.set_buffer(12, ly.A_log); enc.set_buffer(13, ly.dt_bias);
      enc.set_buffer(14, gc.gbuf[gi]); enc.set_buffer(15, gc.betabuf[gi]);
      enc.set_constant(16, Hv); enc.set_constant(17, eps);
      enc.dispatch({(unsigned)(128 * (2 * keyd / 128 + Hv)), 1, 1},
                   {128, 1, 1});
      enc.set_function(_fn_gdn_step_ng);
      enc.set_buffer(0, convout, 0); enc.set_buffer(1, convout, kb_off);
      enc.set_buffer(2, convout, vb_off); enc.set_buffer(3, gc.gbuf[gi]);
      enc.set_buffer(4, gc.betabuf[gi]); enc.set_buffer(5, *sr);
      enc.set_buffer(7, *sw);
      enc.set_constant(8, keep); enc.set_constant(9, Hk);
      enc.set_constant(10, Hv); enc.set_buffer(11, ly.gdn_norm);
      enc.set_buffer(12, gc.qkv[gi]); enc.set_constant(13, Nf);
      enc.set_constant(14, Cd); enc.set_constant(15, eps);
      enc.set_buffer(16, ygdn);
      enc.dispatch({32, 32, (unsigned)Hv}, {32, 32, 1});
      continue;
    }
    enc.set_function(_fn_gdn_conv1d);
    enc.set_buffer(0, *cr); enc.set_buffer(1, gc.qkv[gi]);
    enc.set_buffer(2, ly.conv_w); enc.set_buffer(3, convout);
    enc.set_constant(4, keep); enc.set_constant(5, Cd);
    enc.set_constant(6, Kc); enc.set_constant(7, Cd);
    enc.set_constant(8, keyd); enc.set_buffer(9, *cw);
    enc.dispatch({(unsigned)Cd, 1, 1}, {256, 1, 1});
    rms(0, _gdn_qscale, keep * Hk);
    rms(kb_off, _gdn_kscale, keep * Hk);
    enc.set_function(gdn_step_fn_(gdn4));
    enc.set_buffer(0, convout, 0); enc.set_buffer(1, convout, kb_off);
    enc.set_buffer(2, convout, vb_off); enc.set_buffer(3, gc.gbuf[gi]);
    enc.set_buffer(4, gc.betabuf[gi]); enc.set_buffer(5, *sr);
    enc.set_buffer(6, ygdn); enc.set_buffer(7, *sw);
    enc.set_constant(8, keep); enc.set_constant(9, Hk);
    enc.set_constant(10, Hv);
    enc.dispatch({32, gdn_step_ys_(gdn4, Dv),
                  (unsigned)Hv}, {32, 4, 1});
  }
  if (_ple == nullptr) { return; }
  const int Lp = c.ple_layer, SH = c.hc_count * c.hidden;
  const SharedBuffer* cs = _ctx->conv_slot(cid, Lp, 0);
  const SharedBuffer* co = _ctx->conv_slot(cid, Lp, 1);
  if (cs == nullptr || co == nullptr) { return; }
  enc.set_function(_fn_ple_state);
  enc.set_buffer(0, *cs, _ple->hist_off); enc.set_buffer(1, hv.gvn);
  enc.set_buffer(2, *co, _ple->hist_off);
  enc.set_constant(3, SH); enc.set_constant(4, keep);
  enc.set_constant(5, _ple->hist);
  enc.dispatch({(unsigned)SH, 1, 1}, {256, 1, 1});
  // The last two ids after `keep` rows (the verify wrote its n rows').
  const auto* st = reinterpret_cast<const std::int32_t*>(
      static_cast<const std::uint8_t*>(cs->contents()) + _ple->ids_off);
  auto* so = reinterpret_cast<std::int32_t*>(
      static_cast<std::uint8_t*>(co->contents()) + _ple->ids_off);
  const std::int64_t eos = c.ple_eos;
  std::int64_t h[2] = {st[0] > 0 ? st[0] - 1 : eos,
                       st[1] > 0 ? st[1] - 1 : eos};
  for (int t = 0; t < keep; ++t) {
    h[0] = h[1];
    h[1] = ids[(std::size_t)t];
  }
  so[0] = (std::int32_t)h[0] + 1;
  so[1] = (std::int32_t)h[1] + 1;
}

namespace {
// The priors until a cost or a share is measured: a verify row a share of
// a plain step (MEASURED, M4 Pro, experts cached: 0.43-0.48), a head pass
// (0.12-0.14), a draft's chance it is kept (0.65-0.75 at the first), each
// worth two rounds.
constexpr double kHcRowCost = 0.4;
constexpr double kHcPassCost = 0.12;
constexpr double kHcKeptPrior = 0.7;
}  // namespace

double
MetalQwenModel::HcDraftChoice::verify_ms(int rows) const
{
  // a plain step's ms times the r-row verify's measured ratio to it; an
  // unmeasured one interpolated between measured ones (r = 1 is 1), past
  // the last at its slope, or the prior's with one point
  const double v1 = nv[1] > 0 ? v[1] : 1.0;
  const auto g = [&](int r) { return r == 1 ? 1.0 : v[r]; };
  const auto known = [&](int r) {
    return r == 1 || (r <= kRows && nv[r] > 0);
  };
  if (rows <= 1) { return v1; }
  if (known(rows)) { return v1 * g(rows); }
  int lo = std::min(rows, kRows + 1) - 1, hi = rows + 1;
  while (!known(lo)) { --lo; }
  while (hi <= kRows && !known(hi)) { ++hi; }
  if (hi <= kRows) {
    return v1 * (g(lo) + (g(hi) - g(lo)) * (rows - lo) / (double)(hi - lo));
  }
  int lo2 = lo - 1;
  while (lo2 >= 1 && !known(lo2)) { --lo2; }
  const double slope =
      lo2 >= 1 ? (g(lo) - g(lo2)) / (double)(lo - lo2) : kHcRowCost;
  return v1 * (g(lo) + std::max(slope, 0.0) * (rows - lo));
}

int
MetalQwenModel::HcDraftChoice::best(int k_max) const
{
  // E(k) = 1 + sum_j P(drafts 1..j kept), each the kept share at its
  // position; a round of k costs k head passes (the fold's, which drafts
  // the first, and k - 1 chained) and a verify of k + 1 rows -- k = 0 (no
  // fold: it waits) a plain step.
  const double t0 = verify_ms(1);
  const double dd = nd > 0 ? d : kHcPassCost * t0;
  int b = 0;
  double best_rate = t0 > 0.0 ? 1.0 / t0 : 0.0;
  double e = 1.0, p = 1.0;
  for (int k = 1; k <= std::min(k_max, kMax); ++k) {
    p *= (kept[k - 1] + 2.0 * kHcKeptPrior) / (reached[k - 1] + 2.0);
    e += p;
    const double t = k * dd + verify_ms(k + 1);
    if (t > 0.0 && e / t > best_rate) {
      best_rate = e / t;
      b = k;
    }
  }
  return b;
}

double
MetalQwenModel::HcDFlashChoice::cost(int r) const
{
  // measured; else between the nearest measured counts on either side;
  // else from the nearest one at a prior slope -- a row a quarter of a
  // one-row verify (a MoE verify's measured shape on an M5 Ultra)
  constexpr double kSlope = 0.25;
  r = std::clamp(r, 1, kRows);
  if (nms[r] > 0) { return ms[r]; }
  int lo = r - 1, hi = r + 1;
  while (lo >= 1 && nms[lo] == 0) { --lo; }
  while (hi <= kRows && nms[hi] == 0) { ++hi; }
  if (lo >= 1 && hi <= kRows) {
    return ms[lo] + (ms[hi] - ms[lo]) * (r - lo) / (double)(hi - lo);
  }
  const int k = lo >= 1 ? lo : hi;
  if (k < 1 || k > kRows) { return 1.0 + kSlope * (r - 1); }
  // ms[k] = c1 (1 + kSlope (k - 1)): the one-row cost it implies
  const double c1 = ms[k] / (1.0 + kSlope * (k - 1));
  return c1 * (1.0 + kSlope * (r - 1));
}

double
MetalQwenModel::HcDFlashChoice::share(int at, float c) const
{
  // the kept share at block row `at` and c's bin, with a prior of two
  // rounds at the bin's own middle
  const int bin = std::clamp((int)(c * kBins), 0, kBins - 1);
  const std::size_t u =
      (std::size_t)(std::clamp(at, 1, kRows) - 1) * kBins + (std::size_t)bin;
  return (kept[u] + 2.0 * (bin + 0.5) / kBins) / (reached[u] + 2.0);
}

int
MetalQwenModel::HcDFlashChoice::rows(const float* conf, int L) const
{
  // E(r) = 1 + sum_{j < r} P(drafts 1..j kept): the tokens a verify of r
  // rows yields. Every round drafts, so the round's rate counts it: the
  // rate a round of r rows adds to the decode's (r = 1, the anchor alone,
  // a plain step after the draft).
  const double d = ndraft > 0 ? draft : 0.0;
  const double t1 = d + cost(1);
  int best = 1;
  double best_rate = t1 > 0.0 ? 1.0 / t1 : 0.0;
  double e = 1.0, p = 1.0;
  for (int r = 2; r <= L; ++r) {
    p *= share(r - 1, conf[r - 2]);
    e += p;
    const double t = d + cost(r);
    if (t > 0.0 && e / t > best_rate) {
      best_rate = e / t;
      best = r;
    }
  }
  return best;
}

bool
MetalQwenModel::mtp_decode_hc_(ContextId cid, std::int32_t first_token,
                               int n_steps, std::vector<std::int32_t>& out_ids,
                               long* accepted_out, long* rounds_out,
                               const MtpDecodeCtl& ctl)
{
  out_ids.clear();
  if (ctl.hit_stop) { *ctl.hit_stop = false; }
  if (accepted_out) { *accepted_out = 0; }
  if (rounds_out) { *rounds_out = 0; }
  if (_hc_mtp == nullptr || n_steps <= 0) { return false; }
  const Config& c = _cfg;
  const std::size_t V = (std::size_t)c.vocab;
  const std::size_t row = (std::size_t)c.hc_count * c.hidden * 2;
  const GpuSamplerParams& sp = ctl.sampler;
  const bool sampling = !sp.greedy;
  if (!_fn_argmax.valid() || (sampling && !_fn_sample.valid())) {
    return false;
  }
  const bool penal = sampling && (sp.repetition_penalty != 1.0f ||
                                  sp.presence_penalty != 0.0f);
  // Drafts a round: MEASURED (HcDraftChoice), 0 to 3 -- each draft one
  // pass of the head's single layer, each verify row a fraction of a step
  // that the expert cache's misses decide. A fixed depth was right on one
  // box at one time and wrong after: 3 measured best on the M4 Pro (64 GB,
  // the experts cached) while a plain step took 52 ms; once it took 44 the
  // same depth LOST (0.92x) and 1 won (1.18x), where every expert resident
  // (an M5 Ultra) 1 won as well (107 tok/s; 2 99, 3 90).
  // VPIPE_QWEN_HC_MTP_DEPTH pins it (0: none -- the verify then runs one
  // row, a plain decode step).
  int depth = HcDraftChoice::kMax;
  bool choose = true;
  if (const char* e = std::getenv("VPIPE_QWEN_HC_MTP_DEPTH")) {
    depth = std::clamp(std::atoi(e), 0, 8);
    choose = false;
  }
  HcMtp& M = *_hc_mtp;
  const int main0 = _ctx->seq_len_of(cid);
  HcMtp::Seq& sq = hc_mtp_seq_(cid, main0);
  // GDN double buffer as dflash_decode's: the verify reads ring slot 0 and
  // writes slot 1; a partial accept replays the kept rows 0 -> 1.
  if (!_ctx->gdn_ring_begin(cid, 2)) { return false; }
  // CONTEXT COPY (CopyIndex): a round whose tail occurred earlier in the
  // context verifies the tokens that followed it there in place of the
  // head's draft -- up to seven, a verify of eight rows, the most whose
  // sums are a decode step's -- the head folding what it owes all the
  // same. Its rounds are timed against the head's: while it costs more a
  // kept token it sits out 32 rounds (a wrong block of seven is a verify
  // of eight rows, 31.7 ms against a head round's 15 on an M5 Ultra), and
  // until it has paid in this decode its blocks are three drafts -- then
  // a match that runs further back earns a longer one. The output is the
  // verifier's picks either way. VPIPE_QWEN_HC_COPY=0 turns it off.
  static const bool kCopy = [] {
    const char* e = std::getenv("VPIPE_QWEN_HC_COPY");
    return e == nullptr || std::atoi(e) != 0;
  }();
  constexpr int kCopyMax = 7;
  const int cap = std::max(depth, kCopy ? kCopyMax : 0) + 1;
  // THE FOLD WAITS for a round that drafts: a round of none owes the head
  // its pairs all the same, but nothing reads the head until it drafts, so
  // they are folded then, in one pass (a plain round costs a plain step).
  // The pairs owed past `owed_cap` rows are folded anyway.
  const int owed_cap = cap + 2 * HcDraftChoice::kExplore;
  SharedBuffer fold_in =
      _mc->make_shared_buffer((std::size_t)owed_cap * row);
  SharedBuffer hin = _mc->make_shared_buffer(row);
  SharedBuffer fold_last = _mc->make_shared_buffer(row);
  SharedBuffer picks = _mc->make_shared_buffer((std::size_t)cap * 4);
  SharedBuffer ws = _mc->make_shared_buffer(V * 2);
  SharedBuffer seen_rows = _mc->make_shared_buffer((std::size_t)cap * V);
  if (fold_in.empty() || hin.empty() || fold_last.empty() || picks.empty() ||
      ws.empty() || seen_rows.empty()) {
    _ctx->gdn_ring_end(cid);
    return false;
  }
  std::memset(seen_rows.contents(), 0, seen_rows.byte_size());
  std::vector<std::uint8_t> seen_base;
  if (penal) {
    seen_base.assign(V, 0);
    for (const std::int32_t t : ctl.prime) {
      if (t >= 0 && (std::size_t)t < V) { seen_base[(std::size_t)t] = 1; }
    }
  }
  // The pairs owed to the head: residual rows and the tokens after them.
  // A head in step with this context owes (pending, first token).
  std::vector<std::int32_t> fold_ids;
  long by_k[HcDraftChoice::kMax + 1] = {};
  auto ema = [](double* m, int* n, double x) {
    *m = *n == 0 ? x : *m + (x - *m) / std::min(*n + 1, 8);
    ++*n;
  };
  if (sq.main_len >= 0 && main0 > 0) {
    std::memcpy(fold_in.contents(), sq.pending.contents(), row);
    fold_ids.push_back(first_token);
  }
  SharedBuffer mres, vres;
  std::int32_t anchor = first_token;
  long accepted = 0, rounds = 0, drafted = 0;
  bool terminate = false, failed = false;
  int keep = 0;
  int folded = 0;                     // head rows this round's fold wrote
  std::vector<std::int32_t> vids, preds;
  CopyIndex ci;
  if (kCopy) {
    ci.h.assign(ctl.prime.begin(), ctl.prime.end());
    ci.h.push_back(first_token);
  }
  int copy_off = 0;                   // rounds the copy lane sits out
  bool copy_paid = false;             // its rounds have cost less a token
  int copy_seen = 0;                  // its rounds since it last sat out
  double copy_rate = -1.0, head_rate = -1.0;   // ms a kept token, EMAs
  long copy_rounds = 0, copy_drafted = 0, copy_kept = 0;
  using clk = std::chrono::steady_clock;
  static const bool kProf =
      std::getenv("VPIPE_QWEN_HC_MTP_PROFILE") != nullptr;
  double t_draft = 0, t_verify = 0, t_settle = 0;
  while (!terminate && (int)out_ids.size() < n_steps) {
    const auto t0 = clk::now();
    const int budget = n_steps - (int)out_ids.size();
    // The copy lane's block: 3 drafts until it has paid; then 3 for the
    // bare 6-gram, 5 for a match a token or two further back, 7 past.
    std::vector<std::int32_t> copy;
    if (kCopy && copy_off > 0) {
      --copy_off;
    } else if (kCopy && !fold_ids.empty() && budget > 2) {
      ci.sync();
      int ext = 0;
      const int at = ci.find(&ext);
      if (at >= 0) {
        const int want = !copy_paid ? 3 : ext >= 3 ? 7 : ext >= 1 ? 5 : 3;
        const int len = std::min({want, kCopyMax, budget - 1,
                                  (int)ci.h.size() - at});
        copy.assign(ci.h.begin() + at, ci.h.begin() + at + len);
      }
    }
    // The drafts: the measured choice (one round in kExplore another
    // count -- a plain round every other time, then each count in turn --
    // so every cost stays measured; a plain step's cost first), or the
    // pinned depth.
    int k = 0;
    const int kmax = fold_ids.empty() || !copy.empty()
                         ? 0 : std::min(depth, budget - 1);
    if (!choose) {
      k = kmax;
    } else if (kmax > 0) {
      HcDraftChoice& dc = _hc_dc;
      ++dc.rounds;
      if (dc.rounds % (std::uint64_t)HcDraftChoice::kHalve == 0) {
        for (int i = 0; i < HcDraftChoice::kMax; ++i) {
          dc.reached[i] *= 0.5;
          dc.kept[i] *= 0.5;
        }
      }
      const std::uint64_t ex = dc.rounds / HcDraftChoice::kExplore;
      if (dc.nv[1] == 0) {
        k = 0;
      } else if (dc.rounds % (std::uint64_t)HcDraftChoice::kExplore == 0) {
        k = ex % 2 == 0 ? 0 : 1 + (int)((ex / 2) % (std::uint64_t)kmax);
      } else {
        k = dc.best(kmax);
      }
    }
    if (k >= 0 && k <= HcDraftChoice::kMax) { ++by_k[k]; }
    vids.assign(1, anchor);
    // Fold what is owed; its last row's logits draft the first token, and
    // each draft chains on the head's own residual for the next. The fold
    // is history; the chain's rows are speculative and given back below.
    folded = 0;
    int head_len = M.ctx->seq_len_of(sq.cid);   // its history, after the fold
    if (!fold_ids.empty() &&
        (k > 0 || (int)fold_ids.size() + cap > owed_cap)) {
      const int nf = (int)fold_ids.size();
      std::memcpy(fold_last.contents(),
                  static_cast<const std::uint8_t*>(fold_in.contents()) +
                      (std::size_t)(nf - 1) * row, row);
      // The drafts' ids picked on the GPU (their logits never read back).
      std::int32_t d = 0;
      HcRun r;
      r.mtp_in = &fold_in;
      r.resid = k > 1 ? &mres : nullptr;
      r.no_head = k == 0;
      r.pick = &d;
      std::vector<float> lg = forward_hc_(sq.cid, fold_ids, nullptr, nullptr,
                                          nullptr, -1, nullptr, &r);
      if (lg.empty()) { failed = true; break; }
      folded = nf;
      fold_ids.clear();
      head_len = M.ctx->seq_len_of(sq.cid);
      if (k > 0) {
        vids.push_back(d);
        if (k > 1) {
          std::memcpy(hin.contents(),
                      static_cast<const std::uint8_t*>(mres.contents()) +
                          (std::size_t)(nf - 1) * row, row);
        }
        for (int i = 1; i < k; ++i) {
          HcRun r2;
          r2.mtp_in = &hin;
          r2.resid = &mres;
          std::int32_t d2 = 0;
          r2.pick = &d2;
          lg = forward_hc_(sq.cid, std::span<const std::int32_t>(&d, 1),
                           nullptr, nullptr, nullptr, -1, nullptr, &r2);
          if (lg.empty()) { break; }
          d = d2;
          vids.push_back(d);
          std::memcpy(hin.contents(), mres.contents(), row);
        }
      }
    }
    vids.insert(vids.end(), copy.begin(), copy.end());
    const auto t1 = clk::now();
    const int nv = (int)vids.size();
    const int pos = _ctx->seq_len_of(cid);
    const int g0 = (int)out_ids.size();     // the anchor's index in the run
    // After an image turn the rows take the mROPE-advanced positions:
    // rope_first for the first decoded token, on from there.
    const int rp = ctl.rope_first < 0 ? -1 : ctl.rope_first + (pos - main0);
    // The verifier's pick at every row, on the GPU as a decode step picks
    // -- argmax, or a sample seeded by the token's index in the run,
    // against the seen-set a step would hold there -- encoded at the
    // verify's end.
    if (penal) {
      auto* sr = static_cast<std::uint8_t*>(seen_rows.contents());
      for (int i = 0; i < nv; ++i) {
        std::uint8_t* rw = sr + (std::size_t)i * V;
        std::memcpy(rw, seen_base.data(), V);
        for (int q = 0; q <= i; ++q) {
          const std::int32_t t = vids[(std::size_t)q];
          if (t >= 0 && (std::size_t)t < V) { rw[(std::size_t)t] = 1; }
        }
      }
    }
    HcVerify hv;
    hv.ring = true;
    HcRun vr;
    vr.verify = &hv;
    vr.resid = &vres;
    vr.all_rows = true;
    vr.tail = [&](ComputeEncoder& enc) {
      for (int i = 0; i < nv; ++i) {
        const std::size_t lo = (std::size_t)i * V * 2;
        if (!sampling) {
          encode_argmax_(enc, _hc_logits, lo, picks, (std::size_t)i * 4,
                         c.vocab);
        } else {
          const std::uint32_t seed = (std::uint32_t)(
              sp.seed + 0x9e3779b9ull * (std::uint64_t)(g0 + i + 1));
          encode_sample_core_(enc, _hc_logits, lo, picks,
                              (std::size_t)i * 4, ws, 0, seen_rows,
                              (std::size_t)i * V, sp, seed, c.vocab);
        }
      }
    };
    const bool vok = !forward_hc_(cid, vids, nullptr, nullptr, nullptr, rp,
                                  nullptr, &vr).empty();
    // The chain's rows (and any a failed step left) go: the head keeps
    // only committed pairs.
    if (const int extra = M.ctx->seq_len_of(sq.cid) - head_len; extra > 0) {
      M.ctx->kv_rollback(sq.cid, extra);
    }
    if (!vok) {
      const int extra = _ctx->seq_len_of(cid) - pos;
      if (extra > 0) { _ctx->kv_rollback(cid, extra); }
      failed = true;
      break;
    }
    preds.assign(static_cast<const std::int32_t*>(picks.contents()),
                 static_cast<const std::int32_t*>(picks.contents()) + nv);
    ++rounds;
    // The longest prefix the verifier agrees with; the anchor always is.
    int j = 0;
    while (j < nv - 1 && vids[(std::size_t)j + 1] == preds[(std::size_t)j]) {
      ++j;
    }
    keep = j + 1;
    // A stop token ends the decode and is not kept (as mtp_decode).
    if (ctl.is_stop) {
      for (int i = 0; i < keep; ++i) {
        if (ctl.is_stop(vids[(std::size_t)i])) {
          keep = i;
          terminate = true;
          if (ctl.hit_stop) { *ctl.hit_stop = true; }
          break;
        }
      }
    }
    for (int i = 0; i < keep; ++i) {
      out_ids.push_back(vids[(std::size_t)i]);
      if (penal) {
        const std::int32_t t = vids[(std::size_t)i];
        if (t >= 0 && (std::size_t)t < V) { seen_base[(std::size_t)t] = 1; }
      }
    }
    drafted += nv - 1;
    if (keep > 1) { accepted += keep - 1; }
    if (ctl.next_token && keep > 0) {
      *ctl.next_token = preds[(std::size_t)keep - 1];
    }
    if (!copy.empty()) {
      ++copy_rounds;
      copy_drafted += (long)copy.size();
      copy_kept += std::max(0, keep - 1);
    }
    const auto t2 = clk::now();
    if (choose) {
      // The round's costs and its drafts' fates, for the choice.
      HcDraftChoice& dc = _hc_dc;
      const double vms =
          std::chrono::duration<double, std::milli>(t2 - t1).count();
      if (nv == 1) {
        ema(&dc.v[1], &dc.nv[1], vms);
      } else if (nv <= HcDraftChoice::kRows && dc.nv[1] > 0) {
        ema(&dc.v[nv], &dc.nv[nv], vms / dc.v[1]);
      }
      if (k > 0) {
        ema(&dc.d, &dc.nd,
            std::chrono::duration<double, std::milli>(t1 - t0).count() / k);
        for (int i = 0; i < k && i <= j; ++i) {
          dc.reached[i] += 1.0;
          if (i < j) { dc.kept[i] += 1.0; }
        }
      }
    }
    // The main context: the rejected rows out of the KV; the GDN and PLE
    // state the kept rows' (slot 1 whole, else replayed into it).
    if (keep < nv) { _ctx->kv_rollback(cid, nv - keep); }
    if (keep == nv) {
      _ctx->gdn_ring_advance(cid);
    } else if (keep > 0) {
      metal_compute::CommandStream& st = spec_stream_();
      {
        ComputeEncoder enc = st.begin_compute();
        encode_hc_replay_(enc, cid, keep, hv, vids);
      }
      if (!st.commit().wait_ok()) { failed = true; break; }
      _ctx->gdn_ring_advance(cid);
    }
    if (ctl.on_round && keep > 0) {
      const std::span<const std::int32_t> fresh(
          out_ids.data() + (out_ids.size() - (std::size_t)keep),
          (std::size_t)keep);
      if (!ctl.on_round(fresh)) { terminate = true; }
    }
    if (keep == 0) { terminate = true; }
    if (!terminate && (int)out_ids.size() < n_steps) {
      // Owed to the head: (row i, the token after it) for the kept rows,
      // the last paired with the verifier's next pick -- the anchor --
      // after what it is owed already.
      std::memcpy(static_cast<std::uint8_t*>(fold_in.contents()) +
                      fold_ids.size() * row,
                  vres.contents(), (std::size_t)keep * row);
      fold_ids.insert(fold_ids.end(), vids.begin() + 1, vids.begin() + keep);
      fold_ids.push_back(preds[(std::size_t)keep - 1]);
      anchor = preds[(std::size_t)keep - 1];
      if (kCopy) {
        ci.h.insert(ci.h.end(), vids.begin() + 1, vids.begin() + keep);
        ci.h.push_back(anchor);
      }
    }
    const auto t3 = clk::now();
    // The copy lane against the head, a kept token's milliseconds.
    if (kCopy && keep > 0 && (!copy.empty() || k > 0)) {
      const double r =
          std::chrono::duration<double, std::milli>(t3 - t0).count() / keep;
      double& rate = !copy.empty() ? copy_rate : head_rate;
      rate = rate < 0 ? r : 0.7 * rate + 0.3 * r;
      if (!copy.empty() && head_rate > 0 && ++copy_seen >= 2) {
        if (copy_rate > head_rate) {
          copy_off = 32;
          copy_paid = false;
          copy_seen = 0;
          copy_rate = -1.0;
        } else {
          copy_paid = true;
        }
      }
    }
    if (kProf) {
      auto ms = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
      };
      t_draft += ms(t0, t1);
      t_verify += ms(t1, t2);
      t_settle += ms(t2, t3);
    }
  }
  // Leave the head in step with the context: every pair it is owed and
  // every kept pair but the last folded, the last row's residual pending.
  bool settled = !failed;
  auto fold_owed = [&](int nrows) {
    if (nrows <= 0) { return true; }
    HcRun r;
    r.mtp_in = &fold_in;
    r.no_head = true;
    return !forward_hc_(sq.cid,
                        std::span<const std::int32_t>(fold_ids.data(),
                                                      (std::size_t)nrows),
                        nullptr, nullptr, nullptr, -1, nullptr, &r).empty();
  };
  if (settled && keep > 0) {
    std::memcpy(static_cast<std::uint8_t*>(fold_in.contents()) +
                    fold_ids.size() * row,
                vres.contents(), (std::size_t)(keep - 1) * row);
    fold_ids.insert(fold_ids.end(), vids.begin() + 1, vids.begin() + keep);
    settled = fold_owed((int)fold_ids.size());
    std::memcpy(sq.pending.contents(),
                static_cast<const std::uint8_t*>(vres.contents()) +
                    (std::size_t)(keep - 1) * row, row);
  } else if (settled && rounds > 0) {
    // Nothing kept (the anchor was a stop): its fold row goes, and the
    // residual it carried is pending again -- or, unfolded, the pairs
    // before it are folded and its row is pending.
    if (folded > 0) {
      M.ctx->kv_rollback(sq.cid, 1);
      std::memcpy(sq.pending.contents(), fold_last.contents(), row);
    } else if (!fold_ids.empty()) {
      const int nf = (int)fold_ids.size();
      settled = fold_owed(nf - 1);
      std::memcpy(sq.pending.contents(),
                  static_cast<const std::uint8_t*>(fold_in.contents()) +
                      (std::size_t)(nf - 1) * row, row);
    } else {
      settled = false;
    }
  }
  sq.main_len = settled ? _ctx->seq_len_of(cid) : -1;
  _ctx->gdn_ring_end(cid);
  if (accepted_out) { *accepted_out = accepted; }
  if (rounds_out) { *rounds_out = rounds; }
  if (ctl.drafted) { *ctl.drafted = drafted; }
  if (kProf && rounds > 0) {
    if (const SessionContextIntf* s = _mc->session()) {
      std::string ks;
      for (int i = 0; i <= HcDraftChoice::kMax; ++i) {
        ks += fmt("{}{}", i > 0 ? " / " : "", by_k[i])();
      }
      s->info(fmt("[qwen] MTP depth {} (rounds of 0 .. {} drafts: {}): {} "
                  "tokens in {} rounds ({:.2f} a "
                  "round), {} of {} drafts kept; per round draft {:.1f} ms, "
                  "verify {:.1f} ms, settle {:.1f} ms; context copy {} "
                  "rounds, {} of {} drafts kept",
                  choose ? std::string("measured") : std::to_string(depth),
                  HcDraftChoice::kMax, ks,
                  out_ids.size(), rounds,
                  (double)out_ids.size() / (double)rounds, accepted, drafted,
                  t_draft / rounds, t_verify / rounds, t_settle / rounds,
                  copy_rounds, copy_kept, copy_drafted));
    }
  }
  return !failed || !out_ids.empty();
}

MetalQwenModel::HcTaps
MetalQwenModel::hc_taps_begin_(ContextId cid, int n, int piece)
{
  HcTaps t;
  if (_dflash == nullptr || n <= 0) { return t; }
  t.n = n;
  t.trows = dflash_tap_rows_(n);
  t.pos0 = _ctx->seq_len_of(cid);
  t.layers = &_dflash->config().target_layer_ids;
  if (t.trows > 0) {
    t.buf = _mc->make_shared_buffer(t.layers->size() *
                                    (std::size_t)std::min(piece, t.trows) *
                                    _cfg.hidden * 2);
    if (t.buf.empty()) { t.trows = 0; }
  }
  // A prefill at position 0 is a fresh context, whatever its id: ids are
  // recycled, and a recycled one must not see the last conversation.
  dflash_bind_ctx_(cid, t.pos0 == 0);
  return t;
}

void
MetalQwenModel::hc_taps_piece_(const HcTaps& t, int i0, int m,
                               HcRun& run) const
{
  run.tap_layers = nullptr;
  run.taps = nullptr;
  run.tap_row0 = 0;
  const int r0 = std::max(0, t.n - t.trows - i0);  // first row it sees
  if (t.trows <= 0 || r0 >= m) { return; }
  run.tap_layers = t.layers;
  run.taps = &t.buf;
  run.tap_row0 = r0;
}

bool
MetalQwenModel::hc_taps_ingest_(const HcTaps& t, int i0, int m,
                                const HcRun& run)
{
  if (run.tap_layers == nullptr || _dflash == nullptr) { return true; }
  const int rows = m - run.tap_row0;
  metal_compute::CommandStream& st = spec_stream_();
  {
    ComputeEncoder enc = st.begin_compute();
    _dflash->encode_ingest(enc, t.buf, rows, 0, rows,
                           t.pos0 + i0 + run.tap_row0);
  }
  return st.commit().wait_ok();
}

bool
MetalQwenModel::dflash_decode_hc_(ContextId cid, std::int32_t first_token,
                                  int n_steps,
                                  std::vector<std::int32_t>& out_ids,
                                  const MtpDecodeCtl& ctl, int block,
                                  SpecStats* stats)
{
  const Config& c = _cfg;
  const DFlashConfig& dc = _dflash->config();
  DFlashTarget* hooks = dflash_target();
  if (hooks == nullptr || !_fn_hc_stream_mean.valid()) { return false; }
  const std::size_t V = (std::size_t)c.vocab;
  const int H = c.hidden;
  const GpuSamplerParams& sp = ctl.sampler;
  const bool sampling = !sp.greedy;
  if (!_fn_argmax.valid() || (sampling && !_fn_sample.valid())) {
    return false;
  }
  const bool penal = sampling && (sp.repetition_penalty != 1.0f ||
                                  sp.presence_penalty != 0.0f);
  // Block length: the anchor plus the drafts the verifier sees -- fixed
  // when asked for, else adapted per round (DFlashTuner). The verify's
  // rows are each computed as a decode step computes its one up to 8 (the
  // MoE router and shared expert a row at a time), which keeps the tokens
  // the plain decode's, so a round is held to 8.
  const bool adaptive = block <= 0;
  const int Lmax = std::clamp(dc.block_size, 2, 8);
  const int Lb = adaptive ? Lmax : std::clamp(block, 2, Lmax);
  const int main0 = _ctx->seq_len_of(cid);
  dflash_bind_ctx_(cid);
  // GDN double buffer as dflash_decode's: the verify reads ring slot 0 and
  // writes slot 1; a partial accept replays the kept rows 0 -> 1.
  if (!_ctx->gdn_ring_begin(cid, 2)) { return false; }
  const std::vector<int>& tl = dc.target_layer_ids;
  SharedBuffer taps =
      _mc->make_shared_buffer(tl.size() * (std::size_t)Lmax * H * 2);
  SharedBuffer drafts = _mc->make_shared_buffer((std::size_t)Lmax * 4);
  SharedBuffer blk = _mc->make_shared_buffer((std::size_t)Lmax * 4);
  SharedBuffer picks = _mc->make_shared_buffer((std::size_t)Lmax * 4);
  SharedBuffer ws = _mc->make_shared_buffer(V * 2);
  SharedBuffer seen_rows = _mc->make_shared_buffer((std::size_t)Lmax * V);
  if (taps.empty() || drafts.empty() || blk.empty() || picks.empty() ||
      ws.empty() || seen_rows.empty()) {
    _ctx->gdn_ring_end(cid);
    return false;
  }
  std::memset(seen_rows.contents(), 0, seen_rows.byte_size());
  auto* dp = static_cast<std::int32_t*>(drafts.contents());
  auto* bp = static_cast<std::int32_t*>(blk.contents());
  std::vector<std::uint8_t> seen_base;
  if (penal) {
    seen_base.assign(V, 0);
    for (const std::int32_t t : ctl.prime) {
      if (t >= 0 && (std::size_t)t < V) { seen_base[(std::size_t)t] = 1; }
    }
  }
  // What a round leaves owed to the next one's first buffer: the GDN /
  // PLE replay of a partial accept (over the verify that made it), and
  // the kept rows' taps for the drafter.
  HcVerify hv_owed;
  std::vector<std::int32_t> vids_owed;
  int owe_keep = 0, owe_rows = 0, owe_pos = 0, owe_L = 0;
  auto encode_owed = [&](ComputeEncoder& enc) {
    if (owe_keep > 0) {
      encode_hc_replay_(enc, cid, owe_keep, hv_owed, vids_owed);
      _ctx->gdn_ring_advance(cid);
      owe_keep = 0;
    }
    if (owe_rows > 0) {
      _dflash->encode_ingest(enc, taps, owe_L, 0, owe_rows, owe_pos);
      owe_rows = 0;
    }
  };
  using clk = std::chrono::steady_clock;
  static const bool kProf = std::getenv("VPIPE_DFLASH_PROFILE") != nullptr;
  // VPIPE_DFLASH_PROFILE=2: what the last round owes (the replay, the
  // drafter's ingest) committed apart from the draft, both GPU-timed.
  static const bool kProfSplit = [] {
    const char* e = std::getenv("VPIPE_DFLASH_PROFILE");
    return e != nullptr && std::atoi(e) >= 2;
  }();
  double t_draft = 0.0, t_verify = 0.0, t_denc = 0.0;
  double t_lin = 0.0, t_lgpu = 0.0, t_lout = 0.0;
  double g_owed = 0.0, g_draft = 0.0, g_verify = 0.0;
  long rows_verified = 0;
  SpecStats st;
  std::int32_t anchor = first_token;
  bool terminate = false, failed = false;
  std::vector<std::int32_t> vids, preds;
  // THE ROWS A ROUND VERIFIES BY ITS DRAFTS' CONFIDENCE (adaptive, a
  // DFlash 2 drafter): the whole block drafted, then the prefix of most
  // tokens a ms verified (HcDFlashChoice), one round in kExplore a count
  // in turn -- every count's cost measured, every position labelled.
  // VPIPE_DFLASH_BUDGET=0 picks a block length before drafting instead
  // (DFlashTuner, the rows it drafts all verified).
  static const bool kBudget = [] {
    const char* e = std::getenv("VPIPE_DFLASH_BUDGET");
    return e != nullptr && std::atoi(e) != 0;
  }();
  const bool by_conf = adaptive && kBudget && dc.v2() &&
                       !_dflash->last_confidence().empty() &&
                       Lmax <= HcDFlashChoice::kRows;
  HcDFlashChoice& fc = _hc_dfc;
  auto ema = [](double* m, int* n, double x) {
    *m = *n == 0 ? x : *m + (x - *m) / std::min(*n + 1, 8);
    ++*n;
  };
  std::vector<float> conf;
  // CONTEXT COPY, as the draft head's (mtp_decode_hc_): a round whose
  // tail occurred earlier in the context -- the prompt, then what was
  // kept -- verifies the tokens that followed it there in place of a
  // draft (no draft run that round), while its rounds cost less a kept
  // token than the drafter's; else it sits out 32 rounds.
  // VPIPE_QWEN_HC_COPY=0 turns it off.
  static const bool kCopy = [] {
    const char* e = std::getenv("VPIPE_QWEN_HC_COPY");
    return e == nullptr || std::atoi(e) != 0;
  }();
  CopyIndex ci;
  if (kCopy) {
    ci.h.assign(ctl.prime.begin(), ctl.prime.end());
    ci.h.push_back(first_token);
  }
  int copy_off = 0, copy_seen = 0;
  bool copy_paid = false;
  double copy_rate = -1.0, draft_rate = -1.0;   // ms a kept token, EMAs
  long copy_rounds = 0, copy_kept = 0;
  long rows_hist[17] = {};                 // the profile's: rows chosen
  // ONE SUBMISSION A ROUND where the n-gram rows hash on the GPU
  // (hc_dev_ids_ok_: asked for, the table in memory): the draft is not
  // waited for -- the verify reads its ids where the drafter wrote them
  // (the anchor in drafts[0]), and the host reads the drafts after the
  // verify's one wait. The chooser (by_conf) reads the drafts'
  // confidences first, a penalized sample the drafts themselves, and the
  // split profile times the draft apart: those rounds wait. OFF BY
  // DEFAULT (VPIPE_QWEN_PLE_GPU=1): MEASURED on the M5 Ultra, block 4,
  // +3-4% at 1K-4K but -4% at 8K and -11% at 16K, the GPU's time the
  // same -- a command binding the 36 GB table waits for its residency
  // once the context's memory grows, and its first after a while without
  // it ~300 ms (the table's pages mapped again), so no measured choice
  // between the two can explore. A copy round's ids are the host's
  // already: its owed work is never waited for.
  const bool dev_ok = hc_dev_ids_ok_() && !by_conf && !penal && !kProfSplit;
  long dev_rounds = 0;
  std::vector<std::int32_t> count_ids;
  while (!terminate && (int)out_ids.size() < n_steps) {
    const int budget = n_steps - (int)out_ids.size();
    int L = by_conf    ? std::min(budget, Lmax)
            : adaptive ? _dflash_tuner.pick(std::min(budget, Lmax))
                       : std::min(Lb, budget);
    // The copy lane's block: 3 until it has paid; then 3 for the bare
    // 6-gram, 5 for a match a token or two further back, 7 past.
    std::vector<std::int32_t> copy;
    if (kCopy && copy_off > 0) {
      --copy_off;
    } else if (kCopy && budget > 2) {
      ci.sync();
      int ext = 0;
      const int at = ci.find(&ext);
      if (at >= 0) {
        const int want = !copy_paid ? 3 : ext >= 3 ? 7 : ext >= 1 ? 5 : 3;
        const int len = std::min({want, Lmax - 1, budget - 1,
                                  (int)ci.h.size() - at});
        if (len > 0) {
          copy.assign(ci.h.begin() + at, ci.h.begin() + at + len);
        }
      }
    }
    const bool copying = !copy.empty();
    if (copying) { L = 1 + (int)copy.size(); }
    const int pos = _ctx->seq_len_of(cid);    // the anchor's KV slot
    const auto t0 = clk::now();
    const bool dev_round = dev_ok && L >= 2 && !copying;
    metal_compute::CommandStream::Fence draft_f;   // waited after the verify
    // One buffer: what the last round owes, then the draft.
    {
      metal_compute::CommandStream& ds = spec_stream_();
      double gd0 = 0.0;
      if (kProfSplit) {
        {
          ComputeEncoder enc = ds.begin_compute();
          encode_owed(enc);
        }
        auto f = ds.commit();
        if (!f.wait_ok()) { failed = true; break; }
        g_owed += f.gpu_times().gpu_s * 1e3;
        metal_compute::CommandStream::gpu_time_stats(&gd0, nullptr);
      }
      {
        ComputeEncoder enc = ds.begin_compute();
        encode_owed(enc);
        if (L >= 2 && !copying) {
          _dflash->fill_block_ids(bp, anchor, L);
          dp[0] = anchor;
          _dflash->encode_draft(enc, *hooks, blk, L, pos, drafts, 1);
        }
      }
      t_denc += std::chrono::duration<double, std::milli>(clk::now() - t0)
                    .count();
      const double hc0 = metal_compute::CommandStream::host_seconds();
      auto f = ds.commit();
      if (dev_round || (copying && !kProfSplit)) {
        draft_f = std::move(f);
      } else if (!f.wait_ok()) {
        failed = true;
        break;
      } else if (kProf && f.mtl_command_buffer() != nullptr) {
        // where the draft's wait goes: commit -> GPU start, the GPU, GPU
        // end -> the host awake (one buffer: VPIPE_MC_CMDBUF_SPLIT=0)
        const double hw = metal_compute::CommandStream::host_seconds();
        const double gs = f.mtl_command_buffer()->GPUStartTime();
        const double ge = f.mtl_command_buffer()->GPUEndTime();
        if (ge > gs && gs > 0.0) {
          t_lin += (gs - hc0) * 1e3;
          t_lgpu += (ge - gs) * 1e3;
          t_lout += (hw - ge) * 1e3;
        }
      }
      if (kProfSplit) {
        // The fence times its own buffer: run with VPIPE_MC_CMDBUF_SPLIT=0
        // so the draft is one.
        (void)gd0;
        g_draft += f.gpu_times().gpu_s * 1e3;
      }
    }
    if (by_conf && L >= 2 && !copying) {
      // The rows to verify, from the drafts' confidences.
      const auto* cf =
          static_cast<const float*>(_dflash->last_confidence().contents());
      conf.assign(cf, cf + (L - 1));
      ++fc.rounds;
      if (fc.rounds % (std::uint64_t)HcDFlashChoice::kHalve == 0) {
        for (double& x : fc.reached) { x *= 0.5; }
        for (double& x : fc.kept) { x *= 0.5; }
      }
      int R = fc.rows(conf.data(), L);
      if (fc.rounds % (std::uint64_t)HcDFlashChoice::kExplore == 0) {
        // the whole block every other time, else each count in turn
        const std::uint64_t ex = fc.rounds / HcDFlashChoice::kExplore;
        R = ex % 2 == 0 ? L : 1 + (int)((ex / 2) % (std::uint64_t)L);
      }
      L = R;
      if (L >= 1 && L <= 16) { ++rows_hist[L]; }
    }
    rows_verified += L;
    double gv0 = 0.0;
    if (kProfSplit) {
      metal_compute::CommandStream::gpu_time_stats(&gv0, nullptr);
    }
    vids.assign(1, anchor);
    if (copying) {
      vids.insert(vids.end(), copy.begin(), copy.end());
    } else if (!dev_round) {
      for (int i = 1; i < L; ++i) { vids.push_back(dp[i]); }
    }
    const auto t1 = clk::now();
    // The verify, tapping the drafter's layers at every row.
    const int g0 = (int)out_ids.size();     // the anchor's index in the run
    const int rp = ctl.rope_first < 0 ? -1 : ctl.rope_first + (pos - main0);
    // The verifier's pick at every row, on the GPU as a decode step picks
    // -- argmax, or a sample seeded by the token's index in the run,
    // against the seen-set a step would hold there -- encoded at the
    // verify's end.
    if (penal) {
      auto* sr = static_cast<std::uint8_t*>(seen_rows.contents());
      for (int i = 0; i < L; ++i) {
        std::uint8_t* rw = sr + (std::size_t)i * V;
        std::memcpy(rw, seen_base.data(), V);
        for (int q = 0; q <= i; ++q) {
          const std::int32_t t = vids[(std::size_t)q];
          if (t >= 0 && (std::size_t)t < V) { rw[(std::size_t)t] = 1; }
        }
      }
    }
    HcVerify hv;
    hv.ring = true;
    HcRun vr;
    vr.verify = &hv;
    vr.all_rows = true;
    vr.tap_layers = &tl;
    vr.taps = &taps;
    if (dev_round) {
      // The verify's ids are drafts[0 .. L): a count here, read below.
      vr.dev_ids = &drafts;
      count_ids.assign((std::size_t)L, 0);
      ++dev_rounds;
      ++_hc_dev_rounds;
    }
    vr.tail = [&](ComputeEncoder& enc) {
      for (int i = 0; i < L; ++i) {
        const std::size_t lo = (std::size_t)i * V * 2;
        if (!sampling) {
          encode_argmax_(enc, _hc_logits, lo, picks, (std::size_t)i * 4,
                         c.vocab);
        } else {
          const std::uint32_t seed = (std::uint32_t)(
              sp.seed + 0x9e3779b9ull * (std::uint64_t)(g0 + i + 1));
          encode_sample_core_(enc, _hc_logits, lo, picks,
                              (std::size_t)i * 4, ws, 0, seen_rows,
                              (std::size_t)i * V, sp, seed, c.vocab);
        }
      }
    };
    const bool vok =
        !forward_hc_(cid, dev_round ? count_ids : vids, nullptr, nullptr,
                     nullptr, rp, nullptr, &vr).empty();
    if (draft_f.valid() && !draft_f.wait_ok()) {
      if (vok) {
        const int extra = _ctx->seq_len_of(cid) - pos;
        if (extra > 0) { _ctx->kv_rollback(cid, extra); }
      }
      failed = true;
      break;
    }
    if (dev_round && vok) {
      vids.assign(dp, dp + L);     // the anchor, then the drafts
    }
    if (kProfSplit) {
      double gv1 = 0.0;
      metal_compute::CommandStream::gpu_time_stats(&gv1, nullptr);
      g_verify += gv1 - gv0;
    }
    if (!vok) {
      const int extra = _ctx->seq_len_of(cid) - pos;
      if (extra > 0) { _ctx->kv_rollback(cid, extra); }
      failed = true;
      break;
    }
    preds.assign(static_cast<const std::int32_t*>(picks.contents()),
                 static_cast<const std::int32_t*>(picks.contents()) + L);
    const double round_ms =
        std::chrono::duration<double, std::milli>(clk::now() - t0).count();
    st.gpu_ms += round_ms;
    ++st.rounds;
    // The longest prefix the verifier agrees with; the anchor always is.
    int j = 1;
    while (j < L && vids[(std::size_t)j] == preds[(std::size_t)j - 1]) {
      ++j;
    }
    if (by_conf) {
      // The verify's cost and the verified drafts' fates: kept up to the
      // first the verifier disagreed with, that one rejected (a copy
      // round's verify costs as any; its proposals are no drafts).
      const double vms =
          std::chrono::duration<double, std::milli>(clk::now() - t1).count();
      ema(&fc.ms[L], &fc.nms[L], vms);
      if (!copying) {
        ema(&fc.draft, &fc.ndraft,
            std::chrono::duration<double, std::milli>(t1 - t0).count());
      }
      for (int k = 1; !copying && k <= std::min(j, L - 1); ++k) {
        const int bin = std::clamp((int)(conf[(std::size_t)k - 1] *
                                         HcDFlashChoice::kBins),
                                   0, HcDFlashChoice::kBins - 1);
        const std::size_t u =
            (std::size_t)(k - 1) * HcDFlashChoice::kBins + (std::size_t)bin;
        fc.reached[u] += 1.0;
        if (k < j) { fc.kept[u] += 1.0; }
      }
    } else if (adaptive && !copying) {
      _dflash_tuner.record(L, round_ms, j - 1);
    }
    int keep = j;
    // A stop token ends the decode and is not kept (as mtp_decode).
    if (ctl.is_stop) {
      for (int i = 0; i < keep; ++i) {
        if (ctl.is_stop(vids[(std::size_t)i])) {
          keep = i;
          terminate = true;
          if (ctl.hit_stop) { *ctl.hit_stop = true; }
          break;
        }
      }
    }
    keep = std::min(keep, n_steps - (int)out_ids.size());
    for (int i = 0; i < keep; ++i) {
      out_ids.push_back(vids[(std::size_t)i]);
      if (penal) {
        const std::int32_t t = vids[(std::size_t)i];
        if (t >= 0 && (std::size_t)t < V) { seen_base[(std::size_t)t] = 1; }
      }
    }
    st.drafted += L - 1;
    if (keep > 1) { st.accepted += keep - 1; }
    if (ctl.next_token && keep > 0) {
      *ctl.next_token = preds[(std::size_t)keep - 1];
    }
    // The rejected rows out of the KV; the GDN and PLE state the kept
    // rows' (slot 1 whole, else replayed into it -- owed to the next
    // buffer), and the kept rows' taps to the drafter (owed likewise).
    if (keep < L) { _ctx->kv_rollback(cid, L - keep); }
    if (keep == L) {
      _ctx->gdn_ring_advance(cid);
    } else if (keep > 0) {
      owe_keep = keep;
      hv_owed = std::move(hv);
      vids_owed = vids;
    }
    if (keep > 0) {
      owe_rows = keep;
      owe_pos = pos;
      owe_L = L;
    }
    if (kProf) {
      t_draft += std::chrono::duration<double, std::milli>(t1 - t0).count();
      t_verify += std::chrono::duration<double, std::milli>(
          clk::now() - t1).count();
    }
    if (ctl.on_round && keep > 0) {
      const std::span<const std::int32_t> fresh(
          out_ids.data() + (out_ids.size() - (std::size_t)keep),
          (std::size_t)keep);
      if (!ctl.on_round(fresh)) { terminate = true; }
    }
    if (keep == 0) { terminate = true; }
    if (!terminate) {
      anchor = preds[(std::size_t)keep - 1];
      if (kCopy) {
        ci.h.insert(ci.h.end(), vids.begin() + 1, vids.begin() + keep);
        ci.h.push_back(anchor);
      }
    }
    // The copy lane against the drafter, a kept token's milliseconds.
    if (kCopy && keep > 0) {
      const double r =
          std::chrono::duration<double, std::milli>(clk::now() - t0)
              .count() / keep;
      double& rate = copying ? copy_rate : draft_rate;
      rate = rate < 0 ? r : 0.7 * rate + 0.3 * r;
      if (copying) {
        ++copy_rounds;
        copy_kept += keep - 1;
        if (draft_rate > 0 && ++copy_seen >= 2) {
          if (copy_rate > draft_rate) {
            copy_off = 32;
            copy_paid = false;
            copy_seen = 0;
            copy_rate = -1.0;
          } else {
            copy_paid = true;
          }
        }
      }
    }
  }
  // Settle what the last round owes: the context's state the kept
  // tokens', and the drafter having seen them.
  if (!failed && (owe_keep > 0 || owe_rows > 0)) {
    metal_compute::CommandStream& fs = spec_stream_();
    {
      ComputeEncoder enc = fs.begin_compute();
      encode_owed(enc);
    }
    failed = !fs.commit().wait_ok();
  }
  _ctx->gdn_ring_end(cid);
  if (stats) { *stats = st; }
  if (ctl.drafted) { *ctl.drafted = st.drafted; }
  if (kProf && st.rounds > 0) {
    if (const SessionContextIntf* s = _mc->session()) {
      s->info(fmt("[dflash] {} on {}, block {}: {} tokens in "
                  "{} rounds ({:.2f} a round), {} of {} drafts kept; per "
                  "round draft {:.1f} ms ({:.1f} of it encoding), verify "
                  "{:.1f} ms",
                  dc.kind(), _cfg.hc_family,
                  adaptive ? std::string("auto") : std::to_string(Lb),
                  out_ids.size(), st.rounds,
                  (double)out_ids.size() / (double)st.rounds, st.accepted,
                  st.drafted, t_draft / (double)st.rounds,
                  t_denc / (double)st.rounds,
                  t_verify / (double)st.rounds));
      s->info(fmt("[dflash] a draft's wait, a round: commit -> GPU start "
                  "{:.2f} ms, GPU {:.2f} ms, GPU end -> awake {:.2f} ms",
                  t_lin / (double)st.rounds, t_lgpu / (double)st.rounds,
                  t_lout / (double)st.rounds));
      if (dev_ok) {
        s->info(fmt("[dflash] {} of {} rounds one submission (the n-gram "
                    "rows hashed on the GPU)", dev_rounds, st.rounds));
      }
      if (kCopy) {
        s->info(fmt("[dflash] context copy: {} rounds, {} copied tokens "
                    "kept", copy_rounds, copy_kept));
      }
      if (by_conf) {
        // The rows the rounds verified, and each position's kept share
        // by confidence (the chooser's calibration, kept across decodes).
        std::string hist, cal;
        for (int r = 1; r <= Lmax; ++r) {
          hist += fmt(" {}:{}", r, rows_hist[r])();
        }
        for (int k = 1; k < Lmax; ++k) {
          cal += fmt(" | p{}", k)();
          for (int b = 0; b < HcDFlashChoice::kBins; b += 2) {
            double re = 0.0, ke = 0.0;
            for (int q = b; q < b + 2; ++q) {
              re += fc.reached[(k - 1) * HcDFlashChoice::kBins + q];
              ke += fc.kept[(k - 1) * HcDFlashChoice::kBins + q];
            }
            cal += re > 0.0 ? fmt(" {:.2f}/{:.0f}", ke / re, re)()
                            : std::string(" -");
          }
        }
        s->info(fmt("[dflash] verify rows chosen:{}; draft {:.2f} ms, "
                    "verify ms by rows: {:.1f} {:.1f} {:.1f} {:.1f} {:.1f} "
                    "{:.1f} {:.1f} {:.1f}", hist, fc.draft, fc.cost(1),
                    fc.cost(2), fc.cost(3), fc.cost(4), fc.cost(5),
                    fc.cost(6), fc.cost(7), fc.cost(8)));
        s->info(fmt("[dflash] kept share by confidence (bins 0-.2 .. "
                    ".8-1, share/labels){}", cal));
      }
      if (kProfSplit) {
        const double k = 1.0 / (double)st.rounds;
        s->info(fmt("[dflash] GPU a round: owed (replay + ingest) {:.2f} "
                    "ms, owed + draft {:.2f} ms, verify {:.2f} ms over "
                    "{:.2f} rows (VPIPE_MC_GPU_TIME=1 for the verify)",
                    g_owed * k, g_draft * k, g_verify * k,
                    (double)rows_verified * k));
      }
    }
  }
  return !failed || !out_ids.empty();
}

double
MetalQwenModel::HcDraftShare::chance(std::uint32_t key, int k) const
{
  auto it = rec.find(key);
  if (it == rec.end() || k < 0 || k >= kPos) { return prior; }
  const double re = it->second.reached[k], ke = it->second.kept[k];
  // the prior worth two rounds
  return (ke + 2.0 * prior) / (re + 2.0);
}

void
MetalQwenModel::HcDraftShare::plan(std::span<const ContextId> cids,
                                   std::span<const int> maxd, int rows,
                                   double min_reach,
                                   std::vector<int>& nd) const
{
  const int n = (int)cids.size();
  nd.assign((std::size_t)n, 0);
  std::vector<double> reach((std::size_t)n, 1.0);
  int left = rows - n;
  while (left > 0) {
    int best = -1;
    double bv = min_reach;
    for (int i = 0; i < n; ++i) {
      const int k = nd[(std::size_t)i];
      if (k >= maxd[(std::size_t)i] || k >= kPos) { continue; }
      const double v =
          reach[(std::size_t)i] * chance(cids[(std::size_t)i].v, k);
      if (v > bv || (best < 0 && v >= bv)) {
        bv = v;
        best = i;
      }
    }
    if (best < 0) { break; }
    reach[(std::size_t)best] = bv;
    ++nd[(std::size_t)best];
    --left;
  }
}

void
MetalQwenModel::HcDraftShare::note(ContextId cid, int drafted, int kept)
{
  Rec& r = rec[cid.v];
  for (int k = 0; k < kPos; ++k) {
    r.reached[k] *= 0.95;
    r.kept[k] *= 0.95;
  }
  for (int k = 0; k < drafted && k < kPos && k <= kept; ++k) {
    r.reached[k] += 1.0;
    if (k < kept) { r.kept[k] += 1.0; }
  }
}

bool
MetalQwenModel::hc_draft_many(std::span<const HcDraftReq> reqs)
{
  DFlashTarget* hooks = dflash_target();
  if (!_dflash || hooks == nullptr || reqs.empty() ||
      (hc_round_pending() && !_hcr.settling)) {
    return false;
  }
  // a deferred commit's work at the head of this buffer
  const bool settle = _hcr.settling;
  const int bmax = _dflash->config().block_size;
  int out = 0;
  for (const HcDraftReq& r : reqs) {
    if (!r.cid.valid() || r.L < 2 || r.L > bmax || r.L > 64 ||
        r.drafts == nullptr) {
      return false;
    }
    out += r.L;
  }
  while (_hcd_blk.size() < reqs.size()) {
    _hcd_blk.push_back(_mc->make_shared_buffer(64 * 4));
    if (_hcd_blk.back().empty()) { return false; }
  }
  if (_hcd_out.empty() || (int)(_hcd_out.byte_size() / 4) < out) {
    _hcd_out = _mc->make_shared_buffer((std::size_t)out * 4);
    if (_hcd_out.empty()) { return false; }
  }
  metal_compute::CommandStream& st = spec_stream_();
  // Every conversation's block in ONE drafter forward (the projections
  // read once for every row; each block's attention over its own cache)
  // where the caches are all held and the rows fit; else a forward each.
  // VPIPE_DFLASH_DRAFT_MANY=0 drafts a forward each (an A/B).
  static const bool kMany = [] {
    const char* e = std::getenv("VPIPE_DFLASH_DRAFT_MANY");
    return e == nullptr || std::atoi(e) != 0;
  }();
  bool many = kMany && reqs.size() > 1 && out <= _dflash->max_rows() &&
              (int)reqs.size() <= _dflash->max_contexts() + 1;
  if (many) {
    if (_hcd_cat.empty()) {
      _hcd_cat = _mc->make_shared_buffer(
          (std::size_t)_dflash->max_rows() * 4);
      if (_hcd_cat.empty()) { many = false; }
    }
  }
  {
    ComputeEncoder enc = st.begin_compute();
    if (settle) { hc_settle_encode_(enc); }
    if (many) {
      for (const HcDraftReq& r : reqs) { dflash_bind_ctx_(r.cid); }
      auto* ids = static_cast<std::int32_t*>(_hcd_cat.contents());
      std::vector<MetalDFlashDrafter::DraftSeg> segs;
      int off = 0;
      for (const HcDraftReq& r : reqs) {
        _dflash->fill_block_ids(ids + off, r.anchor, r.L);
        segs.push_back({r.cid.v, r.L, _ctx->seq_len_of(r.cid), off});
        off += r.L;
      }
      many = _dflash->encode_draft_many(enc, *hooks, _hcd_cat, segs,
                                        _hcd_out);
    }
    // each request's candidates: its block's rows 1.. in one forward; a
    // forward each leaves the last request's at row 0
    _hcd_cand.assign(reqs.size(), -1);
    for (std::size_t i = 0, off = 0; i < reqs.size(); ++i) {
      _hcd_cand[i] = many ? (int)off + 1
                          : i + 1 == reqs.size() ? 0 : -1;
      off += (std::size_t)reqs[i].L;
    }
    if (!many) {
      int off = 0;
      for (std::size_t i = 0; i < reqs.size(); ++i) {
        const HcDraftReq& r = reqs[i];
        _dflash->fill_block_ids(
            static_cast<std::int32_t*>(_hcd_blk[i].contents()), r.anchor,
            r.L);
        dflash_bind_ctx_(r.cid);
        _dflash->encode_draft(enc, *hooks, _hcd_blk[i], r.L,
                              _ctx->seq_len_of(r.cid), _hcd_out, off);
        off += r.L;
      }
    }
  }
  const bool dok = st.commit().wait_ok();
  if (settle) { hc_settle_finish_(dok); }
  if (!dok) { return false; }
  const auto* o = static_cast<const std::int32_t*>(_hcd_out.contents());
  int off = 0;
  for (const HcDraftReq& r : reqs) {
    r.drafts->assign(o + off, o + off + (r.L - 1));
    off += r.L;
  }
  return true;
}

bool
MetalQwenModel::hc_verify_many(std::span<const ContextId> cids,
                               std::span<const int> seg_rows,
                               std::span<const std::int32_t> ids,
                               std::vector<std::int32_t>* picks,
                               std::vector<float>* logits,
                               std::span<const int> parents)
{
  if (_hcr.settling && !hc_settle()) { return false; }
  const int ns = (int)cids.size();
  const int n = (int)ids.size();
  if (!_cfg.hc() || ns <= 0 || (int)seg_rows.size() != ns ||
      n > kHcBatchRows || hc_round_pending() ||
      (picks == nullptr) == (logits == nullptr) || !_fn_argmax.valid() ||
      (!parents.empty() && ((int)parents.size() != n || !hc_tree_ready()))) {
    return false;
  }
  HcRound& R = _hcr;
  R = HcRound{};
  R.n = n;
  int r0 = 0;
  for (int g = 0; g < ns; ++g) {
    R.cids.push_back(cids[(std::size_t)g]);
    R.rows.push_back(seg_rows[(std::size_t)g]);
    R.row0.push_back(r0);
    R.pos0.push_back(_ctx->seq_len_of(cids[(std::size_t)g]));
    r0 += seg_rows[(std::size_t)g];
  }
  if (r0 != n) { R = HcRound{}; return false; }
  R.ids.assign(ids.begin(), ids.end());
  R.parent.assign(parents.begin(), parents.end());
  R.mv.clear();     // (hc_commit_paths sets them)
  // each context's linear layers read ring slot 0, write slot 1
  for (int g = 0; g < ns; ++g) {
    if (!_ctx->gdn_ring_begin(R.cids[(std::size_t)g], 2)) {
      for (int q = 0; q < g; ++q) {
        _ctx->gdn_ring_end(R.cids[(std::size_t)q]);
      }
      R = HcRound{};
      return false;
    }
  }
  R.verify.resize((std::size_t)ns);
  std::vector<HcVerify*> vp((std::size_t)ns);
  for (int g = 0; g < ns; ++g) {
    R.verify[(std::size_t)g].ring = true;
    vp[(std::size_t)g] = &R.verify[(std::size_t)g];
  }
  HcRun run;
  run.seg_cids = std::span<const ContextId>(R.cids);
  run.seg_rows = std::span<const int>(R.rows);
  run.seg_verify = std::span<HcVerify* const>(vp);
  run.seg_parent = std::span<const int>(R.parent);
  const std::vector<int>* tl =
      _dflash ? &_dflash->config().target_layer_ids : nullptr;
  if (tl != nullptr && !tl->empty()) {
    R.taps = _mc->make_shared_buffer(tl->size() * (std::size_t)n *
                                     _cfg.hidden * 2);
    if (!R.taps.empty()) {
      run.tap_layers = tl;
      run.taps = &R.taps;
    }
  }
  const std::size_t V = (std::size_t)_cfg.vocab;
  if (picks != nullptr) {
    R.picks = _mc->make_shared_buffer((std::size_t)n * 4);
    run.all_rows = true;
    run.tail = [&](ComputeEncoder& enc) {
      for (int i = 0; i < n; ++i) {
        encode_argmax_(enc, _hc_logits, (std::size_t)i * V * 2, R.picks,
                       (std::size_t)i * 4, _cfg.vocab);
      }
    };
  }
  const bool ok = !forward_hc_(ContextId{}, ids, nullptr, nullptr, nullptr,
                               -1, logits, &run).empty();
  if (!ok) {
    for (const ContextId c : R.cids) { _ctx->gdn_ring_end(c); }
    R = HcRound{};
    return false;
  }
  if (picks != nullptr) {
    const auto* p = static_cast<const std::int32_t*>(R.picks.contents());
    picks->assign(p, p + n);
  }
  return true;
}

bool
MetalQwenModel::hc_commit_many(std::span<const int> keep, bool defer)
{
  HcRound& R = _hcr;
  const int ns = (int)R.cids.size();
  if (ns == 0 || R.settling || (int)keep.size() != ns) { return false; }
  // the rejected rows out of each context's KV (at once: a context's
  // length is what it kept)
  R.keep.resize((std::size_t)ns);
  for (int g = 0; g < ns; ++g) {
    const int k = std::clamp(keep[(std::size_t)g], 0, R.rows[(std::size_t)g]);
    R.keep[(std::size_t)g] = k;
    if (k < R.rows[(std::size_t)g]) {
      _ctx->kv_rollback(R.cids[(std::size_t)g], R.rows[(std::size_t)g] - k);
    }
  }
  R.settling = true;
  if (defer) { return true; }
  return hc_settle();
}

void
MetalQwenModel::hc_settle_encode_(ComputeEncoder& enc)
{
  // each partial accept's replay, each context's kept taps
  HcRound& R = _hcr;
  const int ns = (int)R.cids.size();
  for (int g = 0; g < ns; ++g) {
    const int nr = R.rows[(std::size_t)g];
    const int k = R.keep[(std::size_t)g];
    if (k <= 0) { continue; }
    const ContextId cid = R.cids[(std::size_t)g];
    if (g < (int)R.mv.size()) { hc_encode_path_moves_(enc, g); }
    if (k < nr) {
      encode_hc_replay_(enc, cid, k, R.verify[(std::size_t)g],
                        std::span<const std::int32_t>(
                            R.ids.data() + R.row0[(std::size_t)g],
                            (std::size_t)nr));
    }
    if (!R.taps.empty() && _dflash) {
      dflash_bind_ctx_(cid);
      _dflash->encode_ingest(enc, R.taps, R.n, R.row0[(std::size_t)g], k,
                             R.pos0[(std::size_t)g]);
    }
  }
}

void
MetalQwenModel::hc_settle_finish_(bool ok)
{
  HcRound& R = _hcr;
  for (std::size_t g = 0; g < R.cids.size(); ++g) {
    if (ok && R.keep[g] > 0) { _ctx->gdn_ring_advance(R.cids[g]); }
    _ctx->gdn_ring_end(R.cids[g]);
    // (both callers waited for the round's work: its slots to the pool,
    // so only a round's contexts hold them)
    if (ok) { _ctx->gdn_ring_free(R.cids[g]); }
  }
  R = HcRound{};
}

bool
MetalQwenModel::hc_settle()
{
  HcRound& R = _hcr;
  if (!R.settling) { return true; }
  bool any = false;
  for (std::size_t g = 0; g < R.cids.size(); ++g) {
    any = any || (R.keep[g] > 0 &&
                  (R.keep[g] < R.rows[g] || !R.taps.empty()));
  }
  for (const HcRound::Moves& m : R.mv) {
    any = any || m.kv_n > 0 || m.row_n > 0 || m.tap_n > 0;
  }
  bool ok = true;
  if (any) {
    metal_compute::CommandStream& st = spec_stream_();
    {
      ComputeEncoder enc = st.begin_compute();
      hc_settle_encode_(enc);
    }
    ok = st.commit().wait_ok();
  }
  hc_settle_finish_(ok);
  return ok;
}

bool
MetalQwenModel::hc_tree_ready() const
{
  const Config& c = _cfg;
  if (!c.hc() || !_decode_set.tree_ready() || c.head_dim > 256 ||
      !_fn_gdn_prework_tree.valid() || !_fn_gdn_step_ng_tree.valid() ||
      !_fn_hc_kv_move.valid() || !_fn_hc_row_move.valid() ||
      c.gdn_v_heads * c.gdn_v_dim % 2 != 0) {
    return false;
  }
  if (_ple != nullptr && !_fn_ple_conv_tree.valid()) { return false; }
  if (c.qsa_heads > 0) {
    // a tree's sparse rows: the simdgroup score and both attentions' twins
    if (c.qsa_head_dim > 128 || c.qsa_head_dim % 32 != 0 ||
        !_fn_qsa_store_tree.valid() || !_fn_qsa_pool_tree.valid() ||
        !_fn_qsa_score_simd_tree.valid() ||
        !_fn_qsa_attn_part_tree.valid() ||
        !_fn_qsa_attn_split_tree.valid()) {
      return false;
    }
  }
  return true;
}

bool
MetalQwenModel::hc_commit_paths(std::span<const std::vector<int>> paths,
                                bool defer)
{
  HcRound& R = _hcr;
  const int ns = (int)R.cids.size();
  if (ns == 0 || R.settling || (int)paths.size() != ns) { return false; }
  R.mv.assign((std::size_t)ns, HcRound::Moves{});
  std::vector<std::int32_t> mv;       // every segment's, at its own offset
  std::vector<int> keep((std::size_t)ns);
  const std::size_t estride = _ctx->page_stride_bytes() / 2;
  const int D = _cfg.head_dim;
  std::vector<std::int32_t> pt;
  const std::vector<int>* tl =
      _dflash ? &_dflash->config().target_layer_ids : nullptr;
  const int ntl = tl != nullptr && !R.taps.empty() ? (int)tl->size() : 0;
  for (int g = 0; g < ns; ++g) {
    const std::vector<int>& path = paths[(std::size_t)g];
    const int nr = R.rows[(std::size_t)g];
    const int r0 = R.row0[(std::size_t)g];
    const int k = (int)path.size();
    if (k < 1 || k > nr || path[0] != 0) { return false; }
    bool moved = false;
    for (int j = 1; j < k; ++j) {
      const int x = path[(std::size_t)j];
      // each the child of the one before, in row order
      if (x <= path[(std::size_t)j - 1] || x >= nr ||
          (R.parent.empty() ? x != j
                            : R.parent[(std::size_t)(r0 + x)] !=
                                  path[(std::size_t)j - 1])) {
        return false;
      }
      moved = moved || x != j;
    }
    keep[(std::size_t)g] = k;
    if (!moved) { continue; }
    // the segment's rows' slots (before they are given back): row r at
    // position pos0 + r of the context's pages
    const ContextId cid = R.cids[(std::size_t)g];
    pt.resize((std::size_t)std::max(1, _ctx->page_count_of(cid)) * 3);
    const int np = _ctx->fill_page_table(cid, pt.data());
    auto elem = [&](int r) -> std::int64_t {
      const int x = R.pos0[(std::size_t)g] + r;
      for (int q = np - 1; q >= 0; --q) {
        const int gs = pt[(std::size_t)q * 3 + 2];
        if (gs <= x && x < gs + pt[(std::size_t)q * 3 + 1]) {
          return (std::int64_t)pt[(std::size_t)q * 3] * (std::int64_t)estride +
                 (std::int64_t)(x - gs) * D;
        }
      }
      return -1;
    };
    HcRound::Moves& m = R.mv[(std::size_t)g];
    m.kv_off = (int)mv.size();
    for (int j = 1; j < k; ++j) {
      const int x = path[(std::size_t)j];
      if (x == j) { continue; }
      const std::int64_t dst = elem(j), src = elem(x);
      if (dst < 0 || src < 0 || src > INT32_MAX) { return false; }
      mv.push_back((std::int32_t)dst);
      mv.push_back((std::int32_t)src);
      ++m.kv_n;
    }
    m.row_off = (int)mv.size();
    for (int j = 1; j < k; ++j) {
      const int x = path[(std::size_t)j];
      if (x == j) { continue; }
      mv.push_back(j);
      mv.push_back(x);
      ++m.row_n;
      R.ids[(std::size_t)(r0 + j)] = R.ids[(std::size_t)(r0 + x)];
    }
    m.tap_off = (int)mv.size();
    for (int l = 0; l < ntl; ++l) {
      for (int j = 1; j < k; ++j) {
        const int x = path[(std::size_t)j];
        if (x == j) { continue; }
        mv.push_back(l * R.n + r0 + j);
        mv.push_back(l * R.n + r0 + x);
        ++m.tap_n;
      }
    }
  }
  if (!mv.empty()) {
    R.moves = _mc->make_shared_buffer(mv.size() * 4);
    if (R.moves.empty()) { return false; }
    std::memcpy(R.moves.contents(), mv.data(), mv.size() * 4);
  }
  return hc_commit_many(keep, defer);
}

void
MetalQwenModel::hc_encode_path_moves_(ComputeEncoder& enc, int g)
{
  // a tree's kept path into place, ahead of the replay and the drafter's
  // reads of its rows (hc_commit_paths)
  HcRound& R = _hcr;
  const HcRound::Moves& m = R.mv[(std::size_t)g];
  const int D = _cfg.head_dim, pt = _ctx->page_tokens();
  if (m.kv_n > 0) {
    // every pool: the full layers' K / V and QSA's pseudo layers' keys
    for (int L = 0;; ++L) {
      const SharedBuffer* kp = _ctx->kpool(L);
      if (kp == nullptr) { break; }
      if (kp->empty()) { continue; }
      for (const SharedBuffer* pool : {kp, _ctx->vpool(L)}) {
        if (pool == nullptr || pool->empty()) { continue; }
        enc.set_function(_fn_hc_kv_move);
        enc.set_buffer(0, *pool);
        enc.set_buffer(1, R.moves, (std::size_t)m.kv_off * 4);
        enc.set_constant(2, m.kv_n);
        enc.set_constant(3, D);
        enc.set_constant(4, pt);
        enc.dispatch({(unsigned)D, (unsigned)_cfg.n_kv_heads, 1},
                     {(unsigned)std::min(D, 256), 1, 1});
      }
    }
  }
  auto rows = [&](const SharedBuffer& b, int cols, int off, int cnt) {
    if (b.empty() || cnt <= 0 || cols <= 0) { return; }
    enc.set_function(_fn_hc_row_move);
    enc.set_buffer(0, b);
    enc.set_buffer(1, R.moves, (std::size_t)off * 4);
    enc.set_constant(2, cnt);
    enc.set_constant(3, cols);
    enc.dispatch({(unsigned)cols, 1, 1}, {256, 1, 1});
  };
  if (m.row_n > 0) {
    // the verify's caches a replay of the kept rows reads
    const HcVerify& v = R.verify[(std::size_t)g];
    const GdnVerifyCache& gc = v.gdn;
    const int Cd = _cfg.gdn_conv_dim, vald = _cfg.value_dim();
    const int Hv = _cfg.gdn_v_heads;
    const int W = gc.full ? Cd + vald + 2 * Hv : Cd;
    for (std::size_t li = 0; li < gc.layers.size(); ++li) {
      rows(gc.qkv[li], W / 2, m.row_off, m.row_n);
      rows(gc.gbuf[li], Hv, m.row_off, m.row_n);
      rows(gc.betabuf[li], Hv, m.row_off, m.row_n);
    }
    if (_ple != nullptr) {
      rows(v.gvn, _cfg.hc_count * _cfg.hidden / 2, m.row_off, m.row_n);
    }
  }
  if (m.tap_n > 0) {
    rows(R.taps, _cfg.hidden / 2, m.tap_off, m.tap_n);
  }
}

}  // namespace vpipe::genai
