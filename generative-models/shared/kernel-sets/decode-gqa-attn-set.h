#pragma once

// A "kernel set": a family of INTERCHANGEABLE GPU kernels that all speak ONE
// protocol + dtype contract, autotune WITHIN the set per machine, and expose a
// single unified dispatch() that callers "tap into". Models hold the set and
// call dispatch() -- they don't know which member kernel runs or how it was
// chosen. New models reuse the set instead of re-implementing kernel selection.
//
// This is the DECODE GQA ATTENTION set (paged KV, head_dim 256, f16 OR bf16).
// Members today: vec2 (MLX sdpa_vector 2-pass + the wide merge3) and kbl
// (key-across-lanes block flash + merge); both consume the same paged-context
// protocol below and the same f16/bf16 KV pool. autotune() picks the kernel +
// #position-splits per context-regime (see kernel-autotune.h); dispatch() runs
// the winner for the query's position. Companion sets (prefill attention, the
// q4-g64 / q8-g64 / q8-g32 qmm families) follow the same shape.

#include "apple-silicon/metal-compute/compute-library.h"  // ComputeFunction
#include "apple-silicon/metal-compute/shared-buffer.h"
#include "generative-models/shared/kernel-autotune.h"

#include <span>
#include <string>

namespace vpipe::metal_compute {
class MetalCompute;
class ComputeEncoder;
class ComputeLibrary;
}  // namespace vpipe::metal_compute

namespace vpipe::genai {

class DecodeGqaAttnSet {
 public:
  // The most key splits a member runs (a context's partials, and a
  // caller's for dispatch_rows, are sized at it). vec2 takes 512 from 16k
  // keys: MEASURED on the M5 Ultra (D 256, Hq 16 / Hkv 2, its wide merge)
  // 16k 66 / 72 us at 512 / 256, 32k 110 / 127.
  static constexpr int kMaxSplit = 512;

  // Fixed shape of the attention this set serves.
  struct Dims {
    int D = 256;
    int Hq = 16;
    int Hkv = 2;
  };

  // The paged-decode protocol every member kernel obeys: ONE query row [Hq,D]
  // at global position `pos` attends the paged KV pool [n_pages, Hkv,
  // page_tokens, D]; the [Hq,D] result lands in `out`. Buffers are the active
  // dtype (f16 or bf16); offsets are in BYTES. page_table is {pid,nvalid,gstart}
  // triples. This is the ONLY thing a caller needs to know.
  struct Attn {
    const metal_compute::SharedBuffer* q = nullptr;
    std::size_t q_off = 0;
    const metal_compute::SharedBuffer* kpool = nullptr;
    const metal_compute::SharedBuffer* vpool = nullptr;
    const metal_compute::SharedBuffer* out = nullptr;
    std::size_t out_off = 0;
    const metal_compute::SharedBuffer* page_table = nullptr;
    std::size_t pgt_off = 0;
    int pos = 0;
    int page_tokens = 0;
    int n_pages = 0;
    float scale = 0.0f;
    // A DRAFT TREE's row (optional): the row at `pos` is at depth
    // tree_depth of a tree whose first row is at pos - tree_depth, and
    // its keys from there on are read where `tree` (int [17] at
    // tree_off bytes: its depth, then each ancestor's element offset in
    // the pool, its own last) puts them -- the decode row's keys, blocks
    // and split at `pos`, so the same sums (the members' _tree twins).
    const metal_compute::SharedBuffer* tree = nullptr;
    std::size_t tree_off = 0;
    int tree_depth = 0;
  };

  // Load the member kernels for the active dtype from the compute library.
  // Returns true if the set is usable (>=1 member + its merge available).
  bool load(metal_compute::ComputeLibrary& lib, bool use_bf16);

  // Allocate the set's own partial scratch (O/m/l) and autotune kernel+split per
  // regime for this GPU. Idempotent. Appends timing to `rep`.
  // `measure` false (the accel key `autotune`, accel-keys.h): nothing timed or
  // read from the session's answers -- vec2 at its own split in every regime,
  // the default the probe starts from.
  void prepare(metal_compute::MetalCompute* mc, Dims dims, TuningReport& rep,
               bool measure = true);

  bool ready() const { return _ready; }

  // THE UNIFIED ENTRANCE. Encodes the winning member kernel (+ its tuned split)
  // for a.pos's regime into a.out. No-op if !ready().
  void dispatch(metal_compute::ComputeEncoder& enc, const Attn& a) const;
  // The same for `rows` query rows at once -- row r at a.pos + r, its q
  // at a.q_off + r * Hq * D elements in, its [Hq,D] result as far into
  // a.out -- a speculative verify's rows in one pass and one merge
  // instead of two dispatches a row (each latency-bound), every row's
  // arithmetic the one-row dispatch's at a.pos's split. The caller owns
  // the partials: o >= rows*Hq*kMaxSplit*D floats, m and l >=
  // rows*Hq*kMaxSplit.
  void dispatch_rows(metal_compute::ComputeEncoder& enc, const Attn& a,
                     int rows, const metal_compute::SharedBuffer& o,
                     const metal_compute::SharedBuffer& m,
                     const metal_compute::SharedBuffer& l) const;

  // Several attentions at once (a batched decode step's rows, each its
  // own context's keys): every one's partials, then every one's merge,
  // each set a concurrent scope -- each attention's arithmetic the
  // one-row dispatch's at its position. The caller owns the partials,
  // room for `cap` splits of every head (o cap*Hq*D floats, m and l
  // cap*Hq): each row's packed at its own split, the rows in runs whose
  // splits fit `cap` (each run's two passes before the next run's);
  // splits_of() tells what all of them at once would take.
  void dispatch_many(metal_compute::ComputeEncoder& enc,
                     std::span<const Attn> as,
                     const metal_compute::SharedBuffer& o,
                     const metal_compute::SharedBuffer& m,
                     const metal_compute::SharedBuffer& l,
                     std::size_t cap) const;
  std::size_t splits_of(std::span<const Attn> as) const;

  // Whether both members' draft-tree twins loaded (Attn::tree usable).
  bool tree_ready() const { return _vec2_tree.valid() && _kbl_tree.valid(); }

  // Resolved choice for `pos` (for the model's load-time debug log).
  const char* kernel_name(int pos) const;
  bool uses_vec2(int pos) const;
  int split_for(int pos) const;

 private:
  // ---- members + dtype-active handles ---------------------------------------
  metal_compute::ComputeFunction _vec2, _merge2, _merge3, _kbl, _merge;
  metal_compute::ComputeFunction _vec2_tree, _kbl_tree;
  bool _use_bf16 = false;
  Dims _dims;

  // ---- self-owned partial scratch (O[Hq,split,D], m/l[Hq,split]) -------------
  metal_compute::SharedBuffer _oacc, _m, _l;

  // ---- per-regime selection (autotuned) -------------------------------------
  static constexpr int kRegimes = 3;
  int _kernel[kRegimes] = {1, 1, 1};         // 1=vec2, 0=kbl
  int _split[kRegimes] = {128, 256, 512};
  bool _ready = false;

  int regime_of(int pos) const;
  // Pass 1 (the partials) or 2 (the merge) of encode_member, the
  // partials `part_off` splits into o / m / l.
  void encode_pass_(metal_compute::ComputeEncoder& enc, const Attn& a,
                    bool vec2, int split, int rows,
                    const metal_compute::SharedBuffer* o,
                    const metal_compute::SharedBuffer* m,
                    const metal_compute::SharedBuffer* l,
                    std::size_t part_off, int pass) const;
  void encode_member(metal_compute::ComputeEncoder& enc, const Attn& a,
                     bool vec2, int split, int rows = 1,
                     const metal_compute::SharedBuffer* o = nullptr,
                     const metal_compute::SharedBuffer* m = nullptr,
                     const metal_compute::SharedBuffer* l = nullptr) const;
};

}  // namespace vpipe::genai
