// metal-ace-music-drafter.h -- ACE-Music V1 Flash's DSpark drafter
// (drafter/ in the checkpoint) on metal-compute: five Qwen3 layers that
// read the target's tapped residuals and propose a block of tokens at
// once, for the language model's speculative decode
// (ace-music-lm-protocol's sample loop, MetalAceMusicLm::verify).
//
// The reference (nanovllm dspark.py, the MLX runtime) was READ, not run;
// the golden is tools/dump_ace_music_lm_golden.py's restatement.
//
// CONTEXT. Every committed target row adds one feature row:
//   h = hidden_norm(fc(concat(tap_1 .. tap_5)))       (taps bf16)
// and each layer caches k = rope(k_norm(k_proj(input_ln(h)))) and
// v = v_proj(input_ln(h)) at the row's position (RoPE over the whole head,
// theta 1e7). The features never run the MLP.
//
// A DRAFT of `count` tokens after `anchor` (the token drawn last, not yet
// run through the target):
//   h = hidden_norm(embed([anchor, mask x (count - 1)]))  positions ctx..
//   per layer: q / k / v of input_ln(h); every row attends the cached
//   features AND THE ANCHOR'S key only (no causal mask); h += o_proj;
//   h += MLP(post_ln(h))
//   logits = norm(h) over the target's head rows (its tied table)
//   prev = anchor; draft i = argmax(penalize(logits_i + w2 w1[prev]))
// The norms are PLAIN (w x): the checkpoint's norm weights sit at ~1
// (hidden_norm 0.99, input_ln 0.89, q / k norms 1.1 mean), a `1 + w` form
// would double every scale. The confidence head is not read (nanovllm
// does not either).
//
// The draft runs in ONE command buffer: the stack, the head (the target's
// own head kernels, through MetalAceMusicLm), then each slot's Markov bias
// and choice on the GPU in turn (a slot's choice is the next slot's
// `prev`), the picks read back at the end.

#ifndef VPIPE_GENERATIVE_MODELS_ACE_MUSIC_METAL_ACE_MUSIC_DRAFTER_H
#define VPIPE_GENERATIVE_MODELS_ACE_MUSIC_METAL_ACE_MUSIC_DRAFTER_H

#include "apple-silicon/metal-compute/command-stream.h"
#include "apple-silicon/metal-compute/compute-library.h"
#include "apple-silicon/metal-compute/shared-buffer.h"
#include "generative-models/ace-music/ace-music-params.h"
#include "generative-models/ace-music/metal-ace-music-lm.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vpipe::genai {

class WeightSet;

namespace ace_music {

inline constexpr int kDraftMax = 7;   // a block's drafts at most
inline constexpr int kDraftTopKMax = 1024;  // a sampled draft's top-k

// A sampled slot's distribution: the ids it was drawn over (the order
// drawn) and their probabilities, normalized.
struct DraftQ {
  std::vector<std::int32_t> ids;
  std::vector<float> q;
};

class MetalAceMusicDrafter {
public:
  // `ws` is drafter/'s set; `lm` the target it drafts for (its depth picks
  // the taps; its head and table are the drafter's). Null with `err` when
  // the checkpoint has no tap list for the target's depth.
  static std::unique_ptr<MetalAceMusicDrafter>
  load(std::shared_ptr<WeightSet> ws, MetalAceMusicLm* lm,
       std::string* err);
  ~MetalAceMusicDrafter();
  MetalAceMusicDrafter(const MetalAceMusicDrafter&) = delete;
  MetalAceMusicDrafter& operator=(const MetalAceMusicDrafter&) = delete;

  // The target visits the drafter reads (target_layer_ids_by_depth).
  const std::vector<int>& taps() const noexcept { return _taps; }
  // Test seam: the third tap read one visit late (the target's captures
  // follow taps()). Must fail the drafter's golden on the target's taps.
  void set_test_tap_shift(bool on)
  {
    if (on != _tap_shift && _taps.size() > 2) { _taps[2] += on ? 1 : -1; }
    _tap_shift = on;
  }
  static std::vector<int> taps_of(const std::string& dir, int depth);

  // A new sequence of up to `capacity` positions.
  bool reset(int capacity, std::string* err);
  int context() const noexcept { return _ctx; }
  // The target's last call's first `n` captured rows (its captures set to
  // taps()), appended at context().
  // `hold`: encoded, not submitted -- the next draft's command buffer
  // runs it (one submission a round); settle() before anything else
  // writes the target's captures (VPIPE_ACE_MUSIC_DS_HOLD=0: never held).
  bool ingest(int n, std::string* err, bool hold = false);
  // Submits and waits for held work (none: true).
  bool settle(std::string* err);
  // `n` rows of taps [n, 5 * 2048] f32 (tests: a golden's), appended.
  bool ingest_host(const float* taps, int n, std::string* err);

  // `count` (1..kDraftMax) drafts after `anchor` over `head`'s rows.
  // `penalty` > 1 with `window` > 0 penalizes the ids of `history`'s last
  // `window` as the stage's sampler does (the same counts), on the sum.
  // `logits`, when set, gets the head's logits before the Markov bias
  // [count, head.count()] (tests).
  bool draft(std::int32_t anchor, int count, const HeadRows& head,
             double penalty, int window,
             const std::vector<std::int32_t>& history,
             std::vector<std::int32_t>* drafts, std::string* err,
             std::vector<float>* logits = nullptr);
  // The same block SAMPLED (the rejection rule): slot i drawn from the
  // stage's recipe `s` -- the window penalty over `history` and the
  // drafts before it, temperature, top-k, top-p, renormalized (pick()'s)
  // -- over logits + the Markov bias, with uniforms[i] in [0, 1); the
  // chain follows the draw. `q` gets each slot's distribution.
  bool draft_sampled(std::int32_t anchor, int count, const HeadRows& head,
                     const LmSampling& s,
                     const std::vector<std::int32_t>& history,
                     const std::vector<float>& uniforms,
                     std::vector<std::int32_t>* drafts,
                     std::vector<DraftQ>* q, std::string* err,
                     std::vector<float>* logits = nullptr);
  // Tests: the last slot's Markov bias over `head`'s rows (compact, as
  // `logits` is), from the block just drafted.
  std::vector<float> test_bias(const HeadRows& head) const;
  // VPIPE_ACE_MUSIC_DS_PROFILE=1: the ms spent in the stack, the head,
  // the Markov bias and the pick / sample over the drafts so far, and the
  // drafts' count; zeroed by the call. =2 also the stack's projections,
  // attention, output and MLP (out[4..7]; the stack's own then the rest).
  void profile(double out[8], int* drafts);

  // ---- memory ----
  // What a load of `dir` holds: every tensor but the table copies
  // (embed_tokens, lm_head) and the confidence head.
  static std::size_t held_bytes(const std::string& dir);
  std::size_t resident_bytes() const;
  // A sequence's working set at `capacity` positions: the K/V cache, an
  // ingest piece's rows, a block's rows, the Markov / penalty spans.
  static std::size_t run_bytes(int capacity);

private:
  MetalAceMusicDrafter() = default;
  bool init_(std::string* err);
  bool ingest_packed_(int n, std::string* err, bool hold = false);
  void ensure_cap_(int capacity);
  bool draft_(std::int32_t anchor, int count, const HeadRows& head,
              double penalty, int window,
              const std::vector<std::int32_t>& history,
              const LmSampling* s, const std::vector<float>* uniforms,
              std::vector<std::int32_t>* drafts, std::vector<DraftQ>* q,
              std::string* err, std::vector<float>* logits);

  struct Layer {
    metal_compute::SharedBuffer in_ln, post_ln, q, k, v, o, qn, kn, gate,
        up, down;
  };
  std::shared_ptr<WeightSet> _ws;
  MetalAceMusicLm* _lm = nullptr;
  metal_compute::MetalCompute* _mc = nullptr;
  std::vector<int> _taps;
  bool _tap_shift = false;
  float _eps = 1e-6f;
  metal_compute::SharedBuffer _fc, _hnorm, _norm, _w1, _w2;
  std::vector<Layer> _layers;
  metal_compute::CommandStream _stream;
  bool _held = false;   // ingest work encoded and not yet submitted
  metal_compute::ComputeLibrary _lib;
  metal_compute::ComputeFunction _fn_rms, _fn_rope, _fn_attn, _fn_swiglu,
      _fn_add, _fn_pack, _fn_markov, _fn_pick, _fn_sample;
  // A few rows' projections (a draft block, a round's ingest): the
  // target decode's 32-wide GEMV a row (dense_decode's
  // dense_gemv_t_v32_f16), each weight read once for every row; the
  // GEMMs past kGemvRows (VPIPE_ACE_MUSIC_DS_GEMV=0: always the GEMMs).
  metal_compute::ComputeLibrary _lib_gemv;
  metal_compute::ComputeFunction _fn_gemv;
  // On matrix cores the few rows run the matrix-unit GEMV instead
  // (qmv_nax_rows' dense form, by K split; VPIPE_ACE_MUSIC_DS_NAX=0 the
  // GEMV): f32 sums in tiles, as the GEMMs' -- the GEMV's order put the
  // plan golden 1.11x its bar on an M5 Ultra.
  // The block's attention split over the keys in chunks of kAttnChunk
  // (ace_ds_attn_part + _merge; VPIPE_ACE_MUSIC_DS_ATTN_SPLIT=0 the one
  // threadgroup a (row, head)); the partials for the capacity's chunks.
  metal_compute::ComputeFunction _fn_attn_part, _fn_attn_merge;
  metal_compute::SharedBuffer _apart;
  bool _attn_split = false;
  metal_compute::ComputeLibrary _lib_nax;
  metal_compute::ComputeFunction _fn_nax[4];
  void mm_(metal_compute::ComputeEncoder& enc,
           const metal_compute::SharedBuffer& x, std::size_t xoff,
           const metal_compute::SharedBuffer& w,
           const metal_compute::SharedBuffer& y, std::size_t yoff, int rows,
           int n, int k) const;
  // K / V caches a layer [cap, 512].
  std::vector<metal_compute::SharedBuffer> _K, _V;
  int _cap = 0, _ctx = 0;
  // Ingest scratch (a piece of rows): packed taps, fc out, h, a, k.
  metal_compute::SharedBuffer _packed, _fo, _hc, _ha, _hk;
  // The block: ids, h, a, q, k, v (one row), attention out, o, gate / up,
  // the final norm, picks; the Markov bias and the penalty factors.
  metal_compute::SharedBuffer _bids, _bh, _ba, _bq, _bk, _bv, _bo, _bp,
      _bg, _bu, _bn, _picks, _bias, _factor;
  std::size_t _span_cap = 0;
  // A sampled block: the history's tail, the penalty's powers, the
  // uniforms, each slot's distribution.
  metal_compute::SharedBuffer _shist, _spow, _suni, _sq;
  int _shist_cap = 0;
  double _prof[8] = {};
  int _prof_n = 0;
};

}  // namespace ace_music
}  // namespace vpipe::genai

#endif
