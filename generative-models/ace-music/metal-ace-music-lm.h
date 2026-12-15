// metal-ace-music-lm.h -- ACE-Music V1 Flash's LOOPED language model on
// metal-compute: the Qwen3.5-2B text stack under lm/ (or its MLX 4- / 8-bit
// packs, lm-mlx-4bit/ and lm-mlx-8bit/) run as the reference's loop --
// layers 0-7, then the core 8-15 visited `depth` times, then 16-23 -- with
// the learned boundary in front of every core entry.
//
// The reference (acemusic/backend/pytorch/{lm_transformers,loop_boundary}
// .py, acemusic/lm/flash_loop.py) was READ, not run; the goldens are
// tools/dump_ace_music_lm_golden.py's restatement of it.
//
// THE STACK is MetalQwenModel in its loop mode (Config::visits): every
// VISIT keeps its own K/V or DeltaNet state, a DeltaNet's q / k are
// L2-normalized with eps on the SUM (the reference's rule), and the
// model's visit hook runs the boundary inside the forward's own command
// buffer, before the visit's input norm:
//   the first core visit:  write = T(T(h P^T) * scale); state = table[pos]
//   a later core entry:    write as the first wrote it; state = h
//   retained = T(state * decay); c = <retained, write> / (|write|^2 + eps)
//   h = T(T(retained - c write) + write)
// with scale = T(softplus(dt_bias)), decay = T(exp(-scale_f32 e^log_a)),
// P / log_a / dt_bias from loop/weights.safetensors, eps from
// loop/config.json, T the element type (bf16, the reference's). The
// TABLE is the PyTorch backend's: torch.randn(24576, 2048) from a CPU
// generator seeded 42, / sqrt(2048), rounded to T -- built once at load
// on the host (TorchCpuRandn, bit for bit), held on the GPU (96 MiB).
// Every stage is a NEW sequence from position 0, so a row's table row is
// its position.
//
// THE HEAD is the tied embedding, run here (the stack loads backbone-only)
// over the rows a stage can pick and no others: plan [0, 248077), score
// [0, 248044), music [248077, 280845) and the two stops 248044 / 248046.
// A window runs in steps of 8 rows (the GEMVs' tile), its extra rows read
// and dropped. Logits come back in the element type, widened to f32.
//
// DSPARK (a later phase) taps the residual OUTPUT of logical visits 1, 6,
// 23, 26, 29 at depth 2; set_captures() takes any visits' outputs.

#ifndef VPIPE_GENERATIVE_MODELS_ACE_MUSIC_METAL_ACE_MUSIC_LM_H
#define VPIPE_GENERATIVE_MODELS_ACE_MUSIC_METAL_ACE_MUSIC_LM_H

#include "apple-silicon/metal-compute/command-stream.h"
#include "apple-silicon/metal-compute/compute-library.h"
#include "apple-silicon/metal-compute/shared-buffer.h"
#include "generative-models/context-manager.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace vpipe {
class SessionContextIntf;
}
namespace vpipe::metal_compute {
class ComputeEncoder;
class MetalCompute;
}  // namespace vpipe::metal_compute

namespace vpipe::genai {

class MetalQwenModel;
class WeightSet;
namespace relayvsr {
class Ops;
}

namespace ace_music {

// The vocabulary's landmarks (lm/tokenizer.json).
inline constexpr int kLmVocab = 280845;
inline constexpr int kEosId = 248044;       // <|endoftext|>, also pad
inline constexpr int kImStartId = 248045;
inline constexpr int kImEndId = 248046;
inline constexpr int kThinkId = 248068;     // <think>
inline constexpr int kThinkEndId = 248069;  // </think>
inline constexpr int kMusicFirst = 248077;  // music code 0
inline constexpr int kMusicCodes = 32768;   // ... 280844
inline constexpr int kLmContext = 24576;    // the table's rows
inline constexpr int kLmHidden = 2048;
inline constexpr int kVerifyMax = 8;     // a verify's rows at most
inline constexpr int kDraftTaps = 5;     // the drafter's tapped visits

// The rows a stage's head computes, [first, end) windows.
struct HeadRows {
  std::vector<std::pair<int, int>> windows;
  // Every row the windows cover, in order (the logits' order).
  int count() const;
  static HeadRows plan();   // [0, kMusicFirst)
  static HeadRows score();  // [0, kEosId)
  static HeadRows music();  // the codes, then kEosId, kImEndId
};

class MetalAceMusicLm {
public:
  struct Config {
    // Core visits: 1-3; 0 reads loop/config.json's ("depth": 2).
    int depth = 0;
    // The rows a sequence may reach (the table's length caps it).
    int max_seq = kLmContext;
    // Test seam: the boundary's projection dropped (write = 0 before the
    // scale: the plain stack with decayed table rows). Must fail goldens.
    bool test_no_projection = false;
    // Test seam: the table read one row late. Must fail goldens.
    bool test_table_shift = false;
    // Test seam: the table scaled (a power of two: exact) before its
    // bf16 rounding. The release's table is ~0.4% of the boundary's
    // output, under bf16's error, so the golden's `gain64` runs scale it
    // to make a row late visible.
    float test_table_gain = 1.0f;
  };

  // `ws` is the lm/ (or lm-mlx-*bit/) folder's set; `s` the session (or
  // null). Null with `err` on failure.
  static std::unique_ptr<MetalAceMusicLm>
  load(std::shared_ptr<WeightSet> ws, metal_compute::MetalCompute* mc,
       const SessionContextIntf* s, const Config& cfg, std::string* err);
  ~MetalAceMusicLm();
  MetalAceMusicLm(const MetalAceMusicLm&) = delete;
  MetalAceMusicLm& operator=(const MetalAceMusicLm&) = delete;

  int depth() const noexcept { return _depth; }
  int n_visits() const noexcept { return 16 + 8 * _depth; }
  // 4 / 8 for an MLX pack, 0 dense.
  int bits() const noexcept { return _bits; }
  bool bf16() const noexcept { return true; }

  // A NEW sequence: `ids` at positions 0.., the last row's logits over
  // `head` into `logits` (head.count() floats). The previous sequence's
  // state is given back first.
  bool prefill(const std::vector<std::int32_t>& ids, const HeadRows& head,
               std::vector<float>* logits, std::string* err);
  // Teacher forcing: a NEW sequence over `ids`, every row from `row0` on
  // through the head (logits [(n - row0) * head.count()], row-major).
  // The prefill path's rows, for checking against decode steps.
  bool prefill_rows(const std::vector<std::int32_t>& ids, int row0,
                    const HeadRows& head, std::vector<float>* logits,
                    std::string* err);
  // One more token at position(); its logits over `head`.
  bool step(std::int32_t id, const HeadRows& head,
            std::vector<float>* logits, std::string* err);
  int position() const noexcept { return _pos; }
  // A SPECULATIVE VERIFY: `rows` (1..8: the next token, then drafts) at
  // position().., each row's logits over `head` into `logits` (row-major,
  // head.count() a row). Every row is a decode row bit for bit: the
  // boundary's projection a row at a time, the stack's verify forward
  // (MetalQwenModel::verify_rows_hidden: decode's one-row kernels a row),
  // this class's head a row. The captures hold the rows' taps. Nothing is
  // kept until commit_verify(keep) keeps the first `keep` rows (1..n) and
  // gives the rest back: their K/V rolled back, every visit's DeltaNet
  // state taken from the GDN ring's slot of the last row kept.
  bool verify(const std::vector<std::int32_t>& rows, const HeadRows& head,
              std::vector<float>* logits, std::string* err);
  bool commit_verify(int keep, std::string* err);
  // Test seam: commit_verify leaves the DeltaNet state of every visit at
  // the verify's LAST row (the rollback of the recurrent state skipped).
  // Must fail the spec-equals-plain tests.
  void set_test_skip_gdn_rollback(bool on) { _test_skip_rb = on; }
  // Give the sequence's state back (also done by prefill and ~).
  void end_sequence();

  // Visits whose residual OUTPUT each forward copies out: after a call,
  // captured(i) holds the rows that call ran ([n, 2048] f32) for the i-th
  // visit asked. A visit's output is what the next visit reads before its
  // boundary; the last visit's is the final norm's input.
  void set_captures(std::vector<int> visits);
  const std::vector<float>& captured(std::size_t i) const;
  // Whether a call also reads its captures back to the host (captured());
  // the drafter reads them on the GPU and turns this off.
  void set_capture_host(bool on) { _cap_host = on; }

  // ---- memory (what a plan books) ----
  // What a load of `dir` holds: the stack (MetalQwenModel's figure), the
  // embedding / head table as stored, the boundary's weights and table.
  static std::size_t held_bytes(const std::string& dir,
                                const SessionContextIntf* s,
                                std::string* err = nullptr);
  // A run's working set beside the weights: a sequence of up to
  // `max_tokens` rows (K/V at its pool's growth, every visit's state, a
  // prefill piece, the decode scratch -- MetalQwenModel::run_bytes over
  // the visits) and this class's own buffers (embeddings, the boundary's
  // product and write, the head's logits). `draft`: a speculative
  // decode's own beside it -- the DeltaNet ring's kVerifyMax shadow
  // states of every linear visit, the drafter's five taps captured over
  // the longest prefix, and a verify's rows of logits (the drafter's own
  // working set is MetalAceMusicDrafter::run_bytes).
  static std::size_t run_bytes(const std::string& dir,
                               const SessionContextIntf* s, int max_tokens,
                               int depth = 0, bool draft = false);
  // What this load holds (== held_bytes(dir) after load).
  std::size_t resident_bytes() const;
  // The stack it runs on, for engagement checks (matrix cores, the
  // prefill attention's kernel, the int8 GEMMs).
  const MetalQwenModel& backbone() const { return *_lm; }
  // VPIPE_MTP_VPROFILE: MetalQwenModel::take_verify_profile.
  void take_verify_profile(double ms[3], long* n);
  // The stack's projections and the head's rows run on the matrix units
  // so far (0 on a GPU without them, or with them off).
  std::uint64_t matrix_rows() const;
  bool matrix_head() const noexcept { return _nax_head; }

private:
  friend class MetalAceMusicDrafter;
  MetalAceMusicLm();
  bool init_(const SessionContextIntf* s, std::string* err);
  bool embed_(metal_compute::ComputeEncoder& enc,
              const metal_compute::SharedBuffer& ids, int n,
              const metal_compute::SharedBuffer& out, std::size_t out_off);
  // The head over row `row` of `h`, into slot `slot` of the logits
  // buffer (one padded head's span a slot).
  void head_(metal_compute::ComputeEncoder& enc,
             const metal_compute::SharedBuffer& h, const HeadRows& head,
             int row = 0, int slot = 0);
  // The head over rows [row0, row0 + rows) of `h` into slots 0..rows-1:
  // on the matrix units (_nax_head: a decode row and a verify's rows the
  // same kernel, so the same bits), else head_ a row at a time.
  void head_rows_(metal_compute::ComputeEncoder& enc,
                  const metal_compute::SharedBuffer& h, const HeadRows& head,
                  int row0, int rows);
  bool read_head_(const HeadRows& head, std::vector<float>* logits,
                  int slots = 1);
  bool begin_(const std::vector<std::int32_t>& ids, std::string* err);
  void boundary_(metal_compute::ComputeEncoder& enc, int v,
                 const metal_compute::SharedBuffer& x, std::size_t xoff,
                 int n, int pos0);
  void ensure_rows_(int n);

  Config _cfg;
  int _depth = 2;
  int _bits = 0;
  float _eps = 1e-6f;
  std::shared_ptr<WeightSet> _ws;
  metal_compute::MetalCompute* _mc = nullptr;
  std::unique_ptr<MetalQwenModel> _lm;
  std::unique_ptr<relayvsr::Ops> _ops;
  metal_compute::CommandStream _stream;
  metal_compute::ComputeLibrary _lib, _lib_elt, _lib_dense, _lib_qmv;
  metal_compute::ComputeFunction _fn_boundary, _fn_copy, _fn_gather,
      _fn_gemv;
  // The tied table: dense [V, H], or codes [V, H * bits / 32] + scales /
  // biases [V, H / 64].
  metal_compute::SharedBuffer _embed, _embed_s, _embed_b;
  // The boundary: P [H, H], scale / decay [H], the table [context, H].
  metal_compute::SharedBuffer _proj, _scale, _decay, _table;
  // Per-forward scratch: the ids, embeddings, P h, the write, logits.
  metal_compute::SharedBuffer _ids, _x, _prod, _write, _logits;
  int _rows = 0;
  ContextId _cid;
  bool _live = false;
  int _pos = 0;
  std::vector<int> _cap_visits;
  std::vector<metal_compute::SharedBuffer> _cap_buf;
  std::vector<std::vector<float>> _cap;
  std::vector<int> _cap_rows;
  // The speculative verify: the GDN ring is on for the sequence (R 9)
  // from its first step under captures (or its first verify); rows run
  // but not yet kept.
  bool ring_on_(std::string* err);
  bool _cap_host = true;
  bool _ring = false;
  int _bare_steps = 0;   // steps taken without the ring this sequence
  int _pending = 0;
  bool _per_row = false;
  // The head's rows on the matrix units (VPIPE_ACE_MUSIC_NAX_HEAD=0 off;
  // with the stack's: a dense one only under VPIPE_QWEN_LOOP_NAX_DENSE).
  bool _nax_head = false;
  metal_compute::ComputeFunction _fn_rows_copy;
  metal_compute::SharedBuffer _hrows;   // a window's rows [k, N16]
  bool _test_skip_rb = false;
};

}  // namespace ace_music
}  // namespace vpipe::genai

#endif
