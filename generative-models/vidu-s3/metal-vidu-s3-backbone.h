#ifndef VPIPE_GENERATIVE_MODELS_VIDU_S3_METAL_VIDU_S3_BACKBONE_H
#define VPIPE_GENERATIVE_MODELS_VIDU_S3_METAL_VIDU_S3_BACKBONE_H

// INTERNAL to generative-models/: not installed, not exported.

#include "apple-silicon/metal-compute/command-stream.h"
#include "apple-silicon/metal-compute/compute-encoder.h"
#include "apple-silicon/metal-compute/metal-compute.h"
#include "apple-silicon/metal-compute/shared-buffer.h"
#include "generative-models/shared/dit-flops.h"
#include "generative-models/shared/sol-attention.h"
#include "generative-models/tensor-parallel.h"
#include "generative-models/vidu-s3/vidu-s3-tp.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace vpipe {
namespace genai {

class WeightSet;   // generative-models/weight-set.h
class MetalSolAttention;   // generative-models/shared/metal-sol-attention.h

namespace relayvsr {
class Ops;
struct RawTensor;
}

namespace vidu_s3 {

// A backbone's config.json (GensPI/Vidu-S3, {avatar,editing}-{pro,mini}/
// backbone/quantized). Mini's ("gemm_backend": "int8") is every block
// dense: no experts, its feed-forwards SwiGLU of `ffn`.
struct Config {
  std::string task = "avatar";      // "avatar" | "editing"
  int hidden = 4096;
  int heads = 32;
  int head_dim = 128;
  int layers = 29;
  int ffn = 24576;                  // block 0's dense feed-forward
  int experts = 256;
  int expert_ffn = 1920;
  int top_k = 8;
  int cond_ffn = 16320;             // the caption's and audio's
  int text_dim = 3584;
  int video_ch = 48;
  int dac_ch = 64;
  int speech_ch = 768;
  int ref_embeddings = 8;
  double rope_interp = 1.0;         // the audio's temporal positions
  std::string gemm_backend;         // "w4a8" (Pro) | "int8" (Mini)
  bool avatar() const noexcept { return task == "avatar"; }
  bool mini() const noexcept { return gemm_backend == "int8"; }
};

bool config_from_dir(const std::string& dir, Config* cfg, std::string* err);

// The release's rotary angles (triton_ops/rope.py build_phases): for an
// axis of width w, frequency i = exp(((-2 i) / w) ln 256) ("exp", Pro
// avatar's), 1 / pow(256, (2 i) / w) ("pow", both editing models') or
// exp2((-16 i) / w) ("exp2", Mini avatar's), the angle position *
// frequency in f32, its cos and sin. `pos` holds `axes` positions a row;
// out [rows, sum(widths) / 2], axis after axis.
enum class RopeMode : int { kExp, kPow, kExp2 };
void rope_angles(const std::vector<float>& pos, int axes,
                 const std::vector<int>& widths, std::vector<float>* cos_out,
                 std::vector<float>* sin_out, RopeMode mode = RopeMode::kExp);

// silu in double, rounded to f32.
float silu(float x);

// y[t][n] = sum_k w[n, k] x[t][k] (+ b[n]) on the host, the sum in double
// and rounded to f32 once -- the restatement's x.double() @ w.double().t().
// At most 16 rows.
void host_linear(const relayvsr::RawTensor& w, const std::vector<float>& b,
                 const std::vector<std::vector<float>>& xs,
                 std::vector<std::vector<float>>* ys);

// The release's timestep embedding at each of `times` (backbone and
// refiner alike: timestep_embed.linear1 / 2 around a silu, the time and
// time * 1000 rounded to bf16 first), f32 [times][hidden].
bool timestep_embedding(WeightSet& W, metal_compute::MetalCompute* mc,
                        const std::vector<float>& times,
                        std::vector<std::vector<float>>* temb,
                        std::string* err);

// A W4A8 projection as the release stores it for its four tensor-parallel
// ranks: DENSE (one weight [N, Kp / 2]), COLUMN (output rows split, [4,
// NR, Kp / 2], one smoothing [Kp] -- one quantization of the input) or ROW
// (the input split in four, [4, N, Kp / 8], each with its own smoothing
// [4, Kp / 4] -- quantized per slice, the four partials SUMMED in f32
// here where the release sums bf16 partials).
struct W4A8 {
  enum class Kind : int { kNone, kDense, kColumn, kRow };
  Kind kind = Kind::kNone;
  int n = 0;        // output columns (column: the four ranks together)
  int k = 0;        // input columns
  int nr = 0;       // rows a rank block (column) -- n otherwise
  int ks = 0;       // codes a segment (the input slice; padded to 128)
  int nseg = 1;     // 4 for a row split
  metal_compute::SharedBuffer w, gs, cs, inv;
  bool valid() const noexcept { return kind != Kind::kNone; }
  std::uint64_t bytes() const noexcept
  {
    return w.byte_size() + gs.byte_size() + cs.byte_size() +
           inv.byte_size();
  }
};

}  // namespace vidu_s3

// Vidu-S3 Pro's backbone (GensPI/Vidu-S3: avatar-pro, editing-pro; read
// from the release's engine/transformer as data): a 29-block MoE DiT at
// 4096 (32 heads x 128) over three streams -- the video latent (48
// channels), the caption (T5Gemma features, 3584) and, for Avatar, the
// audio (DAC 64 + wav2vec2 768) -- each with its own AdaLN (scale and
// tanh gate, NO shift, modulating a non-affine RMSNorm), its own q / k / v
// and q / k norms, attending JOINTLY. Block 0's video feed-forward is
// dense (24576); blocks 1..28 route the video through 256 experts of 1920
// (sigmoid router with a selection bias, top 8). Every projection is W4A8
// (int8 activations per row after a smoothing vector, int8 weights stored
// as 3-bit sign-magnitude codes times a u8 scale per 16).
//
// GENERATION IS CHUNKED AND CAUSAL (models/moe_backbone.py): a chunk's
// frames attend the committed history's keys (re-normed and re-rotated
// every forward from the raw keys kept), the references' (computed once),
// the audio's and the caption's (computed once a prompt). A forward that
// COMMITS appends its raw keys and values to the history, which is then
// trimmed to `cache` frames past a `sink`.
//
// EDITING (the editing model: no audio) re-renders a SOURCE video a frame
// a chunk. Its first forward makes the static conditions -- the caption's
// keys and the references', each reference pass attending the references
// and the caption (models/moe_backbone.py prefill_editing) -- in a pass
// over every block of its own, ahead of the chunk. A chunk's first
// evaluation carries its source frame: its keys rotated at the chunk's
// positions and then by a segment rotation (position 1; the references'
// 2), attended beside the chunk's, kept for the chunk's second evaluation,
// and the source rows themselves run with the video's through each block
// (their own attention, their rows in the same expert call). The history
// keeps its sink frames' keys as rotated, the rest normed only and
// rotated each forward at window positions from the sink on.
//
// The release runs these files on FOUR GPUs only: every [4, ...] tensor is
// a rank's share. This port keeps the ranks' arithmetic -- a row-split
// projection quantizes each quarter of its input with that quarter's own
// smoothing and scale -- and sums the quarters' partials in f32, rounding
// once, where the release rounds each and sums in bf16.
class MetalViduS3Backbone {
 public:
  using Config = vidu_s3::Config;

  struct Options {
    // A SUBSET of the stack, in order (the goldens run a few real blocks);
    // empty: all of it.
    std::vector<int> layers;
    // The schedule's times; the AdaLN tables are made for these at load.
    // times[0] is the clean time the caption, audio and references use.
    std::vector<float> times;
    // History bounds (frames): kept while the total is within `cache`,
    // the first `sink` frames always. -1: the task's (avatar 4 / 19,
    // editing 1 / 7).
    int sink = -1;
    int cache = -1;
    // The most frames a forward denoises (the history's buffers are made
    // at the cache plus this, once). -1: the task's (avatar 3, editing 1).
    int chunk_frames = -1;
    // EXPERT RESIDENCY. A MoE block's routed experts (fc1 + fc2: ~2.4 GB
    // at the release's shapes, 67 GB of the avatar model's 83) are held
    // for the first `resident_moe` MoE blocks -- read uncached (pread,
    // F_NOCACHE) into buffers of the model's own and admitted through the
    // session's wired pool, past which they stream -- and the rest STREAM
    // through two slots, each read issued under an earlier block's GPU
    // work. -1: every MoE block the pool admits held.
    int resident_moe = -1;
    // THE M5'S PATHS. `matrix_cores`: the W4A8 GEMMs on their matrix-core
    // twins (vidu_w4a8_nax.metal) where the GPU has them -- int8 x int8
    // into the same int32 sums, folded alike: BIT-IDENTICAL to the
    // simdgroup kernels (VPIPE_VIDU_NO_NAX=1 the A/B). The attention runs
    // the matrix cores' flash kernel there anyway (relayvsr::Ops). `sage`:
    // SageAttention's int8 on it -- 1 the QK, 2 the P*V too -- on the
    // calls past relayvsr::Ops' line of query rows (the video's, and
    // editing's source). Without matrix cores neither runs.
    bool matrix_cores = true;
    int sage = 0;
    // SOL-ATTN (shared/sol-attention.h) on the video's attention over
    // every key, from `sol.dense_layers` on (counted in the model's own
    // layer numbers) and where the keys make 16 blocks: whole key blocks
    // routed during the online softmax, the rest of each block stood in
    // for by its centroid. LOSSY. The CONDITIONING is an exact sink --
    // avatar's references, audio and caption, editing's source,
    // references and caption, laid out after the chunk so that they are
    // one run (`sink_*` here are ignored) -- and the history and the
    // chunk are routed. Its keys are written HEAD-MAJOR for the run
    // (every reader takes them by stride, so the dense calls are the same
    // arithmetic); with `sage`, its exact half takes SageAttention's
    // int8 through relayvsr::Ops' prologue. Editing's source over its
    // own keys and the other calls stay dense.
    sol::Config sol;
    // ...and by STEP, counted in a chunk's denoising order (the driver
    // steps Input::step from times.size() - 1 down, so a step's place is
    // times.size() - 1 - step): the first `sol_dense_steps` dense,
    // `sol_tau_steps` a step's tau (the last past the list; sol.tau when
    // empty).
    int sol_dense_steps = 0;
    std::vector<float> sol_tau_steps;
    // A COMMITTING forward (Input::commit) -- the one whose keys and
    // values every later chunk reads from the history -- dense unless
    // this is set: a routed commit leaves its error in the history, where
    // it compounds chunk after chunk.
    bool sol_route_commits = false;
    // A RANK of a split across hosts (vidu-s3-tp.h): its heads, the
    // feed-forward rows (Mini) or the release's ranks (Pro: whole ranks
    // of 4, its experts' slices of them) that follow, every partial sum
    // exchanged before the gated residual reads it. The router runs whole
    // on every rank. Inactive: the whole model.
    TpShare tp;
  };

  static std::unique_ptr<MetalViduS3Backbone>
  load(std::shared_ptr<WeightSet> ws, metal_compute::MetalCompute* mc,
       const Config& cfg, const Options& opt, std::string* err);
  ~MetalViduS3Backbone();
  MetalViduS3Backbone(const MetalViduS3Backbone&) = delete;
  MetalViduS3Backbone& operator=(const MetalViduS3Backbone&) = delete;

  const Config& config() const noexcept { return _cfg; }
  const Options& options() const noexcept { return _opt; }

  // A generation's state: the caption's and the references' keys and
  // values a block, and the committed history.
  struct Run {
    struct Block {
      metal_compute::SharedBuffer hk, hv, hak, hav;   // raw history
      metal_compute::SharedBuffer ck, cv;             // caption
      metal_compute::SharedBuffer rk, rv;             // references
      metal_compute::SharedBuffer sk, sv;             // source (editing)
    };
    std::vector<Block> blocks;
    struct Entry {
      int frames = 0;
      int audio = 0;
    };
    std::vector<Entry> entries;   // committed, oldest first
    int hist_frames = 0, hist_audio = 0;
    int hist_cap = 0, hista_cap = 0;   // rows the buffers hold
    int caption_tokens = 0;            // 0: none yet
    int ref_tokens = 0;
    bool refs_done = false;
    int grid_h = 0, grid_w = 0;
    int source_rows = 0;               // editing: the chunk's source keys
    int commits = 0;
  };
  std::unique_ptr<Run> begin() const;
  // The next forward reads its Input::caption again (Avatar's prompt
  // timeline: a new caption from the chunk on), or its Input::refs
  // again (Avatar's reference timeline). Editing's conditions are its
  // first forward's.
  static void new_caption(Run& run) noexcept { run.caption_tokens = 0; }
  static void new_references(Run& run) noexcept
  {
    run.refs_done = false;
    run.ref_tokens = 0;
  }

  struct Grid {
    int frames = 0, h = 0, w = 0;
    int tokens() const noexcept { return frames * h * w; }
  };
  struct Input {
    const float* video = nullptr;     // [C, frames, h, w]
    Grid grid;
    int step = 0;                     // index into Options::times
    const float* audio = nullptr;     // [dac + speech, tokens] (avatar)
    int audio_tokens = 0;
    // [tokens, text_dim]: read when the run has no caption yet.
    const float* caption = nullptr;
    int caption_tokens = 0;
    struct Ref {
      const float* lat = nullptr;     // [C, frames, h, w]
      Grid grid;
    };
    std::vector<Ref> refs;            // read on the run's first forward
    // Editing: the chunk's source frame(s) [C, frames, h, w] at the
    // video's grid, on the chunk's first evaluation (null on the second,
    // which attends the first's source keys).
    const float* source = nullptr;
    bool commit = false;
  };

  // The velocity [C, frames, h, w] (bf16 values in f32).
  bool forward(Run& run, const Input& in, std::vector<float>* velocity,
               std::string* err);

  // TEST SEAMS.
  // The MoE layers' picks, in the order the forwards call them (a call's
  // rows x top_k), taken from here instead of the router's top-k.
  void force_routes(std::vector<std::vector<int>> routes);
  // The AdaLN tables (f32): a block's x stream [times][4][hidden], c and a
  // [4][hidden] at times[0]; the final layer's 1 + scale [times][hidden].
  std::vector<float> mod_table(int block, char stream) const;
  std::vector<float> final_scale() const;
  // Bytes the model holds (its two expert slots included).
  std::uint64_t resident_bytes() const;
  // The MoE blocks whose experts stream, and the bytes a block's experts
  // take (a slot's size).
  int streamed_moe() const noexcept { return _moe_streamed; }
  int held_moe() const noexcept { return _moe_held; }
  std::uint64_t expert_block_bytes() const noexcept { return _expert_bytes; }
  // The same off a checkpoint's headers: a MoE block's experts, and what
  // a load holds beside them -- every other tensor as stored, the AdaLN
  // tables it builds at `times` schedule points (0: the task's schedule)
  // in place of the projections and the timestep MLP it reads and drops.
  // A RANK's share where `tp` is one (Options::tp).
  static std::uint64_t expert_block_bytes(const std::string& dir,
                                          const TpShare& tp = {});
  static std::uint64_t trunk_bytes(const std::string& dir, int times = 0,
                                   const TpShare& tp = {});
  // The MoE blocks a checkpoint holds (blocks 1..layers-1).
  static int moe_blocks(const std::string& dir);
  // The cut `tp` makes of the checkpoint in `dir` (cut_of at its heads,
  // whole release ranks on Pro). False, with `err`, where it does not
  // fit; an inactive share is the whole model.
  static bool cut_of(const std::string& dir, const TpShare& tp,
                     vidu_s3::TpCut* out, std::string* err);

  // WHAT A GENERATION HOLDS beside the weights: every block's history,
  // caption, reference and source keys and values, and the forward's
  // scratch at its widest -- off the checkpoint's headers, before a load.
  struct Dims;   // the headers' shapes the figure reads
  struct RunShape {
    int grid_h = 0, grid_w = 0;     // the latent grid
    int caption_tokens = 0;         // the longest caption
    int ref_tokens = 0;             // the widest reference set's tokens
  };
  static std::uint64_t run_bytes(const std::string& dir, const Config& cfg,
                                 const Options& opt, const RunShape& s);
  // The same for a loaded model (its layer subset, its options).
  std::uint64_t run_bytes(const RunShape& s) const;
  // What a run's buffers and the forward's scratch hold now.
  std::uint64_t run_held(const Run& run) const;
  // Makes the forward's scratch at its widest over a run of this shape
  // (a run's first forward does it at its own; ahead, a longer caption
  // later in the run grows nothing).
  void reserve_scratch(const RunShape& s);
  // Gives the forward's scratch back (a run's state is the run's).
  void release_scratch();
  // Scratch requests past a forward's reservation (0: the bound held).
  int scratch_regrowths() const noexcept;
  // TEST SEAMS: the W4A8 GEMMs run on the matrix cores since load, and
  // the attentions that ran int8 (`mode` 1 the QK, 2 the P*V too).
  long matrix_core_gemms() const noexcept;
  long int8_attentions(int mode) const noexcept;
  // Sol-Attn since load: the calls it took, those whose exact half ran
  // SageAttention's int8, and the key blocks they routed among and kept
  // exact (read after each forward's wait), in the exact kernel's key
  // blocks; `sink` the blocks the conditioning covers -- counted off the
  // call's layout, not its configuration, so that the sink must show up
  // in `kept` whatever the routing decides.
  struct SolStats {
    long calls = 0, sage = 0;
    long long kept = 0, total = 0, sink = 0;
  };
  SolStats sol_stats() const noexcept { return _sol_stats; }
  // THE FLOP METER: everything counted and flushed to it since load --
  // every W4A8 projection at 2 M N K (a routed expert at its pairs, a row
  // split at its slices' depth), the embeddings, router and head, and
  // each attention at 4 heads n kn 128; norms, rope and the combine not.
  // Credited to perf_flops as each command buffer retires -- and Sol's
  // routed attention on the first forward of a load, which the meter is
  // credited only at that forward's end (SolFlops::finish).
  std::uint64_t flops_counted() const noexcept
  {
    return _flops.flushed() + _sol_late;
  }

  // A RANK's clip (Options::tp): its exchanges on `ch` from `first_seq`,
  // the clip's `stop` polled while a peer is waited on; the refiner's
  // follow on the same channel from tp_seq(). end_tp_generation() lets
  // the channel go however the clip ended. A rank's forward fails
  // without one.
  bool begin_tp_generation(std::shared_ptr<TpChannel> ch,
                           std::function<bool()> stop,
                           std::uint64_t first_seq, std::string* err);
  void end_tp_generation();
  std::uint64_t tp_seq() const noexcept;
  long tp_exchanges() const noexcept;
  const vidu_s3::TpCut& tp_cut() const noexcept { return _cut; }

 private:
  MetalViduS3Backbone() = default;
  struct Block;
  struct Impl;
  Dims dims_() const;
  void reserve_(const RunShape& s, int frames);

  Config _cfg;
  Options _opt;
  std::shared_ptr<WeightSet> _ws;
  metal_compute::MetalCompute* _mc = nullptr;
  std::unique_ptr<relayvsr::Ops> _ops;
  std::unique_ptr<Impl> _p;
  std::vector<std::unique_ptr<Block>> _blocks;
  std::vector<std::vector<int>> _forced;
  std::size_t _forced_next = 0;
  int _moe_held = 0, _moe_streamed = 0;
  GpuFlopsTally _flops;
  std::uint64_t _expert_bytes = 0;
  std::unique_ptr<MetalSolAttention> _sol;
  SolFlops _sol_flops;
  std::uint64_t _sol_late = 0;    // credited by _sol_flops.finish()
  SolStats _sol_stats;
  vidu_s3::TpCut _cut;
  std::unique_ptr<vidu_s3::TpLink> _tp;
};

}  // namespace genai
}  // namespace vpipe

#endif
