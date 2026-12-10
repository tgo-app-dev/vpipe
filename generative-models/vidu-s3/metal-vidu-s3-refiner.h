#ifndef VPIPE_GENERATIVE_MODELS_VIDU_S3_METAL_VIDU_S3_REFINER_H
#define VPIPE_GENERATIVE_MODELS_VIDU_S3_METAL_VIDU_S3_REFINER_H

// INTERNAL to generative-models/: not installed, not exported.

#include "apple-silicon/metal-compute/command-stream.h"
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
class MetalLlamaWeights;
class MetalSolAttention;   // generative-models/shared/metal-sol-attention.h

namespace relayvsr {
class Ops;
}

namespace vidu_s3 {

// A refiner's config.json (GensPI/Vidu-S3, refiner/{avatar,editing}/
// quantized).
struct RefinerConfig {
  std::string task = "avatar";       // "avatar" | "editing"
  int hidden = 4096;
  int heads = 32;
  int head_dim = 128;
  int layers = 24;
  int ffn = 10880;
  int video_ch = 48;
  int dac_ch = 64;                   // avatar: its audio's channels
  int up_ch = 256;                   // the latent upscaler's width
  int up_blocks = 4;
  double rope_interp = 1.0;          // the audio's temporal positions
  std::string gemm_backend;          // "int8"
  bool avatar() const noexcept { return task == "avatar"; }
};

bool refiner_config_from_dir(const std::string& dir, RefinerConfig* cfg,
                             std::string* err);

// An int8 projection (W8A8): weights int8 [N, K], an f32 scale per (row,
// group of g inputs) -- [N, K / g].
struct Int8Linear {
  int n = 0, k = 0, g = 0;
  metal_compute::SharedBuffer w, ws;
  bool valid() const noexcept { return n > 0; }
  std::uint64_t bytes() const noexcept
  {
    return w.byte_size() + ws.byte_size();
  }
};

// Reads `<nm>.weight` (I8 [N, K]) and `<nm>.weight_scale` (F32 [N, K /
// g], g 64 or 128), the scales GROUP-MAJOR ([K / g, N], a derived entry)
// where `group_major` -- the matrix-core GEMM's layout. The refiner's and
// Mini's backbone's projections.
bool load_int8_linear(WeightSet& ws, metal_compute::MetalCompute* mc,
                      const std::string& nm, bool group_major,
                      Int8Linear* out, std::string* err);
// A RANK's share of one (vidu-s3-tp.h: tp_slice): its output rows and
// input columns (whole groups), the scales cut alike, held by the model
// (never the set's cache).
bool load_int8_linear_cut(WeightSet& ws, metal_compute::MetalCompute* mc,
                          const std::string& nm, bool group_major,
                          const TpSlice& sl, Int8Linear* out,
                          std::string* err);
// What a load of `nm` holds off its headers: its share under `c` (by
// its role, tp_role_of), whole otherwise.
std::uint64_t int8_linear_cut_bytes(const MetalLlamaWeights& src,
                                    const std::string& nm, const TpCut& c);
// The input group of the fc2 a feed-forward's projection `nm` (its fc1
// or fc2) belongs to -- the unit both are cut at.
int int8_fc2_group(const MetalLlamaWeights& src, const std::string& nm);

}  // namespace vidu_s3

// Vidu-S3 Pro's REFINER (GensPI/Vidu-S3 refiner/{avatar,editing}; read from
// the release's models/dense_refiner.py and modules/refiner.py as data):
// the 2x super-resolution stage after the backbone. A window of low-
// resolution latents [48, T, h, w] is enlarged by a LATENT UPSCALER (f32:
// Conv3d 48 -> 256, GroupNorm(32), four residual blocks, a per-frame
// Conv2d to 1024 and pixel_shuffle(2), four more blocks, Conv3d to 48 plus
// the input's bilinear enlargement) and refined in ONE step: the first
// `prefix` frames replaced by the high-resolution reference, the rest
// mixed half and half with noise, and the velocity of a 24-block dense DiT
// at 4096 (32 heads x 128) taken off half of it: out = state - 0.5 v.
//
// The DiT: AdaLN with scale and tanh gate only (no shift) on a non-affine
// RMSNorm, at TWO times -- frames before the selector's frame take t = 0's
// tables, the rest t = 0.5's; Avatar's audio stream (DAC features, its own
// projections) at t = 0 and attending jointly with the video; every
// projection int8 W8A8 groupwise (g 64, fc1 g 128), the SwiGLU's hidden
// quantized at g 64. The release rounds to bf16 after each step; this port
// holds its f32 arithmetic, rounding once where it rounds several times.
class MetalViduS3Refiner {
 public:
  using Config = vidu_s3::RefinerConfig;

  struct Options {
    // A SUBSET of the stack, in order (the goldens run a few real blocks);
    // empty: all of it.
    std::vector<int> layers;
    // THE M5'S PATHS, as the backbone's (MetalViduS3Backbone::Options):
    // the W8A8 GEMMs on their matrix-core twins, BIT-IDENTICAL
    // (VPIPE_VIDU_NO_NAX=1 the A/B); SageAttention's int8 on the joint
    // attention, 1 the QK, 2 the P*V too. Without matrix cores neither.
    bool matrix_cores = true;
    int sage = 0;
    // SOL-ATTN on the joint attention (every GPU): the VIDEO's queries
    // routed over every key, the audio's attended dense; the audio's keys
    // the exact sink, and with `sol_exact_reference` the window's clean
    // frames too (those before Input::sel: the reference picture or the
    // previous window's last frame). Its keys and the video's queries are
    // then HEAD-MAJOR, the audio's keys ahead of the video's. A layer
    // under sol.dense_layers, or a window of fewer than 16 key blocks,
    // runs dense over that layout. Sage's int8 on the exact half where
    // the dense call would take it.
    sol::Config sol;
    bool sol_exact_reference = false;
    // A RANK of a split across hosts (vidu-s3-tp.h): its heads and the
    // feed-forward rows that follow them, every block's four projections
    // cut to them, the out projection's and fc2's partials exchanged.
    // Inactive: the whole model.
    TpShare tp;
  };

  static std::unique_ptr<MetalViduS3Refiner>
  load(std::shared_ptr<WeightSet> ws, metal_compute::MetalCompute* mc,
       const Config& cfg, const Options& opt, std::string* err);
  ~MetalViduS3Refiner();
  MetalViduS3Refiner(const MetalViduS3Refiner&) = delete;
  MetalViduS3Refiner& operator=(const MetalViduS3Refiner&) = delete;

  const Config& config() const noexcept { return _cfg; }

  // The latent upscaler alone: lr [C, T, h, w] -> [C, T, 2h, 2w] f32.
  bool upscale(const float* lr, int T, int h, int w,
               std::vector<float>* out, std::string* err);

  // ONE REFINE STEP (dense_refiner.py infer): lr [C, T, h, w]; ref [C, 1,
  // 2h, 2w] replacing the first frame when `prefix` is 1; noise [C, T -
  // prefix, 2h, 2w]; audio [dac, audio_tokens] (avatar); frames from `sel`
  // on take the t = 0.5 tables. out [C, T, 2h, 2w] f32.
  struct Input {
    const float* lr = nullptr;
    int T = 0, h = 0, w = 0;
    int prefix = 0;
    const float* ref = nullptr;
    const float* noise = nullptr;
    const float* audio = nullptr;
    int audio_tokens = 0;
    int sel = 1;
  };
  bool refine(const Input& in, std::vector<float>* out, std::string* err);

  // TEST SEAM: the DiT's velocity [C, T, H, W] (bf16 values in f32) from a
  // state [C, T, H, W] f32 (rounded to bf16 as the release reads it).
  bool velocity(const float* state, int T, int H, int W,
                const float* audio, int audio_tokens, int sel,
                std::vector<float>* vel, std::string* err);

  // TEST SEAMS: the AdaLN tables (f32): a block's video stream [2][4]
  // [hidden] at t = 0 and 0.5, audio [4][hidden] at t = 0; the final
  // layer's 1 + scale [2][hidden].
  std::vector<float> mod_table(int block, char stream) const;
  std::vector<float> final_scale() const;
  // Bytes the model holds (weights and tables; not its scratch).
  std::uint64_t resident_bytes() const;
  // Bytes its scratch holds now.
  std::uint64_t scratch_bytes() const;
  // What a refine pass over an h x w low-resolution grid holds at most
  // (its widest window), and that scratch made ahead -- a refine then
  // grows nothing; release_scratch() gives it back.
  // `sage`: Options::sage as the load runs it (its int8 operands);
  // `sol`: Options::sol (what Sol-Attn's lends leave it to make).
  // `cut`: a rank's (vidu_s3::cut_of), its exchanges' buffers in.
  static std::uint64_t run_bytes(const Config& cfg, int h, int w,
                                 int sage = 0,
                                 const sol::Config& sol = sol::Config{},
                                 const vidu_s3::TpCut& cut = {});
  // What a load of `dir` holds (resident_bytes()), off its headers: a
  // rank's share of every block's projections where `cut` is active.
  static std::uint64_t weight_bytes(const std::string& dir,
                                    const Config& cfg,
                                    const vidu_s3::TpCut& cut = {});
  void reserve_scratch(int h, int w);
  void release_scratch();
  int scratch_regrowths() const noexcept;
  // TEST SEAMS: the W8A8 GEMMs run on the matrix cores since load, the
  // attentions that ran int8 (`mode` 1 the QK, 2 the P*V too), and the
  // options as the load runs them.
  long matrix_core_gemms() const noexcept;
  long int8_attentions(int mode) const noexcept;
  const Options& options() const noexcept { return _opt; }
  // TEST SEAM: Sol-Attn's calls since load (and those with Sage's int8
  // on the exact half), the key blocks they kept exact, the blocks in
  // all, and the blocks the exact sink made so.
  struct SolStats {
    long calls = 0, sage = 0;
    long long kept = 0, total = 0, sink = 0;
  };
  SolStats sol_stats() const noexcept { return _sol_stats; }
  // THE FLOP METER: everything counted and flushed since load -- the
  // W8A8 GEMMs, the embeddings and head at 2 M N K, the joint attention
  // at 4 heads L^2 128, the upscaler's convs at their live temporal taps
  // (2 outputs cout taps cin); credited to perf_flops at each retire --
  // and Sol's routed attention at the previous forward's kept share, the
  // first forward's credited at its end (SolFlops::finish).
  std::uint64_t flops_counted() const noexcept
  {
    return _flops.flushed() + _sol_late;
  }

  // A RANK's clip (Options::tp): its exchanges on `ch`, from `first_seq`
  // (where the backbone's ended: one channel a clip), the run's `stop`
  // polled while a peer is waited on. end_tp_generation() lets the
  // channel go however the clip ended. A rank's refine fails without one.
  bool begin_tp_generation(std::shared_ptr<TpChannel> ch,
                           std::function<bool()> stop,
                           std::uint64_t first_seq, std::string* err);
  void end_tp_generation();
  std::uint64_t tp_seq() const noexcept;
  long tp_exchanges() const noexcept;
  const vidu_s3::TpCut& tp_cut() const noexcept { return _cut; }

  struct Impl;   // opaque (the .cc's loaders read its parts)

 private:
  MetalViduS3Refiner() = default;
  struct Block;
  struct Rows;
  bool run_upscaler_(const float* lr, int T, int h, int w,
                     std::string* err);
  bool transformer_(const Rows& r, std::string* err);

  Config _cfg;
  Options _opt;
  std::shared_ptr<WeightSet> _ws;
  metal_compute::MetalCompute* _mc = nullptr;
  std::unique_ptr<relayvsr::Ops> _ops;
  std::unique_ptr<Impl> _p;
  std::vector<std::unique_ptr<Block>> _blocks;
  GpuFlopsTally _flops;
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
