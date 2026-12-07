#ifndef VPIPE_GENERATIVE_MODELS_KANDINSKY_SR_METAL_KANDINSKY_SR_DIT_H
#define VPIPE_GENERATIVE_MODELS_KANDINSKY_SR_METAL_KANDINSKY_SR_DIT_H

#include "apple-silicon/metal-compute/command-stream.h"
#include "apple-silicon/metal-compute/metal-compute.h"
#include "apple-silicon/metal-compute/shared-buffer.h"
#include "generative-models/shared/dit-flops.h"
#include "generative-models/shared/fp8-layout.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace vpipe {
namespace genai {

class AneFeedForward;   // generative-models/shared/ane-ffn.h
class WeightSet;   // generative-models/weight-set.h

namespace relayvsr {
class Ops;
}

// Kandinsky ImageSR 2.0's transformer (kandinskylab/Kandinsky-ImageSR-2.0,
// transformer/, KandinskyImageSRBakedTransformer3DModel; MIT): a Kandinsky
// 5 visual DiT of 50 blocks at 2560 (20 heads x 128), retrained into a
// ONE-STEP image restorer over the FLUX.1 VAE's 16-channel latent.
//
// "BAKED": the bundle drops the text encoder, the time embedding and every
// cross-attention. With the text fixed at four zero tokens and only 26
// timesteps used, what they produced ships as tables -- a block's
// modulation (shift, scale, gate for the attention and the feed-forward,
// bf16), the cross-attention's whole output (one f32 vector a timestep,
// since a fixed context gives every token the same), and the out layer's
// time embedding (f32). So a block is: LayerNorm (no affine) modulated,
// self-attention (biased q / k / v / out, per-head RMSNorm on q and k with
// float32's epsilon, 3-D RoPE on adjacent pairs -- 16 time, 24 row, 24
// column pairs, the time at 0), the gated residual, the cross bias, then
// the modulated LayerNorm, an unbiased 10240 GELU (exact) feed-forward and
// its gated residual. The residual stream is bf16 between ops, as the
// reference's autocast run keeps it.
//
// One forward is ONE TILE of baked_latent_size (128) latent cells -- 4096
// tokens -- and its one step: x0 = lq - t v, where lq is the tile's latent
// (the VAE's posterior mean times its scaling factor, NO shift) and t the
// baked timestep. The reference refuses other tile sizes and so does this.
//
// Runs bf16 on relayvsr::Ops: the GEMMs (steel; matmul2d on matrix cores,
// the bias in the epilogue), the int8 tiers of the block projections and
// SageAttention there; the attention through Ops::cross_attention (dense,
// token-major, head dim 128).
class MetalKandinskySrDit {
 public:
  struct Config {
    int dim       = 2560;
    int ffn       = 10240;
    int blocks    = 50;
    int head_dim  = 128;
    int heads     = 20;
    int axes[3]   = {32, 48, 48};   // rotary dims: time, row, column
    int in_ch     = 16;
    int out_ch    = 16;
    int time_dim  = 512;
    int tile      = 128;            // baked_latent_size, latent cells
    float ln_eps  = 1e-5f;          // nn.LayerNorm's default
    std::vector<float> timesteps;   // baked_timesteps
    // The file stores its block projections as ComfyUI's int8 (ConvRot):
    // what the weights' figures book (load() reads it off the file).
    bool int8     = false;

    // ACCELERATION, the stage's to set (none is in the file).
    //
    // The int8 tier of the 50 blocks' six projections (q, k, v, out, the
    // feed-forward's two), as relayvsr::effective_i8_tier answers it: -1
    // off, 0 accurate, 1 fast, 2 token, 3 token_plain. From fast up the
    // projections are HELD in the int8 layout. The embedding and the head
    // stay bf16. load() records the tier it runs.
    int  i8_tier   = -1;
    bool autotune  = true;
    // SageAttention on the matrix cores: the self-attention's QK in int8,
    // with `sage_pv8` its P*V too. The stage sets them only where there are
    // matrix cores.
    bool sage_attn = false;
    bool sage_pv8  = false;
    // THE NEURAL ENGINE (shared/ane-ffn.h), for an M4-class Mac: each
    // block's feed-forward (`ane_ffn`: one GELU module, the EXACT GELU the
    // model was trained with, no biases) and its q / k / v (`ane_qkv`, with
    // ane_ffn: one matmul module, q, k and v stacked into its slot, their
    // biases added on the GPU over the ANE's rows) split by rows with the
    // GPU, the ANE taking the tail. `ane_rows` the ANE's share, <= 0
    // balanced from the two engines' measured times. `ane_int8` runs the
    // q / k / v module in int8 (W8A8; `ane_int8_plain` unrotated) -- the
    // GELU module has no int8 form and keeps fp16. A projection an int8
    // GPU tier holds (fast and up) keeps the GPU.
    bool  ane_ffn        = false;
    bool  ane_qkv        = false;
    float ane_rows       = 0.0f;
    bool  ane_int8       = false;
    bool  ane_int8_plain = false;
    int sage_mode() const noexcept
    {
      return sage_attn ? (sage_pv8 ? 2 : 1) : 0;
    }
    int tokens() const noexcept { return (tile / 2) * (tile / 2); }
  };

  // The architecture off transformer/config.json, checked against what
  // this port implements: a config naming anything else (a non-baked
  // transformer, visual conditioning, sparse attention, another patch) is
  // refused by name rather than run.
  static bool config_from_dir(const std::string& transformer_dir,
                              Config* out, std::string* err);

  static std::unique_ptr<MetalKandinskySrDit>
  load(std::shared_ptr<WeightSet> ws, metal_compute::MetalCompute* mc,
       const Config& cfg, std::string* err);

  ~MetalKandinskySrDit();

  // The index of the baked timestep `t` (within 1e-6, as the reference
  // matches it), -1 for one the bundle does not carry.
  int timestep_index(float t) const;

  // ONE TILE. `lq` f32 [in_ch, tile, tile] (channel-first). Writes x0 = lq
  // - t v as f32 into `x0` and as f16 into `x0h` (what the VAE decodes),
  // each allocated when empty or too small. `t_index` names the baked
  // timestep. `after_block(done, total)`, when set, is called with done =
  // 1 .. total in turn, each once that many blocks' GPU work has finished
  // (a block late: the next one is queued first; the last with the head);
  // false abandons the tile (false returned with no error), every buffer
  // waited for.
  bool forward(const metal_compute::SharedBuffer& lq, int t_index,
               metal_compute::SharedBuffer* x0,
               metal_compute::SharedBuffer* x0h, std::string* err,
               const std::function<bool(int, int)>& after_block = {});

  // One forward's working set (the activations, the modulation in f32,
  // the int8 context's and SageAttention's scratch), and what a load
  // holds, off the config: every block's weights -- the six projections
  // at cfg.i8_tier's layout -- and its tables, the embedding and the head,
  // and the rotary tables it builds.
  static std::uint64_t scratch_bytes(const Config& cfg);
  static std::uint64_t weight_bytes(const Config& cfg);
  // ...and what THIS load holds: weight_bytes' figure with each projection
  // at the layout it took.
  std::uint64_t held_bytes() const;
  // THE NEURAL ENGINE'S MODULES. Whether the tier can take the
  // feed-forward / the q, k, v at cfg.i8_tier (not where an int8 tier holds
  // them, which the staging cannot read); what the modules hold at the
  // chunk a forward builds them at -- a CoreML claim's unit, both modules
  // as one -- and what the modules built hold (0 without one).
  static bool ane_stages(const Config& cfg);
  static bool ane_qkv_stages(const Config& cfg);
  static std::uint64_t ane_runtime_bytes(const Config& cfg);
  std::uint64_t ane_held_bytes() const;
  // Whether the tier was tried (at the first forward with it asked) and
  // whether each module was built; the rows the ANE took in the last
  // forward, summed over its blocks.
  bool ane_attempted() const noexcept { return _ane_tried; }
  bool ane_armed() const noexcept { return _ane != nullptr; }
  bool ane_qkv_armed() const noexcept { return _ane_qkv != nullptr; }
  long ane_rows() const noexcept { return _ane_rows; }
  long ane_qkv_rows() const noexcept { return _ane_qkv_rows; }

  const Config& config() const noexcept { return _cfg; }
  bool uses_matrix_cores() const noexcept;
  bool attention_on_matrix_cores() const noexcept;
  // What the last forward ran: GEMMs on the int8 route and densely.
  long i8_gemms() const noexcept { return _i8_gemms; }
  long dense_gemms() const noexcept { return _dense_gemms; }

  // The GPU arithmetic forward() credits to the achieved-FLOP/s meter
  // (common/perf-flops.h): every GEMM the GPU runs -- the rows the ANE
  // took are its own to credit -- and the self-attention, counted as
  // encoded, credited as each command buffer retires. The elementwise
  // ops and the int8 tiers' quantizers are not counted.
  const GpuFlopsTally& gpu_flops() const noexcept { return _flops; }
  // What one forward credits with every row on the GPU, off the config.
  static std::uint64_t forward_flops(const Config& cfg);

  // TEST SEAM: the residual stream after block 0 of the last forward, f32.
  void keep_debug(bool on) noexcept { _keep_debug = on; }
  const std::vector<float>& debug_block0() const noexcept
  {
    return _dbg_blk0;
  }

 private:
  MetalKandinskySrDit() = default;
  struct Block;
  struct Scratch;
  bool ensure_scratch_(std::string* err);
  // The modulation of every block and the head at timestep `ti`, in f32.
  void set_timestep_(int ti);
  // The ANE tier, built at the first forward; per block, whether a
  // module can take it, and its staging.
  int ane_chunk_() const;
  bool ane_setup_();
  bool ane_ffn_eligible_(int bi) const;
  bool ane_qkv_eligible_(int bi) const;
  void ane_ffn_stage_(int bi);
  void ane_qkv_stage_(int bi);
  // Wait for whatever either module has in flight (an early exit).
  void ane_join_();

  Config _cfg{};
  metal_compute::MetalCompute* _mc = nullptr;
  std::shared_ptr<WeightSet> _ws;
  std::unique_ptr<relayvsr::Ops> _ops;
  std::vector<Block> _blocks;
  std::unique_ptr<Scratch> _sc;
  metal_compute::CommandStream _stream;
  bool _have_stream = false;
  fp8::Layout _f8;

  metal_compute::ComputeLibrary _lib_ksr, _lib_elt;
  metal_compute::ComputeFunction _fn_patch, _fn_qk, _fn_bias, _fn_x0,
      _fn_gelu, _fn_bias_rows;

  std::unique_ptr<AneFeedForward> _ane, _ane_qkv;
  bool _ane_tried = false;
  long _ane_rows = 0, _ane_qkv_rows = 0;

  // The embedding and the head (bf16), the head's modulation at every
  // timestep (f32 [timesteps, 2, dim]: shift, then scale -- what the
  // reference's autocast computes from the time-embedding table), the
  // rotary tables (f32 [tokens, 64]).
  metal_compute::SharedBuffer _embed_w, _embed_b, _head_w, _head_b;
  std::vector<float> _head_mod;
  metal_compute::SharedBuffer _rope_cos, _rope_sin;
  int _mod_t = -1;   // the timestep the f32 modulation holds

  long _i8_gemms = 0, _dense_gemms = 0;
  GpuFlopsTally _flops;
  bool _keep_debug = false;
  std::vector<float> _dbg_blk0;
};

}  // namespace genai
}  // namespace vpipe

#endif
