#ifndef VPIPE_GENERATIVE_MODELS_SEEDVR2_METAL_SEEDVR2_DIT_H
#define VPIPE_GENERATIVE_MODELS_SEEDVR2_METAL_SEEDVR2_DIT_H

#include "apple-silicon/metal-compute/command-stream.h"
#include "apple-silicon/metal-compute/metal-compute.h"
#include "apple-silicon/metal-compute/shared-buffer.h"
#include "generative-models/seedvr2/seedvr2-windows.h"
#include "generative-models/shared/dit-flops.h"
#include "generative-models/shared/fp8-layout.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace vpipe {
namespace genai {

class AneFeedForward;      // generative-models/shared/ane-ffn.h
class MetalLlamaWeights;   // generative-models/llama3/metal-llama-weights.h
class MetalSageAttention;  // generative-models/shared/metal-sage-attention.h
class WeightSet;           // generative-models/weight-set.h

namespace relayvsr {
class Ops;
struct Proj;
}  // namespace relayvsr

// SeedVR2's transformer (ByteDance-Seed/SeedVR2-3B / -7B, Apache-2.0, as
// Comfy-Org/SeedVR2 repackages it: one diffusion_models/*.safetensors with
// the text embedding inside). A one-step video restorer: the noise and the
// VAE latent of the (already resized) low-quality clip, concatenated with a
// mask channel of ones, go in; the flow velocity comes out, and one Euler
// step from sigma 1 is x0 = noise - v.
//
// The NaDiT, as ComfyUI's comfy/ldm/seedvr/model.py runs it (read as data):
// patch (1, 2, 2) rows of 33 channels; a 58-token text (the file's
// `positive_conditioning`, [58, 5120], through txt_in); a timestep MLP to
// the AdaSingle modulation (6 x dim: shift, scale, gate for attention and
// feed-forward; x * (A + B) + (A + B), not 1 + scale); blocks of
// RMSNorm (no affine) -> modulation -> q|k|v -> per-head RMSNorm ->
// rotary -> WINDOW attention -> out -> gate -> residual, then the same for
// the feed-forward. The 3B: 32 blocks at 2560 (20 heads), SwiGLU without
// biases, text and video sharing their weights from block 10 on ("all"),
// the last block's text never modulated (vid-only), an output RMSNorm +
// modulation; the rotary is the "mm" one -- integer positions, theta 1e4,
// 21 frequencies an axis, the video's time offset by the text length, the
// text at (l, l, l). The 7B: 36 blocks at 3072 (24 heads), a GELU-tanh MLP
// with biases, separate weights everywhere, no output norm; its rotary
// turns the video only, at linspace(-1, 1) positions over each window's
// extent (frequencies linspace(1, 128, 10) pi).
//
// THE WINDOW ATTENTION (seedvr2-windows.h): every layer partitions the
// video token grid into windows -- (4, 3, 3) scaled to a 45 x 80 token
// area, alternately plain and shifted by half a window -- and each window
// attends ITS video tokens and the WHOLE text, the rotary positions local
// to the window; a text token's output is the mean of its outputs over the
// windows. Here every window is one segment of a packed sequence, padded to
// whole tiles, and the block-sparse steel / NAX attention visits each query
// tile's own segment (the padding keys masked).
//
// Runs bf16 on relayvsr::Ops (steel GEMMs; matmul2d with the bias in the
// epilogue on matrix cores; ComfyUI's int8 ConvRot block projections kept as
// stored; the int8 tiers). The timestep MLP runs once a timestep on the
// host in f32.
class MetalSeedVr2Dit {
 public:
  struct Config {
    int dim       = 2560;
    int heads     = 20;
    int head_dim  = 128;
    int blocks    = 32;
    int mm_layers = 10;        // blocks below this keep separate weights
    int ffn       = 6912;
    bool swiglu   = true;      // 3B: SwiGLU, no biases; 7B: GELU-tanh
    bool out_norm = true;      // 3B: vid_out_norm + vid_out_ada
    bool pixel_rope = false;   // 7B: the video-only pixel rotary
    int text_dim  = 5120;
    int text_len  = 58;        // positive_conditioning's rows
    float eps     = 1e-5f;
    // The file stores its block projections as ComfyUI's int8 (load()
    // reads it off the file).
    bool int8     = false;
    // ACCELERATION, the stage's to set: the int8 tier of the blocks'
    // projections (relayvsr::effective_i8_tier: -1 off, 0 accurate, 1
    // fast, 2 token, 3 token_plain; held from fast up), and SageAttention
    // on the matrix cores (QK in int8, with sage_pv8 P*V too).
    int  i8_tier   = -1;
    bool autotune  = true;
    bool sage_attn = false;
    bool sage_pv8  = false;
    // BLOCK STREAMING: the first `resident_blocks` of the run held, the
    // rest read through two slots refilled in place by pread, the next
    // block's read issued under the current one's GPU work
    // (shared/block-slots.h). -1: every block held. A streamed slot keeps
    // the file's own bytes (bf16, or ComfyUI's int8 codes and their row
    // scales) and, on a tier that holds its own int8 layout, that layout
    // rebuilt after each refill -- so a streamed block runs exactly the
    // resident one's arithmetic. VPIPE_SEEDVR2_NO_SLOTS reads per block
    // instead (the A/B).
    int resident_blocks = -1;
    // THE NEURAL ENGINE (shared/ane-ffn.h), for an M4-class Mac: each
    // block's VIDEO feed-forward (`ane_ffn`: the 3B's SwiGLU, the 7B's
    // GELU-tanh with its biases) and its q|k|v (`ane_qkv`, with ane_ffn:
    // one matmul module) split by rows with the GPU, the ANE taking the
    // tail. The text's 58 rows keep the GPU. `ane_rows` the ANE's share,
    // <= 0 balanced from the two engines' measured times; `ane_int8` runs
    // the q|k|v module in int8 (W8A8; `ane_int8_plain` unrotated). A
    // projection an int8 tier holds keeps the GPU.
    bool  ane_ffn        = false;
    bool  ane_qkv        = false;
    float ane_rows       = 0.0f;
    bool  ane_int8       = false;
    bool  ane_int8_plain = false;
    // TEST SEAM: load and run only these blocks, in this order, each at
    // its own index (its window kind, shared weights, last-block rule).
    std::vector<int> only_blocks;
    int sage_mode() const noexcept
    {
      return sage_attn ? (sage_pv8 ? 2 : 1) : 0;
    }
  };

  // The architecture off the tensors (3B / 7B), checked: anything else is
  // refused by name.
  static bool config_from_weights(const MetalLlamaWeights& w, Config* out,
                                  std::string* err);

  static std::unique_ptr<MetalSeedVr2Dit>
  load(std::shared_ptr<WeightSet> ws, metal_compute::MetalCompute* mc,
       const Config& cfg, std::string* err);
  ~MetalSeedVr2Dit();

  // A latent grid: T frames, H x W cells (both even).
  struct Grid {
    int t = 1, h = 2, w = 2;
    long long cells() const noexcept { return (long long)t * h * w; }
    int tokens() const noexcept { return t * (h / 2) * (w / 2); }
  };

  // ONE FORWARD. `noise`, `cond` f32 [16, T, H, W] (the condition: the
  // VAE latent times its scaling factor). Writes the velocity -- or, with
  // `x0`, the step noise - sigma v -- as f32 [16, T, H, W] into `out`
  // (allocated when empty or small). `timestep` is sigma x 1000.
  // `after_block(done, total)`, when set, is called once each block's GPU
  // work has finished; false abandons the forward (false, no error).
  bool forward(const metal_compute::SharedBuffer& noise,
               const metal_compute::SharedBuffer& cond, const Grid& g,
               float timestep, bool x0, metal_compute::SharedBuffer* out,
               std::string* err,
               const std::function<bool(int, int)>& after_block = {});

  // One forward's working set at a grid (activations, the packed
  // attention, the tables, the int8 context's and SageAttention's
  // scratch), and what a load holds off the config.
  static std::uint64_t scratch_bytes(const Config& cfg, const Grid& g);
  // What a load holds: the trunk (the model-level linears, the text, the
  // tables), the resident blocks, and -- streaming -- the slot pair.
  static std::uint64_t weight_bytes(const Config& cfg);
  // ...its parts: the trunk; block `i` as a resident load holds it; one
  // streamed slot (the widest block's file bytes, and its held int8 layout
  // where the tier holds one); and the floor, the trunk + a slot pair.
  static std::uint64_t trunk_bytes(const Config& cfg);
  static std::uint64_t block_bytes(const Config& cfg, int i);
  static std::uint64_t slot_bytes(const Config& cfg);
  static std::uint64_t floor_bytes(const Config& cfg);
  // The ANE's modules for a forward of `tokens` video rows, as CoreML holds
  // them (0 where the config builds none), and what the modules this load
  // built hold.
  static std::uint64_t ane_runtime_bytes(const Config& cfg, int tokens);
  std::uint64_t ane_held_bytes() const;
  bool ane_attempted() const noexcept { return _ane_tried; }
  bool ane_armed() const noexcept { return _ane != nullptr; }
  bool ane_qkv_armed() const noexcept { return _ane_qkv != nullptr; }
  // The video rows the ANE took in the last forward, per module.
  long ane_rows() const noexcept { return _ane_rows; }
  long ane_qkv_rows() const noexcept { return _ane_qkv_rows; }
  // Streaming: whether blocks stream, the blocks held, the reads the last
  // forward found already done, and the slot rebuilds across the 3B's
  // separate / shared boundary.
  bool streams() const noexcept { return _streaming != nullptr; }
  // The blocks held now: the load's own and those residency kept since.
  int resident_blocks() const noexcept;
  // BLOCK RESIDENCY on a streaming load (shared/block-residency.h): a
  // streamed block is KEPT after its forward where the box has room for
  // it -- measured (admission against the budget, the wired pool, a page
  // walk of what was kept), never predicted -- so a roomy box ends up
  // holding the whole stack after one forward and a tight one what it
  // will really hold. Growth stays off until a reserve is set (0 is an
  // answer; never setting one is not): the room the rest of the run still
  // needs beside the DiT. `forwards` sizes the first forward's probe (one
  // forward keeps nothing worth its copy). A kept block holds what a
  // resident load holds (a held int8 layout without its source), so it
  // runs exactly the streamed and the resident arithmetic.
  void set_residency_reserve(std::size_t bytes);
  void set_residency_schedule(int forwards);
  // Blocks kept by residency, and their bytes.
  int kept_blocks() const noexcept;
  std::uint64_t kept_block_bytes() const noexcept;
  // The last forward's blocks kept under the NEXT block's GPU work (out of
  // their slot into a spare at the wait, copied out after the next commit),
  // and streamed blocks whose q|k|v the ANE staged ahead of their turn.
  int deferred_keeps() const noexcept;
  int ane_staged_ahead() const noexcept;
  // Every block resident: the slot pair given back (between forwards).
  std::uint64_t release_idle_slots();
  // Give back at least `bytes` of kept blocks (the last first).
  std::uint64_t release_kept_blocks(std::uint64_t bytes);
  int prefetch_hits() const noexcept;
  int slot_relayouts() const noexcept;
  // What this load holds (each projection at the layout it took).
  std::uint64_t held_bytes() const;
  // What the load itself holds for a moment past held_bytes: the widest
  // tensor read and converted beside the model.
  static std::uint64_t load_transient_bytes(const Config& cfg);

  const Config& config() const noexcept { return _cfg; }
  // A block's weights (opaque outside the .cc).
  struct Block;
  bool uses_matrix_cores() const noexcept;
  bool attention_on_matrix_cores() const noexcept { return _nax; }
  long i8_gemms() const noexcept { return _i8_gemms; }
  long dense_gemms() const noexcept { return _dense_gemms; }
  long sage_attentions() const noexcept { return _n_sage; }
  const GpuFlopsTally& gpu_flops() const noexcept { return _flops; }

  // TEST SEAM: keep the video residual (f32 [tokens, dim]) after each
  // block of the next forward.
  void keep_taps(bool on) noexcept { _keep_taps = on; }
  const std::vector<std::vector<float>>& taps() const noexcept
  {
    return _taps;
  }

 private:
  MetalSeedVr2Dit() = default;
  struct Scratch;
  struct Layout;
  struct Streaming;
  void configure_streaming_();
  bool build_slot_(int i, Block& b);
  bool post_refill_(Block& b);
  void residency_begin_();
  bool keep_block_(int bpos, const Block& ran);
  void keep_held_(int bpos, std::size_t nb);
  void keep_finish_();
  bool clone_block_(const Block& src, Block& dst, bool copy,
                    bool kept = false) const;
  std::size_t wire_block_(Block& b, bool on);
  std::size_t evict_tail_block_();
  void kept_pages_(std::size_t* examined, std::size_t* incore,
                   std::size_t* paged_out) const;
  bool ane_setup_(int tokens);
  bool ane_ffn_eligible_(const Block& b) const;
  bool ane_qkv_eligible_(const Block& b) const;
  void ane_ffn_stage_(int bi, const Block& b);
  void ane_qkv_stage_(int bi, const Block& b);
  void ane_join_();
  bool ensure_scratch_(const Grid& g, std::string* err);
  bool set_timestep_(float t, std::string* err);
  bool load_sage_(std::string* err);

  Config _cfg{};
  metal_compute::MetalCompute* _mc = nullptr;
  std::shared_ptr<WeightSet> _ws;
  std::unique_ptr<relayvsr::Ops> _ops;
  std::vector<Block> _blocks;
  std::unique_ptr<Scratch> _sc;
  metal_compute::CommandStream _stream;
  bool _have_stream = false;
  fp8::Layout _f8;

  metal_compute::ComputeLibrary _lib, _lib_elt, _lib_attn, _lib_nax;
  metal_compute::ComputeFunction _fn_patch, _fn_rmsmod, _fn_gated,
      _fn_pack, _fn_unpack_v, _fn_unpack_t, _fn_unpatch, _fn_swiglu,
      _fn_gelu;
  metal_compute::ComputeFunction _fn_attn, _fn_attn_sage[2];
  bool _nax = false;
  std::unique_ptr<MetalSageAttention> _sage;
  long _n_sage = 0;
  std::unique_ptr<Streaming> _streaming;
  std::unique_ptr<AneFeedForward> _ane, _ane_qkv;
  bool _ane_tried = false;
  long _ane_rows = 0, _ane_qkv_rows = 0;

  // Top level: vid_in, txt_in, vid_out (bf16 or the file's), the output
  // norm's weight, the text embedding (bf16 [L, text_dim]), the rotary
  // frequencies (f32 [blocks, 21] for the 3B, read off the file as the
  // reference loads its buffer; [10] for the 7B, computed).
  std::unique_ptr<relayvsr::Proj> _vid_in, _txt_in, _vid_out;
  metal_compute::SharedBuffer _out_norm_w, _text, _freqs;
  // The timestep MLP's weights (f32, host) and the modulation they made
  // last: f32 [blocks, 2 branches, 6, dim] + the output's [2, dim].
  std::vector<float> _t_in_w, _t_in_b, _t_hid_w, _t_hid_b, _t_out_w,
      _t_out_b;
  std::vector<float> _ada_b;   // [blocks, 2, 6, dim]: the B parts
  std::vector<float> _out_ada; // [2, dim]: out_shift, out_scale
  float _mod_t = -1.0f;

  long _i8_gemms = 0, _dense_gemms = 0;
  GpuFlopsTally _flops;
  bool _keep_taps = false;
  std::vector<std::vector<float>> _taps;
};

}  // namespace genai
}  // namespace vpipe

#endif
