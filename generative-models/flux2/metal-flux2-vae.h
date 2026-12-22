#ifndef GENERATIVE_MODELS_FLUX2_METAL_FLUX2_VAE_H
#define GENERATIVE_MODELS_FLUX2_METAL_FLUX2_VAE_H

#include "apple-silicon/metal-compute/metal-compute.h"
#include "apple-silicon/metal-compute/shared-buffer.h"
#include "generative-models/shared/dit-flops.h"
#include "generative-models/shared/kernel-sets/vae-conv3x3-tune.h"
#include "generative-models/shared/kernel-sets/vae-mid-attn-tune.h"

#include <functional>
#include <map>
#include <utility>
#include <memory>
#include <string>
#include <vector>

namespace vpipe {
namespace genai {

class MetalLlamaWeights;   // fwd
class WeightSet;           // generative-models/weight-set.h

// FLUX.2 VAE (AutoencoderKLFlux2), run in f16 on the metal-compute backend. A
// standard diffusers 2D AutoencoderKL (GroupNorm-32 + SiLU ResnetBlock2D conv
// net, mid-block single-head attention, 8x spatial via 3 down/up samples) with
// two FLUX.2-specific wrappers on the latent:
//   * patch_size [2,2]: the encoder's latent is pixel-UNSHUFFLED (2x2) to
//     prod(patch)*latent = 4*32 = 128 channels at H/16 -- so the latent the DiT
//     consumes is [128, H/16, W/16] (the DiT has patch_size 1, in_channels 128).
//   * a BatchNorm2d over those 128 channels (running stats -> a per-channel
//     affine) is the whitening; decode inverts it before unpatchifying.
//
// It ALSO serves the PLAIN diffusers `AutoencoderKL` -- the FLUX.1 VAE that
// Boogu-Image uses -- which is the same conv trunk with the two wrappers turned
// off: patch 1 (the latent IS [16, H/8, W/8]), no quant/post-quant 1x1 convs,
// and a SCALAR whitening (z = (x - shift_factor) * scaling_factor) instead of
// the BatchNorm. Both come straight off vae/config.json, so one code path
// serves both: patch 1 makes the pixel-(un)shuffle an identity and the scalar
// factors fold into the same per-channel affine the BatchNorm produces.
//
// Channel-last [H*W, C] activation layout (as Krea-2's VAE) so 3x3 convs are
// im2col -> dense_gemm and 1x1/attention reuse the LM/vision kernels.
//
// Bring-up scope: correct-first (dense f16, im2col GEMM convs). The patch/bn
// latent flow + downsample padding convention are a best reading of
// AutoencoderKLFlux2; VERIFY against a diffusers golden.
class MetalFlux2Vae {
 public:
  struct Config {
    int in_channels     = 3;
    int latent_channels = 32;
    // Whether its kernel tuners MEASURE (the 3x3 conv route, the mid-block
    // attention, the int8 split): false takes the choice believed fastest
    // on this GPU, timing nothing -- the accel key `autotune`.
    bool autotune = true;
    int block_out[4]    = {128, 256, 512, 512};
    // The DECODER's widths, when they differ from the encoder's:
    // `decoder_block_out_channels`, the FLUX.2 "small decoder" MOSS-Image
    // ships ([96, 192, 384, 384]). Absent, it is block_out.
    int dec_block_out[4] = {128, 256, 512, 512};
    int layers_per_block = 2;
    int norm_groups     = 32;
    int patch           = 2;        // patch_size (per spatial dim); 1 = plain
    float norm_eps      = 1e-6f;    // GroupNorm eps
    // The plain AutoencoderKL can be built without the 1x1 moment convs
    // (use_quant_conv / use_post_quant_conv false -- the FLUX.1 VAE Boogu
    // uses); then encode/decode skip them entirely.
    bool use_quant_conv      = true;
    bool use_post_quant_conv = true;
    // SCALAR latent whitening z = (x - shift) * scale. Used only when the
    // checkpoint has no BatchNorm running stats (scale 0 = "not configured",
    // which leaves the whitening to the bn tensors).
    float shift_factor   = 0.0f;
    float scaling_factor = 0.0f;
    // Whether the whitening subtracts shift_factor. A model trained on
    // z * scale ALONE sets it false: Kandinsky ImageSR 2.0's pipeline
    // multiplies by FLUX.1's scaling_factor and ignores the shift its
    // config.json still states. Not read from config.json (load() keeps
    // the caller's).
    bool apply_shift     = true;
    // Whether bn.running_mean / running_var are stored in TOKEN order --
    // (ph, pw, c), c fastest, the order a DiT token's features take --
    // rather than the patchified channel order c * 4 + ph * 2 + pw that
    // FLUX.2's pipeline whitens in. Ideogram 4.6's VAE stores them so
    // (its pipeline views them [patch, patch, channels]); load() permutes
    // them into the channel order every caller here uses. Not read from
    // config.json: load() also sets it where the checkpoint's root says
    // so (bn_in_token_order).
    bool bn_token_order  = false;
    // BatchNorm's eps (config.json `batch_norm_eps`).
    float bn_eps         = 1e-4f;
    // Channels the DiT sees = prod(patch)*latent_channels.
    int dit_channels() const { return patch * patch * latent_channels; }
  };

  // Prefer the WeightSet overload: the set is the manager's shared,
  // reference-counted view of the checkpoint, so a second VAE over the
  // same directory reuses these tensors instead of loading its own copy.
  // The dir overload opens a PRIVATE set (tests, and callers with no
  // session to ask).
  static std::unique_ptr<MetalFlux2Vae>
  load(const std::string& model_dir, metal_compute::MetalCompute* mc,
       const Config& cfg, bool with_encoder = false);

  // Whether the VAE in `vae_dir` keeps its BatchNorm statistics in token
  // order: its root's model_index.json names an Ideogram 4.6 pipeline.
  static bool bn_in_token_order(const std::string& vae_dir);
  // The statistic channel `cc` of the patchified latent (cc = lc * P2 +
  // ph * patch + pw) is read from: itself, or in a token-order file
  // (ph * patch + pw) * latent_channels + lc.
  static int
  bn_source(int cc, const Config& cfg) noexcept
  {
    const int p2 = cfg.patch * cfg.patch;
    return cfg.bn_token_order ? (cc % p2) * cfg.latent_channels + cc / p2
                              : cc;
  }

  static std::unique_ptr<MetalFlux2Vae>
  load(std::shared_ptr<WeightSet> ws, metal_compute::MetalCompute* mc,
       const Config& cfg, bool with_encoder = false);

  // The widths and wrappers `vae_dir`'s config.json states, over the
  // fields of *cfg (an absent key keeps them). What load() reads, so a
  // plan can size the model before it loads. False when the directory
  // holds no config.json.
  static bool read_config(const std::string& vae_dir, Config* cfg);

  // Materialise the encoder half now, if it is not already loaded. The
  // point of deferring it: a graph that never receives a reference image
  // never calls this, so the encoder's weights are never read. Cheap and
  // idempotent once loaded. False if the encoder cannot be loaded.
  bool ensure_encoder();

  // Decode a latent [dit_channels, h16, w16] (the DiT-facing patchified+whitened
  // latent) into an RGB image [3, h16*8*patch, w16*8*patch], channel-first, in
  // [-1,1] (so 16x per cell at patch 2, 8x on the plain AutoencoderKL).
  // Empty on failure; *err set on an over-commit/allocation/GPU failure.
  metal_compute::SharedBuffer
  decode(const metal_compute::SharedBuffer& z, int h16, int w16,
         std::string* err = nullptr);

  std::size_t decode_peak_bytes(int h16, int w16) const noexcept;

  // What encode() allocates at an H x W picture beside the picture it is
  // handed and the latent it returns: the conv band, and at full
  // resolution the picture's channel-last copy with three planes of
  // block_out[0] channels (a resnet's input, its normed and its conv
  // outputs) -- 9.3 GB at 12 MP, where the encoder is not tiled -- and
  // the int8 route's copy where it takes the encode. The static form
  // sizes a VAE not loaded yet: `hw_conv` the hardware convolution
  // (matrix cores), `i8` the int8 route on the encode.
  std::size_t encode_peak_bytes(int H, int W) const noexcept;
  static std::size_t encode_peak_bytes(const Config& c, int H, int W,
                                       bool hw_conv, bool i8) noexcept;

  // Encode an RGB image [3, H, W] (channel-first, in [-1,1]) into the DiT-facing
  // latent [dit_channels, H/(8*patch), W/(8*patch)] (patchified + whitened
  // posterior mode). With `noise` (f32 [latent_channels, H/8, W/8],
  // channel-first) the posterior is SAMPLED instead: mean + exp(logvar / 2)
  // noise, before the patchify (TripoSplat's encode, deterministic=False).
  metal_compute::SharedBuffer
  encode(const metal_compute::SharedBuffer& img, int H, int W,
         const float* noise = nullptr);
  bool has_encoder() const { return _has_encoder; }

  // The GPU arithmetic decode() and encode() have credited to the
  // achieved-FLOP/s meter (common/perf-flops.h): every 3x3 conv, 1x1
  // conv and the mid-block attention, counted as encoded and credited
  // as each command buffer retires. For a test to hold against shapes.
  const GpuFlopsTally& gpu_flops() const noexcept { return _flops; }

  // 3x3 convs the hardware conv has run on a 32- or 16-channel
  // destination tile (a width that is not a multiple of 64), counted as
  // encoded. For a test to assert the narrow tile actually engaged.
  int narrow_hw_convs() const noexcept { return _narrow_hw_convs; }

  // How the last decode() ran, for a test to assert the path it meant to
  // exercise actually ran (a budget that fits takes the whole decode and
  // proves nothing about tiling).
  struct DecodeReport {
    bool exact = false;          // decode_exact_ drew the picture
    int whole_stages = 0;        // up-path stages it ran whole
    int passes = 0;              // tiled passes (statistics + the picture)
    int tiles = 0;               // tiles over all passes
    int kept = 0;                // planes kept whole as a later source
    double work = 0.0;           // up-path work over a whole decode's
  };
  const DecodeReport& last_decode() const noexcept { return _report; }

  const Config& config() const { return _cfg; }
  // The mid-block attention the recipe chose at load (vae_mid_attn::name
  // of it: "nax-split", "mma-q32", ...).
  const char* mid_attn_name() const
  {
    return vae_mid_attn::name(_attn_pick);
  }

  // ACCELERATED MODE (LOSSY), the stages' `i8_gemm` / `i8_gemm_tier`: the
  // 3x3 convs on the hardware int8 convolution (conv2d_hw_3x3_*_i8), as
  // MetalKrea2Vae runs them and on the same kernels -- an activation
  // channel at a step of its own (a 3x3 window sums nine pixels in one
  // pass, so no finer scale is possible there), folded into a per-call
  // int8 copy of the weight by SmoothQuant's migration (alpha 0.25,
  // VPIPE_VAE_I8_ALPHA), the scales and bias in the conv's epilogue. A
  // resnet's conv reads GroupNorm -> SiLU, its pixels' magnitude already
  // evened by the norm, and its SiLU goes into the quantizer.
  //
  //   THE TIER (0 accurate, 1 fast, 2 token, 3 token_plain -- the DiTs'
  //   vocabulary): accurate takes the resnet convs alone; every other
  //   tier also takes the 3x3s that read the unnormalized residual
  //   stream (the up / downsamples, conv_in where it is wide enough).
  //   The tiers differ in the convs they take, not in how: a conv's
  //   quantization is per channel at every tier.
  //
  // Not the mid-block attention: on matrix cores its tuner picks a flash
  // kernel, whose products are not GEMMs this route can take.
  //
  // THE EXACT TILED DECODE keeps its tiles f16: a per-call activation
  // scale is a statistic of the plane the conv sees, so a tile would
  // quantize by its own and the decode would stop being the whole one.
  // Its head, which runs whole, takes the route.
  //
  // Off by default and for the reason vae-decode-stage gives: a codec is
  // the last step before the pixels, with nothing after it to absorb an
  // approximation. Set before decode() / encode(); cheap (flags only --
  // the int8 weight is folded per call), and a GPU without matrix cores
  // or the kernels quietly keeps f16.
  struct Accel {
    bool i8_gemm = false;
    int  i8_tier = 0;
    // Whether encode() takes the route too (decode() always does when it
    // is on). A caller whose encoder loses more than its decoder turns it
    // off: MEASURED on FLUX.1's VAE at 640^2 on an M5 Ultra, the int8
    // decode 51.0 dB from the f16 one and the int8 encode (decoded in f16)
    // 45.5, the fold's alpha no help (0 / 0.125 / 0.5 / 0.75: 42.2 / 43.9
    // / 44.5 / 40.2).
    bool encode = true;
  };
  void set_accel(const Accel& a);
  // What set_accel turned on, for the stage's log line ("" for nothing).
  std::string accel_note() const;
  // 3x3 convs the int8 route has run, counted as encoded. For a test to
  // assert the route engaged.
  int i8_convs() const noexcept { return _i8_convs; }

 private:
  MetalFlux2Vae() = default;

  using PoolAlloc =
      std::function<metal_compute::SharedBuffer&(std::size_t)>;
  using PoolRelease =
      std::function<void(const metal_compute::SharedBuffer&)>;

  // A conv weight stored as dense-gemm W[Cout, K]: 1x1 -> K=Cin; 3x3 -> K=9*Cin
  // flattened (ky,kx,cin) to pair with im2col_hwc_3x3. When the NAX hardware
  // conv is active (_use_hwconv), 3x3 weights ALSO carry an HWIO twin
  // ([3,3,Cin,Cout], out-channel fastest) -- the layout the convolution2d op
  // consumes.
  struct Conv {
    metal_compute::SharedBuffer w, b, whwio;
    int cin = 0, cout = 0, k = 0;
  };
  // GroupNorm affine (gamma/beta [C]).
  struct GNorm { metal_compute::SharedBuffer g, b; int c = 0; };
  struct ResBlock {
    GNorm n1, n2;
    Conv c1, c2, shortcut;
    bool has_short = false;
    int cin = 0, cout = 0;
  };
  struct Attn {
    GNorm n;
    Conv q, k, v, proj;   // separate 1x1 convs (to_q/k/v/to_out.0)
    int dim = 0;
  };
  struct UpBlock {
    std::vector<ResBlock> resnets;
    bool has_up = false;
    Conv up;              // upsamplers.0.conv (3x3, after nearest-2x)
    int up_dim = 0;
  };
  struct DownStage {
    std::vector<ResBlock> resnets;
    bool has_down = false;
    Conv down;            // downsamplers.0.conv (3x3 stride-2)
  };

  Conv load_conv3x3_(WeightSet& w, const std::string& nm);
  Conv load_conv1x1_(WeightSet& w, const std::string& nm);
  GNorm load_gnorm_(WeightSet& w, const std::string& nm);
  metal_compute::SharedBuffer load_vec_(WeightSet& w,
                                        const std::string& nm);
  bool load_resblock_(WeightSet& w, const std::string& pre,
                      ResBlock& rb, int cin, int cout);
  Attn load_attn_(WeightSet& w, const std::string& pre, int dim);
  bool load_encoder_(WeightSet& w);

  // The checkpoint these weights come from, held for this model's whole
  // life: the cached tensors are aliases into buffers it owns (and
  // mapped ones alias its mmap), so it has to outlive them.
  std::shared_ptr<WeightSet> _ws;
  // Part the loaders currently attribute their tensors to; "" is the
  // always-resident trunk, "encoder" the half release_part() can drop.
  std::string _part;

  metal_compute::MetalCompute* _mc = nullptr;
  Config _cfg;

  // Decoder path.
  Conv _post_quant;                 // post_quant_conv (1x1, latent->latent)
  Conv _conv_in;                    // decoder.conv_in (3x3, latent->block_out[-1])
  ResBlock _mid_res0, _mid_res1;
  Attn _mid_attn;
  std::vector<UpBlock> _up_blocks;
  GNorm _norm_out;                  // decoder.conv_norm_out
  Conv _conv_out;                   // decoder.conv_out (3x3 -> 3)

  // Latent whitening: BatchNorm2d over dit_channels folded to per-channel affine
  // bn(x) = a*x + b (a = gamma/sqrt(var+eps), b = beta - a*mean). Decode inverts
  // (x = (z - b) / a); encode applies (a*x + b).
  std::vector<float> _bn_a, _bn_b;

  // Encoder path (loaded only when with_encoder).
  bool _has_encoder = false;
  GpuFlopsTally _flops;   // see gpu_flops()
  DecodeReport _report;   // see last_decode()
  Conv _enc_conv_in;                // 3 -> block_out[0]
  std::vector<DownStage> _enc_down;
  ResBlock _enc_mid_res0, _enc_mid_res1;
  Attn _enc_mid_attn;
  GNorm _enc_norm_out;
  Conv _enc_conv_out;               // -> 2*latent (mean, logvar)
  Conv _quant_conv;                 // quant_conv (1x1, 2*latent -> 2*latent)

  // y_row0: write the M-row result into y starting at output row y_row0 (the
  // tiled im2col conv feeds one band at a time into out[r0:r0+M]); 0 = at y[0].
  void conv_gemm_bias_(metal_compute::ComputeEncoder& enc,
                       const metal_compute::SharedBuffer& x,
                       const metal_compute::SharedBuffer& w,
                       const metal_compute::SharedBuffer& b,
                       const metal_compute::SharedBuffer& y, int M, int N, int K,
                       int y_row0 = 0);

  // Row-tiled im2col 3x3 conv (stride 1 or 2) into a pre-alloc'd `out`: streams
  // output-row bands through `col` (bounded to `cap` ELEMS) instead of the full
  // [OH*OW, 9*cin] scratch. Each band's GEMM is one un-chunked dispatch under
  // the matmul2d M-corruption threshold (band <= _mma_max_m/2). Shared by
  // decode + encode; the caller does the hw-conv fast path first.
  void tiled_conv3x3_(metal_compute::ComputeEncoder& enc,
                      const metal_compute::SharedBuffer& in,
                      const metal_compute::SharedBuffer& out, int H, int W,
                      const Conv& c, int stride,
                      const metal_compute::SharedBuffer& col, std::size_t cap);

  metal_compute::ComputeLibrary _lib_gemm, _lib_elt, _lib_sdpa;
  metal_compute::ComputeFunction _fn_gemm_bias, _fn_groupnorm, _fn_mul_sigmoid,
      _fn_residual, _fn_clamp, _fn_sdpa, _fn_im2col, _fn_im2col_s2,
      _fn_im2col_tiled, _fn_im2col_s2_tiled, _fn_upsample, _fn_bias_add;
  // Two-pass group norm. _fn_groupnorm runs one threadgroup per group, which
  // on a full-resolution VAE activation (~100M elements) is ~8K threads and a
  // few GB/s -- MEASURED ~120 ms for the single norm_out at 1024x768, ~26% of
  // a decode once every resblock's two norms are counted. These split the
  // reduction so both passes saturate: per-channel partials over row blocks,
  // a tiny per-group reduce, then a fully parallel apply. Falls back to
  // _fn_groupnorm when unavailable or under VPIPE_VAE_NO_FAST_GNORM.
  metal_compute::ComputeFunction _fn_gn_stats, _fn_gn_reduce, _fn_gn_apply;
  bool _fast_gnorm = false;
  // Direct 3x3 for a small output-channel count. The hardware conv needs
  // cout % 64 == 0, so every VAE's final conv (to 3, or to 2*latent) drops to
  // im2col AT FULL RESOLUTION and pays ~1.8 GB of materialization for a
  // ~5 GFLOP convolution -- MEASURED 764 ms for 128->3 at 1024x768. This
  // keeps the small output vector in registers and reads the activation
  // directly. VPIPE_VAE_NO_SMALL_COUT_CONV falls back to im2col.
  metal_compute::ComputeFunction _fn_conv_small_cout;
  // Above this the im2col+GEMM path is the better trade (the register
  // accumulators and the per-tap re-read stop paying).
  static constexpr int kSmallCoutMax = 32;
  // Which 3x3 fallback route this GPU prefers once the hardware conv and the
  // small-cout kernel have declined -- MEASURED at load, not branched on
  // supports_matrix_cores(). See vae-conv3x3-tune.h: the on-chip gather wins
  // outright on an M4 Pro and LOSES 1.24-1.28x on an M5, where the im2col arm
  // it replaces feeds matmul2d.
  // PER (cin, cout): the winner is not a property of the GPU alone. MEASURED
  // on M5 at a 256x256 probe -- 128->128 and 256->128 go to the on-chip gather
  // (1.10x), while 256->256, 512->256 and 512->512 go to im2col + matmul2d by
  // 1.41x, 1.43x and 1.95x. cout is what swings it: the gather re-reads the
  // activation once per output tile, so a wide cout pays for it repeatedly
  // while im2col materializes once and hands the GEMM a wide N. A single
  // global answer loses either way, which is why a whole-decode A/B read
  // "on-chip is 1.24x slower" while a 128-channel probe read the opposite.
  std::map<std::pair<int, int>, vae_conv3x3::Kind> _conv_pick;
  vae_conv3x3::Kind conv_route_(int cin, int cout) const;
  void autotune_conv3x3_(metal_compute::MetalCompute* mc);
  // LAZY, and only when the fallback will actually carry work. Where the
  // hardware conv is available every 3x3 in this decoder goes to it (all of
  // block_out is a multiple of 64), so the tune's answer is never read at
  // ordinary resolutions -- it starts mattering once conv3x3_hw_ declines,
  // which is cin*W*H past 2^31 (4096x4096 at cin=128) or a grid that is not a
  // multiple of 8. Tuning at load would spend ~0.5 s on every M5 load for a
  // result nothing consults. Called at the top of decode()/encode(), where the
  // resolution is finally known; the tuner memoizes, so it runs once.
  bool _conv_tuned = false;
  // VPIPE_VAE_DIRECT_CONV_MMA2 forces the on-chip gather for EVERY shape,
  // including the ones autotune_conv3x3_ does not tune (cout <= kSmallCoutMax
  // normally goes to conv3x3_small_cout_ instead). An override that only
  // reached the tuned shapes would leave the direct-conv A/B comparing im2col
  // against itself -- which it silently did once already.
  bool _conv_force_onchip = false;
  void maybe_tune_conv_(int H, int W);
  // Returns false when the shape is not a fit, leaving the caller on im2col.
  bool conv3x3_small_cout_(metal_compute::ComputeEncoder& enc,
                           const metal_compute::SharedBuffer& in,
                           const Conv& c,
                           const metal_compute::SharedBuffer& out,
                           int H, int W, int stride);
  // Reused across every norm in a decode: partials [NB][2*C] f32 and the
  // per-group [G][2] (mean, inv) both size off the LARGEST C in the model.
  metal_compute::SharedBuffer _gn_part, _gn_stats;
  static constexpr int kGnBlocks = 512;   // row blocks in the stats pass
  // One group norm over `rows` x `C` channel-last, into `out`.
  void group_norm_(metal_compute::ComputeEncoder& enc,
                   const metal_compute::SharedBuffer& in,
                   const metal_compute::SharedBuffer& gamma,
                   const metal_compute::SharedBuffer& beta,
                   const metal_compute::SharedBuffer& out,
                   int rows, int C, int G, float eps);
  // Matrix-core FULL flash-attention for the mid-block self-attention (D = the
  // mid channel dim block_out[-1]). Replaces the scalar O(N^2) sdpa_full_f16
  // that dominates decode at high res. Best-effort (matrix cores + D in
  // {384,512}); _fn_sdpa stays the fallback. VPIPE_FLUX2_NO_MMA_ATTN forces it.
  metal_compute::ComputeLibrary _lib_sdpa_mma;
  metal_compute::ComputeFunction _fn_sdpa_full_mma;   // matmul2d (M5)
  // simdgroup_matrix FULL flash (sdpa_full_mma_f16, D%64==0 && D<=512): the
  // non-matmul2d flash used on pre-M5 GPUs (emulated matmul2d is slow there);
  // from _lib_sdpa. Preferred over _fn_sdpa_full_mma when no matrix cores.
  metal_compute::ComputeFunction _fn_sdpa_full_smm;
  bool _use_attn_mma2 = false;   // prefer matmul2d flash (true on M5 only)
  // Wide-query-tile twin of the above (sdpa_full_mma2_dN_qBQ_f16). Identical
  // math and f32 accumulators; it keeps O in registers instead of threadgroup
  // memory, which is what lets BQ exceed 8 and so divides the K/V bandwidth
  // this attention is bound by. Preferred over _fn_sdpa_full_mma whenever it
  // loaded. VPIPE_FLUX2_VAE_ATTN_BQ picks the tile (8 = the narrow kernel).
  metal_compute::ComputeFunction _fn_sdpa_full_wide16, _fn_sdpa_full_wide32,
      _fn_sdpa_full_wide64;
  void load_wide_attn_(int mid_d);
  // MLX's head-dim split flash at D = 512 (attn_steel_nax_dsplit_h_bd512):
  // four simdgroups each hold a 128-wide slice of the head and trade their
  // partial scores, so a 512-wide head fits the matrix units' registers.
  // Matrix cores only (the library carries a stub elsewhere). One pipeline
  // per alignment of the token count to its 32-row tiles: [1] aligned.
  // VPIPE_VAE_NO_SPLIT_ATTN leaves it unloaded.
  metal_compute::ComputeLibrary _lib_attn_nax;
  metal_compute::ComputeFunction _fn_attn_split[2];
  void load_split_attn_(metal_compute::MetalCompute* mc, int mid_d);
  // Simdgroup count the kernel of query tile `bq` was instantiated with; the
  // dispatch has to match it exactly (matmul2d's execution scope is UB
  // otherwise). Mirrors the SAW_INST table in sdpa_mma.metal.
  static unsigned attn_threads_(int bq)
  {
    return (bq == 16 ? 4u : bq == 32 ? 8u : 16u) * 32u;
  }

  // The interchangeable mid-block attention kernels. All compute the same
  // D=384/512 single-head full attention; they differ only in how they get
  // there, and which is fastest is a property of the GPU. The choice is
  // vae_mid_attn's RECIPE -- a fixed order per kind of GPU, measured at the
  // sizes a mid block runs at -- behind its correctness gate, never a
  // timing: the same member on every load, so the same rounding.
  using MidAttn = vae_mid_attn::Kind;
  MidAttn _attn_pick = MidAttn::kScalar;
  // True when this member's kernels loaded on this GPU.
  bool mid_attn_available_(MidAttn k) const;
  // Encode ONE mid attention with the chosen member. `alloc`/`release` supply
  // scratch: the decode's pool in the real path, plain buffers in the tuner --
  // which is what lets both share this code instead of the tuner re-deriving
  // the band loop it is supposed to be measuring.
  void encode_mid_attn_(metal_compute::ComputeEncoder& enc, MidAttn kind,
                        const metal_compute::SharedBuffer& q,
                        const metal_compute::SharedBuffer& k,
                        const metal_compute::SharedBuffer& v,
                        const metal_compute::SharedBuffer& att,
                        std::size_t hw, int C, float scale,
                        const std::function<metal_compute::SharedBuffer&(
                            std::size_t)>& alloc,
                        const std::function<void(
                            const metal_compute::SharedBuffer&)>& release);
  // Take the recipe's first member that loaded and passes the gate
  // (vae_mid_attn::choose). An override names a member outright.
  void choose_mid_attn_(metal_compute::MetalCompute* mc, int C);

  // M5 matrix-core dense GEMM (matmul2d) for the conv/1x1 GEMMs, mirroring
  // the Krea-2 VAE. The VAE runs at large M (M = H*W pixels), so the tiled
  // matmul2d amortizes well; bias is folded by a separate bias_add_rows pass
  // (the mma kernel has no bias slot). Steel stays the fallback (small M /
  // non-matrix-core GPUs). VPIPE_FLUX2_NO_MMA2 A/B off (shared with the DiT).
  metal_compute::ComputeLibrary _lib_dense_mma;
  metal_compute::ComputeFunction _fn_dense_mma, _fn_dense_mma_deep;
  bool _use_mma2 = false;
  int  _mma_min_m = 64;
  // Min output cols for the matmul2d path: a tiny N (e.g. the 3-channel
  // conv_out) wastes the 128/256-wide tile, so route N < _mma_min_n to steel.
  // VPIPE_FLUX2_VAE_MMA_MIN_N overrides (A/B; 0 = always matmul2d).
  int  _mma_min_n = 16;
  // Max rows per matmul2d dispatch: the MPP matmul2d op corrupts output rows
  // past M ~= 2^19 (a >=1024px decode has M = H*W = 2^20). conv_gemm_bias_
  // splits a taller GEMM into row-chunks of this size (each its own dispatch
  // over a sub-range of x/y) so every chunk stays under the limit; the
  // dense_gemm_mma tensors are column-major so a contiguous r0*K / r0*N element
  // offset selects rows [r0, r0+mc). VPIPE_FLUX2_VAE_MMA_MAX_M overrides (0 = no
  // split). See the Krea-2 VAE conv_gemm_bias_ for the diagnosed root cause.
  int  _mma_max_m = 1 << 19;

  // NAX hardware convolution2d (M5+) for the 3x3 s1/s2 convs: the op reads
  // the full NHWC activation itself (zero-filled pad-1 halo included) -- no
  // im2col scratch, no DRAM round-trip; ~2-3x the im2col+matmul2d path at
  // decoder shapes, bit-identical. Gated on matrix cores; needs whole 8x8
  // dest tiles and a destination channel tile the width divides by (64,
  // else 32, else 16 -- see hw_tile_); others keep im2col. Bias folds via
  // bias_add_rows like the mma path. VPIPE_VAE_NO_HWCONV=1 opts out (A/B).
  // conv3x3_hw_ returns false -- nothing encoded -- when not applicable.
  bool conv3x3_hw_(metal_compute::ComputeEncoder& enc,
                   const metal_compute::SharedBuffer& in, const Conv& c,
                   const metal_compute::SharedBuffer& out, int H, int W,
                   int stride);
  // The widest destination channel tile the hardware conv has for this
  // width (64, 32, 16), or 0 when it has none.
  int hw_tile_(int cout, int stride) const noexcept;
  // Simdgroup-MMA dense GEMM for the non-matrix-core conv path (see
  // conv_gemm_bias_). Best-effort: invalid leaves the scalar fallback.
  metal_compute::ComputeFunction _fn_gemm_t_bm64, _fn_gemm_t_bm64bn64;
  // Direct (im2col-free) 3x3 conv: gathers the 3x3 neighbourhood into
  // threadgroup memory and runs the SAME simdgroup MMA as the GEMMs above, so
  // the [H*W, 9*cin] scratch is never written or read back. On M4 the im2col
  // round-trip was ~56% of a large conv even after its index math was fixed.
  // VPIPE_VAE_NO_DIRECT_CONV falls back to im2col + conv_gemm_bias_.
  metal_compute::ComputeFunction _fn_conv3x3_s1_bn64, _fn_conv3x3_s1_bn32,
      _fn_conv3x3_s2_bn64, _fn_conv3x3_s2_bn32, _fn_conv3x3_s1_bn128,
      _fn_conv3x3_s2_bn128;
  // Returns false when the shape is not a fit, leaving the caller on im2col.
  bool direct_conv3x3_(metal_compute::ComputeEncoder& enc,
                       const metal_compute::SharedBuffer& in,
                       const metal_compute::SharedBuffer& out, int H, int W,
                       const Conv& c, int stride);
  // MATERIALIZED attention for the mid block. The flash kernels run the whole
  // D=512 SINGLE-head contraction in one threadgroup, which forces the D axis
  // to be split across simdgroups and a cross-simdgroup softmax reduction per
  // key block; MEASURED 0.65 TFLOP/s against ~4 TFLOP/s for the dense GEMM on
  // the same box. Q.K^T -> row softmax -> P.V through those GEMMs instead.
  // The score matrix is O(hw^2) (8.6 GB at 2Kx2K), so queries run in BANDS:
  // mat_attn_band_ picks the largest band whose scores fit kMatAttnScoreBytes.
  // VPIPE_VAE_NO_MAT_ATTN restores the flash path (A/B).
  static constexpr std::size_t kMatAttnScoreBytes = 256u << 20;   // 256 MB
  int mat_attn_band_(std::size_t hw) const noexcept;

  // TILED decode. A whole-image decode's peak scales with the OUTPUT area, so
  // a resolution that fits a 64 GB box can exceed a 16 GB one; decode() used to
  // reject those outright. Instead, split the LATENT into overlapping windows,
  // decode each through the normal path, and cross-fade the RGB results, which
  // bounds the peak at one window regardless of output size.
  //
  // This is NOT numerically identical to a whole-image decode: the mid-block
  // attention is GLOBAL, so per-window attention sees only its own window,
  // every GroupNorm normalizes by the window's statistics, and the
  // convolutions see zero padding at window edges rather than real
  // neighbours. The overlap cross-fade hides the conv seam; the rest shifts
  // each window's tone -- MEASURED at 4096^2 against a 128-cell window,
  // 12-cell windows read 26.7 dB with R +3.0 / B -1.9 levels. So a decode
  // that does not fit takes decode_exact_ below; this is the A/B
  // (VPIPE_VAE_TILE=<cells>, VPIPE_VAE_WINDOWED=1) and the last resort when
  // not even the exact decode's floor fits. VPIPE_VAE_NO_TILE turns both off
  // (a decode that does not fit fails).
  static constexpr int kTileMin16 = 8;      // smallest useful latent window
  static constexpr int kTileOvNum = 1;      // overlap = 1/4 of the window
  static constexpr int kTileOvDen = 4;
  // Largest square latent window whose decode peak fits `budget` (0 if none).
  int decode_tile_side_(std::size_t budget) const noexcept;
  // Bytes of im2col band scratch a decode at this latent size allocates.
  // CAPPED, and the cap is the whole point -- see the definition.
  std::size_t decode_band_bytes_(int h16, int w16) const noexcept;
  // The cap. A band is a GEMM M-dimension and nothing else, so it needs to
  // be big enough to keep the GEMM efficient and not one byte more. Same
  // figure as MetalKrea2Vae::kDecodeBandMax, for the same reason.
  static constexpr std::size_t kDecodeBandMax = 128ull << 20;
  metal_compute::SharedBuffer decode_tiled_(
      const metal_compute::SharedBuffer& z, int h16, int w16, int tile16,
      std::string* err);
  metal_compute::ComputeFunction _fn_softmax_rows, _fn_transpose;

  // The decoder's ops over one compute encoder and a pool of reusable
  // buffers, shared by the whole decode and the exact tiled one so the two
  // cannot route an op differently. Defined in the .cc.
  struct Ops;

  // EXACT TILED decode: the same arithmetic as a whole-image decode, in
  // bounded memory. Only two things in the decoder are global -- the mid
  // block's attention and every GroupNorm's statistics -- and everything
  // else is local (3x3 convs, 1x1s, pointwise ops, a nearest upsample).
  // So the mid block runs WHOLE at the latent's size (64x smaller than the
  // picture at patch 2), and each up-path GroupNorm whose input is too big
  // to hold is given its whole-plane statistics by a pass over tiles that
  // only sums; with every statistic known ahead of time, the rest is a
  // local operator, and a tile with enough halo is exactly the whole
  // image's. A plane that fits is kept whole and becomes the next pass's
  // source, so a pass recomputes only back to it; plan_exact_ picks which
  // planes to keep, for the least recompute inside `budget`. Differs from
  // decode() only in f32 summation order inside the statistics.
  // `latent` is the unpatchified, un-whitened [h8*w8, latent] map.
  // Empty with *err set when even its floor does not fit.
  metal_compute::SharedBuffer decode_exact_(
      const metal_compute::SharedBuffer& latent, int h8, int w8,
      std::size_t budget, std::string* err);
  // One stage of the up path: a resnet, an upsampler (nearest 2x + its
  // 3x3), or the output head (GroupNorm, SiLU, conv_out). Plane p is
  // stage p's input, H x W x cin.
  struct UpStage {
    enum Kind { kRes, kUp, kOut };
    Kind kind = kRes;
    const ResBlock* rb = nullptr;   // kRes
    const Conv* up = nullptr;       // kUp
    int H = 0, W = 0, cin = 0, cout = 0;
  };
  std::vector<UpStage> up_stages_(int h8, int w8) const;
  // Rect copy with 64-bit offsets; per-rect GroupNorm channel sums.
  metal_compute::ComputeFunction _fn_copy_rect_wide, _fn_gn_stats_rect;
  // A rect copy between channel-last planes of widths sw / dw (pixels).
  void copy_rect_(metal_compute::ComputeEncoder& enc,
                  const metal_compute::SharedBuffer& src, int sw, int sy,
                  int sx, const metal_compute::SharedBuffer& dst, int dw,
                  int dy, int dx, int rh, int rw, int C);

  metal_compute::ComputeLibrary _lib_convhw;
  metal_compute::ComputeFunction _fn_conv_hw_s1, _fn_conv_hw_s2;
  // The 32- and 16-channel destination tiles, for a width that is not a
  // multiple of 64: MOSS-Image's small decoder is 96 wide at full
  // resolution, so without them its most expensive level is the one on
  // im2col. VPIPE_VAE_NO_C32 / VPIPE_VAE_NO_C16 decline each (the A/B).
  metal_compute::ComputeFunction _fn_conv_hw_s1_c32, _fn_conv_hw_s2_c32;
  metal_compute::ComputeFunction _fn_conv_hw_s1_c16, _fn_conv_hw_s2_c16;
  bool _use_hwconv = false;
  int _narrow_hw_convs = 0;   // see narrow_hw_convs()

  // The int8 route (set_accel): the hardware int8 conv at each
  // destination tile, and its four quantizers (conv2d_mma.metal).
  metal_compute::ComputeFunction _fn_conv_i8_s1, _fn_conv_i8_s1_c32,
      _fn_conv_i8_s1_c16, _fn_conv_i8_s2, _fn_conv_i8_s2_c32,
      _fn_conv_i8_s2_c16;
  metal_compute::ComputeFunction _fn_i8_zero, _fn_i8_amax, _fn_i8_steps,
      _fn_i8_quant, _fn_i8_fold;
  bool _i8_conv = false;         // the route is on
  bool _i8_all_convs = false;    // ...for the residual stream's convs too
  bool _i8_encode = true;        // ...in encode() as well (Accel::encode)
  float _i8_alpha = 0.25f;       // SmoothQuant's migration
  int _i8_convs = 0;             // see i8_convs()
  // The int8 tile for this width (64, 32, 16), or 0 when it has none.
  int i8_tile_(int cout, int stride) const noexcept;
  // Whether conv3x3_i8_ takes this conv at this geometry -- the one
  // predicate the real run and a dry run (Ops) both ask, so a plan sizes
  // the scratch the run allocates.
  bool i8_conv_takes_(const Conv& c, int H, int W, int stride) const noexcept;
  // The scratch the route asks of the pool, in its order (f16 elements):
  // the int8 activation, the int8 weight, the steps, the weight scales.
  static void i8_conv_scratch_(const Conv& c, std::size_t rows,
                               std::size_t out[4]) noexcept;
  // One 3x3 conv on the int8 route; false (nothing encoded) when it does
  // not take the conv. `silu`: the input is a norm's output, SiLU'd in
  // the quantizer.
  bool conv3x3_i8_(metal_compute::ComputeEncoder& enc,
                   const metal_compute::SharedBuffer& in, const Conv& c,
                   const metal_compute::SharedBuffer& out, int H, int W,
                   int stride, bool silu, const PoolAlloc& alloc,
                   const PoolRelease& release);
};

}  // namespace genai
}  // namespace vpipe

#endif
