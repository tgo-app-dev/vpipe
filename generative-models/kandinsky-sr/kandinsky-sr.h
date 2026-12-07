#ifndef VPIPE_GENERATIVE_MODELS_KANDINSKY_SR_KANDINSKY_SR_H
#define VPIPE_GENERATIVE_MODELS_KANDINSKY_SR_KANDINSKY_SR_H

// Kandinsky ImageSR 2.0 (kandinskylab/Kandinsky-ImageSR-2.0; MIT, its VAE
// FLUX.1-schnell's, Apache-2.0): one-step image restoration at x1 and
// upscaling at x2 / x4, as the reference pipeline runs it
// (kandinskylab/kandinsky-image-sr, pipeline.py + tiling.py):
//
//   the picture padded (replicate) to at least one low-quality tile
//   (1024 / factor px), cut into tiles that overlap by `overlap` (0.25),
//   and EACH TILE on its own: bicubic-upsampled to 1024 px (torch's
//   kernel, A = -0.75), clamped to [0, 1], encoded by the VAE (posterior
//   mean x scaling_factor -- no shift), one transformer step x0 = lq - t v
//   at a baked timestep, decoded; then blended in PIXELS under a
//   boundary-aware Hanning window and cut back to the picture's size.
//
// No noise and no seed: the latent of the picture itself is the step's
// starting point, and `t` (the "creativity") is how far the model is let
// move it. Host-only, not installed.

#include "apple-silicon/metal-compute/metal-compute.h"
#include "apple-silicon/metal-compute/shared-buffer.h"
#include "generative-models/kandinsky-sr/metal-kandinsky-sr-dit.h"

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace vpipe {
namespace genai {

class MetalFlux2Vae;
class WeightSet;

namespace kandinsky_sr {

// The bundle's parts: a root holding model_index.json (its _class_name
// KandinskyImageSRPipeline), transformer/ and vae/.
struct Files {
  std::string root, transformer, vae;
};
bool is_root(const std::string& path);
bool resolve(const std::string& path, Files* out, std::string* err = nullptr);

// What model_index.json states.
struct Bundle {
  std::vector<int> factors{1, 2, 4};       // upscale_factors
  std::map<int, float> default_t;          // one_step_t_by_factor
  int tile = 1024;                         // tile_size, pixels
  float overlap = 0.25f;
};
bool read_bundle(const std::string& root, Bundle* out,
                 std::string* err = nullptr);

// The calibrated creativity presets (pipeline.py's CREATIVITY_TIMESTEPS):
// the timestep level 0..8 picks at x1, x2 or x4 -- level 4 each factor's
// default. A bundle whose x1 default is the first release's 0.035 takes
// that release's x1 row, as the reference does. False for a factor with no
// presets or a level outside 0..8.
bool creativity_timestep(const Bundle& b, int factor, int level, float* t);

// ---- the tiling: the pipeline's, exactly --------------------------------

// tiling.py's tile_positions: [0] for a side no longer than a tile, else
// every `stride` from 0 and the last tile flush with the end.
std::vector<int> tile_positions(int length, int tile, int stride);

// One picture's tiling: the low-quality tile (tile / factor), its stride
// max(1, int(lq_tile (1 - overlap))), the picture padded to at least one
// tile, and the tiles' corners in the padded picture.
struct Plan {
  int factor = 1, tile = 0, lq_tile = 0, stride = 0;
  int h = 0, w = 0;      // the picture
  int ph = 0, pw = 0;    // ...padded (replicate) to one low-quality tile
  std::vector<int> tops, lefts;
  int out_h() const noexcept { return h * factor; }
  int out_w() const noexcept { return w * factor; }
  int tiles() const noexcept { return (int)(tops.size() * lefts.size()); }
};
Plan plan(int h, int w, int factor, int tile, float overlap);

// torch's F.interpolate(..., mode="bicubic", align_corners=False) of the
// s x s crop at (y0, x0) of a planar f32 [3, sh, sw] picture, to T x T,
// clamped to [0, 1]: A = -0.75, the source index clamped at the crop's
// own edges (each tile is interpolated alone), each output row's four
// taps summed along x first, then down y -- the order torch's CPU kernel
// takes. s == T copies (and clamps). `dst` planar [3, T, T].
void bicubic_tile(const float* src, int sh, int sw, int y0, int x0, int s,
                  float* dst, int T);

// tiling.py's boundary_aware_window, one axis: 0.5 - 0.5 cos(2 pi i / n),
// its first half 1 at a tile on the picture's leading edge (`lo`), its
// second half at the trailing edge (`hi`).
std::vector<float> window(int n, bool lo, bool hi);

// A picture being assembled: the windowed sum of its tiles over the padded
// output and the windows' sum; upscale() leaves `rgb` normalized and cut to
// [3, h, w] (the picture times its factor) and `wsum` freed.
struct Canvas {
  int h = 0, w = 0;
  std::vector<float> rgb;
  std::vector<float> wsum;
  // What it holds at its largest: the padded sum and weights, then the cut
  // picture beside the sum.
  static std::uint64_t bytes(const Plan& p);
};

// One tile: the 1024 px tile in [0, 1] (`in`, planar [3, T, T]) to its
// output in [0, 1] (`out`, the same shape). `index` of `count`, in the
// pipeline's order (rows, then columns). False ends the pass.
using TileFn = std::function<bool(int index, int count, const float* in,
                                  float* out)>;

// The pass over a planar f32 [3, h, w] picture in [0, 1].
bool upscale(const float* in, const Plan& p, const TileFn& fn, Canvas* out);

// What one picture's pass holds on the host beside the model: the input
// (f32) and, where it is smaller than one tile, its padded copy, one tile
// in and out (f32) with its tap tables and windows, and the canvas.
std::uint64_t host_bytes(const Plan& p);

}  // namespace kandinsky_sr

// The model as the stage runs it: the transformer and the FLUX.1 VAE
// (MetalFlux2Vae, its whitening the scaling factor alone), and one tile
// through them.
class KandinskySr {
 public:
  // The transformer's config off the bundle (MetalKandinskySrDit::
  // config_from_dir of its transformer/).
  static bool configs(const kandinsky_sr::Files& f,
                      MetalKandinskySrDit::Config* dit,
                      std::string* err = nullptr);

  // `vae_i8_tier` (0 accurate .. 3 token_plain, -1 off): the VAE DECODER's
  // 3x3 convs on the hardware int8 convolution at that tier
  // (MetalFlux2Vae::set_accel; a GPU without matrix cores keeps f16). The
  // encode stays f16 (VPIPE_KANDINSKY_SR_VAE_I8=2 takes it too, the A/B).
  static std::unique_ptr<KandinskySr>
  load(std::shared_ptr<WeightSet> ws_dit, std::shared_ptr<WeightSet> ws_vae,
       metal_compute::MetalCompute* mc,
       const MetalKandinskySrDit::Config& dit, bool autotune,
       std::string* err, int vae_i8_tier = -1);
  ~KandinskySr();

  // ONE TILE (KandinskySr's TileFn): `in` / `out` planar f32 [3, T, T] in
  // [0, 1], T the bundle's tile (1024). `after_block(done, total)` as
  // MetalKandinskySrDit::forward takes it.
  bool tile(const float* in, float* out, int t_index, std::string* err,
            const std::function<bool(int, int)>& after_block = {});

  // Where the last tile's time went, wall milliseconds: the pixels into
  // the VAE's dtype, the encode, the latent widened, the transformer's
  // step, the decode, the pixels back.
  struct TileTimes {
    double in = 0, encode = 0, latent = 0, dit = 0, decode = 0, out = 0;
    double total() const noexcept
    {
      return in + encode + latent + dit + decode + out;
    }
  };
  const TileTimes& last_times() const noexcept { return _times; }

  // What a tile holds beside the weights on the GPU: the transformer's
  // forward, its latents and the VAE's pixel and latent buffers -- not the
  // VAE's own working set (the stage books it from the VAE's config:
  // model_memory::vae_decode_scratch_bytes).
  static std::uint64_t tile_bytes(const MetalKandinskySrDit::Config& dit);

  int tile_pixels() const noexcept { return _dit->config().tile * 8; }
  MetalKandinskySrDit& dit() noexcept { return *_dit; }
  MetalFlux2Vae& vae() noexcept { return *_vae; }

 private:
  KandinskySr() = default;
  metal_compute::MetalCompute* _mc = nullptr;
  std::unique_ptr<MetalKandinskySrDit> _dit;
  std::unique_ptr<MetalFlux2Vae> _vae;
  metal_compute::SharedBuffer _img, _lq, _x0, _x0h;
  TileTimes _times;
};

}  // namespace genai
}  // namespace vpipe

#endif
