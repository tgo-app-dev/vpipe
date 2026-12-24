#ifndef VPIPE_GENERATIVE_MODELS_SEEDVR2_METAL_SEEDVR2_VAE_H
#define VPIPE_GENERATIVE_MODELS_SEEDVR2_METAL_SEEDVR2_VAE_H

#include "apple-silicon/metal-compute/command-stream.h"
#include "apple-silicon/metal-compute/compute-library.h"
#include "apple-silicon/metal-compute/metal-compute.h"
#include "apple-silicon/metal-compute/shared-buffer.h"
#include "generative-models/shared/dit-flops.h"

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace vpipe {
namespace genai {

class WeightSet;   // generative-models/weight-set.h

// SeedVR2's video VAE (Comfy-Org/SeedVR2 vae/seedvr2_ema_vae_fp16): SD3's
// AutoencoderKL inflated to CAUSAL 3-D -- four levels of 128 / 256 / 512 /
// 512 channels, 16 latents, x8 in space and x4 in time (the second and
// third encoder levels halve time, the first two decoder levels double
// it), every 3 x 3 x 3 convolution causal (the clip's first frame
// replicated twice ahead), GroupNorm (32 groups, eps 1e-6) PER FRAME, a
// single-head attention over each frame's pixels in the mid blocks. The
// latent is the posterior mean times 0.9152, with no shift.
//
// RUN A FRAME AT A TIME. Nothing in the network reads across frames but
// the causal convolutions, so each keeps the two frames before (its
// "window") and the clip streams through: an encode takes 1 + 4 n pixel
// frames to 1 + n latents, a decode the reverse. That is exactly the
// whole-clip network (the reference's slicing is the same identity), at
// one frame's activations a level. Activations are f32 channel-last;
// every convolution is Vidu's implicit GEMM (operands rounded to half,
// f32 sums -- the reference runs fp16), on the matrix cores where the GPU
// has them.
class MetalSeedVr2Vae {
 public:
  static constexpr float kScale = 0.9152f;

  static std::unique_ptr<MetalSeedVr2Vae>
  load(std::shared_ptr<WeightSet> ws, metal_compute::MetalCompute* mc,
       bool encoder, bool decoder, std::string* err);
  ~MetalSeedVr2Vae();

  // The clip's frame t into `dst` (f32 [3, H, W], -1..1; GPU-visible).
  using FrameIn = std::function<bool(int t, float* dst)>;
  // Frame t of the decode: f32 [3, H, W], about -1..1 (unclamped).
  using FrameOut = std::function<bool(int t, const float* src)>;

  // ENCODE `frames` (1 + 4 n) of H x W (multiples of 16) into `latent`
  // f32 [16, 1 + n, H / 8, W / 8] (allocated when small). `frame(t, dst)`
  // fills each frame as it is needed.
  bool encode(int frames, int H, int W, const FrameIn& frame,
              metal_compute::SharedBuffer* latent, std::string* err);
  // DECODE `latent` f32 [16, T, h, w]: 1 + 4 (T - 1) frames of 8h x 8w,
  // each handed to `out` as it is made; false from `out` stops.
  bool decode(const metal_compute::SharedBuffer& latent, int T, int h, int w,
              const FrameOut& out, std::string* err);

  // STREAMING, a frame at a time: a session holds the causal windows
  // between pushes. `single`: the clip is one frame (no window is kept).
  struct Session;
  class SessionPtr {
   public:
    SessionPtr();
    ~SessionPtr();
    SessionPtr(SessionPtr&&) noexcept;
    SessionPtr& operator=(SessionPtr&&) noexcept;
    explicit operator bool() const noexcept { return s != nullptr; }
    std::unique_ptr<Session> s;
  };
  SessionPtr begin(bool encoder, int H, int W, bool single,
                   std::string* err);
  // One pixel frame (host f32 [3, H, W], -1..1); the latent it completes,
  // if any, into `latent` (host f32 [16, H / 8, W / 8]): the clip's first
  // frame and every fourth after.
  bool encode_push(SessionPtr& s, const float* px, float* latent,
                   bool* emitted, std::string* err);
  // One latent (host f32 [16, h, w]); its frames (1 for the first, then
  // 4) handed to `out` in order.
  bool decode_push(SessionPtr& s, const float* latent, const FrameOut& out,
                   std::string* err);

  // The working set of one encode / decode at a size, beside the weights
  // (both causal windows and one frame's activations a level; the clip's
  // own buffers are the caller's). `frames` > 1 keeps the windows.
  static std::uint64_t encode_bytes(int frames, int H, int W);
  static std::uint64_t decode_bytes(int T, int h, int w);
  // ...in two parts: the activations every session shares (`bufs`), and
  // one session's causal windows (`wins`), which each tile keeps.
  static void encode_parts(int frames, int H, int W, std::uint64_t* bufs,
                           std::uint64_t* wins);
  static void decode_parts(int T, int h, int w, std::uint64_t* bufs,
                           std::uint64_t* wins);
  std::uint64_t held_bytes() const noexcept { return _held; }
  static std::uint64_t weight_bytes(bool encoder, bool decoder);

  // Give the working set back (between pictures / clips).
  void release_scratch();

  bool uses_matrix_cores() const noexcept;
  const GpuFlopsTally& gpu_flops() const noexcept { return _flops; }

  struct Conv;
  struct Norm;
  struct Res;
  struct Attn;
  struct Net;

 private:
  MetalSeedVr2Vae() = default;
  struct Run;
  bool load_net_(bool enc, std::string* err);

  metal_compute::MetalCompute* _mc = nullptr;
  std::shared_ptr<WeightSet> _ws;
  std::unique_ptr<Net> _enc, _dec;
  metal_compute::ComputeLibrary _lib, _lib_v, _lib_vn, _lib_attn;
  metal_compute::ComputeFunction _fn_part, _fn_stat, _fn_apply, _fn_window,
      _fn_half, _fn_shuffle, _fn_split, _fn_in, _fn_out;
  metal_compute::ComputeFunction _fn_conv_f, _fn_conv_h;
  metal_compute::ComputeFunction _fn_attn, _fn_attn_split[2];
  bool _nax = false, _split = false;
  metal_compute::SharedBuffer _dummy;
  metal_compute::CommandStream _stream;
  // The activations, shared by every session (one runs at a time).
  std::map<std::string, metal_compute::SharedBuffer> _bufs;
  std::uint64_t _held = 0;
  GpuFlopsTally _flops;
};

}  // namespace genai
}  // namespace vpipe

#endif
