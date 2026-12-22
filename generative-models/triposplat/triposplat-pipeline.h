#ifndef VPIPE_GENERATIVE_MODELS_TRIPOSPLAT_TRIPOSPLAT_PIPELINE_H
#define VPIPE_GENERATIVE_MODELS_TRIPOSPLAT_TRIPOSPLAT_PIPELINE_H

#include "generative-models/triposplat/metal-triposplat-decoder.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace vpipe {
class FlexData;
class SessionContextIntf;
namespace metal_compute {
class MetalCompute;
}
namespace genai {

class MetalDinov3;
class MetalFlux2Vae;
class MetalTripoSplatFlow;

// TripoSplat's own parameters, as its model-config source emits them
// ({model_family: "triposplat", +steps, +guidance_scale, +shift,
// +gaussians, +erode_radius, +image_encoder, +vae}) -- one parse for the
// source and the family, so both refuse the same things.
struct TripoSplatParams {
  static constexpr const char* kFamily = "triposplat";
  int steps = 20;              // 1 .. 200
  double guidance = 3.0;       // 1 = no guidance, up to 20
  double shift = 3.0;          // the schedule's, 0.1 .. 20
  int gaussians = 262144;      // 32768 .. 262144
  int erode = 1;               // the alpha's erosion radius, 0 .. 8
  std::string image_encoder;   // DINOv3 ViT-H+ elsewhere ("" = the repo's)
  std::string vae;             // the FLUX.2 VAE elsewhere
  // Null: the defaults.
  static bool from_flex(const FlexData& cfg, TripoSplatParams* out,
                        std::string* err);
};

// TRIPOSPLAT, IMAGE TO 3D GAUSSIANS (VAST-AI-Research/TripoSplat, MIT;
// TripoSplatPipeline): a cut-out picture -> N Gaussians (32,768 .. 262,144).
//
//   picture -> its shorter side to 1024 (Pillow's LANCZOS), the alpha
//     eroded a pixel, a square crop 1.2x the alpha's box, 1024^2,
//     composited on black
//   -> DINOv3 ViT-H/16+ (every token, its final norm then a plain layer
//     norm) beside the FLUX.2 VAE's SAMPLED latent, patchified and
//     whitened: 4101 tokens of 1280 and of 128
//   -> the flow model (MetalTripoSplatFlow): 8192 x 16 latent tokens and a
//     camera token from noise, Euler, the schedule shifted (3), guidance
//     against the zero condition (3), 20 steps
//   -> the decoder (MetalTripoSplatDecoder): an octree places N / 32
//     points, 32 Gaussians each.
//
// The reference's noise is a torch generator from the seed -- the VAE's
// posterior, then the latent, then the camera -- drawn here as torch's
// CPU generator draws it (a CUDA run draws other numbers). Its octree
// sampling draws from torch's unseeded global generator; this draws from
// a stream of its own off the seed. Its background removal (BiRefNet) is
// not here: a picture without transparency is refused.
class TripoSplat {
 public:
  struct Paths {
    std::string root;      // VAST-AI/TripoSplat
    std::string flow;      // diffusion_models/triposplat_fp16.safetensors
    std::string decoder;   // vae/triposplat_vae_decoder_fp16.safetensors
    std::string dino;      // clip_vision/dino_v3_vit_h.safetensors
    std::string vae;       // vae/flux2-vae.safetensors
  };
  // `root` (the repository, or any file of it) and, where named, the
  // image encoder and the VAE elsewhere (each a file or a directory
  // holding it).
  static bool resolve(const std::string& root, const std::string& dino,
                      const std::string& vae, Paths* out, std::string* err);
  // Whether `path` is TripoSplat's (its flow model's file in its layout).
  static bool recognizes(const std::string& path);

  struct Options {
    std::uint64_t seed = 42;
    int steps = 20;
    double guidance = 3.0;
    double shift = 3.0;
    int gaussians = 262144;
    int erode = 1;
    // The flow model's and the decoder's int8 GEMM tier (-1 off; see
    // MetalTripoSplatFlow::Config).
    int i8_tier = -1;
    bool autotune = true;
  };
  static constexpr int kMinGaussians = 32768;
  static constexpr int kMaxGaussians = 262144;
  // The count the reference runs for `n`: refused outside [32768,
  // 262144] (false), rounded to a multiple of 32 (half to even).
  static bool gaussian_count(int n, int* out, std::string* err);
  // The flow's times, shift t / (1 + (shift - 1) t) over linspace(1, 0).
  static std::vector<double> schedule(int steps, double shift);

  static std::unique_ptr<TripoSplat>
  open(const Paths& paths, metal_compute::MetalCompute* mc,
       const SessionContextIntf* session, int i8_tier, bool autotune,
       std::string* err);
  ~TripoSplat();

  struct Result {
    MetalTripoSplatDecoder::Gaussians gaussians;   // the reference's frame
    std::vector<std::uint8_t> prepared;   // planar u8 [3, 1024, 1024]
    std::vector<float> camera;            // the flow's camera token [5]
    double flops = 0;
    struct Phase {
      const char* name;
      double seconds;
      double flops;
    };
    std::vector<Phase> phases;   // encode, flow, decode
    long i8_gemms = 0;
  };
  // `rgba` planar u8 [4, h, w]. `progress(fraction, what)`; `stop()`
  // asked between forwards (a stop returns false with an empty error).
  bool run(const std::uint8_t* rgba, int h, int w, const Options& o,
           Result* out, std::string* err,
           const std::function<void(double, const char*)>& progress = {},
           const std::function<bool()>& stop = {});

  // The reference's preprocess_image (without BiRefNet), byte for byte:
  // planar u8 [3, 1024, 1024]. False where the picture has no
  // transparency or no opaque pixel.
  static bool preprocess(const std::uint8_t* rgba, int h, int w, int erode,
                         std::vector<std::uint8_t>* rgb, std::string* err);

  // The parts' figures for the plan, off the files: each checkpoint and
  // what a load holds of it, at a tier.
  static bool plan_weights(const Paths& p, int i8_tier,
                           std::vector<std::pair<std::string,
                                                 std::uint64_t>>* out,
                           std::string* err);
  // What a picture holds at its largest beside the weights, at `gaussians`
  // (the flow's forward, or the encoders, or the decoder, whichever is
  // more, with the run's host buffers).
  static std::uint64_t run_bytes(int gaussians, int i8_tier = -1,
                                 bool autotune = true);

  // The parts (tests).
  MetalDinov3* dino() const noexcept { return _dino.get(); }
  MetalFlux2Vae* vae() const noexcept { return _vae.get(); }
  MetalTripoSplatFlow* flow() const noexcept { return _flow.get(); }
  MetalTripoSplatDecoder* decoder() const noexcept { return _dec.get(); }
  std::vector<std::pair<std::string, std::uint64_t>> holdings() const;

  // The picture's two token sets from a prepared picture, with the VAE's
  // posterior noise f32 [32, 128, 128] (tests feed the reference's).
  bool encode(const std::vector<std::uint8_t>& rgb,
              const std::vector<float>& noise, std::vector<float>* f1,
              std::vector<float>* f2, std::string* err);
  // The sampler from given noise (tests).
  bool sample(const std::vector<float>& noise_lat,
              const std::vector<float>& noise_cam, const Options& o,
              std::vector<float>* lat, std::vector<float>* cam,
              std::string* err,
              const std::function<void(double, const char*)>& progress = {},
              const std::function<bool()>& stop = {});

 private:
  TripoSplat() = default;
  Paths _paths;
  metal_compute::MetalCompute* _mc = nullptr;
  const SessionContextIntf* _session = nullptr;
  std::unique_ptr<MetalDinov3> _dino;
  std::unique_ptr<MetalFlux2Vae> _vae;
  std::unique_ptr<MetalTripoSplatFlow> _flow;
  std::unique_ptr<MetalTripoSplatDecoder> _dec;
};

}  // namespace genai
}  // namespace vpipe

#endif
