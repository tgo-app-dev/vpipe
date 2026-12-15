#ifndef VPIPE_GENERATIVE_MODELS_ACE_MUSIC_METAL_ACE_MUSIC_DECODER_H
#define VPIPE_GENERATIVE_MODELS_ACE_MUSIC_METAL_ACE_MUSIC_DECODER_H

// ACE-Music V1 Flash's audio decoder (the repository's decoder/: a
// weights.safetensors of folded F32 tensors and a config.json) on the
// metal-compute backend.
//
// A 25 Hz latent [128, frames] becomes 48 kHz stereo PCM. A spectral
// network predicts each channel's complex spectrum -- a 1-D bottleneck to
// 8192 channels read as a (1024 channel x 8 bin) grid, a pre-split block
// to 2048 channels, then LEFT and RIGHT halves each through the same
// seven up-sampling blocks (time x4, bins 8 -> 2048) and a 7x7 output
// conv to (real, imaginary) -- and a centred f32 inverse STFT (fft 4096,
// hop 480, periodic Hann, the Nyquist bin zero) makes each channel's
// waveform, 1920 samples a latent frame.
//
// A song is decoded in CHUNKS of 128 frames on a 96-frame hop, each
// chunk's centre kept and the pieces butted together with hard cuts --
// the reference's iter_pcm, restated in chunk_plan() below.
//
// HOW IT RUNS. Activations are channel-LAST f16 grids [time][bin][ch]
// with f32 sums: every 3x3 conv is the shared gather conv
// (conv3x3_gemm_*), every 1x1 a steel GEMM (dense_gemm_t_*). Each
// ConvTranspose2d is rewritten as a 3x3 pad-1 conv over its INPUT grid
// with stride_t * stride_f phases of output channels, and those phases
// are put in place by one kernel that also adds the block's nearest-
// upsampled shortcut (in place where the time stride is 1: the phases are
// already the output's layout there). The bottleneck's c * 8 + f split is
// folded into its weight rows. Snakes run in f32 on their own pass; the
// output conv in f32 into the inverse STFT's own layout. Each side runs
// in turn, so the working set is one side's.

#include "apple-silicon/metal-compute/compute-library.h"
#include "apple-silicon/metal-compute/shared-buffer.h"
#include "generative-models/shared/dit-flops.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace vpipe::metal_compute {
class MetalCompute;
class ComputeEncoder;
}

namespace vpipe::genai {

class WeightSet;
class MetalLlamaWeights;

class MetalAceMusicDecoder {
public:
  // One up-sampling block: (in channels, out channels, time stride,
  // bin stride) and the bins it reads.
  struct Block {
    int cin = 0, cout = 0, st = 1, sf = 1, bins = 0;
  };
  struct Config {
    int latent_channels    = 128;
    int fft_size           = 4096;
    int hop_size           = 480;
    int samples_per_latent = 1920;
    int chunk_frames       = 128;
    int chunk_overlap      = 32;
    int sample_rate        = 48000;
    // Off the tensors: the bottleneck's width (8192), the pre-split
    // grid's bins (8) and channels (1024 in, 2048 out), the seven blocks
    // and the output conv's input width (128).
    int bottleneck = 8192;
    int pre_bins   = 8;
    int pre_cin    = 1024;
    int pre_cout   = 2048;
    std::vector<Block> blocks;
    int out_cin    = 128;
    // The spectrum the network ends at: frames a latent frame (4) and
    // bins (2048; the inverse STFT's 2049th, Nyquist, is zero).
    int time_up() const;
    int out_bins() const;
  };

  // decoder/config.json plus the tensors' headers. `dir` is the decoder
  // directory itself.
  static bool config_from_dir(const std::string& dir, Config* out,
                              std::string* err = nullptr);
  // A directory holding ACE-Music's decoder: its config.json names the
  // inverse STFT and the chunking, and weights.safetensors is beside it.
  static bool is_decoder_dir(const std::string& dir);
  // The decoder under a repository root (root/decoder), or `root` itself
  // when that is the decoder. Empty when neither is.
  static std::string decoder_dir(const std::string& root);

  // What a load HOLDS, off the headers: every 1x1 / 3x3 weight and bias
  // in f16 (each transposed conv as its phase conv, 9 * st * sf taps of
  // its input), the snakes' parameters and the output conv in f32 as
  // stored. The loader's buffers add up to this, byte for byte.
  static std::size_t held_bytes(const MetalLlamaWeights& src,
                                const Config& c);
  // The device memory a decode of `frames` latent frames allocates
  // beyond the weights: one chunk's scratch (a chunk is at most
  // chunk_frames long), both sides' spectra included. Exact for what
  // ensure_scratch_ allocates.
  static std::size_t decode_scratch_bytes(const Config& c, int frames);
  // The host memory a decode holds beyond its PCM: the latent chunk's
  // upload copy and both sides' inverse-STFT output.
  static std::size_t decode_host_bytes(const Config& c, int frames);

  static std::unique_ptr<MetalAceMusicDecoder> load(
      std::shared_ptr<WeightSet> ws, metal_compute::MetalCompute* mc,
      const Config& cfg, std::string* err = nullptr);
  ~MetalAceMusicDecoder();

  const Config& config() const { return _cfg; }

  // The reference's chunk rule (iter_pcm): chunks [start, end) of the
  // latent, and the samples of each to keep, [keep0, keep1) counted from
  // the chunk's first sample. Pieces butt: chunk i's last kept sample is
  // chunk i + 1's first's predecessor. A chunk ending at or before
  // `start_sample` is skipped.
  struct Chunk {
    int start = 0, end = 0;
    std::int64_t keep0 = 0, keep1 = 0;
  };
  static std::vector<Chunk> chunk_plan(const Config& c, int frames,
                                       std::int64_t start_sample);

  // Called once per chunk with (done, total). Return false to stop.
  using ProgressFn = std::function<bool(int done, int total)>;

  // `z` is CHANNEL-major [latent_channels, frames] f32 (a TensorBeat
  // [1, 128, frames] without its batch axis). `pcm` comes back PLANAR
  // [2, frames * 1920 - start_sample] f32, left then right, not clamped
  // (the reference does not clamp). `start_sample` in [0, frames * 1920]
  // skips the samples a caller already holds, as iter_pcm's does.
  bool decode(const float* z, int frames, std::int64_t start_sample,
              std::vector<float>* pcm, const ProgressFn& progress = {},
              std::string* err = nullptr);

  // One chunk's network alone, for tests: the latent frames [f0, f1) of
  // `z` (f1 - f0 <= chunk_frames) to both sides' spectra, each
  // [time_up() * (f1 - f0), out_bins(), 2] f32 (real, imaginary).
  bool decode_spectra(const float* z, int frames, int f0, int f1,
                      std::vector<float>* left, std::vector<float>* right,
                      std::string* err = nullptr);

  // The weights this decoder holds (== held_bytes) and the scratch it
  // holds now (<= decode_scratch_bytes of the longest decode).
  std::size_t resident_bytes() const { return _weight_bytes; }
  std::size_t scratch_bytes() const;
  // Give the scratch back (the next decode makes it again).
  void release_scratch();

  // The GPU arithmetic decode() credited to the achieved-FLOP/s meter:
  // every conv and GEMM as the GEMM it runs, the output conv as one of
  // 49 * 128 deep. Credited as each chunk's command buffer retires.
  const GpuFlopsTally& gpu_flops() const noexcept { return _flops; }
  // Chunks decoded since load (tests assert engagement).
  int chunks_decoded() const noexcept { return _chunks; }

private:
  MetalAceMusicDecoder() = default;

  struct Conv {
    metal_compute::SharedBuffer w, b;     // f16 [cout, k * cin], [cout]
    int cin = 0, cout = 0;
  };
  struct Snake {
    metal_compute::SharedBuffer a, ib;    // f32 [n]
    int n = 0;
  };
  struct UpBlock {
    Snake act;
    Conv  conv1, proj, phase;             // phase: [st sf cout, 9 cout]
    int   st = 1, sf = 1, bins = 0;
  };

  bool init_(std::string* err);
  // The scratch of a chunk of T frames, buffer by buffer, in the order
  // of _lat, _bA, _bY, _bZ, _pB, _r0, _r1, _rs, _rb, _spec[0], _spec[1].
  static std::vector<std::size_t> scratch_layout_(const Config& c, int T);
  bool ensure_scratch_(int T);
  bool run_chunk_(const float* z, int frames, int f0, int f1,
                  std::string* err);

  void gemm_(metal_compute::ComputeEncoder& enc,
             const metal_compute::SharedBuffer& x,
             const metal_compute::SharedBuffer& w, std::size_t w_off,
             const metal_compute::SharedBuffer& b, std::size_t b_off,
             const metal_compute::SharedBuffer& y, int M, int N, int K);
  void conv3_(metal_compute::ComputeEncoder& enc,
              const metal_compute::SharedBuffer& in,
              const metal_compute::SharedBuffer& w, std::size_t w_off,
              const metal_compute::SharedBuffer& b, std::size_t b_off,
              const metal_compute::SharedBuffer& out, int H, int W,
              int cin, int cout, const metal_compute::SharedBuffer* res);
  void snake_(metal_compute::ComputeEncoder& enc, const Snake& s,
              const metal_compute::SharedBuffer& in,
              const metal_compute::SharedBuffer& out, std::size_t rows,
              int C, int bins);
  void up_add_(metal_compute::ComputeEncoder& enc,
               const metal_compute::SharedBuffer& p,
               const metal_compute::SharedBuffer& s,
               const metal_compute::SharedBuffer& out, int T, int F,
               int C, int st, int sf);

  metal_compute::MetalCompute* _mc = nullptr;
  Config _cfg;
  std::shared_ptr<WeightSet> _ws;
  std::size_t _weight_bytes = 0;

  // The bottleneck (its conv2 and shortcut rows in grid order), the
  // pre-split block, the seven blocks, the output conv.
  Snake _b_act, _b_act2;
  Conv  _b_conv1, _b_conv2, _b_short;
  UpBlock _pre;
  std::vector<UpBlock> _blocks;
  metal_compute::SharedBuffer _out_w, _out_b;   // f32 [2, 49, cin], [2]

  metal_compute::ComputeLibrary _lib_gemm, _lib_elt, _lib_ace;
  metal_compute::ComputeFunction _fn_gemm32, _fn_gemm64;
  metal_compute::ComputeFunction _fn_conv, _fn_conv_add, _fn_add;
  metal_compute::ComputeFunction _fn_conv64;
  metal_compute::ComputeFunction _fn_snake, _fn_up_add, _fn_out;

  // Scratch for one chunk of `_scratch_T` frames; see scratch_sizes_.
  int _scratch_T = 0;
  metal_compute::SharedBuffer _lat, _bA, _bY, _bZ, _pB;
  metal_compute::SharedBuffer _r0, _r1, _rs, _rb, _spec[2];

  GpuFlopsTally _flops;
  int _chunks = 0;
};

// The reference's Timeline.accept / finish (acemusic/timeline.py),
// restated for a caller that decodes WINDOWS of a song as they arrive and
// publishes one continuous stream: each window's PCM is cross-faded onto
// what the previous window left pending (a linear ramp over the overlap),
// the stable part published, the rest held for the next window. PCM is
// PLANAR [2, n] here (the reference's is [n, 2]); the arithmetic is the
// reference's in f32, sample for sample.
struct AcePcmTimeline {
  struct Window {
    int  start = 0, end = 0;        // latent frames of the song
    bool final = false;
  };
  static constexpr int kContext = 256;      // frames held back a window

  std::int64_t committed = 0;
  std::vector<float> pending[2];

  // `pcm` is the window's decode from `pcm_start` on: (end - start) *
  // 1920 - codec_tail - pcm_start samples a channel (codec_tail 0 for
  // decode() above, which emits every sample). The published piece goes
  // to `out` (planar [2, n]), its first sample's index in the stream to
  // `begin`. False, with `err`, where the reference raises.
  bool accept(const Window& w, const float* pcm, std::int64_t n,
              std::int64_t pcm_start, int codec_tail, std::int64_t* begin,
              std::vector<float>* out, std::string* err = nullptr);
  // Publish what is pending.
  void finish(std::int64_t* begin, std::vector<float>* out);
};

}  // namespace vpipe::genai

#endif  // VPIPE_GENERATIVE_MODELS_ACE_MUSIC_METAL_ACE_MUSIC_DECODER_H
