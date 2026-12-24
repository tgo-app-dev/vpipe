#ifndef VPIPE_GENERATIVE_MODELS_SEEDVR2_SEEDVR2_STREAM_H
#define VPIPE_GENERATIVE_MODELS_SEEDVR2_SEEDVR2_STREAM_H

#include "apple-silicon/metal-compute/metal-compute.h"
#include "generative-models/seedvr2/metal-seedvr2-dit.h"
#include "generative-models/seedvr2/metal-seedvr2-vae.h"

#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace vpipe {

class WaveletColorFix;

namespace genai {

// SeedVR2's restoration of a clip, as ComfyUI's SeedVR2 workflow runs it
// (comfy_extras/nodes_seedvr.py, read as data) from the resized frames on:
//
//   SeedVR2Preprocess  clamp to 0..1, zero-pad bottom / right to a multiple
//                      of 16, make the clip 1 + 4n frames by repeating its
//                      last (1 stays 1, 2..4 become 5);
//   VAEEncode          (x 2 - 1), the posterior mean x 0.9152;
//   SeedVR2TemporalChunk / Merge
//                      the latent cut into chunks of `chunk_latents`
//                      overlapping by `overlap`, each restored on its own
//                      and cross-faded back (a Hann fade over the middle
//                      third of each overlap);
//   KSampler           one Euler step from sigma 1 at the noise torch's CPU
//                      generator draws for the chunk at `seed`: x0 = noise
//                      - v(noise | latent | 1, t = 1000);
//   VAEDecode          the frames, (x + 1) / 2 clamped;
//   SeedVR2PostProcessing
//                      cut back to the frame's size, the colour matched to
//                      the frame as it came ('wavelet' / 'adain', or
//                      'none'), cut to even sides.
//
// A STREAM: frames are encoded as they come (the VAE is causal), a chunk
// restored once its latents are in, decoded as each latent is final, and
// handed out in order -- so the stage holds a chunk's latents, not the
// clip's frames. Whole-clip chunking (`chunk_latents` 0) holds the latents
// until the end. The result is the same either way: nothing but the chunk
// rule decides what is restored together.
class Seedvr2Stream {
 public:
  enum class Color { kNone, kWavelet, kAdain };
  struct Options {
    int chunk_latents = 0;   // 0: the whole clip at once
    int overlap = 0;         // latent frames shared by adjacent chunks
    std::uint64_t seed = 959948902156062ull;
    Color color = Color::kNone;
    // ComfyUI's tiled VAE (tiled_vae): the frame encoded and decoded in
    // `tile`-pixel tiles overlapping by `tile_overlap`, blended by cosine
    // ramps. 0: the whole frame (what the reference runs where it fits).
    int tile = 0;
    int tile_overlap = 64;
  };

  Seedvr2Stream(MetalSeedVr2Dit* dit, MetalSeedVr2Vae* vae,
                metal_compute::MetalCompute* mc, const Options& o);
  ~Seedvr2Stream();

  // Where a chunk is, as it goes: its frames READ (encoded) toward it, its
  // transformer's blocks RESTORING it, its frames DECODED -- each a count
  // of its own over the chunk's frames, first .. last (0-based, the clip's
  // own frames; padding left out). A chunk's restore and decode are one
  // call of push() or finish(), minutes long on a big frame: without this
  // nothing moves until its frames come out. Encode's total is 0 where the
  // clip is one chunk (its length not known until it ends).
  enum class Step { kEncode, kRestore, kDecode };
  using Progress = std::function<void(Step, int done, int total,
                                      std::int64_t first,
                                      std::int64_t last)>;
  void set_progress(Progress p) { _progress = std::move(p); }

  // One frame, f32 planar [3, h, w] in 0..1 (the resized picture); every
  // frame of a stream one size. `stop` is asked between frames, between
  // the transformer's blocks and between the latents decoded: a stop
  // inside a chunk ends it there (true, no error). A push or finish with
  // stop() true takes nothing and encodes nothing. The state stays
  // whole: the stopped chunk would run again if pushed on.
  bool push(const float* frame, int h, int w, std::string* err,
            const std::function<bool()>& stop = {});
  // The clip's end: the padding frames, the last chunk, the last latents.
  bool finish(std::string* err, const std::function<bool()>& stop = {});

  // A frame out: f32 planar [3, h, w] in 0..1 (h, w even), valid until the
  // next call to next().
  struct Frame {
    std::int64_t index = 0;
    int h = 0, w = 0;
    const float* px = nullptr;
  };
  bool next(Frame* f);
  std::int64_t frames_in() const noexcept { return _in; }
  std::int64_t frames_out() const noexcept { return _out_n; }
  int chunks() const noexcept { return _chunks_run; }
  // Where the time went: seconds and GFLOP counted by each part.
  struct Meter {
    double s = 0.0;
    double gflop = 0.0;
  };
  const Meter& dit_meter() const noexcept { return _m_dit; }
  const Meter& encode_meter() const noexcept { return _m_enc; }
  const Meter& decode_meter() const noexcept { return _m_dec; }

  // What a stream of h x w frames holds beside the models: the DiT's
  // forward at a chunk, the VAE's encode and decode, and the host's
  // latents, references and frames out.
  static std::uint64_t run_bytes(const MetalSeedVr2Dit::Config& dit, int h,
                                 int w, int chunk_latents, int frames,
                                 Color color, int tile = 0,
                                 int tile_overlap = 64);

 private:
  struct Tile {
    int y0 = 0, y1 = 0, x0 = 0, x1 = 0;   // in the input's units
    bool whole = false;
    std::vector<float> wy, wx;           // the output's weights
    MetalSeedVr2Vae::SessionPtr s;
  };
  static std::vector<Tile> tiles_(int h, int w, int ti_h, int ti_w, int ov_h,
                                  int ov_w, int num, int den, int blend_h,
                                  int blend_w);
  static void accumulate_(const Tile& t, const float* src, int C, int oh,
                          int ow, int ys, int xs, int H, int W, float* acc,
                          float* cnt);
  static void normalize_(float* acc, int C, std::size_t plane,
                         const float* cnt);
  bool begin_tiles_(bool encoder, bool single, std::string* err);
  bool encode_(const float* padded01, std::string* err);
  bool chunks_(bool final, std::string* err,
               const std::function<bool()>& stop);
  bool decode_(int upto, std::string* err,
               const std::function<bool()>& stop);
  // A chunk of latents [start, end)'s frames, first .. last (clamped to
  // the frames given: padding is not the clip's).
  std::int64_t first_frame_(int start) const;
  std::int64_t last_frame_(int end) const;
  void encode_progress_();
  bool emit_(int k, const float* raw, std::string* err);

  MetalSeedVr2Dit* _dit;
  MetalSeedVr2Vae* _vae;
  metal_compute::MetalCompute* _mc;
  Options _o;
  int _h = 0, _w = 0;          // the frames as given
  int _H = 0, _W = 0;          // padded to 16
  std::int64_t _in = 0;        // frames given
  std::int64_t _out_n = 0;     // frames handed out
  bool _finished = false;
  std::vector<float> _first;   // the first frame, padded, until we know
  std::vector<float> _last;    // the last frame, padded (for the padding)
  std::vector<float> _px;      // a frame for the encode (-1..1)
  std::deque<std::vector<float>> _refs;   // frames given, for the colour
  std::int64_t _ref0 = 0;      // the index of _refs.front()
  std::vector<Tile> _etiles, _dtiles;
  bool _single = false;
  std::vector<float> _tl;                 // a tile's input
  std::vector<std::vector<float>> _facc;  // decoded frames, accumulated
  std::vector<float> _fcnt;
  Meter _m_dit, _m_enc, _m_dec;
  std::vector<std::vector<float>> _lat;   // encoded latents, [16, h, w]
  std::vector<std::vector<float>> _merged;
  int _lat0 = 0;               // index of _lat[0] / _merged[0]
  int _next_start = 0;         // the next chunk's first latent
  int _filled = 0;             // latents merged so far
  int _final = 0;              // latents final (no chunk will touch them)
  int _decoded = 0;            // latents decoded
  int _chunks_run = 0;
  metal_compute::SharedBuffer _noise, _cond, _x0;
  std::deque<std::vector<float>> _ready;
  std::deque<std::int64_t> _ready_idx;
  std::vector<float> _cur;
  std::unique_ptr<WaveletColorFix> _wave;
  Progress _progress;
};

}  // namespace genai
}  // namespace vpipe

#endif
