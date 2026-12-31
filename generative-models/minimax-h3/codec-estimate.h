// CodecOPSD codec pruning's signals ESTIMATED on the GPU, where no
// x264 is at hand (codec-x264.h is the exact source).
//
// An H.264-shaped encoder of the reference's luma -- integer
// throughout, so its output is tools/dump_codecopsd_estimate.py's bit
// for bit -- in place of x264's re-encode and the reader:
//   - a picture: intra 16 x 16 (V / H / DC predicted from the source's
//     neighbours) at x264's qp for crf 35, its decoded residual's |sum|
//     scaled by 0.6 (superfast's I4x4 spends less than I16 alone);
//   - a video: frame 0 likewise at crf 33's I qp; every later frame a
//     full +-16 whole-pixel search against the previous frame's
//     reconstruction (SAD + 4 |mv|), the residual quantized as x264
//     quantizes it (bias 11/64) and decimated as it decimates, a skip
//     probed at the median of the neighbours' vectors, intra taken
//     where cheaper and needed. The per-frame qp follows x264's CRF
//     rate model on a low-resolution cost (fitted to its own q, 0.4-0.7
//     qp rms).
// MEASURED against the reader's masks (Jaccard of the DiT's tokens,
// the goldens): pictures 0.76-0.91, videos 0.56-0.83 -- an estimate;
// `exact` when the loaded FFmpeg has libx264.

#pragma once

#include "generative-models/minimax-h3/codec-pruning.h"

#include "apple-silicon/metal-compute/command-stream.h"
#include "apple-silicon/metal-compute/compute-library.h"
#include "apple-silicon/metal-compute/shared-buffer.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vpipe {
namespace metal_compute { class MetalCompute; }
namespace genai {
namespace codecopsd {

class GpuEstimator {
public:
  // Null (and `err`) when the kernels do not load.
  static std::unique_ptr<GpuEstimator> create(
      metal_compute::MetalCompute* mc, std::string* err = nullptr);

  // `rgb` interleaved [frames, h, w, 3] u8, whole tokens (pad_to_tokens's
  // output); a picture is one frame of Kind::kImage.
  bool run(const std::uint8_t* rgb, int frames, int h, int w, Kind kind,
           MacroblockSignals* out, std::string* err = nullptr);

  // The qp each frame was coded at, the last run's.
  const std::vector<int>& qps() const noexcept { return _qps; }

  // The device memory a run holds (each buffer page rounded), and what
  // the buffers hold now; release_scratch gives them back.
  static std::uint64_t scratch_bytes(int frames, int h, int w);
  std::uint64_t held_bytes() const noexcept;
  void release_scratch();

private:
  GpuEstimator() = default;
  bool ensure_(metal_compute::SharedBuffer* b, std::uint64_t bytes,
               std::string* err);

  metal_compute::MetalCompute* _mc = nullptr;
  metal_compute::CommandStream _stream;
  metal_compute::ComputeLibrary _lib;
  metal_compute::ComputeFunction _fn_luma, _fn_lowres, _fn_lcost,
      _fn_intra, _fn_motion, _fn_inter;
  metal_compute::SharedBuffer _rgb, _y, _lo, _lcost, _irec, _rec[2], _ci,
      _ires, _cm, _mv, _motion, _residual, _skip;
  std::vector<int> _qps;
};

}  // namespace codecopsd
}  // namespace genai
}  // namespace vpipe
