#ifndef VPIPE_GENERATIVE_MODELS_DEPTH_PRO_2_DEPTH_PRO2_STREAM_H
#define VPIPE_GENERATIVE_MODELS_DEPTH_PRO_2_DEPTH_PRO2_STREAM_H

#include "common/flex-data.h"
#include "generative-models/depth-pro-2/metal-depth-pro2.h"

#include <cstdint>
#include <deque>
#include <memory>
#include <string>
#include <vector>

namespace vpipe {
namespace genai {

// DEPTH PRO 2'S OWN PARAMETERS, as a `depth-pro2-model-config` source
// emits them (stages/model-config-source.h) and a depth stage reads them:
// the family tag, and the keys that are this model's rather than any
// depth model's -- its focal-length estimator and how its stream reads a
// video. A key the object does not carry keeps the release's default.
struct DepthPro2Params {
  static constexpr const char* kFamily = "depth-pro2";

  // "auto": the estimator beside the depth model, else the models-DB's;
  // "none": no estimator; else a models-DB key or a folder.
  std::string focal_dir = "auto";
  // A video: clips cross-faded (true) or a frame at a time over a cache.
  bool buffered = true;
  int window = 16;
  int overlap = 4;

  // The object's keys onto `out` (defaults where absent); false with
  // `err` set where one is out of range or of the wrong kind. The family
  // tag is not checked here: the consumer matches it.
  static bool from_flex(const FlexData& fd, DepthPro2Params* out,
                        std::string* err);
};

// A SESSION OVER ONE VIDEO, as the reference's DepthStream: each frame's
// prediction returned once, in order, never revised.
//
// Buffered: clips of `window` frames overlapping by `overlap`, the
// overlaps cross-faded (a linear ramp, no scale fit). Unbuffered: a clip
// of one frame, attending the `window - 1` before it through the model's
// rings. A window of 1 is one picture at a time. The focal length is the
// one given, else the lower median of the focal estimator's fields of
// view over every clip so far, kept once `window` estimates are in (none
// without an estimator: depth stays unknown).
class DepthPro2Stream {
 public:
  struct Frame {
    MetalDepthPro2::Picture pic;
    std::shared_ptr<const void> keep;   // holds pic.data
    std::uint64_t tag = 0;              // the caller's, handed back
  };
  struct Prediction {
    std::vector<float> inv;   // focal-normalized inverse depth, h x w
    float f_px = 0.0f;        // 0: unknown
    std::uint64_t tag = 0;
  };

  // `focal` may be null; `f_px` > 0 is given.
  DepthPro2Stream(MetalDepthPro2* depth, MetalDepthPro2* focal, int window,
                  int overlap, float f_px, bool buffered);
  ~DepthPro2Stream();

  // The frame's size is the stream's: a frame of another size is refused
  // (flush, then open a new stream).
  bool step(Frame f, int h, int w, std::vector<Prediction>* out,
            std::string* err);
  bool flush(std::vector<Prediction>* out, std::string* err);

  int h() const noexcept { return _h; }
  int w() const noexcept { return _w; }
  // Frames held (inputs not yet returned or kept as a clip's context) and
  // predictions held for the next cross-fade.
  std::size_t frames_held() const noexcept { return _frames.size(); }
  std::size_t predictions_held() const noexcept { return _held.size(); }
  int clip() const noexcept { return _clip; }
  float f_px() const noexcept { return _f_px; }

 private:
  bool predict_(int length, int keep, std::vector<Prediction>* out,
                std::string* err);
  bool focal_(const std::vector<MetalDepthPro2::Picture>& pics, float* f,
              std::string* err);
  void emit_(int count, float f, std::vector<Prediction>* out);

  MetalDepthPro2* _depth;
  MetalDepthPro2* _focal;
  int _window, _overlap, _clip;
  float _f_px;      // > 0 once given or settled
  std::vector<std::array<float, 2>> _fovs;
  std::unique_ptr<MetalDepthPro2::Cache> _cache;
  std::deque<Frame> _frames;
  struct Held {
    std::vector<float> inv;
    std::uint64_t tag;
  };
  std::vector<Held> _held;
  int _new = 0;
  int _h = 0, _w = 0;
};

}  // namespace genai
}  // namespace vpipe

#endif
