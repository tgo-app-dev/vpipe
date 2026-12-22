#ifndef VPIPE_STAGES_VISION_DEPTH_FAMILY_H
#define VPIPE_STAGES_VISION_DEPTH_FAMILY_H

// THE FAMILIES depth-estimate runs. The stage is the TASK's -- a picture
// (or a video's frames) in, each pixel's depth out at the picture's size
// -- and knows nothing of a model; a family answers the stage's few
// questions through these interfaces, so a new one is a Family, a Runner,
// a Stream and a line in families().
//
// A Family is stateless: it tells its checkpoints apart, checks its model
// config, and sizes a run from the checkpoint, the config and the use
// alone -- the plan asks before anything loads. A Runner is the loaded
// model; a Stream one picture's prediction or one video's, frame by frame.
//
// What a prediction is differs by model, so it says which:
//   kInverseOverWidth  Depth Pro 2's: inverse depth times the picture's
//                      width over the focal length -- metres need f_px
//   kDepth             depth itself, in `units` ("relative": the model's
//                      own scale, as Depth Anything 3's)

#include "common/flex-data.h"

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace vpipe {

class SessionContextIntf;

namespace depth {

// The int8 / SageAttention tiers as this GPU takes them.
struct Accel {
  int i8_tier = -1;     // relayvsr::effective_i8_tier's answer
  bool autotune = true;
  bool sage_attn = false;
  bool sage_pv8 = false;
};

// How the stage will run the model: a video read as one, and whether the
// caller gives the focal length (a model need not estimate it then).
struct Use {
  bool video = false;
  bool focal_given = false;
};

// One frame as it arrives: planar [3 | 4, h, w] (alpha ignored),
// contiguous. `keep` holds its bytes for as long as the stream may read
// them; a stream that copies what it needs at step() may let it go.
struct Frame {
  enum class Kind { kU8, kF16, kF32 };
  const void* data = nullptr;
  Kind kind = Kind::kU8;
  std::uint64_t tag = 0;
  std::shared_ptr<const void> keep;
};

struct Prediction {
  enum class Kind { kInverseOverWidth, kDepth };
  std::uint64_t tag = 0;
  Kind kind = Kind::kInverseOverWidth;
  std::vector<float> plane;          // [h, w]
  // The focal length (pixels) the prediction assumes or estimated; 0 none.
  float f_px = 0.0f;
  // kDepth's units ("relative", "m").
  std::string units;
  // OPTIONAL: each pixel's confidence (higher surer), [h, w].
  std::vector<float> confidence;
  // OPTIONAL: each pixel's sky score (Depth Anything 3's mono / metric
  // models: sky at 0.3 or more), [h, w].
  std::vector<float> sky;
  // A family's own, merged into the outputs' sideband.
  FlexData extra;
  // OPTIONAL: the camera the family estimated for this frame -- K in the
  // picture's pixels and world-to-camera (OpenCV axes), each row-major;
  // a video's in one world (see the family).
  bool camera = false;
  std::array<float, 9> K{};
  std::array<float, 16> w2c{};
};

class Stream {
public:
  virtual ~Stream() = default;
  virtual int h() const = 0;
  virtual int w() const = 0;
  // A frame in; whatever predictions are ready out (a video's may come
  // later, in order).
  virtual bool step(Frame f, int h, int w, std::vector<Prediction>* out,
                    std::string* err) = 0;
  // The rest out: the end of a picture or a video.
  virtual bool flush(std::vector<Prediction>* out, std::string* err) = 0;
};

// What a run holds, for the plan: each checkpoint it opens and what the
// load keeps of it, and its working set beside the weights for frames of
// h x w (the model's and the frames and predictions it holds; not the
// stage's output beats).
struct Plan {
  std::vector<std::pair<std::string, std::uint64_t>> weights;
  std::function<std::uint64_t(int h, int w)> run_bytes;
  // A prediction's confidence / sky plane (the stage books its port).
  bool confidence = false;
  bool sky = false;
};

class Runner {
public:
  virtual ~Runner() = default;
  // The load line.
  virtual std::string describe() const = 0;
  virtual std::vector<std::pair<std::string, std::uint64_t>>
  holdings() const = 0;
  // A picture's or a video's stream; `f_px` the focal length the caller
  // has for it (0 none: the model's own, where it has one).
  virtual std::unique_ptr<Stream> open(const Use& use, float f_px) = 0;
  virtual void release_scratch() {}
  // The tiers the load took (-1 / 0 where the GPU or the model declined).
  virtual int i8_tier() const { return -1; }
  virtual int sage_mode() const { return 0; }
};

class Family {
public:
  virtual ~Family() = default;
  // Its model-config family ("depth-pro2").
  virtual const char* tag() const noexcept = 0;
  virtual const char* name() const noexcept = 0;
  virtual bool recognizes(const std::string& path) const = 0;
  // A model config of this family (null: the defaults).
  virtual bool check_config(const FlexData& cfg, std::string* err) const = 0;
  virtual bool plan(const SessionContextIntf* session,
                    const std::string& path, const FlexData& cfg,
                    const Accel& accel, const Use& use, Plan* out,
                    std::string* err) const = 0;
  virtual std::unique_ptr<Runner>
  load(const SessionContextIntf* session, const std::string& path,
       const FlexData& cfg, const Accel& accel, const Use& use,
       std::string* err) const = 0;
};

const std::vector<const Family*>& families();
const Family* family_for(const std::string& path);

const Family& depth_pro2_family();
const Family& depth_anything3_family();

}  // namespace depth
}  // namespace vpipe

#endif
