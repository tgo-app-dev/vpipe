#ifndef VPIPE_STAGES_VISION_NORMAL_FAMILY_H
#define VPIPE_STAGES_VISION_NORMAL_FAMILY_H

// THE FAMILIES normal-estimate runs. The stage is the TASK's -- a picture
// in, each pixel's surface normal out at the picture's size -- and knows
// nothing of a model; a family answers the stage's few questions through
// these interfaces, so a new one is a Family, a Runner and a line in
// families().
//
// A Family is stateless: it tells its checkpoints apart and sizes a run
// from the checkpoint alone -- the plan asks before anything loads. A
// Runner is the loaded model.
//
// A normal is a unit (x, y, z) in the CAMERA's frame, as the family's
// release defines it (Sapiens 2: the picture's x right, y up, z toward
// the camera -- see docs/NORMAL-ESTIMATE.md).

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace vpipe {

class SessionContextIntf;

namespace normal {

// The int8 / SageAttention tiers as this GPU takes them.
struct Accel {
  int i8_tier = -1;     // relayvsr::effective_i8_tier's answer
  bool autotune = true;
  bool sage_attn = false;
  bool sage_pv8 = false;
};

// What a run holds, for the plan: each checkpoint it opens and what the
// load keeps of it, and its working set beside the weights for a picture
// of h x w (the model's and the family's own host buffers; not the
// stage's output beats).
struct Plan {
  std::vector<std::pair<std::string, std::uint64_t>> weights;
  std::function<std::uint64_t(int h, int w)> run_bytes;
};

class Runner {
public:
  virtual ~Runner() = default;
  // The load line.
  virtual std::string describe() const = 0;
  virtual std::vector<std::pair<std::string, std::uint64_t>>
  holdings() const = 0;
  // A planar RGB picture [3, h, w] of bytes (rows `row` apart): its
  // normals planar f32 [3, h, w], and its colour picture u8 [3, h, w] --
  // (n + 1) / 2 * 255, x red, y green, z blue -- where `color` is not
  // null.
  virtual bool estimate(const std::uint8_t* rgb, int w, int h,
                        std::size_t row, float* normals,
                        std::uint8_t* color, std::string* err) = 0;
  virtual void release_scratch() {}
  // The FLOPs its forwards counted since it loaded (0: none counted).
  virtual std::uint64_t flops_counted() const { return 0; }
  // The tiers the load took (-1 / false where the GPU declined).
  virtual int i8_tier() const { return -1; }
  virtual bool sage() const { return false; }
};

class Family {
public:
  virtual ~Family() = default;
  virtual const char* tag() const noexcept = 0;
  virtual const char* name() const noexcept = 0;
  virtual bool recognizes(const std::string& path) const = 0;
  virtual bool plan(const std::string& path, const Accel& accel, Plan* out,
                    std::string* err) const = 0;
  virtual std::unique_ptr<Runner>
  load(const SessionContextIntf* session, const std::string& path,
       const Accel& accel, std::string* err) const = 0;
};

const std::vector<const Family*>& families();
const Family* family_for(const std::string& path);

const Family& sapiens2_normal_family();

}  // namespace normal
}  // namespace vpipe

#endif
