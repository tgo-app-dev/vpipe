#ifndef VPIPE_STAGES_VISION_POSE_FAMILY_H
#define VPIPE_STAGES_VISION_POSE_FAMILY_H

// THE POSE FAMILIES pose-estimate runs. The stage is the TASK's -- a
// picture and the persons' boxes in, keypoints out -- and knows nothing of
// a model; each family answers the stage's few questions through these
// two interfaces, so a new one (DWPose, RTMW-3D, SAM 3D Body) is a Family,
// a Runner and a line in families().
//
// A Family is stateless: it tells its checkpoints apart from others', and
// sizes a run from the checkpoint and its model config alone -- the plan
// asks before anything loads. A Runner is one loaded model.
//
// What a Person (pose-record.h) carries is what every family shares: the
// box it was found in and 2-D keypoints in the picture's pixels. A
// family that reads more -- 3-D keypoints (RTMW-3D), a body mesh and
// camera (SAM 3D Body) -- puts it in `extra` under the keys
// docs/POSE-ESTIMATE.md reserves, and the stage writes them through.

#include "common/flex-data.h"
#include "generative-models/pose/pose-skeleton.h"
#include "stages/vision/pose-record.h"
#include "stages/vision/pose-topdown.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace vpipe {

class SessionContextIntf;

namespace pose {

// The int8 / SageAttention tiers as this GPU takes them.
struct Accel {
  int i8_tier = -1;     // relayvsr::effective_i8_tier's answer
  bool autotune = true;
  bool sage_attn = false;
  bool sage_pv8 = false;
};

// What a run holds, for the plan: each checkpoint it opens (the path its
// weight claim names) and what the load keeps of it, and its working set
// beside the weights for a picture of h x w -- the model's and the
// family's host buffers, not the stage's.
struct Plan {
  std::vector<std::pair<std::string, std::uint64_t>> weights;
  std::function<std::uint64_t(int h, int w)> run_bytes;
};

class Runner {
public:
  virtual ~Runner() = default;
  // The load line's description ("Sapiens 1B (Goliath, 308 keypoints),
  // 40 blocks x 1536, on the matrix cores, ...").
  virtual std::string describe() const = 0;
  virtual const genai::pose::Skeleton& skeleton() const = 0;
  // Each checkpoint and what it holds now.
  virtual std::vector<std::pair<std::string, std::uint64_t>>
  holdings() const = 0;
  // The keypoints of every person in `persons` (their boxes in), off a
  // planar RGB picture [3, h, w] of bytes, rows `row` apart.
  virtual bool estimate(const std::uint8_t* rgb, int w, int h,
                        std::size_t row, std::vector<Person>* persons,
                        std::string* err) = 0;
  // Gives the working set back (the next call makes it again).
  virtual void release_scratch() = 0;
  // Whether it runs the stage's int8 / Sage keys (Accel) at all.
  virtual bool takes_accel() const { return true; }
  // The FLOPs its forwards counted since it loaded (the meter's
  // credits; 0 for a family that counts none).
  virtual std::uint64_t flops_counted() const { return 0; }
};

class Family {
public:
  virtual ~Family() = default;
  // Its model-config family ("sapiens-pose").
  virtual const char* tag() const noexcept = 0;
  virtual const char* name() const noexcept = 0;
  // Whether `path` (a folder or a file, resolved) holds its checkpoint.
  virtual bool recognizes(const std::string& path) const = 0;
  // Its model config parsed (null: the release's defaults).
  virtual bool check_config(const FlexData& cfg, std::string* err) const = 0;
  virtual bool plan(const std::string& path, const FlexData& cfg,
                    const Accel& accel, Plan* out,
                    std::string* err) const = 0;
  virtual std::unique_ptr<Runner>
  load(const SessionContextIntf* session, const std::string& path,
       const FlexData& cfg, const Accel& accel, std::string* err) const = 0;
};

// Every family, in the order a checkpoint is asked about.
const std::vector<const Family*>& families();
// The family that recognizes `path`; null for none.
const Family* family_for(const std::string& path);

// The families.
const Family& sapiens_pose_family();
const Family& rtmw_pose_family();

}  // namespace pose
}  // namespace vpipe

#endif
