#ifndef VPIPE_STAGES_VISION_REID_FAMILY_H
#define VPIPE_STAGES_VISION_REID_FAMILY_H

// THE RE-IDENTIFICATION FAMILIES person-reid runs. The stage is the
// TASK's -- a picture and its persons' boxes in, an appearance feature
// and an identity each out -- and knows nothing of a model; a family
// turns boxes into features through these two interfaces, so another
// re-identification model (CLIP-ReID, SOLIDER, an OSNet) is a Family, a
// Runner and a line in families(). The identities are the stage's
// (reid-gallery.h), whatever made the features.
//
// A Family is stateless: it tells its checkpoints apart from others', and
// sizes a run from the checkpoint alone -- the plan asks before anything
// loads. A Runner is one loaded model.

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace vpipe {

class SessionContextIntf;

namespace reid {

struct Box {
  float x1 = 0, y1 = 0, x2 = 0, y2 = 0;
};

// What every family is asked for. `bnneck` the feature a family's BNNeck
// makes where it has one (the one that separates identities by a fixed
// similarity), else the backbone's own.
struct Options {
  bool bnneck = true;
  bool flip_test = false;
  int batch = 16;
  // The int8 tiers as this GPU takes them (relayvsr::effective_i8_tier's
  // answer; -1 off).
  int i8_tier = -1;
  bool autotune = true;
};

// What a run holds, for the plan: each checkpoint it opens (the path its
// weight claim names) and what the load keeps of it, and its working set
// beside the weights for a picture of h x w -- the model's and the
// family's host buffers, not the stage's.
struct Plan {
  std::vector<std::pair<std::string, std::uint64_t>> weights;
  // The model's own: its scratch for a forward, and the host's crops,
  // region, resize and a forward's features, for a picture of h x w.
  std::function<std::uint64_t(int h, int w)> run_bytes;
  int dim = 0;   // the feature's width
};

class Runner {
public:
  virtual ~Runner() = default;
  // The load line's description.
  virtual std::string describe() const = 0;
  // A feature's width.
  virtual int dim() const = 0;
  // Each checkpoint and what it holds now.
  virtual std::vector<std::pair<std::string, std::uint64_t>>
  holdings() const = 0;
  // The feature of every box, L2-normalized, [boxes, dim] into *out, off
  // a planar RGB picture [3, h, w] of bytes, rows `row` apart.
  virtual bool embed(const std::uint8_t* rgb, int w, int h,
                     std::size_t row, const std::vector<Box>& boxes,
                     std::vector<float>* out, std::string* err) = 0;
  // Gives the working set back (the next call makes it again).
  virtual void release_scratch() = 0;
  // Whether it runs the stage's int8 keys at all.
  virtual bool takes_accel() const { return true; }
  // The FLOPs its forwards counted since it loaded.
  virtual std::uint64_t flops_counted() const { return 0; }
  // The similarity at which its features name one person, for the
  // stage's match_threshold when the graph sets none.
  virtual float default_threshold() const = 0;
};

class Family {
public:
  virtual ~Family() = default;
  virtual const char* tag() const noexcept = 0;
  virtual const char* name() const noexcept = 0;
  // Whether `path` (a folder or a file, resolved) holds its checkpoint.
  virtual bool recognizes(const std::string& path) const = 0;
  virtual bool plan(const std::string& path, const Options& opt, Plan* out,
                    std::string* err) const = 0;
  virtual std::unique_ptr<Runner>
  load(const SessionContextIntf* session, const std::string& path,
       const Options& opt, std::string* err) const = 0;
};

// Every family, in the order a checkpoint is asked about.
const std::vector<const Family*>& families();
// The family that recognizes `path`; null for none.
const Family* family_for(const std::string& path);

const Family& personvit_family();

// A box as whole pixels of a w x h picture, rounded OUTWARD (floor the
// near edge, ceil the far one) and clamped; false where nothing is left.
bool crop_rect(const Box& b, int w, int h, int* x0, int* y0, int* x1,
               int* y1);

}  // namespace reid
}  // namespace vpipe

#endif
