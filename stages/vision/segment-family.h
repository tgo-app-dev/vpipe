#ifndef VPIPE_STAGES_VISION_SEGMENT_FAMILY_H
#define VPIPE_STAGES_VISION_SEGMENT_FAMILY_H

// THE FAMILIES segment runs. The stage is the TASK's -- a picture in, the
// masks of what is in it out, one plane an object, at the picture's size
// -- and knows nothing of a model; a family answers the stage's few
// questions through these interfaces, so a new one is a Family, a Runner
// and a line in families().
//
// A Family is stateless: it tells its checkpoints apart and sizes a run
// from the checkpoint alone -- the plan asks before anything loads. A
// Runner is the loaded model.
//
// A family's masks are probabilities in [0, 1] (the stage cuts them to
// binary where asked). A MATTING family's one mask is an alpha matte: it
// says so (Result::soft), and the stage keeps it soft by default.

#include "common/flex-data.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace vpipe {

class SessionContextIntf;

namespace segment {

// The int8 / SageAttention tiers as this GPU takes them.
// ...and whether the load needs a TRACKER (Query::track not kOff).
struct Accel {
  int i8_tier = -1;     // relayvsr::effective_i8_tier's answer
  bool autotune = true;
  bool sage_attn = false;
  bool sage_pv8 = false;
  bool tracker = false;
  // The Neural Engine (a family that takes_ane()): the backbone's
  // feed-forward split with the GPU, with ane_qkv its q / k / v too.
  bool ane_ffn = false;
  bool ane_qkv = false;
  float ane_rows = 0.0f;
  bool ane_int8 = false;
  bool ane_int8_plain = false;
};

// What the stage asks of a picture. A PROMPTED family (SAM 3) finds every
// instance of `prompt` -- a short noun phrase -- scoring over
// `score_threshold`, at most `max_instances` (the best); one that finds a
// fixed thing (a matte) reads none of it.
// An exemplar box in the picture's pixels: `positive` "more like this",
// else "not this".
struct Box {
  float x1 = 0, y1 = 0, x2 = 0, y2 = 0;
  bool positive = true;
};

// An OBJECT to track (a family that takes_objects: SAM 3's tracker): its
// id (the caller's), points in the picture's pixels -- `positive` "this",
// else "not this" -- and / or a box around it.
struct Point {
  float x = 0, y = 0;
  bool positive = true;
};
struct ObjectPrompt {
  int id = 0;
  std::vector<Point> points;
  bool has_box = false;
  Box box;
};
// How objects are segmented: kOff not at all (the text prompt / exemplar
// boxes find instances); kVideo the pictures are a video's frames, each
// object prompted where its prompt arrives and tracked from there;
// kPictures each picture on its own, every object prompted on it.
enum class Track { kOff, kVideo, kPictures };
struct Query {
  std::string prompt;
  std::vector<Box> boxes;
  float score_threshold = 0.3f;
  int max_instances = 16;
  Track track = Track::kOff;
  std::vector<ObjectPrompt> objects;   // this picture's object prompts
  // A video tracked by what `prompt` names (track 'video', no objects):
  // the detector's instances become objects, carried by the tracker.
  bool text_track = false;
  bool empty() const noexcept
  {
    return prompt.empty() && boxes.empty() && objects.empty();
  }
};

// A box list as JSON -- [[x1, y1, x2, y2], ...], an entry's optional fifth
// element its label (1 positive, 0 negative), or objects {x1, y1, x2, y2,
// positive} -- appended to *out; false with *err on a bad entry.
bool parse_boxes(const FlexData& v, std::vector<Box>* out, std::string* err);
// A point list -- [[x, y], ...], an entry's optional third element its
// label (1 positive, 0 negative), or objects {x, y, positive} -- appended.
bool parse_points(const FlexData& v, std::vector<Point>* out,
                  std::string* err);
// An object list -- [{id, points, box}, ...]: `points` as parse_points
// reads them, `box` [x1, y1, x2, y2], at least one of the two; `id` a
// non-negative integer (default: the entry's index + 1) -- appended. Two
// entries of one id are refused.
bool parse_objects(const FlexData& v, std::vector<ObjectPrompt>* out,
                   std::string* err);

// What a run holds, for the plan: each checkpoint it opens and what the
// load keeps of it, and its working set beside the weights for a picture
// of h x w (the model's and the family's own host buffers -- the Result
// included -- not the stage's output beats).
struct Plan {
  std::vector<std::pair<std::string, std::uint64_t>> weights;
  std::function<std::uint64_t(int h, int w)> run_bytes;
  // The most masks a picture can yield (the stage books its outputs by
  // it): 1 for a matte.
  int max_masks = 1;
  // The Neural Engine's modules (CoreML's bytes, claimed as one unit);
  // 0 where none would be built.
  std::uint64_t coreml = 0;
};

// One object found: what it is, how sure, and its box in the picture's
// pixels (x2 / y2 one past the last).
struct Segment {
  int id = -1;                    // a tracked object's id
  std::string label;
  double score = 0.0;
  int x1 = 0, y1 = 0, x2 = 0, y2 = 0;
};

// What a picture yields: `planes` planar f32 [(foreground ? 3 : 0) +
// masks, h, w] -- the foreground's colour premultiplied by its mask (R,
// G, B) first where the family makes one, then each mask -- in [0, 1].
struct Result {
  std::vector<float> planes;
  int masks = 0;
  bool foreground = false;
  bool soft = false;              // the masks are mattes
  std::vector<Segment> segments;  // one a mask
  const float* mask(int i, std::size_t hw) const
  {
    return planes.data() + (std::size_t)((foreground ? 3 : 0) + i) * hw;
  }
};

class Runner {
public:
  virtual ~Runner() = default;
  // The load line.
  virtual std::string describe() const = 0;
  virtual std::vector<std::pair<std::string, std::uint64_t>>
  holdings() const = 0;
  // A planar RGB picture [3, h, w] of bytes (rows `row` apart).
  virtual bool segment(const std::uint8_t* rgb, int w, int h,
                       std::size_t row, const Query& q, Result* out,
                       std::string* err) = 0;
  virtual void release_scratch() {}
  // The end of a video (Track::kVideo): every object and its memories
  // forgotten.
  virtual void end_stream() {}
  // The FLOPs its forwards counted since it loaded (0: none counted).
  virtual std::uint64_t flops_counted() const { return 0; }
  // The tiers the load took (-1 / false where the GPU declined).
  virtual int i8_tier() const { return -1; }
  virtual bool sage() const { return false; }
  // The Neural Engine: whether its modules were tried (after a first
  // picture), what the built ones hold, the rows it took in the last
  // picture (q / k / v, feed-forward) of how many.
  virtual bool ane_attempted() const { return false; }
  virtual std::uint64_t ane_held_bytes() const { return 0; }
  virtual long ane_qkv_rows() const { return 0; }
  virtual long ane_ffn_rows() const { return 0; }
  virtual long ane_split_rows() const { return 0; }
};

class Family {
public:
  virtual ~Family() = default;
  virtual const char* tag() const noexcept = 0;
  virtual const char* name() const noexcept = 0;
  virtual bool recognizes(const std::string& path) const = 0;
  // Whether it needs Query::prompt (the stage refuses an empty one).
  virtual bool takes_prompt() const noexcept { return false; }
  // Whether it tracks objects (Query::objects, Query::track).
  virtual bool takes_objects() const noexcept { return false; }
  // Whether it runs the int8 / SageAttention tiers at all.
  virtual bool takes_accel() const noexcept { return true; }
  virtual bool takes_ane() const noexcept { return false; }
  virtual bool plan(const std::string& path, const Accel& accel,
                    const Query& q, Plan* out, std::string* err) const = 0;
  virtual std::unique_ptr<Runner>
  load(const SessionContextIntf* session, const std::string& path,
       const Accel& accel, std::string* err) const = 0;
};

const std::vector<const Family*>& families();
const Family* family_for(const std::string& path);

const Family& sapiens2_matting_family();
const Family& sam3_family();

// The box of a mask's pixels above `threshold` (all zero: none, false).
bool mask_box(const float* m, int w, int h, float threshold, Segment* out);

}  // namespace segment
}  // namespace vpipe

#endif
