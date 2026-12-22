#ifndef VPIPE_STAGES_GAUSSIANS_GAUSSIANS_FAMILY_H
#define VPIPE_STAGES_GAUSSIANS_GAUSSIANS_FAMILY_H

// THE FAMILIES generate-gaussians runs. The stage is the TASK's -- one or
// more views of a scene or an object in, a cloud of 3-D Gaussians out --
// and knows nothing of a model; each family answers the stage's few
// questions through these interfaces, so a new one is a Family, a Runner
// and a line in families().
//
// Two shapes of model are meant to fit, and the interfaces carry what
// both need:
//   - A GENERATOR from ONE picture of an object (TripoSplat): a cut-out
//     picture (alpha, or a mask beside it) in, a sampled cloud of a fixed
//     count out, the hidden sides invented. No camera in; its own camera
//     guess out (`Output::cameras`).
//   - A FEED-FORWARD RECONSTRUCTOR from N views of a scene (Depth
//     Anything 3's Gaussian head): N pictures in, OPTIONALLY each view's
//     camera (intrinsics, extrinsics), one Gaussian a pixel out, with
//     the cameras it estimated and, as by-products, depth and confidence
//     maps (`Output::extra`).
//
// A Family is stateless: it tells its checkpoints apart, says what input
// it takes (Requirements), and sizes a run from the checkpoint and its
// model config alone -- the plan asks before anything loads. A Runner is
// one loaded model.

#include "common/flex-data.h"
#include "stages/camera-record.h"
#include "stages/gaussians/gaussians-format.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace vpipe {

class SessionContextIntf;

namespace gaussians {

// The int8 / SageAttention tiers as this GPU takes them.
struct Accel {
  int i8_tier = -1;     // relayvsr::effective_i8_tier's answer
  bool autotune = true;
  bool sage_attn = false;
  bool sage_pv8 = false;
};

// A view's camera and its record, vpipe.cameras/1 (stages/camera-record.h:
// depth-estimate writes it too).
using camera_record::Camera;
using camera_record::cameras_from_flex;
using camera_record::cameras_to_flex;

// One view: planar u8 [channels, height, width], contiguous, channels 3
// (RGB) or 4 (RGBA, straight alpha).
struct View {
  const std::uint8_t* pixels = nullptr;
  int channels = 3, width = 0, height = 0;
};

struct Input {
  std::vector<View> views;
  // Empty, or one a view.
  std::vector<Camera> cameras;
  std::uint64_t seed = 42;
};

struct Output {
  Cloud cloud;   // glTF's frame
  // What the model looked at, a planar u8 [3, h, w] a view (a family's
  // crop, composite or resize), for a viewer to check.
  std::vector<std::vector<std::uint8_t>> prepared;
  int prepared_width = 0, prepared_height = 0;
  // The cameras the model used or estimated (empty: none to say).
  std::vector<Camera> cameras;
  // A family's own (Depth Anything 3's depth / confidence maps' shapes,
  // TripoSplat's camera token), carried into the cloud's header.
  FlexData extra;
  struct Phase {
    std::string name;
    double seconds = 0, flops = 0;
  };
  std::vector<Phase> phases;
  long i8_gemms = 0;
};

// What input a family takes.
struct Requirements {
  int min_views = 1, max_views = 1;
  // A picture must carry transparency (alpha or a mask): the object is
  // what is opaque.
  bool needs_alpha = false;
  // It reads `Input::cameras` (when given).
  bool takes_cameras = false;
};

// What a run holds, for the plan: each checkpoint it opens (the path its
// weight claim names) and what the load keeps of it, and its working set
// beside the weights for `views` pictures of h x w.
struct Plan {
  std::vector<std::pair<std::string, std::uint64_t>> weights;
  std::function<std::uint64_t(int views, int h, int w)> run_bytes;
  // How many views the launch books before a beat says (each at the
  // stage's planning size; the first beat revises it).
  int launch_views = 1;
};

using Progress = std::function<void(double fraction, const char* what)>;
using Stop = std::function<bool()>;

class Runner {
public:
  virtual ~Runner() = default;
  virtual std::string describe() const = 0;
  virtual std::vector<std::pair<std::string, std::uint64_t>>
  holdings() const = 0;
  // A stop (stop() true between steps) returns false with `err` empty.
  virtual bool generate(const Input& in, Output* out, std::string* err,
                        const Progress& progress, const Stop& stop) = 0;
  virtual void release_scratch() {}
  virtual bool takes_accel() const { return true; }
};

class Family {
public:
  virtual ~Family() = default;
  // Its model-config family ("triposplat").
  virtual const char* tag() const noexcept = 0;
  virtual const char* name() const noexcept = 0;
  virtual bool recognizes(const std::string& path) const = 0;
  virtual bool check_config(const FlexData& cfg, std::string* err) const = 0;
  virtual Requirements requirements(const FlexData& cfg) const = 0;
  virtual bool plan(const std::string& path, const FlexData& cfg,
                    const Accel& accel, Plan* out,
                    std::string* err) const = 0;
  virtual std::unique_ptr<Runner>
  load(const SessionContextIntf* session, const std::string& path,
       const FlexData& cfg, const Accel& accel, std::string* err) const = 0;
};

const std::vector<const Family*>& families();
const Family* family_for(const std::string& path);

const Family& triposplat_family();
const Family& depth_anything3_family();
const Family& nopo4d_family();

// TripoSplat's Gaussians (its frame: +Z up, the picture's viewer at -Y;
// rotations not normalized) as a cloud in glTF's frame: (x, y, z) ->
// (x, z, -y), each rotation normalized and turned with it. Moves the
// arrays out of `xyz` .. `dc` (positions, scales, rotations, opacities,
// DC colour, each [N, k]).
void triposplat_to_gltf(std::vector<float>&& xyz, std::vector<float>&& scale,
                        std::vector<float>&& rot,
                        std::vector<float>&& opacity,
                        std::vector<float>&& dc, Cloud* out);

}  // namespace gaussians
}  // namespace vpipe

#endif
