#ifndef VPIPE_GENERATIVE_MODELS_RTMW_METAL_RTMW_H
#define VPIPE_GENERATIVE_MODELS_RTMW_METAL_RTMW_H

#include "apple-silicon/metal-compute/command-stream.h"
#include "apple-silicon/metal-compute/metal-compute.h"
#include "apple-silicon/metal-compute/shared-buffer.h"
#include "common/flex-data.h"
#include "generative-models/shared/dit-flops.h"

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace vpipe {
namespace genai {

class WeightSet;   // generative-models/weight-set.h

// RTMW's own parameters, from its model config (rtmw-pose-model-config)
// on a pose-estimate stage's model_config iport; absent keys keep the
// release's test_cfg.
struct RtmwPoseParams {
  static constexpr const char* kFamily = "rtmw";

  // Each person's crop and its mirror, the SimCC vectors averaged.
  bool flip_test = true;
  // Persons a forward (1 .. 16).
  int batch = 4;
  // A person's box grown by this before its crop (mmpose's padding).
  float box_padding = 1.25f;

  static bool from_flex(const FlexData& fd, RtmwPoseParams* out,
                        std::string* err);
};

// RTMW (open-mmlab/mmpose's rtmw-{m,l,x}_simcc-cocktail14, Apache-2.0):
// top-down whole-body keypoints -- COCO-WholeBody's 133 -- out of a
// person crop of 256 x 192 or 384 x 288, a SimCC classifier a keypoint
// and axis (two bins a pixel).
//
// THE NETWORK: CSPNeXt (P5: a 3-conv stem, four stages of a stride-2
// 3x3 conv then a CSP layer -- the last an SPP before it -- each CSP
// layer a short and a main 1x1 conv, blocks of 3x3 conv + depthwise 5x5
// + pointwise 1x1, concatenated, a channel attention, a final 1x1;
// BatchNorm + SiLU everywhere), CSPNeXtPAFPN over stages 2-4 (outputs
// 1 and 2), and RTMWHead: a 7x7 conv of the top map to a map a keypoint,
// ScaleNorm + Linear to 128, beside the top map pixel-shuffled, a 7x7
// conv, concatenated with the middle map, a 7x7 conv likewise; the two
// halves one 256-wide row a keypoint through a gated attention unit
// (relu^2 attention) and the SimCC Linears. FLIP TEST: the crop and its
// mirror both run, the mirror's vectors put back (keypoints swapped,
// x reversed) and averaged.
//
// EVERY STEP ON THE GPU (gpu-kernels/metal/ops/rtmw.metal): the host
// computes a person's crop matrix (mmpose's, cv2.getAffineTransform's
// arithmetic) and uploads the picture; the crop (OpenCV's bilinear bit
// for bit), the normalization, the mirror, the network, the averaging,
// the argmax and the way back into the picture all run there, and the
// host reads back three floats a keypoint. Weights in f16 with the
// BatchNorm folded (the checkpoint is f32), the head's Linears in f32;
// activations f16 NHWC, every sum f32; the head f32 from the flattened
// maps on.
//
// The config is read off the tensors (the block counts, every conv's
// shape) and config.json (the input size, the SimCC split ratio).
class MetalRtmw {
public:
  struct Config {
    int in_w = 0, in_h = 0;     // the network's input
    int keypoints = 0;
    float split_ratio = 2.0f;
    int simcc_x = 0, simcc_y = 0;   // the classifiers' widths
    int mlp_d = 0;              // each half of a keypoint's row (128)
    int gau_e = 0, gau_s = 0;   // the unit's expansion and its q / k width
    int stem = 0;               // the stem's last conv's channels
    // Every conv (BatchNorm-folded): name -> {Cout, Cin, k, depthwise}.
    std::map<std::string, std::array<int, 4>> conv;
    // A CSP layer's block count, and the CSP layers with attention.
    std::map<std::string, int> blocks;
    std::set<std::string> attention;
    // The head's flattened map sizes (mlp.1's and mlp2.1's widths).
    int head_hw = 0, head_hw2 = 0;
    float g_mlp = 1, g_mlp2 = 1, g_gau = 1;  // the ScaleNorms' g

    bool flip_test = true;
    int batch = 4;               // persons a forward (1..16)

    // A name for the size ("m", "l", "x"), off the stem's width.
    const char* size_name() const noexcept;
  };

  // A person: the crop's INVERSE warp (inverse_warp of pose-topdown.h:
  // input pixel -> picture), and the box's center and scale.
  struct Person {
    float minv[6] = {0, 0, 0, 0, 0, 0};
    float center[2] = {0, 0}, scale[2] = {0, 0};
  };

  // What a probed forward keeps of person 0 (the tests): each named
  // tensor channel-major (CHW, f32): stem, stage1..stage4, neck_b, neck_t;
  // feats, gau [K, 256]; pred_x / pred_y (the crop's), flip_x / flip_y
  // (the mirror's), avg_x / avg_y; and the crop u8 [3, in_h, in_w].
  struct Probe {
    std::map<std::string, std::vector<float>> t;
    std::map<std::string, std::vector<int>> shape;
    std::vector<std::uint8_t> crop;
  };

  static constexpr const char* kKey = "rtmw/";

  // The checkpoint's folder: `path` itself, or a model.safetensors' own
  // folder ("" with `err` set when neither holds an RTMW checkpoint).
  static std::string checkpoint_dir(const std::string& path,
                                    std::string* err);
  // The checkpoint folder's config (model.safetensors + config.json).
  static bool config_from_dir(const std::string& dir, Config* out,
                              std::string* err);
  // What load() holds of `dir`'s weights.
  static std::uint64_t weight_bytes(const std::string& dir,
                                    std::string* err);
  // A forward's working set at `persons` a batch over a w x h picture.
  static std::uint64_t scratch_bytes(const Config& c, int persons, int w,
                                     int h);

  static std::unique_ptr<MetalRtmw>
  load(std::shared_ptr<WeightSet> ws, metal_compute::MetalCompute* mc,
       const Config& cfg, const std::vector<int>& flip_index,
       std::string* err);

  ~MetalRtmw();

  const Config& config() const noexcept { return _cfg; }
  std::uint64_t held_bytes() const noexcept { return _held; }
  std::uint64_t flops_counted() const noexcept { return _flops_total; }
  // Whether the convolutions and head GEMMs run on the matrix cores (M5
  // and later; VPIPE_RTMW_NO_NAX=1 the A/B), and how many dispatches of
  // a forward took them so far (the tests' engagement count).
  bool matrix_cores() const noexcept { return _nax; }
  std::uint64_t nax_dispatches() const noexcept { return _nax_dispatches; }

  // Keypoints [persons, K, 3] (x, y, score; picture pixels) of the planar
  // RGB picture [3, h, w] (rows `row` bytes apart) for each person, in
  // batches of config().batch. With `probe`, one person and its
  // intermediate tensors.
  bool estimate(const std::uint8_t* rgb, int w, int h, std::size_t row,
                const std::vector<Person>& persons, std::vector<float>* out,
                std::string* err, Probe* probe = nullptr);

  void release_scratch();

private:
  MetalRtmw() = default;
  struct Graph;
  bool load_weights_(std::string* err);
  bool ensure_(metal_compute::SharedBuffer* b, std::uint64_t bytes,
               std::string* err);
  bool commit_(const char* what, std::string* err);

  struct Conv {
    metal_compute::SharedBuffer w, b;
    std::array<int, 4> shape{};
  };
  struct Attn {
    metal_compute::SharedBuffer w, b;
  };

  Config _cfg;
  std::shared_ptr<WeightSet> _ws;
  metal_compute::MetalCompute* _mc = nullptr;
  metal_compute::CommandStream _stream;
  metal_compute::ComputeLibrary _lib;
  metal_compute::ComputeFunction _fn_warp, _fn_conv, _fn_dw, _fn_mean,
      _fn_fc, _fn_scale, _fn_pool, _fn_copy, _fn_shuf, _fn_mlp, _fn_norm,
      _fn_mm, _fn_qk, _fn_dec;
  metal_compute::ComputeLibrary _lib_nax;
  metal_compute::ComputeFunction _fn_conv_nax, _fn_mm_nax;
  bool _nax = false;
  std::uint64_t _nax_dispatches = 0;
  std::map<std::string, Conv> _conv;
  std::map<std::string, Attn> _attn;
  metal_compute::SharedBuffer _mlp1, _mlp2, _uv, _o, _gamma, _beta, _rs,
      _clsx, _clsy, _flip;
  metal_compute::SharedBuffer _arena, _pic;
  int _pic_w = 0, _pic_h = 0;
  std::uint64_t _held = 0;
  GpuFlopsTally _flops;
  std::uint64_t _flops_total = 0;
};

}  // namespace genai
}  // namespace vpipe

#endif
