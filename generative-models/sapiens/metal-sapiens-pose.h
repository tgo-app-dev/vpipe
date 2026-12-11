#ifndef VPIPE_GENERATIVE_MODELS_SAPIENS_METAL_SAPIENS_POSE_H
#define VPIPE_GENERATIVE_MODELS_SAPIENS_METAL_SAPIENS_POSE_H

#include "apple-silicon/metal-compute/command-stream.h"
#include "apple-silicon/metal-compute/metal-compute.h"
#include "apple-silicon/metal-compute/shared-buffer.h"
#include "common/flex-data.h"
#include "generative-models/shared/dit-flops.h"
#include "generative-models/shared/metal-sage-attention.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vpipe {
namespace genai {

class WeightSet;   // generative-models/weight-set.h

namespace relayvsr {
class Ops;
}

// SAPIENS POSE (facebook/sapiens-pose-*, noahcao/sapiens-pose-coco; Meta's
// CC BY-NC 4.0): top-down 2-D keypoints, a person crop of 1024 x 768 in,
// a heatmap a keypoint at 256 x 192 out.
//
// THE NETWORK: a plain ViT over 16 x 16 patches (the Conv2d pads the
// picture by 2, so the grid is 64 x 48; a learned position embedding, no
// cls token; pre-LN blocks, LayerNorm eps 1e-6, q|k|v and every linear
// biased, exact GELU, plain residuals; a final LayerNorm) -- 0.3B 1024 x
// 24, 0.6B 1280 x 32, 1B 1536 x 40, 2B 1920 x 48 (heads 16 / 16 / 24 /
// 32: the heads are not in the checkpoint, they are mmpretrain's arch
// table) -- then mmpose's heatmap head: two ConvTranspose2d(4, 2, 1)
// to 768 channels, each an InstanceNorm and a SiLU after it, two 1x1
// convs likewise, and a 1x1 conv to the keypoints. The checkpoint's
// keypoint count names the skeleton: 308 Goliath, 133 COCO-WholeBody,
// 17 COCO. FLIP TEST: the crop and its mirror both run, the mirror's
// heatmaps swapped left for right and mirrored back, the two averaged.
//
// Every weight held in f16 (the checkpoint is f32), the residual stream
// f32, every other activation f16 (the 1B's residual reaches ~1300, f16's
// range). A head dim under 64 (2B's 60) or between 64 and 128 (0.6B's 80)
// is PADDED with zero lanes to the attention kernels' 64 / 128 -- q|k|v's
// rows and the output projection's columns -- the scale the true head
// dim's. The GEMMs run through relayvsr::Ops (steel; matmul2d on matrix
// cores; the int8 tiers there), the transposed convs as 3x3 convs of four
// output parities on the shared gather conv (each read in place by the
// next), the attention on the steel flash kernel (its matrix-core twin on
// an M5; SageAttention there).
// Sapiens pose's own parameters, from its model config
// (sapiens-pose-model-config) on a pose-estimate stage's model_config
// iport; absent keys keep the release's test_cfg.
struct SapiensPoseParams {
  static constexpr const char* kFamily = "sapiens-pose";

  // Which checkpoint of a folder holding several: "goliath",
  // "coco_wholebody", "coco" ("": the folder's only one).
  std::string keypoints;
  // Each person's crop and its mirror, the heatmaps averaged.
  bool flip_test = true;
  // Persons a forward.
  int batch = 1;
  // A person's box grown by this before its crop (mmpose's
  // bbox_padding).
  float box_padding = 1.25f;

  // The object's keys onto `out` (defaults where absent); false with
  // `err` set where one is out of range or of the wrong kind. The family
  // tag is not checked here: the consumer matches it.
  static bool from_flex(const FlexData& fd, SapiensPoseParams* out,
                        std::string* err);
};

class MetalSapiensPose {
 public:
  static constexpr int kInH = 1024, kInW = 768;      // the crop
  static constexpr int kGridH = 64, kGridW = 48;     // the patch grid
  static constexpr int kHeatH = 256, kHeatW = 192;   // a heatmap
  static constexpr int kDeconv = 768;                // the head's width

  struct Config {
    int dim = 0;
    int depth = 0;
    int heads = 0;
    int ffn = 0;
    int keypoints = 0;
    float eps = 1e-6f;          // the ViT's LayerNorm
    // The head dim, and what the attention runs it at (64 or 128).
    int head_dim() const noexcept { return heads > 0 ? dim / heads : 0; }
    int head_pad() const noexcept { return head_dim() <= 64 ? 64 : 128; }
    // Flip test (the release's test_cfg): each crop and its mirror.
    bool flip_test = true;
    // Persons a forward (each two images under the flip test).
    int batch = 1;

    // ACCELERATION, matrix cores only (the stage sets them there and
    // nowhere else). `i8_tier` the ViT blocks' four projections on the
    // int8 GEMM tiers (relayvsr::effective_i8_tier's answer: -1 off, 0
    // accurate, 1 fast, 2 token, 3 token_plain); the patch embedding and
    // the head stay f16. `autotune` false: the accurate tier's split-K
    // tuner times nothing. `sage_attn`: every block's attention with Q and
    // K in int8, `sage_pv8` the P*V too.
    int  i8_tier  = -1;
    bool autotune = true;
    bool sage_attn = false;
    bool sage_pv8  = false;
    int sage_mode() const noexcept
    {
      return sage_attn ? (sage_pv8 ? 2 : 1) : 0;
    }
  };

  // The checkpoint a path names: a .pth file, or a folder holding one --
  // or several, one of them named for `keypoints` ("goliath", "coco",
  // "coco_wholebody"; empty: refused where there is more than one).
  static std::string checkpoint_file(const std::string& path,
                                     const std::string& keypoints,
                                     std::string* err);
  // The configuration off the checkpoint's tensors.
  static bool config_from_file(const std::string& file, Config* out,
                               std::string* err);
  // The skeleton a keypoint count names ("goliath", "coco_wholebody",
  // "coco"; "" for another count).
  static const char* skeleton_of(int keypoints) noexcept;

  // `ws` opened on the checkpoint FILE.
  static std::unique_ptr<MetalSapiensPose>
  load(std::shared_ptr<WeightSet> ws, metal_compute::MetalCompute* mc,
       const Config& cfg, std::string* err);

  ~MetalSapiensPose();

  const Config& config() const noexcept { return _cfg; }

  // ---- memory ----------------------------------------------------------
  //
  // What a load holds (weight_bytes: the checkpoint's tensors as held, at
  // an int8 tier's layout where it holds one), what it allocates beside
  // them while it loads (one tensor's read, a padded or held weight's
  // build), and a forward's working set for `persons` crops at once
  // (page-rounded, as the device allocates).
  static std::uint64_t weight_bytes(const std::string& file, int i8_tier,
                                    std::string* err);
  static std::uint64_t load_transient_bytes(const std::string& file,
                                            int i8_tier, std::string* err);
  static std::uint64_t scratch_bytes(const Config& cfg, int persons);
  std::uint64_t held_bytes() const noexcept { return _held; }
  std::uint64_t scratch_held() const;
  void release_scratch();

  // ---- the forward -----------------------------------------------------
  //
  // Crops, each planar u8 [3, kInH, kInW] (RGB): one heatmap set a crop,
  // [keypoints, kHeatH, kHeatW] f32 (flip-averaged under the flip test),
  // appended to *out. The crops run cfg.batch at a time.
  bool heatmaps(const std::vector<const std::uint8_t*>& crops,
                std::vector<float>* out, std::string* err);

  // TEST SEAM: the first crop's intermediates in the reference's layouts
  // (one forward of that crop alone): the stream after block 0 [T, D],
  // the backbone's output [D, 64, 48], the head after its second deconv
  // [768, 256, 192], and the heatmaps before the flip average [K, 256,
  // 192].
  struct Probe {
    std::vector<float> layer0, backbone, deconv, heat;
  };
  bool probe(const std::uint8_t* crop, Probe* out, std::string* err);

  // Engagement and accounting.
  bool uses_matrix_cores() const noexcept;
  int i8_tier() const noexcept;
  long i8_gemms() const noexcept;
  long dense_gemms() const noexcept;
  long sage_calls() const noexcept { return _sage_calls; }
  long sage_pv8_calls() const noexcept { return _sage_pv8_calls; }
  bool sage_loaded() const noexcept { return static_cast<bool>(_sage); }
  // FLOPs counted since load (the meter's figure).
  std::uint64_t flops_counted() const noexcept { return _flops_total; }

 private:
  struct Block;
  struct Scratch;

  MetalSapiensPose() = default;

  bool load_weights_(std::string* err);
  bool ensure_scratch_(int images, std::string* err);
  bool reserve_accel_(int images, std::string* err);
  const metal_compute::ComputeFunction* attention_fn_(bool aq, bool ak,
                                                      int i8 = 0);
  void attend_(metal_compute::ComputeEncoder& enc, int B);
  void block_(metal_compute::ComputeEncoder& enc, const Block& b, int B);
  void instance_norm_silu_(metal_compute::ComputeEncoder& enc,
                           const metal_compute::SharedBuffer& x, int B,
                           int N);
  void conv_(metal_compute::ComputeEncoder& enc,
             const metal_compute::ComputeFunction& fn, int bn,
             const metal_compute::SharedBuffer& in, std::size_t in_off,
             const metal_compute::SharedBuffer& w,
             const metal_compute::SharedBuffer& out, std::size_t out_off,
             int H, int W, int Cin, int Cout, int OH, int OW);
  // Encodes images [B] (crop i / 2 and its mirror under the flip test)
  // through the backbone; `stop_after` >= 0 ends after that block.
  void encode_(metal_compute::ComputeEncoder& enc, int B, int flips,
               int stop_after);
  void head_(metal_compute::ComputeEncoder& enc, int B, int stop_after);
  bool commit_(const char* what, std::string* err);

  Config _cfg;
  metal_compute::MetalCompute* _mc = nullptr;
  std::shared_ptr<WeightSet> _ws;
  std::unique_ptr<relayvsr::Ops> _ops;
  metal_compute::CommandStream _stream;
  metal_compute::ComputeLibrary _lib, _lib_gemm, _lib_attn;
  bool _nax = false;

  metal_compute::ComputeFunction _fn_patch, _fn_embed, _fn_ln, _fn_add,
      _fn_gelu, _fn_in_part, _fn_in_reduce, _fn_in_apply, _fn_heat,
      _fn_unshuf;
  metal_compute::ComputeFunction _cv_s1, _cv_sh2;
  metal_compute::ComputeFunction _fn_attn[12];
  bool _have_attn[12] = {};
  std::unique_ptr<MetalSageAttention> _sage;
  sage::Config _sage_cfg;
  long _sage_calls = 0, _sage_pv8_calls = 0;

  // The weights.
  metal_compute::SharedBuffer _pe_w, _pe_b, _pos, _ln_w, _ln_b;
  std::vector<std::unique_ptr<Block>> _blocks;
  metal_compute::SharedBuffer _dc_w[2];          // 3x3 parity weights
  metal_compute::SharedBuffer _cv_w[2], _cv_b[2], _fin_w, _fin_b, _flip;
  std::uint64_t _held = 0;

  std::unique_ptr<Scratch> _s;
  GpuFlopsTally _flops;
  std::uint64_t _flops_total = 0;
};

}  // namespace genai
}  // namespace vpipe

#endif  // VPIPE_GENERATIVE_MODELS_SAPIENS_METAL_SAPIENS_POSE_H
