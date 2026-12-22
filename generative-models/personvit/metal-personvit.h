#ifndef VPIPE_GENERATIVE_MODELS_PERSONVIT_METAL_PERSONVIT_H
#define VPIPE_GENERATIVE_MODELS_PERSONVIT_METAL_PERSONVIT_H

#include "apple-silicon/metal-compute/command-stream.h"
#include "apple-silicon/metal-compute/metal-compute.h"
#include "apple-silicon/metal-compute/shared-buffer.h"
#include "generative-models/shared/dit-flops.h"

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

// PERSONVIT (hustvl/personvit, lakeAGI/PersonViTReID; Apache-2.0): person
// re-identification -- a person's 256 x 128 crop in, one feature vector
// out, the same person's crops near each other wherever and whenever they
// were seen.
//
// THE NETWORK (transreid_pytorch's TransReID with NECK 'bnneck', JPM, SIE,
// stem conv and pooling all off): a plain ViT over 16 x 16 patches (the
// Conv2d has no padding: a 16 x 8 grid), a cls token, a learned position
// embedding [1, 129, D], pre-LN blocks (LayerNorm eps 1e-6, q|k|v and
// every linear biased, exact GELU), a final LayerNorm, the cls row out --
// ViT-S 384 x 12 (6 heads), ViT-B 768 x 12 (12 heads); the heads are
// vit_pytorch.py's factories', not in the checkpoint. Then the BNNeck, a
// BatchNorm1d in eval: an affine of the feature.
//
// WHICH FEATURE. The release's evaluation ranks a gallery by the feature
// BEFORE the BNNeck (TEST.NECK_FEAT 'before'), L2-normalized. Ranking is
// relative; a gallery that decides "same person or not" by a fixed
// similarity is not, and there the feature AFTER the BNNeck separates far
// better (MEASURED on two people and a background crop: cosine 0.83-0.96
// for one person's crops after against 0.93-0.99 before, different people
// 0.0-0.2 after against 0.53-0.79 before) -- the running mean the
// BNNeck subtracts is what every person shares. Both are offered
// (Feature).
//
// Every weight held in f16 (the checkpoint is f32), the residual stream
// f32, every other activation f16, the final norm and the feature f32.
// The GEMMs run through relayvsr::Ops (steel; matmul2d on matrix cores;
// the int8 tiers there), the attention on the steel flash kernel (its
// matrix-core twin on an M5). SageAttention is not offered: 129 tokens a
// crop is far under the length where its prologue pays.
class MetalPersonVit {
 public:
  static constexpr int kInH = 256, kInW = 128;     // the crop
  static constexpr int kGridH = 16, kGridW = 8;    // the patch grid
  static constexpr int kPatches = kGridH * kGridW;
  static constexpr int kTokens = kPatches + 1;     // + the cls token

  enum class Feature { kBnNeck, kBackbone };

  struct Config {
    int dim = 0;
    int depth = 0;
    int heads = 0;
    int ffn = 0;
    float eps = 1e-6f;         // the ViT's LayerNorm
    bool has_bnneck = false;   // the checkpoint carries `bottleneck.*`
    int head_dim() const noexcept { return heads > 0 ? dim / heads : 0; }
    // Crops a forward (each two images under the flip test).
    int batch = 16;
    // Each crop and its mirror, the two features averaged (not the
    // release's evaluation, which runs the crop alone).
    bool flip_test = false;
    // ACCELERATION, matrix cores only: the blocks' four projections on
    // the int8 GEMM tiers (relayvsr::effective_i8_tier's answer: -1 off,
    // 0 accurate, 1 fast, 2 token, 3 token_plain); the patch embedding
    // stays f16. `autotune` false: the accurate tier's split-K tuner
    // times nothing.
    int i8_tier = -1;
    bool autotune = true;
  };

  // The checkpoint a path names: a .pth file, or a folder holding exactly
  // one (a release folder: transformer_120.pth beside its train log).
  static std::string checkpoint_file(const std::string& path,
                                     std::string* err);
  // The configuration off the checkpoint's tensors.
  static bool config_from_file(const std::string& file, Config* out,
                               std::string* err);
  // "PersonViT ViT-S/16" / "ViT-B/16" / "ViT-Ti/16".
  static std::string arch_name(int dim);

  // `ws` opened on the checkpoint FILE.
  static std::unique_ptr<MetalPersonVit>
  load(std::shared_ptr<WeightSet> ws, metal_compute::MetalCompute* mc,
       const Config& cfg, std::string* err);

  ~MetalPersonVit();

  const Config& config() const noexcept { return _cfg; }

  // ---- memory ----------------------------------------------------------
  //
  // What a load holds (the tensors read, at an int8 tier's layout where
  // it holds one), what it allocates beside them while it loads (one
  // tensor's read and its build), and a forward's working set for
  // `persons` crops (page-rounded, as the device allocates).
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
  // Crops, each planar u8 [3, kInH, kInW] (RGB): the backbone's feature a
  // crop, [dim] f32 (the cls row after the final norm; under the flip
  // test the crop's and its mirror's averaged), appended to *out.
  bool features(const std::vector<const std::uint8_t*>& crops,
                std::vector<float>* out, std::string* err);
  // A backbone feature [dim] made the requested one, in place: through
  // the BNNeck's affine (kBnNeck; the checkpoint's running statistics,
  // eps 1e-5), then L2-normalized when `normalize`.
  void finish(float* feat, Feature f, bool normalize) const;

  // TEST SEAM: the first crop's stream after block 0 [kTokens, dim] f32
  // (one forward of that crop alone, no flip).
  bool probe_layer0(const std::uint8_t* crop, std::vector<float>* out,
                    std::string* err);

  // Engagement and accounting.
  bool uses_matrix_cores() const noexcept;
  int i8_tier() const noexcept;
  long i8_gemms() const noexcept;
  long dense_gemms() const noexcept;
  // FLOPs counted since load (the meter's figure).
  std::uint64_t flops_counted() const noexcept { return _flops_total; }

 private:
  struct Block;
  struct Scratch;

  MetalPersonVit() = default;

  bool load_weights_(std::string* err);
  bool ensure_scratch_(int crops, std::string* err);
  bool reserve_accel_(int images, std::string* err);
  const metal_compute::ComputeFunction* attention_fn_(bool aq, bool ak);
  void attend_(metal_compute::ComputeEncoder& enc, int B);
  void block_(metal_compute::ComputeEncoder& enc, const Block& b, int B);
  // Encodes images [B] (crop i / 2 and its mirror under the flip test)
  // through the backbone into the feature rows; `stop_after` >= 0 ends
  // after that block.
  void encode_(metal_compute::ComputeEncoder& enc, int B, int flips,
               int stop_after);
  bool commit_(const char* what, std::string* err);

  Config _cfg;
  metal_compute::MetalCompute* _mc = nullptr;
  std::shared_ptr<WeightSet> _ws;
  std::unique_ptr<relayvsr::Ops> _ops;
  metal_compute::CommandStream _stream;
  metal_compute::ComputeLibrary _lib, _lib_attn;
  bool _nax = false;

  metal_compute::ComputeFunction _fn_patch, _fn_embed, _fn_ln, _fn_add,
      _fn_gelu, _fn_out;
  metal_compute::ComputeFunction _fn_attn[4];
  bool _have_attn[4] = {};

  // The weights.
  metal_compute::SharedBuffer _pe_w, _pe_b, _cls, _pos, _ln_w, _ln_b;
  std::vector<std::unique_ptr<Block>> _blocks;
  // The BNNeck as an affine of the feature: y = x * _bn_scale + _bn_shift.
  std::vector<float> _bn_scale, _bn_shift;
  std::uint64_t _held = 0;

  std::unique_ptr<Scratch> _s;
  GpuFlopsTally _flops;
  std::uint64_t _flops_total = 0;
};

}  // namespace genai
}  // namespace vpipe

#endif  // VPIPE_GENERATIVE_MODELS_PERSONVIT_METAL_PERSONVIT_H
