#ifndef VPIPE_GENERATIVE_MODELS_SAPIENS2_METAL_SAPIENS2_H
#define VPIPE_GENERATIVE_MODELS_SAPIENS2_METAL_SAPIENS2_H

#include "apple-silicon/metal-compute/command-stream.h"
#include "apple-silicon/metal-compute/metal-compute.h"
#include "apple-silicon/metal-compute/shared-buffer.h"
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

// SAPIENS 2 (facebook/sapiens2-{pose,normal}-{0.4b,0.8b,1b,5b},
// facebook/sapiens2-matting-1b; Meta's
// Sapiens2 License -- see docs/POSE-ESTIMATE.md): a ViT pretrained on
// human pictures, a picture of 1024 x 768 in, and one of two heads.
//
// THE BACKBONE (sapiens/backbones/standalone/sapiens2.py): 16 x 16 patches
// (a Conv2d with no padding: the 64 x 48 grid), a cls token and 8 storage
// tokens ahead of them (P = 9), no position embedding -- a 2-D RoPE over
// the patch tokens instead, base 100, coordinates the cells' centres
// mapped to [-1, 1] on each axis, the table and its application in bf16
// AS THE RELEASE COMPUTES THEM (its buffers are bf16 whatever the model
// runs in: the q / k heads rounded to bf16, each product and the sum
// rounded again); pre-norm blocks, RMSNorm eps 1e-6, q|k|v and every
// linear biased, a per-head RMSNorm on q and k before the rope,
// grouped-query attention in all but the first and last 8 blocks (half the
// heads' K / V), the attention's output scaled by a LayerScale, a SwiGLU
// (w12 [gate | value], w3), plain residuals; a final RMSNorm, the patch
// tokens out. 0.4B 1024 x 24 (16 heads of 64), 0.8B 1280 x 32 (16 of 80),
// 1B 1536 x 40 (24 of 64), 5B 2432 x 56 (32 of 76) -- all off the tensors.
//
// THE POSE HEAD (pose/src/models/heads/pose_heatmap_head.py): two
// ConvTranspose2d(4, 2, 1) (no bias), three 1x1 convs, each an
// InstanceNorm and a SiLU after it, a 1x1 conv to the 308 Goliath
// keypoints: heatmaps of 256 x 192. As Sapiens' (metal-sapiens-pose.h):
// the transposed convs as 3x3 convs of four output parities, the flip test
// averaging each crop with its mirror.
//
// THE NORMAL HEAD (dense/src/models/heads/normal_head.py): a 3x3 conv, then
// four 3x3 convs each a PixelShuffle(2) after it (64 x 48 -> 1024 x 768),
// three 3x3 convs, each an InstanceNorm and a SiLU after it, a 1x1 conv to
// (x, y, z) -- made unit length: each pixel's surface normal in the
// camera's frame. A picture of any size is resized into 1024 x 768
// keeping its aspect and padded (the release's NormalResizePadImage), the
// normals cut back to it and resized to the picture.
//
// THE MATTING HEAD (dense/src/models/heads/matting_head.py): the normal
// head's convs, a 1x1 conv to 4 and a sigmoid -- the person's colour
// premultiplied by alpha (RGB) and the alpha matte. The picture is
// STRETCHED to 1024 x 768 (the release's MattingResize, keep_ratio
// False: cv2's INTER_AREA where the width shrinks, else INTER_LINEAR),
// and the four planes resized back to the picture (F.interpolate
// bilinear, align_corners False) and clipped to [0, 1], as vis_matting.py
// does.
//
// Every weight held in f16 (the checkpoint is f32), the residual stream
// f32, every other activation f16. A head dim the attention kernels do not
// take (80, 76) is padded with zero lanes to 128 -- q|k|v's rows and the
// output projection's columns -- the scale the true head dim's. The GEMMs
// run through relayvsr::Ops (steel; matmul2d on matrix cores; the int8
// tiers there). The heads' 3x3 convs (and the pose head's transposed
// convs, as 3x3 parity convs) run on the hardware convolution on matrix
// cores (MPP convolution2d, HWIO weights, the bias in its epilogue), a
// parity / PixelShuffle map laid out plain for it (s2_d2s) into the
// buffer the conv just read; elsewhere on the shared gather conv, which
// reads such a map in place (its SHUF input). A conv holds one weight
// layout, so the bytes held do not depend on the route. The attention on
// the steel flash kernel (its matrix-core twin on an M5; SageAttention
// there).
class MetalSapiens2 {
 public:
  static constexpr int kInH = 1024, kInW = 768;      // the picture
  static constexpr int kGridH = 64, kGridW = 48;     // the patch grid
  static constexpr int kPrefix = 9;                  // cls + 8 storage
  static constexpr int kHeatH = 256, kHeatW = 192;   // a heatmap

  enum class Head { kPose, kNormal, kMatte };

  struct Config {
    Head head = Head::kPose;
    int dim = 0;
    int depth = 0;
    int heads = 0;
    int hd = 0;                 // the head dim (the q norm's width)
    std::vector<int> kv;        // each block's K / V heads
    int ffn = 0;
    float eps = 1e-6f;
    // The pose head: the transposed convs' and the 1x1 convs' widths, the
    // keypoints.
    std::vector<int> deconv, conv;
    int keypoints = 0;
    // The normal and matting heads: the upsampling convs' widths (each 4x
    // before its shuffle) and the 3x3 convs'.
    std::vector<int> up, nconv;
    // The rope's periods (f32 as stored; rounded to bf16 at use).
    std::vector<float> periods;

    int head_pad() const noexcept { return hd <= 64 ? 64 : 128; }
    int tokens() const noexcept { return kPrefix + kGridH * kGridW; }
    // Flip test (pose; the release's val_cfg): each crop and its mirror.
    bool flip_test = true;
    // Persons a forward (pose; each two images under the flip test).
    int batch = 1;

    // ACCELERATION, matrix cores only: `i8_tier` the blocks' four
    // projections on the int8 GEMM tiers (relayvsr::effective_i8_tier's
    // answer: -1 off); `autotune` false: the accurate tier's split-K
    // tuner times nothing; `sage_attn` every block's attention with Q and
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

  // Whether a checkpoint file is Sapiens 2's (a backbone with storage
  // tokens), and which head it has.
  static bool is_checkpoint(const std::string& file, Head* head = nullptr);
  // The checkpoint a path names: a .safetensors file, or a folder holding
  // one with the head `want` (the release's sapiens2_<size>_<head>
  // .safetensors and HF's model.safetensors copy: one).
  static std::string checkpoint_file(const std::string& path, Head want,
                                     std::string* err);
  static bool config_from_file(const std::string& file, Config* out,
                               std::string* err);
  // "0.4B" ... by width ("" another).
  static const char* size_name(int dim) noexcept;

  // `ws` opened on the checkpoint FILE.
  static std::unique_ptr<MetalSapiens2>
  load(std::shared_ptr<WeightSet> ws, metal_compute::MetalCompute* mc,
       const Config& cfg, std::string* err);

  ~MetalSapiens2();

  const Config& config() const noexcept { return _cfg; }

  // ---- memory ----------------------------------------------------------
  //
  // What a load holds (weight_bytes), what it allocates beside them while
  // it loads (one tensor's read and what is built from it), and a
  // forward's working set (pose: `persons` crops at once; normal: one
  // picture of h x w), page-rounded as the device allocates.
  static std::uint64_t weight_bytes(const std::string& file, int i8_tier,
                                    std::string* err);
  static std::uint64_t load_transient_bytes(const std::string& file,
                                            int i8_tier, std::string* err);
  static std::uint64_t scratch_bytes(const Config& cfg, int persons,
                                     int h = 0, int w = 0);
  std::uint64_t held_bytes() const noexcept { return _held; }
  std::uint64_t scratch_held() const;
  void release_scratch();

  // ---- the forwards ----------------------------------------------------
  //
  // POSE: crops, each planar u8 [3, kInH, kInW] (RGB): one heatmap set a
  // crop, [keypoints, kHeatH, kHeatW] f32 (flip-averaged under the flip
  // test), appended to *out.
  bool heatmaps(const std::vector<const std::uint8_t*>& crops,
                std::vector<float>* out, std::string* err);
  // NORMAL: a picture, planar u8 RGB [3, h, w] (rows `row` bytes apart):
  // its normals planar f32 [3, h, w] into `out`, and the colour picture u8
  // [3, h, w] into `color` (null: none).
  bool normals(const std::uint8_t* rgb, int w, int h, std::size_t row,
               float* out, std::uint8_t* color, std::string* err);
  // MATTE: a picture as above: planar f32 [4, h, w] into `out` -- the
  // foreground's colour premultiplied by alpha (R, G, B) and the alpha,
  // each in [0, 1].
  bool matte(const std::uint8_t* rgb, int w, int h, std::size_t row,
             float* out, std::string* err);

  // The canvas a picture of h x w is laid on (NormalResizePadImage):
  // resized to rw x rh at (left, top).
  struct Fit {
    int rw = 0, rh = 0, left = 0, top = 0;
  };
  static Fit fit(int h, int w);

  // TEST SEAM: the intermediates of ONE image (the first crop alone, no
  // flip; or the normal model's padded picture), in the reference's
  // layouts: the stream after block 0 [P + T, D] f32, the backbone's
  // output [D, 64, 48], the head's output (pose: heatmaps [K, 256, 192];
  // normal: the unit normals [3, 1024, 768] before the cut; matte: the
  // four planes [4, 1024, 768] after the sigmoid), and for normal and
  // matte the picture u8 [3, 1024, 768] it saw.
  struct Probe {
    std::vector<float> layer0, backbone, head;
    std::vector<std::uint8_t> canvas;
  };
  // Pose: `img` a crop [3, kInH, kInW]. Normal / matte: a picture (w, h,
  // row) -- or, with `canvas` set, `img` IS the 1024 x 768 picture the
  // network sees (a test feeding the reference's own resize).
  bool probe(const std::uint8_t* img, int w, int h, std::size_t row,
             Probe* out, std::string* err, bool canvas = false);

  // The stretch MattingResize makes, as cv2.resize's taps: for each output
  // column (row) the source columns (rows) and their weights. `area`:
  // cv2's area averaging (INTER_AREA with neither side growing);
  // `area_linear`: INTER_AREA's coefficients on cv2's bilinear path (one
  // side growing); neither: INTER_LINEAR. Public for a test.
  struct Taps {
    std::vector<int> ofs;     // [dst + 1] into idx / wt
    std::vector<int> idx;
    std::vector<float> wt;
  };
  static void matte_taps(int src, int dst, bool area, bool area_linear,
                         Taps* out);
  // Which of those a picture of h x w takes.
  static void matte_resize_mode(int h, int w, bool* area,
                                bool* area_linear);

  // Whether the heads' 3x3 convs (and the pose head's transposed convs)
  // run on the hardware convolution: matrix cores, unless
  // VPIPE_SAPIENS2_NO_HWCONV says otherwise.
  static bool hw_conv_wanted(const metal_compute::MetalCompute* mc);

  // Engagement and accounting.
  bool uses_matrix_cores() const noexcept;
  long hw_convs() const noexcept { return _hw_dispatches; }
  long gather_convs() const noexcept { return _gather_dispatches; }
  int i8_tier() const noexcept;
  long i8_gemms() const noexcept;
  long dense_gemms() const noexcept;
  long sage_calls() const noexcept { return _sage_calls; }
  bool sage_loaded() const noexcept { return !_sage.empty(); }
  std::uint64_t flops_counted() const noexcept { return _flops_total; }

 private:
  struct Block;
  struct Scratch;

  MetalSapiens2() = default;

  bool load_weights_(std::string* err);
  bool ensure_scratch_(int images, int h, int w, std::string* err);
  bool reserve_accel_(int images, std::string* err);
  const metal_compute::ComputeFunction* attention_fn_(bool aq, bool ak,
                                                      int i8 = 0);
  void attend_(metal_compute::ComputeEncoder& enc, int B, int kv);
  void block_(metal_compute::ComputeEncoder& enc, const Block& b, int B);
  void instance_norm_silu_(metal_compute::ComputeEncoder& enc,
                           const metal_compute::SharedBuffer& x, int B,
                           int N, int C);
  // `taps`: the live taps a FLOP count takes (a transposed conv's 4).
  // Head conv `wi`: its weight in the layout the load took for it (HWIO
  // on the hardware convolution, else tap-major on the gather conv, SHUF
  // reading a parity map in place), `b` its bias (null: none).
  void conv_(metal_compute::ComputeEncoder& enc, int shuf, int taps,
             const metal_compute::SharedBuffer& in, std::size_t in_off,
             std::size_t wi, const metal_compute::SharedBuffer* b,
             const metal_compute::SharedBuffer& out, std::size_t out_off,
             int H, int W, int Cin, int Cout, int OH, int OW);
  // A parity map [images, gh, gw, 4 C] laid out plain (s2_d2s).
  void d2s_(metal_compute::ComputeEncoder& enc,
            const metal_compute::SharedBuffer& in,
            const metal_compute::SharedBuffer& out, int gh, int gw, int C,
            int images);
  // Images [B] (crop i / 2 and its mirror under the flip test) from src
  // through the backbone into s.n's [B, P + T, D]; `stop_after` >= 0 ends
  // after that block.
  void encode_(metal_compute::ComputeEncoder& enc, int B, int flips,
               int stop_after);
  void pose_head_(metal_compute::ComputeEncoder& enc, int B);
  // The normal and matting heads: their convs, then the last 1x1 conv
  // (and the normals' unit length, or the matte's sigmoid) into s.nrm.
  void dense_head_(metal_compute::ComputeEncoder& enc);
  void canvas_(metal_compute::ComputeEncoder& enc, int w, int h,
               std::size_t row);
  void stretch_(metal_compute::ComputeEncoder& enc, int w, int h,
                std::size_t row);
  // The stretch's taps for a picture of h x w into the scratch.
  bool matte_tables_(int w, int h, std::string* err);
  bool commit_(const char* what, std::string* err);

  Config _cfg;
  metal_compute::MetalCompute* _mc = nullptr;
  std::shared_ptr<WeightSet> _ws;
  std::unique_ptr<relayvsr::Ops> _ops;
  metal_compute::CommandStream _stream;
  metal_compute::ComputeLibrary _lib, _lib_sp, _lib_gemm, _lib_attn;
  bool _nax = false;

  metal_compute::ComputeFunction _fn_patch, _fn_embed, _fn_rms, _fn_qk,
      _fn_add, _fn_swiglu, _fn_in_part, _fn_in_reduce, _fn_in_apply,
      _fn_heat, _fn_resize, _fn_nout, _fn_nresize, _fn_mout, _fn_mresize,
      _fn_stretch;
  // The gather conv: [shuf 0/1][bn 128 / 64 / 32].
  metal_compute::ComputeFunction _cv[2][3];
  metal_compute::ComputeFunction _fn_attn[12];
  // The hardware convolution, bias epilogue: [tile 64 / 32 / 16][tail].
  bool _hwconv = false;
  metal_compute::ComputeLibrary _lib_hw;
  metal_compute::ComputeFunction _cvh[3][2], _fn_d2s;
  long _hw_dispatches = 0, _gather_dispatches = 0;
  bool _have_attn[12] = {};
  // SageAttention, one object a K / V head count: its scratch is built
  // for one geometry, and the blocks alternate between all heads and
  // half (one would rebuild at every change, each superseded scratch
  // held to the end of the forward's command buffer).
  std::vector<std::pair<int, std::unique_ptr<MetalSageAttention>>> _sage;
  MetalSageAttention* sage_for_(int kv) const;
  sage::Config _sage_cfg;
  long _sage_calls = 0;

  // The weights.
  metal_compute::SharedBuffer _pe_w, _pe_b, _prefix, _ln_w, _cos, _sin;
  std::vector<std::unique_ptr<Block>> _blocks;
  // Pose: the transposed convs' parity weights, the 1x1 convs and the
  // last; normal: the input conv, the upsampling convs (rows in parity
  // order), the 3x3 convs and the last (f32 [3, C] + [3]; matte [4, C]).
  std::vector<metal_compute::SharedBuffer> _hw, _hb;
  std::vector<char> _hio;   // _hw[i] is HWIO (the hardware convolution)
  metal_compute::SharedBuffer _fin_w, _fin_b, _flip;
  std::uint64_t _held = 0;

  std::unique_ptr<Scratch> _s;
  GpuFlopsTally _flops;
  std::uint64_t _flops_total = 0;
};

}  // namespace genai
}  // namespace vpipe

#endif  // VPIPE_GENERATIVE_MODELS_SAPIENS2_METAL_SAPIENS2_H
