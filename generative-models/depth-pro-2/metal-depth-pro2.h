#ifndef VPIPE_GENERATIVE_MODELS_DEPTH_PRO_2_METAL_DEPTH_PRO2_H
#define VPIPE_GENERATIVE_MODELS_DEPTH_PRO_2_METAL_DEPTH_PRO2_H

#include "apple-silicon/metal-compute/command-stream.h"
#include "apple-silicon/metal-compute/metal-compute.h"
#include "apple-silicon/metal-compute/shared-buffer.h"
#include "generative-models/shared/dit-flops.h"
#include "generative-models/shared/metal-sage-attention.h"

#include <array>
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

// DEPTH PRO 2 (apple/DepthPro2-{S,B,L,H} and apple/DepthPro2-focal;
// Apple's research licence): monocular metric depth for pictures and
// video, at the picture's own resolution.
//
// THE DEPTH MODEL: a DINOv3 ViT (S 384 x 12, B 768 x 12, L 1024 x 24,
// H+ 1280 x 32; heads of 64; a cls and four register tokens; 2-D rotary
// position over the patch grid; layer-scaled residuals; GELU, or SwiGLU on
// H+), the patch tokens of four blocks reassembled into a pyramid (1/4,
// 1/8, 1/16, 1/32 of the picture), a DPT decoder fusing it upward to 1/2,
// and a head to one channel at full size: INVERSE DEPTH normalized by the
// focal length (the metric depth is f_px / (width * inv)). Some blocks
// are CROSS-FRAME: over a clip they attend every frame's patches at once
// (the five prefix tokens averaged over the frames; each frame keeps its
// own), and in unbuffered video each frame's patches attend the last
// `window` frames' through a key / value ring. A single picture runs them
// as a clip of one: the prefix tokens keep their input.
//
// THE FOCAL ESTIMATOR (DepthPro2-focal): a ViT-S trunk over the picture
// resized to a 512 short edge (bilinear, antialiased; 16:9 at most, the
// rest cut from the centre), four of its blocks' tokens normalized and
// projected to 248, the patches pooled 2 x 2 with a sine position, and two
// small transformer blocks under a query token to the field of view's two
// angles. The trunk runs on the GPU; the head (a few hundred tokens at
// 248) on the host in f32, as the reference runs it in float32.
//
// Every tensor is held in f16 (the checkpoint is f32); the residual stream
// of the ViT is f32, every other activation f16. The GEMMs run through
// relayvsr::Ops (steel; matmul2d on matrix cores), the 3x3 convolutions
// on the shared gather conv (reading a transposed conv's output in place),
// the attention on the steel flash kernel (its matrix-core twin on an M5).
class MetalDepthPro2 {
 public:
  struct Config {
    enum class Kind : int { kDepth, kFocal };
    Kind kind = Kind::kDepth;
    std::string preset;        // the depth model's backbone_preset
    int dim = 0;
    int depth = 0;
    int heads = 0;             // heads of 64
    int ffn = 0;               // the MLP's hidden width
    bool swiglu = false;       // H+'s fc1_g / fc1_x
    std::vector<int> taps;     // the four tapped (reassembled) blocks
    std::vector<int> cross;    // the cross-frame blocks
    int dec = 0;               // dim_decoder
    std::array<int, 4> reasm{};  // dims_reassemble
    float eps = 1e-5f;         // the ViT's LayerNorm

    // ACCELERATION, matrix cores only (M5 and later; the stage sets them
    // there and nowhere else). `i8_tier`: the ViT blocks' projections (q|k|v,
    // the attention's output, the MLP's two) on the int8 GEMM tiers, as
    // relayvsr::effective_i8_tier answers it -- -1 off, 0 accurate (each
    // f16 weight quantized per call at groups of 64, where K >= 1024),
    // 1 fast / 2 token / 3 token_plain (the layout HELD, converted once at
    // load; a depth the layout cannot take stays f16). The patch
    // embedding, the decoder and the focal head stay f16 / f32.
    // `autotune` false: the accurate tier's split-K tuner times nothing.
    int  i8_tier  = -1;
    bool autotune = true;
    // SageAttention: every block's attention with Q and K in int8 (per
    // query / key block, K smoothed by its mean); `sage_pv8` the P*V too.
    bool sage_attn = false;
    bool sage_pv8  = false;
    int sage_mode() const noexcept
    {
      return sage_attn ? (sage_pv8 ? 2 : 1) : 0;
    }
  };

  // The configuration of a DepthPro2 folder (config.json + the tensors).
  // A folder holding `trunk.*` and `head.*` is the focal estimator.
  static bool config_from_dir(const std::string& dir, Config* out,
                              std::string* err);

  static std::unique_ptr<MetalDepthPro2>
  load(std::shared_ptr<WeightSet> ws, metal_compute::MetalCompute* mc,
       const Config& cfg, std::string* err);

  ~MetalDepthPro2();

  const Config& config() const noexcept { return _cfg; }

  // A picture, planar [3, h, w]: bytes, or f16 / f32 in 0..1, or (f32
  // `normalized`) already ImageNet-normalized as the reference's
  // transform leaves it.
  struct Picture {
    enum class Kind : int { kU8, kF16, kF32 };
    const void* data = nullptr;
    Kind kind = Kind::kU8;
    bool normalized = false;
  };

  // UNBUFFERED video's state: the cross-frame blocks' prefix rings and
  // key / value rings over the last `window` frames. One per stream; a
  // frame of another size restarts it.
  class Cache {
   public:
    explicit Cache(int window);
    ~Cache();
    int window() const noexcept { return _window; }
    int seen() const noexcept { return _seen; }
    void reset();

   private:
    friend class MetalDepthPro2;
    struct Ring;
    int _window = 1;
    int _seen = 0;
    int _gh = 0, _gw = 0;
    std::vector<std::unique_ptr<Ring>> _rings;
  };

  // INVERSE DEPTH of `frames` (one size, h x w), focal-normalized: F *
  // h * w f32 into `out`. Without a cache the frames are ONE CLIP (the
  // buffered mode's forward); with one each frame runs alone through its
  // rings, in order (unbuffered). Depth model only.
  bool predict(const std::vector<Picture>& frames, int h, int w,
               Cache* cache, std::vector<float>* out, std::string* err);

  // THE FIELD OF VIEW of each frame, (horizontal, vertical) degrees.
  // Focal estimator only.
  bool fov(const std::vector<Picture>& frames, int h, int w,
           std::vector<std::array<float, 2>>* out, std::string* err);

  // The focal length in pixels from fields of view (the lower median over
  // them), as the reference's median_focal_length_px.
  static float median_focal_px(const std::vector<std::array<float, 2>>& fov,
                               int h, int w);

  // The size the focal estimator reads a picture at, (h, w), before its
  // 16:9 crop.
  static std::array<int, 2> fov_input_size(int h, int w);

  // MEMORY. What a load holds (every tensor in f16, the small ones in f32;
  // the transposed convs re-laid; off the headers), and one call's working
  // set for F frames of h x w (`cached`: unbuffered, a frame at a time,
  // plus its rings at `window`).
  static std::uint64_t weight_bytes(const std::string& dir,
                                    std::string* err = nullptr);
  // ...with the ViT blocks' projections at `i8_tier` (Config::i8_tier):
  // the layout where the tier holds their depth, else f16.
  static std::uint64_t weight_bytes(const std::string& dir, int i8_tier,
                                    std::string* err = nullptr);
  // What a load holds BRIEFLY beyond weight_bytes(): each tensor is read
  // as stored into a device buffer of its own and converted from there,
  // so the largest one's stored bytes at a time.
  // A stacked weight (H+'s fc1_g | fc1_x) holds one half's read beside
  // the stack; a held layout (`i8_tier` 1..3) its f16 weight beside the
  // read, until the layout is made.
  static std::uint64_t load_transient_bytes(const std::string& dir,
                                            std::string* err = nullptr);
  static std::uint64_t load_transient_bytes(const std::string& dir,
                                            int i8_tier,
                                            std::string* err = nullptr);
  // With cfg.i8_tier / cfg.sage_mode(): the int8 context's scratch and
  // SageAttention's at the call's largest projection and attention.
  static std::uint64_t scratch_bytes(const Config& cfg, int frames, int h,
                                     int w, bool cached = false,
                                     int window = 1);
  // What the load holds, counted from its buffers.
  std::uint64_t held_bytes() const;
  // The working set the forward holds now.
  std::uint64_t scratch_held() const;
  // Give the working set back (the next call makes it again).
  void release_scratch();

  bool uses_matrix_cores() const noexcept;
  // ENGAGEMENT, since load: the int8 tier this load runs (-1 off), the
  // projections that ran on the int8 route / densely, and the attention
  // calls that ran SageAttention (with its int8 P*V).
  int i8_tier() const noexcept;
  long i8_gemms() const noexcept;
  long dense_gemms() const noexcept;
  long sage_calls() const noexcept { return _sage_calls; }
  long sage_pv8_calls() const noexcept { return _sage_pv8_calls; }
  // SageAttention as this load runs it: 0 off (or declined), 1 QK, 2 QK
  // and P*V.
  int sage_mode() const noexcept
  {
    return !_sage ? 0 : _sage->pv8_for(_sage_cfg) ? 2 : 1;
  }
  // THE FLOP METER: every GEMM, conv and attention this model runs, counted
  // at encode, credited at retire (common/perf-flops.h).
  std::uint64_t flops_counted() const noexcept { return _flops_total; }

  // TEST SEAMS. With `debug` set the next call keeps its intermediates:
  // the depth model's four taps ([F T, D] each) and the decoder's output
  // for frame 0 ([H/2, W/2, dec], channel-last); the focal estimator's
  // resized picture ([F, 3, h', w']), trunk tokens ([F, 5 + T, 4 D]) and
  // logits ([F, 2]).
  struct Debug {
    std::vector<std::vector<float>> taps;
    std::vector<float> decoded;
    std::vector<float> resized;
    std::vector<float> tokens;
    std::vector<float> logits;
  };
  void set_debug(Debug* d) noexcept { _debug = d; }

 private:
  struct Block;
  struct Decoder;
  struct FocalHead;
  struct Scratch;

  MetalDepthPro2() = default;

  bool load_vit_(const std::string& prefix, std::string* err);
  bool load_decoder_(std::string* err);
  bool load_focal_head_(std::string* err);
  bool ensure_scratch_(int frames, int gh, int gw, bool cached, int window,
                       int h, int w, std::string* err);
  const metal_compute::SharedBuffer& rope_table_(int gh, int gw);
  const metal_compute::ComputeFunction* attention_fn_(bool aq, bool ak,
                                                      int i8 = 0);
  // The largest attention call (query rows, keys) of a forward.
  static std::array<int, 2> attn_extent_(const Config& cfg, int F, int T,
                                         bool cached, int window);

  // The ViT over F frames' patch rows already in the stream (x f32).
  void vit_(metal_compute::ComputeEncoder& enc, int F, int gh, int gw,
            Cache* cache, bool focal_taps);
  void block_(metal_compute::ComputeEncoder& enc, const Block& b, int B,
              int L, int T, const metal_compute::SharedBuffer& x,
              std::size_t x_off, int skip);
  void cached_block_(metal_compute::ComputeEncoder& enc, const Block& b,
                     int idx, int T, Cache* cache);
  bool ensure_rings_(Cache* cache, int gh, int gw);
  void mlp_(metal_compute::ComputeEncoder& enc, const Block& b, int rows,
            const metal_compute::SharedBuffer& x, std::size_t x_off,
            int per, int skip);
  void attend_(metal_compute::ComputeEncoder& enc,
               const metal_compute::SharedBuffer& q, std::size_t q_off,
               const metal_compute::SharedBuffer& k, std::size_t k_off,
               const metal_compute::SharedBuffer& v, std::size_t v_off,
               std::int64_t q_batch, std::int64_t q_row,
               std::int64_t kv_batch, std::int64_t kv_row,
               const metal_compute::SharedBuffer& o, int B, int qL, int kL);
  // Before a forward's first encoder: the int8 context's and Sage's
  // scratch at its largest shapes, so nothing grows under the encoder.
  bool reserve_accel_(int F, int T, bool cached, int window,
                      std::string* err);
  void decode_frame_(metal_compute::ComputeEncoder& enc, int f, int gh,
                     int gw, int h, int w, std::size_t out_off);
  void conv_(metal_compute::ComputeEncoder& enc,
             const metal_compute::ComputeFunction& fn, int bn,
             const metal_compute::SharedBuffer& in,
             const metal_compute::SharedBuffer& w,
             const metal_compute::SharedBuffer* b,
             const metal_compute::SharedBuffer& out,
             const metal_compute::SharedBuffer* res, int H, int W, int Cin,
             int Cout, int OH, int OW);
  // A DPT residual unit over r = relu(its input): out = res + conv(relu(
  // conv(r))), `which` 1 or 2 of fusion `level`.
  void residual_(metal_compute::ComputeEncoder& enc, int which, int level,
                 const metal_compute::SharedBuffer& r,
                 const metal_compute::SharedBuffer& res,
                 const metal_compute::SharedBuffer& out, int H, int W);
  void relu_(metal_compute::ComputeEncoder& enc,
             const metal_compute::SharedBuffer& x,
             const metal_compute::SharedBuffer& out, std::size_t n);
  bool commit_(const char* what, std::string* err);
  void encode_frames_(metal_compute::ComputeEncoder& enc,
                      const std::vector<Picture>& frames,
                      std::size_t first, std::size_t count, int h, int w,
                      int gh, int gw);
  void head_(const std::vector<float>& tokens, int F, int gh, int gw,
             std::vector<float>* logits) const;

  Config _cfg;
  std::shared_ptr<WeightSet> _ws;
  metal_compute::MetalCompute* _mc = nullptr;
  std::unique_ptr<relayvsr::Ops> _ops;
  metal_compute::ComputeLibrary _lib, _lib_gemm, _lib_attn;
  bool _nax = false;
  metal_compute::ComputeFunction _fn_patch[3], _fn_embed, _fn_ln, _fn_rope,
      _fn_gadd, _fn_swiglu, _fn_gelu, _fn_gather, _fn_scatter, _fn_pool,
      _fn_kv, _fn_tap, _fn_cols, _fn_relu, _fn_fuse, _fn_head;
  // The attention by alignment (2 bits) and int8 (none, QK, QK + P*V).
  metal_compute::ComputeFunction _fn_attn[12];
  bool _have_attn[12] = {};
  std::unique_ptr<MetalSageAttention> _sage;
  sage::Config _sage_cfg;
  long _sage_calls = 0, _sage_pv8_calls = 0;
  bool _have_stream = false;
  // The gather convs: plain stride 1 (BN 128 / 64 / 32), with ReLU (64 /
  // 32), + residual (64 / 32), stride 2 symmetric (128), and reading a 2x
  // / 4x transposed conv's GEMM output in place.
  metal_compute::ComputeFunction _cv_s1[3], _cv_relu[2], _cv_add[2],
      _cv_s2, _cv_sh2[3], _cv_sh2_relu, _cv_sh4[2];
  std::vector<std::unique_ptr<Block>> _blocks;
  metal_compute::SharedBuffer _pe_w, _pe_b, _cls, _reg;
  std::unique_ptr<Decoder> _dec;
  std::unique_ptr<FocalHead> _fh;
  std::uint64_t _held = 0;   // what the load holds, counted as it loads
  std::unique_ptr<Scratch> _s;
  // The rotary tables by grid.
  struct Rope {
    int gh = 0, gw = 0;
    metal_compute::SharedBuffer tab;
  };
  std::vector<Rope> _ropes;
  metal_compute::CommandStream _stream;
  GpuFlopsTally _flops;
  std::uint64_t _flops_total = 0;
  Debug* _debug = nullptr;
};

}  // namespace genai
}  // namespace vpipe

#endif
