#ifndef VPIPE_GENERATIVE_MODELS_DEPTH_ANYTHING_3_METAL_DEPTH_ANYTHING3_H
#define VPIPE_GENERATIVE_MODELS_DEPTH_ANYTHING_3_METAL_DEPTH_ANYTHING3_H

#include "apple-silicon/metal-compute/command-stream.h"
#include "apple-silicon/metal-compute/metal-compute.h"
#include "apple-silicon/metal-compute/shared-buffer.h"
#include "generative-models/shared/dit-flops.h"
#include "generative-models/shared/metal-sage-attention.h"

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace vpipe {
class FlexData;
}

namespace vpipe {
namespace genai {

class WeightSet;   // generative-models/weight-set.h

namespace relayvsr {
class Ops;
}

// DEPTH ANYTHING 3 (ByteDance-Seed; depth-anything/DA3-{SMALL,BASE,LARGE,
// GIANT}(-1.1), DA3MONO-LARGE, DA3METRIC-LARGE): depth, cameras and -- on
// the Giant -- 3-D Gaussians from one or more views of a scene.
//
// THE BACKBONE is a DINOv2 ViT (S 384 x 12, B 768 x 12, L 1024 x 24, G
// 1536 x 40 with SwiGLU; heads of 64; patches of 14; a cls token; the
// learned 37 x 37 position table resampled bicubically to the grid) that
// from block `alt_start` on ALTERNATES: even blocks attend within a view,
// odd ones across every view at once. From `qknorm_start` q and k are
// LayerNorm'd per head and from `rope_start` turned by a 2-D rotary
// embedding (frequency 100; the first half of a head by the patch's row,
// the second by its column, cls at (0, 0) and patches from (1, 1); the
// cross-view blocks put every patch at (1, 1)). At `alt_start` each view's
// cls token is replaced by a CAMERA TOKEN: a learned reference token on
// the reference view and a learned source token on the rest, or, with
// cameras given, the camera encoder's token of each view. Four blocks are
// tapped: [the last within-view block's tokens | this block's, normalized]
// (cat_token), or this block's normalized (mono / metric).
//
// THE REFERENCE VIEW (three views or more, no cameras): chosen from the cls
// tokens entering block alt_start - 1 ("saddle_balanced": the view whose
// mean similarity to the others, norm and variance sit nearest the middle
// of their ranges). The reference reorders the views to put it first and
// restores the order after; the attention is blind to the order across
// views (every patch sits at (1, 1) there), so here the reference token is
// simply put on that view.
//
// THE HEADS. DualDPT (the any-view models): each tap LayerNorm'd, projected
// 1x1 to four widths, a UV position embedding added, reassembled to 4x,
// 2x, 1x and 1/2 of the patch grid (transposed convs, a stride-2 conv), a
// DPT fusion from 1/2 up to 8x (residual conv units, bilinear with aligned
// corners), a 3x3 at 8x, bilinear to the picture, the position embedding
// again, 3x3 + ReLU, 1x1 to depth = exp, confidence = exp + 1. Its second
// (ray) branch is not run: the cameras come from the camera decoder, as the
// reference's default. DPT (mono / metric): the same without the input
// norm or position embedding, one channel (exp), and a sky branch. GSDPT
// (the Giant's Gaussian head): DualDPT's shape on the raw taps, a small
// conv stack over the picture added at full size, 38 channels a pixel.
//
// THE CAMERAS. The decoder (two 2D x 2D layers over the last tap's camera
// token, then translation, quaternion and field of view) runs on the host
// in f32, as the reference runs it. The encoder (cameras in: each pose's
// translation, quaternion and two fields of view through an MLP and four
// small transformer blocks attending across the views) runs on the GPU.
//
// THE GAUSSIANS (host, f32, the reference's adapter): one a pixel, at the
// depth plus the head's offset along the pixel's ray (nudged by its xy
// offset), the scale a sigmoid between 1e-5 and 30 times depth over focal,
// the head's quaternion turned into the world, SH of degree 2 (the higher
// degrees damped) turned by each view's camera with e3nn's Wigner matrices
// as the reference calls them, the opacity the confidence's sigmoid. In
// the WORLD of the reference view's camera (OpenCV's frame).
//
// Every tensor is held in f16 (the checkpoint is f32); the ViT's residual
// stream and the taps are f32, every other activation f16.
//
// NOPO4D (bralani01/nopo4d, MIT; the source's NoPo4D section): DA3-LARGE-1.1 fine-
// tuned to turn unposed multi-view VIDEO (C cameras x F frames, views
// camera-major) into 4-D Gaussians. The backbone is this one with a TIME
// TOKEN (each view's timestamp's sinusoid, base 10000, [sin | cos]) joining
// every view's tokens at alt_start, at (0, 0) for the rotary embedding --
// inserted after the reference view's reordering with the timestamps in
// their own order, so on the reordered views (the reference first, then
// the views before it shifted by one): reproduced. The cameras are the
// decoder's pose encodings AVERAGED over each camera's frames. Then: a
// MOTION ENCODER (each tap's consecutive frame pairs, every camera's
// frame p then frame p + 1 with a learned embedding each, through one
// plain ViT block of 2 D, 16 heads; frame p's half the forward tokens of
// p, frame p + 1's the backward tokens of p + 1, zeros at the ends), a
// VELOCITY DPT head run on the forward and the backward tokens (an image-
// plane shift, a depth change, a motion probability and a temporal
// extent a pixel -- turned into a world velocity by the depth and the
// camera), a GAUSSIAN DPT head (a 7 x 7 picture shortcut; opacity, scale,
// rotation, SH of degree 1, an opacity SH, a fusion confidence), one
// Gaussian a pixel at the depth, fused by voxel (the release's 0.002) with
// the confidence's softmax as weights.
// A run's parameters as a family's model config states them (the
// reference's inference API's): every key optional, absent = its default.
struct DepthAnything3Params {
  static constexpr const char* kFamily = "depth-anything-3";
  // The views' resize: the longest (upper_bound) or shortest (lower_bound)
  // side to process_res, then each side to a multiple of 14 by a small
  // resize (*_resize) or a centred crop (*_crop).
  int process_res = 504;                        // 140 .. 2016
  std::string process_res_method = "upper_bound_resize";
  std::string ref_view_strategy = "saddle_balanced";
  // The cloud: the spherical harmonics kept (0: the DC term, as the
  // reference's export; up to the model's), the border trimmed
  // (8 / 256 of each side), the farthest Gaussians of each view dropped
  // (kept: depth <= this quantile; 1 keeps all), every Nth view's.
  int sh_degree = 0;
  bool prune_border = true;
  double depth_percentile = 0.9;
  int views_interval = 1;
  // Given cameras (a cameras port) conditioning the backbone.
  bool use_cameras = true;
  // depth-estimate's video: clips of `window` views overlapping by
  // `overlap` (each clip's depth scaled to the clip before on the overlap
  // and cross-faded there), the overlap under half the window.
  int window = 8;
  int overlap = 2;
  // Null: the defaults.
  static bool from_flex(const FlexData& cfg, DepthAnything3Params* out,
                        std::string* err);
  // A picture of h x w as the model is handed it.
  void processed_size(int h, int w, int* ph, int* pw) const;
  bool crops() const;
  // A planar RGB u8 picture [3, h, w] resized as the model takes it --
  // Pillow's bicubic straight to the processed size (the *_crop methods:
  // to the bounded size, then a centred crop) -- into `out` [3, ph, pw].
  // `tr`: K's x / y scale and the crop's left / top, for a camera's
  // intrinsics.
  void prepare(const std::uint8_t* rgb, int h, int w,
               std::vector<std::uint8_t>* out, float tr[4]) const;
};

// NoPo4D's own parameters (generate-gaussians' nopo4d family; the
// nopo4d-model-config stage writes them).
struct NoPo4DParams {
  static constexpr const char* kFamily = "nopo4d";
  // The views' resize, as Depth Anything 3's (448: the release's own
  // training and example size).
  int process_res = 448;
  std::string process_res_method = "upper_bound_resize";
  // How many cameras the views are, camera-major: cameras x frames (the
  // release's cam0_t0, cam0_t1, ..., cam1_t0, ...).
  int cameras = 1;
  // Each view's time, 0..1, camera-major; empty: each camera's frames
  // evenly over 0..1 (the release's inference). `still`: no times -- a
  // static scene, no motion.
  std::vector<double> timestamps;
  bool still = false;
  // The voxel fusion's size in the cameras' units (< 0: the release's
  // 0.002; 0: one Gaussian a pixel), and the SH kept (up to the model's 1).
  double voxel_size = -1;
  int sh_degree = 1;
  static bool from_flex(const FlexData& cfg, NoPo4DParams* out,
                        std::string* err);
  // The resize as DA3Params does it.
  DepthAnything3Params resize() const;
  // The views' times for `views` views (empty when still).
  bool times(int views, std::vector<float>* out, std::string* err) const;
};

class MetalDepthAnything3 {
 public:
  struct Config {
    // the backbone
    std::string net;         // vits | vitb | vitl | vitg
    int dim = 0, depth = 0, heads = 0, ffn = 0;
    bool swiglu = false;
    std::array<int, 4> taps{};
    int alt_start = -1, qknorm_start = -1, rope_start = -1;
    bool cat_token = true;
    int pos_grid = 37;       // the position table's side
    // the depth head
    enum class Head : int { kDualDpt, kDpt };
    Head head = Head::kDualDpt;
    int head_in = 0;         // 2 D with cat_token, else D
    int head_out = 2;        // channels: depth (+ confidence)
    int features = 256;
    std::array<int, 4> reasm{};
    bool head_pos = true;    // the UV position embedding
    bool head_norm = true;   // a LayerNorm on the taps
    bool sky = false;        // DPT's sky branch
    // DA3METRIC (config.json's model_name): depth in metres is
    // f * depth / 300, f the focal length in the processed picture's
    // pixels (the reference's README); DA3MONO: relative.
    bool metric = false;
    // the cameras
    bool cam_enc = false, cam_dec = false;
    int cam_heads = 16;      // the encoder's trunk
    // the Gaussians
    bool gs = false;
    int gs_out = 38;
    int sh_degree = 2;
    bool offset_depth = true, offset_xy = true;
    float scale_min = 1e-5f, scale_max = 30.0f;

    // NoPo4D (above): the backbone's time token, the motion encoder, the
    // velocity and Gaussian heads, and its adapter's settings (sh_degree,
    // scale_min / scale_max are its; the DA3 Gaussian head off).
    bool nopo4d = false;
    bool time_token = false;
    int motion_dim = 0, motion_heads = 16, motion_ffn = 0;
    int motion_blocks = 1;
    float voxel_size = 0.002f;   // 0: one Gaussian a pixel

    // ACCELERATION, matrix cores only (relayvsr::effective_i8_tier's
    // answer; -1 off): the ViT blocks' projections on the int8 tiers;
    // SageAttention on the blocks' attention.
    int  i8_tier  = -1;
    bool autotune = true;
    bool sage_attn = false;
    bool sage_pv8  = false;
    int sage_mode() const noexcept
    {
      return sage_attn ? (sage_pv8 ? 2 : 1) : 0;
    }
  };

  // The configuration of a DA3 folder (config.json + model.safetensors).
  // A nested model (anyview + metric in one file) is refused by name.
  // A Depth Anything 3 checkpoint's folder (config.json naming a ViT and a
  // model.safetensors beside it), whatever its head.
  static bool recognizes(const std::string& path);
  // A NoPo4D folder (config.json with its encoder_cfg on a DA3 backbone,
  // model.safetensors beside it); config_from_dir reads it too.
  static bool recognizes_nopo4d(const std::string& path);
  static bool config_from_dir(const std::string& dir, Config* out,
                              std::string* err);

  static std::unique_ptr<MetalDepthAnything3>
  load(std::shared_ptr<WeightSet> ws, metal_compute::MetalCompute* mc,
       const Config& cfg, std::string* err);

  ~MetalDepthAnything3();

  const Config& config() const noexcept { return _cfg; }

  // How the reference view is chosen (three views or more, no cameras).
  enum class RefStrategy : int {
    kSaddleBalanced,   // the reference's default
    kSaddleSimRange,
    kFirst,
    kMiddle,
  };
  static bool ref_strategy_from(const std::string& s, RefStrategy* out);

  // A view: planar [3, h, w], bytes or f16 / f32 in 0..1. Every view of a
  // call is one size, h and w multiples of 14.
  struct Picture {
    enum class Kind : int { kU8, kF16, kF32 };
    const void* data = nullptr;
    Kind kind = Kind::kU8;
  };

  struct Input {
    std::vector<Picture> views;
    int h = 0, w = 0;
    // Cameras (OpenCV's: K in this picture's pixels; world-to-camera),
    // one a view, or none. Only a model with the camera encoder reads
    // them; they are normalized as the reference does (the first camera
    // the identity, the translations over their median distance).
    std::vector<std::array<float, 9>> K;
    std::vector<std::array<float, 16>> w2c;
    RefStrategy ref_strategy = RefStrategy::kSaddleBalanced;
    int force_ref = -1;      // TEST: this view the reference, whatever
    bool gaussians = false;  // run the Gaussian head (Giant only)
    // NoPo4D: each view's timestamp (0..1; empty: a still scene), how many
    // cameras the views are (camera-major: `cameras` x frames; the poses
    // are averaged over each camera's frames), and whether to run its 4-D
    // heads (else the depth and cameras alone).
    std::vector<float> timestamps;
    int cameras = 1;
    bool dynamic = false;
    // DPT (mono / metric): set the sky to far, as the reference does after
    // its head (sky_to_far); Result::raw_depth keeps the head's own.
    bool sky_to_far = true;
  };

  // The Gaussians in the reference's own layout and frame: means [N, 3],
  // scales [N, 3] (linear), rotations [N, 4] (as its renderer reads them,
  // w x y z), sh [N, 3, (sh_degree + 1)^2] (channel-major, 3DGS's basis),
  // opacities [N]; N = views * h * w, view-major then row-major.
  struct Gaussians {
    std::vector<float> means, scales, rotations, sh, opacities;
    int d_sh = 0;
    std::size_t count() const noexcept { return opacities.size(); }
  };

  // NoPo4D's Gaussians in its own layout and frame (the cameras' world,
  // OpenCV's), as its adapter assembles them: means [N, 3], scales [N, 3]
  // (linear, NOT the renderer's clamp), rotations [N, 4] (w x y z,
  // normalized), sh [N, 3, d_sh] (channel-major, the higher degree
  // damped), opacities [N], opacity_sh [N, d_sh] (a view-dependent
  // opacity offset), and the motion: t [N] (the Gaussian's own time),
  // cov_t [N] (its temporal variance), ms3_fwd / ms3_bwd [N, 3] (world
  // velocities forward / backward in time), omega_fwd / omega_bwd [N, 3]
  // (angular velocities, the Gaussian's own frame). N: one a pixel
  // (view-major, row-major) or one a fused voxel (in the voxels' key
  // order). The motion arrays are empty for a still scene.
  struct Dynamic {
    std::vector<float> means, scales, rotations, sh, opacities, opacity_sh;
    std::vector<float> t, cov_t, ms3_fwd, ms3_bwd, omega_fwd, omega_bwd;
    int d_sh = 0;
    std::size_t count() const noexcept { return opacities.size(); }
  };

  struct Result {
    int views = 0, h = 0, w = 0;
    Dynamic dynamic;
    std::vector<float> depth;   // [V, h, w]
    std::vector<float> conf;    // [V, h, w] (empty for mono / metric)
    std::vector<float> sky;     // [V, h, w] (DPT only; ReLU'd)
    // DPT with sky_to_far: the head's depth before the sky was set to
    // far (empty otherwise).
    std::vector<float> raw_depth;
    // The cameras the decoder estimated (world: the reference view's camera
    // frame), w2c row-major [16] and K [9] a view; empty without a decoder.
    std::vector<std::array<float, 16>> w2c;
    std::vector<std::array<float, 9>> K;
    int ref_view = -1;           // the reference view picked (-1: none)
    int natural_ref_view = -1;   // its pick before force_ref
    float pose_scale = 1.0f;     // cameras given: the adapter's Umeyama
    Gaussians gaussians;
  };

  // Sky at or past this on the sky branch (the reference's
  // compute_sky_mask).
  static constexpr float kSkyThreshold = 0.3f;
  // The reference's mono sky step over every view at once (see the .cc);
  // false where it leaves the depth as it is.
  static bool sky_to_far(const std::vector<float>& sky,
                         std::vector<float>* depth);

  using Progress = std::function<void(double fraction, const char* what)>;
  using Stop = std::function<bool()>;
  // False with `err`; a stop (stop() true between steps) false with `err`
  // empty.
  bool predict(const Input& in, Result* out, std::string* err,
               const Progress& progress = {}, const Stop& stop = {});

  // MEMORY. What a load holds (off the headers: every tensor f16, the
  // small ones f32, the camera decoder f32 on the host, the transposed
  // convs re-laid, the unused ray branch left out), and a call's working
  // set for V views of h x w.
  static std::uint64_t weight_bytes(const std::string& dir, int i8_tier,
                                    std::string* err = nullptr);
  // What a load holds BRIEFLY beyond weight_bytes(): the largest tensor's
  // stored bytes (read into a buffer of its own and converted from there),
  // with a held layout's f16 weight beside it.
  static std::uint64_t load_transient_bytes(const std::string& dir,
                                            int i8_tier,
                                            std::string* err = nullptr);
  static std::uint64_t scratch_bytes(const Config& cfg, int views, int h,
                                     int w, bool gaussians);
  // The host bytes a call holds beside: the result (depth, confidence,
  // cameras, the Gaussians at N = views h w) and the Gaussian head's raw
  // output read back.
  static std::uint64_t result_bytes(const Config& cfg, int views, int h,
                                    int w, bool gaussians);
  // NoPo4D's extras beside scratch_bytes / result_bytes: the widened
  // stream, the motion encoder's pass, the backward taps, the velocity
  // head's wider convs; and the host's per-pixel parameters and cloud.
  static std::uint64_t nopo4d_scratch_bytes(const Config& cfg, int views,
                                            int cameras, int h, int w);
  static std::uint64_t nopo4d_result_bytes(const Config& cfg, int views,
                                           int h, int w);
  std::uint64_t held_bytes() const { return _held; }
  std::uint64_t scratch_held() const;
  void release_scratch();

  bool uses_matrix_cores() const noexcept;
  int i8_tier() const noexcept;
  long i8_gemms() const noexcept;
  long dense_gemms() const noexcept;
  long sage_calls() const noexcept { return _sage_calls; }
  long sage_pv8_calls() const noexcept { return _sage_pv8_calls; }
  int sage_mode() const noexcept
  {
    return !_sage ? 0 : _sage->pv8_for(_sage_cfg) ? 2 : 1;
  }
  // THE FLOP METER (common/perf-flops.h).
  std::uint64_t flops_counted() const noexcept { return _flops_total; }

  // TEST SEAMS. With `debug` set the next call keeps its intermediates:
  // the four taps [V, T, head_in] and camera tokens [V, head_in] (as the
  // reference hands them to the heads), the camera encoder's tokens
  // [V, D], the Gaussian head's raw output [V, h, w, gs_out - 1] and
  // densities [V, h, w].
  struct Debug {
    std::vector<std::vector<float>> taps;
    std::vector<std::vector<float>> cam_tokens;
    std::vector<float> enc_tokens;
    std::vector<float> raw_gs, densities;
    std::vector<std::array<float, 16>> normalized_w2c;
    // NoPo4D: the decoder's pose encodings before the average [V, 9], the
    // motion encoder's forward / backward tokens of each tap [V, T,
    // head_in], the velocity head's raw output forward / backward [V, h,
    // w, 9], the Gaussian head's raw output [V, h, w, 28], the
    // Gaussians' features before the fusion [V, h, w, 40] and points
    // [V, h, w, 3].
    std::vector<float> pose_raw;
    std::vector<std::vector<float>> mfwd, mbwd;
    std::vector<float> vel_fwd, vel_bwd, anchor, points;
  };
  void set_debug(Debug* d) noexcept { _debug = d; }

  // The reference's math on the host, exposed for the tests.
  // e3nn's real Wigner matrices for degree 1 (3 x 3) and 2 (5 x 5) of a
  // camera-to-world rotation, as rotate_sh builds them (the axes permuted
  // yzx -> xyz, the Euler angles taken, beta negated).
  static void sh_rotation(const float R[9], float D1[9], float D2[25]);
  // Umeyama's Sim(3) scale of the camera centres of `est` onto `ref`
  // (w2c each), as evo's align(correct_scale) computes it.
  static double umeyama_scale(const std::vector<std::array<float, 16>>& ref,
                              const std::vector<std::array<float, 16>>& est);
  // NoPo4D's voxel fusion as the release runs it: each point's (x, y, z,
  // t) bin (round(p / voxel), round(t F), half to even), the bins sorted
  // as torch.unique does (lexicographically), each voxel's features,
  // points and times the confidence's softmax-weighted sum. feats [N, C],
  // pts [N, 3], conf [N], times [N] (null: a still scene, one bin).
  static void nopo4d_voxelize(const float* feats, int C, const float* pts,
                              const float* conf, const float* times,
                              int frames, std::size_t n, float voxel,
                              std::vector<float>* out_feats,
                              std::vector<float>* out_pts,
                              std::vector<float>* out_times);

 private:
  struct Block;
  struct Dpt;
  struct CamEnc;
  struct CamDec;
  struct Scratch;

  MetalDepthAnything3() = default;
  static std::uint64_t scratch_total_(const Config& cfg, int views,
                                      int cameras, int h, int w, bool gs);

  bool load_backbone_(std::string* err);
  // The DPT heads this file runs: DA3's depth head and Gaussian head,
  // NoPo4D's velocity head and Gaussian head.
  enum class DptKind : int { kDepth, kDa3Gs, kN4Vel, kN4Gs };
  bool load_dpt_(const std::string& pre, DptKind kind, Dpt* d,
                 std::string* err);
  struct Motion;
  bool load_nopo4d_(std::string* err);
  bool nopo4d_heads_(const Input& in, int gh, int gw, Result* out,
                     std::string* err, const Progress& progress,
                     const Stop& stop);
  void motion_block_(metal_compute::ComputeEncoder& enc, int k, int rows);
  void attend128_(metal_compute::ComputeEncoder& enc, int B, int L, int H);
  const metal_compute::ComputeFunction* attention128_fn_(bool aq, bool ak);
  bool load_cameras_(std::string* err);
  bool ensure_scratch_(int V, int h, int w, bool gs, std::string* err,
                       int cameras = 1);
  const metal_compute::SharedBuffer& pos_table_(int gh, int gw);
  const metal_compute::ComputeFunction* attention_fn_(bool aq, bool ak,
                                                      int i8 = 0);
  void attend_(metal_compute::ComputeEncoder& enc, int B, int L);
  bool reserve_accel_(int V, int T, std::string* err);
  void block_(metal_compute::ComputeEncoder& enc, int i, int V, int L,
              int gh, int gw);
  void embed_(metal_compute::ComputeEncoder& enc, const Input& in, int gh,
              int gw);
  void tap_(metal_compute::ComputeEncoder& enc, int k, int V, int L,
            bool local_is_x);
  bool cam_encode_(const Input& in, std::vector<float>* tokens,
                   std::string* err);
  void cam_decode_(const std::vector<float>& tok, int V, int h, int w,
                   int groups, Result* out) const;
  void dpt_view_(metal_compute::ComputeEncoder& enc, const Dpt& d, int v,
                 int V, int gh, int gw, int h, int w, const Input& in,
                 const metal_compute::SharedBuffer* taps = nullptr);
  void conv_(metal_compute::ComputeEncoder& enc, int kind,
             const metal_compute::SharedBuffer& in, std::size_t in_off,
             const metal_compute::SharedBuffer& w,
             const metal_compute::SharedBuffer* b,
             const metal_compute::SharedBuffer& out,
             const metal_compute::SharedBuffer* res, int H, int W, int Cin,
             int Cout, int OH, int OW);
  void resize_(metal_compute::ComputeEncoder& enc,
               const metal_compute::SharedBuffer& in, int H, int W,
               const metal_compute::SharedBuffer& out, int OH, int OW,
               int C, const metal_compute::SharedBuffer* add, bool pe,
               int ph, int pw, int h, int w);
  void add_pe_(metal_compute::ComputeEncoder& enc,
               const metal_compute::SharedBuffer& x, int H, int W, int C,
               int h, int w);
  void elt_(metal_compute::ComputeEncoder& enc, int op,
            const metal_compute::SharedBuffer& a,
            const metal_compute::SharedBuffer* b,
            const metal_compute::SharedBuffer& out,
            const metal_compute::SharedBuffer* out2, std::size_t n);
  bool commit_(const char* what, std::string* err);
  void gaussians_(const Result& r, const std::vector<float>& raw,
                  const std::vector<std::array<float, 16>>* gt,
                  Result* out) const;

  Config _cfg;
  std::string _pre;   // the checkpoint's tensor prefix ("model.")
  // Each part's prefix: DA3's (_pre + "backbone.pretrained." ...) or
  // NoPo4D's ("encoder.backbone._aggregator.pretrained." ...).
  std::string _p_vit, _p_head, _p_gs, _p_dec, _p_enc;
  std::shared_ptr<WeightSet> _ws;
  metal_compute::MetalCompute* _mc = nullptr;
  std::unique_ptr<relayvsr::Ops> _ops;
  metal_compute::ComputeLibrary _lib, _lib_gemm, _lib_attn;
  bool _nax = false;
  metal_compute::ComputeFunction _fn_patch[3], _fn_embed, _fn_ln, _fn_ln32,
      _fn_qk, _fn_gadd, _fn_swiglu, _fn_gelu, _fn_settok, _fn_copy,
      _fn_tapc, _fn_cast, _fn_pe, _fn_resize, _fn_elt, _fn_head,
      _fn_sattn, _fn_widen, _fn_pair, _fn_unpair;
  metal_compute::ComputeFunction _fn_mergers[3], _fn_mergers7[3];
  metal_compute::ComputeFunction _fn_attn128[4];
  bool _have_attn128[4] = {};
  metal_compute::ComputeFunction _fn_attn[12];
  bool _have_attn[12] = {};
  std::unique_ptr<MetalSageAttention> _sage;
  sage::Config _sage_cfg;
  long _sage_calls = 0, _sage_pv8_calls = 0;
  bool _have_stream = false;
  // The gather convs (dense_gemm): stride 1 (BN 128 / 64 / 32), with ReLU
  // (64 / 32), + residual (64 / 32), stride-2 symmetric (128), and reading
  // a 2x / 4x transposed conv's GEMM output in place.
  metal_compute::ComputeFunction _cv_s1[3], _cv_relu[2], _cv_add[2],
      _cv_s2, _cv_sh2[3], _cv_sh4[2];
  std::vector<std::unique_ptr<Block>> _blocks;
  metal_compute::SharedBuffer _pe_w, _pe_b, _cls, _camtok, _norm_w, _norm_b;
  std::vector<float> _pos;     // the position table [1 + g g, D], host f32
  std::unique_ptr<Dpt> _head, _gs, _vel, _n4gs;
  std::unique_ptr<Motion> _motion;
  std::unique_ptr<CamEnc> _enc;
  std::unique_ptr<CamDec> _dec;
  std::uint64_t _held = 0;
  std::unique_ptr<Scratch> _s;
  int _tail = 0;   // NoPo4D: a time token ends each view's rows
  struct Pos {
    int gh = 0, gw = 0;
    metal_compute::SharedBuffer tab;
  };
  std::vector<Pos> _poss;
  metal_compute::CommandStream _stream;
  GpuFlopsTally _flops;
  std::uint64_t _flops_total = 0;
  Debug* _debug = nullptr;
};

}  // namespace genai
}  // namespace vpipe

#endif
