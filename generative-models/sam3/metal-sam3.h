#ifndef VPIPE_GENERATIVE_MODELS_SAM3_METAL_SAM3_H
#define VPIPE_GENERATIVE_MODELS_SAM3_METAL_SAM3_H

#include "apple-silicon/metal-compute/command-stream.h"
#include "apple-silicon/metal-compute/metal-compute.h"
#include "apple-silicon/metal-compute/shared-buffer.h"
#include "generative-models/shared/dit-flops.h"
#include "generative-models/shared/sage-attention.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vpipe {
namespace genai {

class WeightSet;   // generative-models/weight-set.h
class AneFeedForward;   // generative-models/shared/ane-ffn.h
namespace relayvsr {
class Ops;
class Profile;
struct Proj;
}
namespace sam3 {
class ClipTokenizer;
}
class MetalSageAttention;

// SAM 3 (facebook/sam3, the SAM License): promptable concept segmentation
// -- a picture and a short noun phrase ("child", "red car"), every
// instance of it as a mask, a box and a score. This is the release's
// DETECTOR (transformers' Sam3Model: the checkpoint's detector_model.*);
// the tracker that carries masks through a video is not here.
//
// THE PICTURE: stretched to 1008 x 1008 as the processor does it
// (torchvision's antialiased bilinear on the u8 picture: horizontal, then
// vertical, int16 weights at the precision they fit, rounded between the
// passes), scaled to [-1, 1].
//
// THE VISION ENCODER: a ViT of 32 x 1024 (16 heads of 64) over 14 x 14
// patches -- a 72 x 72 grid; the 24 x 24 pretraining position table
// TILED three times; a LayerNorm before the blocks; pre-norm blocks, an
// axial 2-D RoPE on adjacent pairs (16 frequencies for x, then 16 for y),
// windows of 24 x 24 in all blocks but 7, 15, 23, 31 (global; their rope
// at a third of a cell a patch), exact GELU MLPs of 4736. The stream is
// kept WINDOW-MAJOR (window, row, column) throughout: every op but the
// rope is per token, and a global attention does not care about order.
// THE NECK: a 2x2-stride-2 transposed conv pair (with a GELU between) to
// 288 x 288, one to 144 x 144, none at 72 x 72 -- each then a 1x1 and a
// 3x3 conv to 256 (the fourth, half-resolution level is unused).
//
// THE TEXT ENCODER: CLIP's text tower (24 x 1024, causal, exact GELU) over
// 32 tokens, its last hidden state (final LayerNorm) projected to 256.
//
// THE DETR ENCODER: 6 pre-norm layers over the 72 x 72 level (256 wide, 8
// heads of 32): self-attention with a sine position embedding on q / k,
// cross-attention to the prompt's valid tokens, a ReLU MLP of 2048.
// THE DECODER: 200 queries and a presence token, 6 post-norm layers --
// self-attention, cross-attention to the prompt, cross-attention to the
// image with a BOX-RELATIVE POSITION BIAS (each query's box edges against
// each cell's row and column, log-scaled, an MLP to the 8 heads; added as
// a row table plus a column table, never formed whole), a ReLU MLP --
// each refining its box. A query's score is a dot product with the
// prompt's pooled features, times the presence token's probability.
// THE MASK DECODER: the encoder's output after a cross-attention to the
// prompt replaces the 72 x 72 level; an FPN (nearest 2x, add, 3x3 conv,
// GroupNorm(8), ReLU) to 288 x 288; each kept query's mask is its MLP
// embedding against those pixels' projection, sigmoid, then bilinear to
// the picture.
//
// Every weight held in f16 (the checkpoint is f32), the residual streams
// f32, other activations f16; GEMMs through relayvsr::Ops, the ViT's and
// the DETR encoder's self-attention on the steel flash kernel (head dim 64;
// the encoder's 32-wide heads zero-padded to 64), the small attentions on
// a kernel of this port's own.
class MetalSam3 {
 public:
  static constexpr int kIn = 1008;             // the picture's side
  static constexpr int kGrid = 72;             // the patch grid
  static constexpr int kWin = 24;              // a window's side
  static constexpr int kTok = kGrid * kGrid;   // 5184
  static constexpr int kMaskSide = 288;        // the masks' side
  static constexpr int kQueries = 200;
  static constexpr int kText = 32;
  // Exemplar boxes a picture at most; the prompt's rows with them (the
  // text, then each box and the geometry encoder's CLS token).
  static constexpr int kMaxBoxes = 32;
  static constexpr int kPromptRows = kText + kMaxBoxes + 1;

  // An exemplar box in the picture's pixels: `positive` "more like this",
  // else "not this".
  struct Box {
    float x1 = 0, y1 = 0, x2 = 0, y2 = 0;
    bool positive = true;
  };

  struct Config {
    // The checkpoint FILE (model.safetensors) and the tokenizer.json.
    std::string file, tokenizer;
    // The ViT's block projections on the int8 tiers (relayvsr::
    // effective_i8_tier's answer: -1 off, 0 accurate .. 3 token_plain),
    // and SageAttention's int8 QK (with `sage_pv8` the P*V too) on the
    // full-sequence attentions (the ViT's global layers and the DETR
    // encoder's self-attention). Matrix cores only; the loader declines
    // them elsewhere.
    int i8_tier = -1;
    bool autotune = true;
    // Load the TRACKER too (tracker_model.* and tracker_neck.*): points
    // and boxes for one object each, and objects carried through a video
    // (track_begin / track).
    bool tracker = false;
    bool sage_attn = false, sage_pv8 = false;
    int sage_mode() const noexcept
    {
      return sage_attn ? (sage_pv8 ? 2 : 1) : 0;
    }
    // THE NEURAL ENGINE (shared/ane-ffn.h), for an M4-class Mac: the
    // ViT's feed-forward (`ane_ffn`: one GELU module, the exact GELU, its
    // biases staged with it) and its fused q / k / v (`ane_qkv`, with
    // ane_ffn: one matmul module, the biases added on the GPU over the
    // ANE's rows), split by rows with the GPU, the ANE taking the tail.
    // `ane_rows` the ANE's share (<= 0 balanced from measured times);
    // `ane_int8` the q / k / v module in int8 (`ane_int8_plain`
    // unrotated). A projection an int8 GPU tier holds stays on the GPU.
    bool  ane_ffn        = false;
    bool  ane_qkv        = false;
    float ane_rows       = 0.0f;
    bool  ane_int8       = false;
    bool  ane_int8_plain = false;
  };
  // The release's folder (or its model.safetensors): Config with both
  // paths, false (with *err) when either is missing or the file is not
  // SAM 3's detector.
  static bool resolve(const std::string& path, Config* out,
                      std::string* err);
  static bool is_checkpoint(const std::string& file);

  static std::unique_ptr<MetalSam3>
  load(std::shared_ptr<WeightSet> ws, metal_compute::MetalCompute* mc,
       const Config& cfg, std::string* err);
  ~MetalSam3();

  // ---- the Neural Engine ---------------------------------------------
  //
  // What the modules hold for `cfg` (0 with neither asked or both held by
  // an int8 tier): CoreML's bytes, which no other ledger sees -- a
  // family claims them as one CoreML unit. What the modules built hold
  // (after the first forward), whether they were tried, the rows the ANE
  // took in the last forward (q / k / v, feed-forward).
  static std::uint64_t ane_runtime_bytes(const Config& cfg);
  std::uint64_t ane_held_bytes() const;
  bool ane_attempted() const noexcept { return _ane_tried; }
  bool ane_armed() const noexcept { return _ane != nullptr; }
  bool ane_qkv_armed() const noexcept { return _ane_qkv != nullptr; }
  long ane_rows() const noexcept { return _ane_rows; }
  long ane_qkv_rows() const noexcept { return _ane_qkv_rows; }

  // ---- memory ----------------------------------------------------------
  //
  // What a load holds; what it allocates beside them while loading (one
  // tensor's raw read and what is built from it); a forward's working set
  // with up to `masks` masks resized to a picture of h x w (the planes are
  // the caller's), page-rounded as the device allocates.
  static std::uint64_t weight_bytes(const std::string& file, int i8_tier,
                                    std::string* err);
  static std::uint64_t load_transient_bytes(const std::string& file,
                                            int i8_tier);
  static std::uint64_t scratch_bytes(const Config& cfg, int masks, int h,
                                     int w);
  std::uint64_t held_bytes() const noexcept { return _held; }
  std::uint64_t scratch_held() const;
  void release_scratch();

  // ---- the forward -----------------------------------------------------

  struct Instance {
    int query = 0;
    float score = 0;            // sigmoid(logit) * sigmoid(presence)
    float x1 = 0, y1 = 0, x2 = 0, y2 = 0;   // in the picture's pixels
  };
  struct Output {
    std::vector<Instance> instances;   // query order
    float presence = 0;                // sigmoid(presence logit)
  };
  // A picture, planar u8 RGB [3, h, w] (rows `row` bytes apart), and the
  // prompt -- a phrase, exemplar boxes, or both (boxes alone run the
  // release's default text, "visual"): every query scoring over
  // `threshold` (at most `max_masks`, the best by score, kept in query
  // order), and each one's mask probability planar f32 [n, h, w] into
  // `masks`.
  bool segment(const std::uint8_t* rgb, int w, int h, std::size_t row,
               const std::string& prompt, const std::vector<Box>& boxes,
               float threshold, int max_masks, Output* out,
               std::vector<float>* masks, std::string* err);
  bool segment(const std::uint8_t* rgb, int w, int h, std::size_t row,
               const std::string& prompt, float threshold, int max_masks,
               Output* out, std::vector<float>* masks, std::string* err)
  {
    return segment(rgb, w, h, row, prompt, {}, threshold, max_masks, out,
                   masks, err);
  }

  // The 1008 x 1008 picture the processor makes, planar u8 (public for a
  // test).
  static void resize_1008(const std::uint8_t* rgb, int w, int h,
                          std::size_t row, std::uint8_t* out);
  const sam3::ClipTokenizer& tokenizer() const noexcept { return *_tok; }

  // TEST SEAM: every stage of one forward over the processor's own pixel
  // values (f32 [3, 1008, 1008]) and token ids / mask, in the reference's
  // layouts: the ViT after layer 0 and its output (row-major [5184,
  // 1024]), the three FPN levels ([256, h, w]), the projected text [32,
  // 256], the DETR encoder [5184, 256], the decoder's six layer-normed
  // query states [6, 200, 256], their input boxes [6, 200, 4] and the
  // presence logits [6], the final logits [200], boxes (xyxy in [0, 1])
  // [200, 4], and every query's mask logits [200, 288, 288].
  // With exemplar boxes (`nb` of them, normalized cxcywh [nb, 4] as the
  // processor writes them, labels 1 / 0): the geometry encoder's output
  // [nb + 1, 256] too.
  struct Probe {
    std::vector<float> vit0, vit, fpn[3], text, geo, enc, dec, ref,
        presence, logits, boxes, masks;
  };
  bool probe(const float* pixel_values, const std::int32_t* ids,
             const std::int32_t* mask, Probe* out, std::string* err,
             const float* boxes_cxcywh = nullptr,
             const std::int32_t* labels = nullptr, int nb = 0);

  // ---- THE TRACKER --------------------------------------------------------
  //
  // tracker_model (SAM 2's interactive head and video memory) over the
  // detector's ViT through its own neck (tracker_neck), as transformers'
  // Sam3TrackerVideoModel runs it under Sam3VideoModel:
  //
  // A FRAME: the ViT, the tracker's neck (the 288 and 144 levels through
  // the mask decoder's conv_s0 / conv_s1). Each object: on a frame where
  // it is prompted (points, a box -- two corner points labelled 2, 3 --
  // or both) its features plus the no-memory embedding; on a tracked frame
  // the MEMORY ATTENTION (4 layers, one head of 256, an axial rope on
  // adjacent pairs; cross-attention to the memories of up to 4 prompted
  // frames and the 6 frames before, each with its temporal embedding, and
  // the object pointers of the prompted frames and the 15 frames before,
  // each split into 4 tokens of 64 with a sine of its distance). Then the
  // prompt encoder and the MASK DECODER (a two-way transformer: 2 blocks
  // of token self-attention, token-to-image and image-to-token
  // cross-attention at 128 wide, 8 heads of 16; upscaled by two
  // transposed convs with the high-resolution features added; four mask
  // tokens' hypernetworks, an IoU head, an object score head). Multimask
  // (best of three by IoU) with at most one point or on a tracked frame,
  // else the single mask, or the best of three when its stability is
  // under 0.98. The chosen token's object pointer; the memory: the mask
  // (1152 x 1152, binarized where the frame was prompted, else sigmoid,
  // x 20 - 10) downsampled by four 3x3 stride-2 convs, added to the
  // features, two ConvNeXt blocks, projected to 64, rounded to bf16.
  // An object whose score is not above 0 is absent: its mask is empty and
  // its pointer the no-object pointer.
  struct Point {
    float x = 0, y = 0;     // the picture's pixels
    bool positive = true;   // "this", else "not this"
  };
  struct ObjectPrompt {
    std::vector<Point> points;
    bool has_box = false;
    Box box;                // the picture's pixels (its label unread)
  };
  struct Tracked {
    int id = 0;
    float score = 0;        // object score logit: present when > 0
    float iou = 0;          // the chosen mask's predicted IoU
    // Text tracking (track_text): the detection score the object was
    // found with, this frame's tracker probability, its mask's box.
    float det_score = 0;
    float prob = 0;
    int x1 = 0, y1 = 0, x2 = 0, y2 = 0;
  };
  // An object's memory of one frame.
  struct TrackMemory {
    int frame = 0;
    metal_compute::SharedBuffer mem;   // [5184, 64] f16 (bf16 values)
    metal_compute::SharedBuffer ptr;   // [256] f32
  };
  struct TrackObject {
    int id = 0;
    std::vector<TrackMemory> cond;     // the frames it was prompted on
    std::vector<TrackMemory> recent;   // tracked frames, newest last
    float det_score = 0;               // text tracking: found with
    int last_occluded = -1;            // text tracking: -1 never
  };
  // A video's tracking state: its objects and their memories. `frames`
  // the video's length where it is known (the reference then scales the
  // pointers' distances by min(frames, 16) - 1), 0 streaming (by 15).
  struct Track {
    int frames = 0;
    int next = 0;                      // the next frame's index
    int next_id = 0;                   // text tracking: the next id
    // false: no later frame reads this track's memories (a picture
    // segmented alone), so a frame encodes none -- its masks the same.
    bool remember = true;
    std::vector<TrackObject> objects;
    std::uint64_t bytes() const;
  };
  bool tracker_loaded() const noexcept { return _trk != nullptr; }
  static std::unique_ptr<Track> track_begin(int frames = 0);
  // One frame (planar u8 RGB [3, h, w], rows `row` bytes apart): each
  // prompt starts or re-prompts its object here (ids the caller's); every
  // object prompted before is tracked. Per object (in the order objects
  // first appeared) its result and its mask probability f32 [h, w] in
  // *masks (resized to n * h * w). An object never prompted is unknown.
  bool track(Track& t, const std::uint8_t* rgb, int w, int h,
             std::size_t row,
             const std::vector<std::pair<int, ObjectPrompt>>& prompts,
             std::vector<Tracked>* out, std::vector<float>* masks,
             std::string* err);
  // TEXT TRACKING (the release's Sam3VideoModel, streaming): each frame
  // the detector finds `prompt`'s instances and the tracker carries the
  // objects it has; a confident detection no object covers becomes a new
  // object (ids from 0, in order found), entered as its mask. Per object
  // reported (ids ascending; empty masks left out) its result and its
  // binary mask f32 0 / 1 [h, w] in *masks, no two overlapping. At most
  // `max_objects` objects (the scratch is sized for them).
  bool track_text(Track& t, const std::uint8_t* rgb, int w, int h,
                  std::size_t row, const std::string& prompt,
                  int max_objects, std::vector<Tracked>* out,
                  std::vector<float>* masks, std::string* err);
  // Goldens: one text-tracked frame from the processor's pixel values;
  // the masks at h x w as track_text makes them, and every object's
  // low-res mask logits the step produced (ids ascending) [m, 288, 288].
  struct TextProbe {
    std::vector<int> lr_ids;
    std::vector<float> lowres;
    std::vector<float> det_scores;     // the detections kept
  };
  bool track_text_probe(Track& t, const float* pixel_values, int w, int h,
                        const std::string& prompt, int max_objects,
                        std::vector<Tracked>* out,
                        std::vector<float>* masks, TextProbe* probe,
                        std::string* err);
  // Goldens: one frame from the processor's pixel values, each prompt
  // already in 1008 space as the processor writes it ([x, y, label]:
  // labels 1 / 0 points, 2 / 3 a box's corners).
  struct TrackProbe {
    std::vector<float> neck[3];        // [C, side, side]
    std::vector<float> dec_masks;      // prompted objects [n, 4, 288, 288]
    std::vector<float> dec_iou, dec_obj;
    std::vector<float> ptr, mem;       // [n, 256], [n, 5184, 64]
    std::vector<float> memattn;        // tracked objects [n, 5184, 256]
    std::vector<float> masks, scores;  // every object [n, 288, 288], [n]
  };
  using RawPrompt = std::vector<std::array<float, 3>>;
  bool track_probe(Track& t, const float* pixel_values,
                   const std::vector<std::pair<int, RawPrompt>>& prompts,
                   TrackProbe* out, std::string* err);
  // What the tracker's weights hold beside the detector's; a frame's
  // working set for a picture of h x w and `objects` objects (the
  // largest memory bank); what one object's memories hold.
  static std::uint64_t tracker_weight_bytes(const std::string& file);
  static std::uint64_t track_scratch_bytes(int objects, int h, int w);
  static std::uint64_t track_object_bytes();
  // A text-tracked frame's host working set for `objects` objects at
  // most: every detection's mask at 288 (logits and binary), each
  // object's mask copies, the outputs' planes, the component search.
  static std::uint64_t track_text_host_bytes(int objects);

  // Engagement and accounting.
  bool uses_matrix_cores() const noexcept;
  // The int8 tier the ViT runs (-1 none), its int8 GEMMs since load;
  // whether Sage loaded, the attentions that ran int8 since load.
  int i8_tier() const noexcept;
  long i8_gemms() const noexcept;
  bool sage_loaded() const noexcept { return _sage_vit != nullptr; }
  long sage_calls() const noexcept { return _sage_calls; }
  const Config& config() const noexcept { return _cfg; }
  std::uint64_t flops_counted() const noexcept { return _flops_total; }

 private:
  struct Layer;
  struct TextLayer;
  struct EncLayer;
  struct DecLayer;
  struct Scratch;
  MetalSam3() = default;

  bool load_weights_(std::string* err);
  bool ensure_scratch_(int masks, int h, int w, std::string* err);
  bool commit_(const char* what, std::string* err);

  // The stages, each encoded into `enc` (forward_ all of them, the
  // picture's pixel values in s.pv and the ids in s.ids).
  void forward_(metal_compute::ComputeEncoder& enc, int valid, int nb);
  void vision_(metal_compute::ComputeEncoder& enc, int stop_after);
  struct Fpn;
  // A neck's three levels (the detector's, or the tracker's) from s.vit
  // into outs[0..2]; its weights under `pre` (e.g.
  // "detector_model.vision_encoder.neck.fpn_layers.").
  void neck_(metal_compute::ComputeEncoder& enc, const Fpn* fpn,
             const metal_compute::SharedBuffer* const* outs);
  bool load_neck_(const std::string& pre, Fpn* fpn, std::string* err);
  void text_(metal_compute::ComputeEncoder& enc, int valid);
  // The geometry encoder over s.gbox (normalized cxcywh) / s.glab: its
  // nb + 1 rows into the prompt after the text's `valid`.
  void geometry_(metal_compute::ComputeEncoder& enc, int valid, int nb);
  // The host side of a box prompt: s.gbox, s.glab, s.gxy, s.gpos.
  void stage_boxes_(const float* cxcywh, const std::int32_t* labels,
                    int nb);
  void detr_encoder_(metal_compute::ComputeEncoder& enc, int valid);
  void decoder_(metal_compute::ComputeEncoder& enc, int valid);
  void scoring_(metal_compute::ComputeEncoder& enc, int valid);
  void pixels_(metal_compute::ComputeEncoder& enc, int valid);
  void gn_relu_(metal_compute::ComputeEncoder& enc,
                const metal_compute::SharedBuffer& x, int N,
                const metal_compute::SharedBuffer& w,
                const metal_compute::SharedBuffer& b);

  // Helpers.
  void ln_(metal_compute::ComputeEncoder& enc,
           const metal_compute::SharedBuffer& x, bool x32,
           const metal_compute::SharedBuffer& w,
           const metal_compute::SharedBuffer& b,
           const metal_compute::SharedBuffer& y, bool y32, int rows, int D,
           float eps, std::size_t x_off = 0, std::size_t y_off = 0);
  void add_(metal_compute::ComputeEncoder& enc,
            const metal_compute::SharedBuffer& x, std::size_t x_off,
            const metal_compute::SharedBuffer& y, std::size_t y_off,
            std::size_t n);
  void act_(metal_compute::ComputeEncoder& enc,
            const metal_compute::SharedBuffer& x, std::size_t n, int mode,
            std::size_t x_off = 0);
  // out f16 = a (f32 when a32) (+ b f16); offsets in bytes.
  void cvt_(metal_compute::ComputeEncoder& enc,
            const metal_compute::SharedBuffer& a, bool a32,
            std::size_t a_off, const metal_compute::SharedBuffer* b,
            std::size_t b_off, const metal_compute::SharedBuffer& out,
            std::size_t o_off, std::size_t n);
  // x f32 = y f16; dst f32 = src f32.
  void widen_(metal_compute::ComputeEncoder& enc,
              const metal_compute::SharedBuffer& y, std::size_t y_off,
              const metal_compute::SharedBuffer& x, std::size_t x_off,
              std::size_t n);
  void copy32_(metal_compute::ComputeEncoder& enc,
               const metal_compute::SharedBuffer& src, std::size_t s_off,
               const metal_compute::SharedBuffer& dst, std::size_t d_off,
               std::size_t n);
  void steel_(metal_compute::ComputeEncoder& enc,
              const metal_compute::SharedBuffer& q, std::size_t q_off,
              const metal_compute::SharedBuffer& k, std::size_t k_off,
              const metal_compute::SharedBuffer& v, std::size_t v_off,
              std::int64_t row, const metal_compute::SharedBuffer& o,
              std::int64_t orow, int B, int L, int H, int hd);
  // The small attention (queries over keys, head dim 32 or 64): `nk`
  // keys, of which the first `valid` count; `causal`; `bias` 1 the
  // decoder's separable box bias (s.rpbx / s.rpby, query row r > 0 its
  // box r - 1). Strides in elements; f16 in and out.
  void attn_(metal_compute::ComputeEncoder& enc,
             const metal_compute::SharedBuffer& q, std::size_t q_off,
             int qrow, const metal_compute::SharedBuffer& k,
             std::size_t k_off, const metal_compute::SharedBuffer& v,
             std::size_t v_off, int krow,
             const metal_compute::SharedBuffer& o, int orow, int nq, int nk,
             int valid, int heads, int hd, bool causal, int bias);
  // y = x W^T + b for a few output columns (N < 32), f32 out.
  void small_linear_(metal_compute::ComputeEncoder& enc,
                     const metal_compute::SharedBuffer& x, bool x32,
                     const metal_compute::SharedBuffer& w,
                     const metal_compute::SharedBuffer& b,
                     const metal_compute::SharedBuffer& y,
                     std::size_t y_off, int M, int N, int K, bool relu,
                     std::size_t x_off = 0);

  Config _cfg;
  metal_compute::MetalCompute* _mc = nullptr;
  std::shared_ptr<WeightSet> _ws;
  std::unique_ptr<relayvsr::Ops> _ops;     // dense: all but the ViT
  std::unique_ptr<relayvsr::Ops> _vops;    // the ViT (its int8 tier)
  // VPIPE_SAM3_PROFILE: a forward's sections, each a commit + wait (its
  // GPU time); null when off.
  relayvsr::Profile* _prof = nullptr;
  // The Neural Engine's modules (built at the first ViT pass).
  std::unique_ptr<AneFeedForward> _ane, _ane_qkv;
  bool _ane_tried = false;
  long _ane_rows = 0, _ane_qkv_rows = 0;
  bool ane_setup_();
  bool ane_ffn_eligible_(int layer) const;
  bool ane_qkv_eligible_(int layer) const;
  void ane_ffn_stage_(int layer);
  void ane_qkv_stage_(int layer);
  void ane_join_();
  // Sage, one object a geometry (16 heads, the ViT; 8, the encoder).
  std::unique_ptr<MetalSageAttention> _sage_vit, _sage_enc;
  sage::Config _sage_cfg;
  long _sage_calls = 0;
  std::unique_ptr<sam3::ClipTokenizer> _tok;
  metal_compute::CommandStream _stream;
  metal_compute::ComputeLibrary _lib, _lib_attn;
  bool _nax = false;
  metal_compute::ComputeFunction _fn_patch, _fn_pixels, _fn_embed, _fn_ln,
      _fn_rope, _fn_add, _fn_widen, _fn_copy32, _fn_cvt, _fn_act,
      _fn_bias_rows, _fn_add_ln,
      _fn_raster, _fn_deconv, _fn_text_embed, _fn_attn32, _fn_attn64,
      _fn_box_sine, _fn_rpb, _fn_refine, _fn_small_lin, _fn_pool,
      _fn_score, _fn_up_add, _fn_gn_part, _fn_gn_stats, _fn_gn_apply,
      _fn_mask_out, _fn_roi, _fn_geo_sum;
  // [f16 | int8 QK | int8 QK and P*V][aq][ak]
  metal_compute::ComputeFunction _fn_steel[3][4];

  // ---- the weights (held f16 unless noted f32) ----
  metal_compute::SharedBuffer _pe_w;          // [1024, 640] (588 padded)
  metal_compute::SharedBuffer _pos;           // [576, 1024] f32
  metal_compute::SharedBuffer _ln_pre_w, _ln_pre_b;   // f32
  metal_compute::SharedBuffer _rope_win_c, _rope_win_s;    // [576, 64] f32
  metal_compute::SharedBuffer _rope_glob_c, _rope_glob_s;  // [5184, 64]
  std::vector<std::unique_ptr<Layer>> _layers;
  // The neck: per level the transposed convs (GEMM weights [4 Cout, Cin],
  // rows (a, b, co); f32 biases), proj1 [256, Cin], proj2 tap-major.
  struct Fpn {
    metal_compute::SharedBuffer up_w[2], up_b[2];
    int ups = 0, cin = 0;
    std::unique_ptr<relayvsr::Proj> p1;
    metal_compute::SharedBuffer p2_w, p2_b;
  };
  Fpn _fpn[3];
  metal_compute::SharedBuffer _pos72;          // [5184, 256] f16, sine
  // Text.
  metal_compute::SharedBuffer _tok_emb;        // [49408, 1024] f16
  metal_compute::SharedBuffer _txt_pos;        // [32, 1024] f32
  std::vector<std::unique_ptr<TextLayer>> _text;
  metal_compute::SharedBuffer _txt_ln_w, _txt_ln_b;
  std::unique_ptr<relayvsr::Proj> _txt_proj;   // [256, 1024]
  // DETR.
  std::vector<std::unique_ptr<EncLayer>> _enc;
  std::vector<std::unique_ptr<DecLayer>> _dec;
  metal_compute::SharedBuffer _query, _ref0, _presence_tok;   // f32
  metal_compute::SharedBuffer _out_ln_w, _out_ln_b, _pres_ln_w, _pres_ln_b;
  std::unique_ptr<relayvsr::Proj> _box1, _box2, _rph1, _rph2;
  metal_compute::SharedBuffer _box3_w, _box3_b;            // f32
  metal_compute::SharedBuffer _pres1_w, _pres1_b, _pres2_w, _pres2_b,
      _pres3_w, _pres3_b;                                   // f32
  metal_compute::SharedBuffer _rpb_x, _rpb_y;  // f32 packed MLP 2-256-8
  // Scoring.
  std::unique_ptr<relayvsr::Proj> _sc_mlp1, _sc_mlp2, _sc_query;
  metal_compute::SharedBuffer _sc_ln_w, _sc_ln_b, _sc_text_w, _sc_text_b;
  // The geometry encoder.
  struct GeoLayer {
    metal_compute::SharedBuffer n1w, n1b, n2w, n2b, n3w, n3b;
    std::unique_ptr<relayvsr::Proj> q[2], k[2], v[2], o[2], fc1, fc2;
  };
  std::vector<GeoLayer> _geo;
  metal_compute::SharedBuffer _g_dir_w, _g_dir_b, _g_pos_w, _g_pos_b,
      _g_label, _g_cls, _g_vln_w, _g_vln_b, _g_pln_w, _g_pln_b, _g_oln_w,
      _g_oln_b;   // f32
  std::unique_ptr<relayvsr::Proj> _g_pool, _g_final;
  // Mask decoder.
  std::unique_ptr<relayvsr::Proj> _md_q, _md_k, _md_v, _md_o, _md_inst,
      _md_emb[3];
  metal_compute::SharedBuffer _md_ln_w, _md_ln_b;
  metal_compute::SharedBuffer _px_w[2], _px_b[2], _gn_w[2], _gn_b[2];

  std::uint64_t _held = 0;
  std::unique_ptr<Scratch> _s;
  // The tracker's weights and scratch (metal-sam3-tracker.cc).
  struct Tracker;
  struct TrackerDel {
    void operator()(Tracker* t) const;
  };
  std::unique_ptr<Tracker, TrackerDel> _trk;
  bool from_rgb_ = false;   // the next frame's pixels come from s.src
  bool load_tracker_(std::string* err);
  std::uint64_t trk_scratch_held_() const;
  void trk_release_();
  static bool ensure_trk_scratch_(metal_compute::MetalCompute* mc,
                                  Tracker& t, int objects, int h, int w,
                                  std::string* err);
  // A frame through the tracker (prompts in 1008 space; probe optional).
  struct TextStep;
  bool track_frame_(Track& t,
                    const std::vector<std::pair<int, RawPrompt>>& prompts,
                    int h, int w, std::vector<Tracked>* out,
                    std::vector<float>* masks, TrackProbe* probe,
                    std::string* err, TextStep* text = nullptr);
  GpuFlopsTally _flops;
  std::uint64_t _flops_total = 0;
};

}  // namespace genai
}  // namespace vpipe

#endif  // VPIPE_GENERATIVE_MODELS_SAM3_METAL_SAM3_H
