#ifndef GENERATIVE_MODELS_MINIMAX_H3_MINIMAX_H3_REFERENCE_ENCODER_H
#define GENERATIVE_MODELS_MINIMAX_H3_MINIMAX_H3_REFERENCE_ENCODER_H

#include "apple-silicon/metal-compute/shared-buffer.h"
#include "generative-models/minimax-h3/codec-pruning.h"
#include "generative-models/minimax-h3/metal-minimax-h3-video-vae.h"
#include "generative-models/minimax-h3/minimax-h3-layout.h"
#include "generative-models/minimax-h3/minimax-h3-text-encoder.h"
#include "generative-models/qwen3/metal-qwen-vision.h"

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace vpipe {
namespace genai {

class MetalMiniMaxH3AudioVae;
class MetalMiniMaxH3VideoVae;
class MetalQwenVisionEncoder;
class MiniMaxH3TextEncoder;

namespace minimax_h3 {

// Turning a `ref2va` request's decoded media into everything the DiT
// needs: the conditioning rows, the reference latent rows of both
// modalities, and the per-reference geometry the packed layout is built
// from.
//
// This is the glue over four pieces that already exist -- the reference
// normalization (minimax-h3-references.h), the Qwen3-VL vision tower,
// the video VAE encoder and the audio VAE encoder -- and it is its own
// file because the ORDER and the pairing are the parts that fail
// silently. Two of them in particular:
//
//   * a reference is read TWICE, by two models with different rules.
//     The vision tower sees it at 2 fps and at its own smart-resized
//     canvas; the video VAE sees the full 24 fps clip at MiniMax-H3's
//     canvas. Feeding either one the other's pixels still produces a
//     well-shaped tensor.
//   * every reference contributes to a shared, ORDERED clock. The
//     layout numbers the `<Picture i>` / `<Audio j>` / `<Video k>`
//     labels and advances the rotary origin in the order the references
//     are read, so the rows emitted here and the runs the layout
//     reserves have to be built from one traversal, not two.
//
// Nothing here opens a media file. The caller decodes (common/
// media-decode.h) and brings the RATES along -- a frame rate lost on the
// way in is a reference conditioned at the wrong speed, with nothing to
// raise about it.

// One decoded reference, in the order the model should read it.
struct MediaReference {
  enum class Kind { kImage, kVideo, kAudio };
  Kind kind = Kind::kImage;

  // Pixels: `num_frames` consecutive planar [3, height, width] u8
  // planes, at `fps`. One frame for kImage; unused by kAudio.
  std::vector<std::uint8_t> rgb;
  int    num_frames = 0;
  int    height     = 0;
  int    width      = 0;
  double fps        = kFps;

  // The soundtrack: planar [channels, samples] f32 at `sample_rate`,
  // ALREADY at the audio VAE's rate (see normalize_audio_reference on
  // why the resample belongs to the decoder). Empty for a reference
  // that carries none; a kAudio reference is nothing but this.
  std::vector<float> pcm;
  int channels    = 0;
  int sample_rate = 0;

  bool has_audio() const { return channels > 0 && !pcm.empty(); }

  // ALREADY-ENCODED conditioning, in the DiT's whitened space -- what
  // `generate-video` emits on its latent oports. When either is set the
  // VAE is SKIPPED for that stream and these rows are packed as they
  // are.
  //
  // WHY THIS EXISTS. Handing a clip to the next one through a FILE makes
  // the encoder re-derive a latent from decoded pixels, and a VAE
  // encoder is not the inverse of its decoder: MEASURED on MiniMax-H3,
  // encode(decode(z)) recovers z at correlation 0.875 with a systematic
  // 0.86 gain, 21 of 24 channels attenuated. The reference the model
  // then conditions on is a flatter, noisier thing than the clip it is
  // supposed to continue. Carrying the latent skips the VAE, the codec
  // and every resample between them.
  //
  // `video_latent` is [z, frames, height, width] row-major; the extents
  // are the LATENT's, not the picture's. `audio_latent` is [2, channels,
  // latents] -- the stereo pair outer, as generate-video's audio_latent
  // oport writes it -- `audio_latent_channels` the latent's width (32)
  // and `audio_latent_frames` its length. Both are taken at their own
  // length: a carried latent was cut by its producer (a load-tensor
  // window), so the generated duration does not cut it again.
  std::vector<float> video_latent;
  int latent_z      = 0;
  int latent_frames = 0;
  int latent_height = 0;
  int latent_width  = 0;
  std::vector<float> audio_latent;
  int audio_latent_channels = 0;
  int audio_latent_frames   = 0;

  bool has_video_latent() const {
    return !video_latent.empty() && latent_z > 0 && latent_frames > 0;
  }
  bool has_audio_latent() const {
    return !audio_latent.empty() && audio_latent_channels > 0 &&
           audio_latent_frames > 0;
  }
  // A soundtrack either way: PCM for the audio VAE, or its latent.
  bool has_soundtrack() const { return has_audio() || has_audio_latent(); }

  // This reference's own canvas short edge, overriding the plan's for
  // this one reference. Negative uses the plan's; 0 takes the clip at
  // the size it arrived, under the area cap (resolve_canvas_within).
  //
  // Per REFERENCE and not per kind, because the reason to set it is a
  // property of the picture rather than of the checkpoint: a caller that
  // has already sized one -- through a resample stage, a crop, or a
  // generator -- is telling the encoder to leave that one alone, and it
  // may be telling it about only one of nine.
  int short_edge = -1;

  // Kept WHOLE: not truncated to the generated duration, as every other
  // reference is -- its frames and its soundtrack alike, since the
  // layout's clock moves on by the longer of the two and cutting one
  // would skew them. Off the released recipe, which truncates them all:
  // a caller's choice (a song drawn on as a whole), and a long clip so
  // kept is a long block of rows on every step.
  bool whole = false;

  // PRESENTED to the conditioner: labelled in the prompt presentation
  // (`<Picture i>: ` with the vision tower's tokens, `<Audio j>: `), as
  // every reference is by default. Not presented, it is the DiT's alone
  // -- its rows packed and on the clock as ever, the prompt neither
  // naming it nor reading it, the labels numbered over the presented
  // ones: what the reference's ComfyUI RefMod "Apply" node does with a
  // stored latent (appended to the conditioning's references, the text
  // encoder never told). A visual reference carried as a latent with no
  // pixels has nothing for the vision tower, so it can only be so.
  bool presented = true;
};

// What the encoder had to do to a reference to make it fit.
//
// REPORTED here rather than warned about, because this is a library:
// which of these deserves a user's attention is the caller's judgement,
// and a test wants the numbers rather than a sentence. A stage turns
// them into warnings.
//
// The temporal counts are kept separate on purpose -- there are three
// distinct reductions and they have different remedies. A 30 fps clip
// loses frames to the RATE resample whether or not it is also too long;
// `target_frames` then truncates; and the VAE additionally snaps down to
// a whole number of `17n + 5` chunks. Collapsing them into one
// percentage tells a user that something was lost without telling them
// which knob gets it back.
struct ReferenceFit {
  MediaReference::Kind kind = MediaReference::Kind::kImage;

  // Pixels in, pixels encoded. Equal when the reference was already on
  // the grid -- the pass-through route, and the only one that reproduces
  // the caller's pixels exactly.
  int src_h = 0, src_w = 0;
  int canvas_h = 0, canvas_w = 0;

  double src_fps     = 0.0;
  int    src_frames  = 0;   // as handed in
  int    rate_frames = 0;   // after the 24 fps resample
  int    used_frames = 0;   // after truncation to target_frames
  int    vae_frames  = 0;   // after the 17n+5 snap, what the VAE saw

  double audio_src_seconds  = 0.0;
  double audio_kept_seconds = 0.0;

  bool rescaled() const
  {
    return canvas_h > 0 && (canvas_h != src_h || canvas_w != src_w);
  }
  bool upscaled() const
  {
    return canvas_h > src_h || canvas_w > src_w;
  }
};

// The limits MiniMax-H3 documents for the released checkpoint. They
// bound validation and nothing else, so a fine-tune that packs more
// raises them rather than patching around them.
struct ReferenceLimits {
  int max_images     = 9;
  int max_videos     = 3;
  int max_audios     = 3;
  int max_references = 12;
};

// Everything the encoders need that is not a model or a reference.
struct ReferencePlan {
  // The GENERATED frame count, already snapped to `17n + 5`. Both the
  // video and the audio truncation are measured against it: a reference
  // is cut to the duration of what is being generated.
  int target_frames = 0;

  // The reference-image rule (its own short edge, no area cap) and the
  // canvas rule a reference VIDEO shares with the target.
  //
  // `canvas_short_edge` of 0 means the source clip's own short edge --
  // the never-upscale route, which is not a different rule but the same
  // one started from what the file actually carries. See
  // normalize_video_reference; the area cap still binds a large source
  // either way.
  //
  // It moves THREE things, not two. The reference rows the DiT attends
  // to and the VAE encode that produced them are the obvious pair; the
  // third is the CONDITIONER, because the vision tower is handed the
  // same normalized pixels and smart-resizes from them, so this canvas
  // also decides how many vision tokens a clip contributes. MEASURED on
  // the two-reference ref2va example, 1344x768 -> 960x544: 13120 -> 7144
  // reference rows AND 3115 -> 2119 conditioning rows. Lowering it is a
  // fidelity decision on both channels, not a pure cost one.
  int          reference_image_short_edge = 2048;
  int          canvas_multiple            = 32;
  int          canvas_short_edge          = 768;
  std::int64_t canvas_max_pixels          = 768LL * 1344LL;
  // The image path's area cap. 0 -- uncapped -- is the released
  // checkpoint's rule, where `reference_image_short_edge` is the only
  // bound. It stops being a bound the moment a caller says 0 to take a
  // picture as it arrived, and an uncapped 4K still is 8160 DiT rows and
  // ~220 VAE tiles, so a graph that feeds raw pictures wants this set.
  std::int64_t reference_image_max_pixels = 0;
  // False: `reference_image_short_edge` is a ceiling, a smaller picture
  // kept at its size (ComfyUI's 'max'); true scales it up to the edge.
  bool         reference_image_upscale    = true;
  // A FLOOR on the image short edge: > 0, a picture keeps its own short
  // edge within [this, reference_image_short_edge] -- smaller enlarged
  // to it, larger reduced to the edge (CodecOPSD's [1024, 2048]);
  // `reference_image_upscale` is not read then.
  int          reference_image_min_short_edge = 0;

  // The rate the CONDITIONER reads a video reference at -- every
  // `fps / video_sample_fps`-th of the normalized frames. Not the rate
  // the VAE encodes it at, which is the full 24.
  double video_sample_fps = 2.0;
  int    temporal_patch   = 2;   // Qwen3-VL's, for the block merge

  // The DiT's spatial patch, for packing latents into rows.
  int patch_h = 2;
  int patch_w = 2;

  // The CONDITION NOISE AUGMENTATION every visual conditioning row is
  // mixed with: `aug*z + (1-aug)*noise`. 0.999 is the released
  // checkpoint's -- it was trained with slightly noised anchors, so
  // exactly 1.0 is off-distribution. 1.0 disables the mix.
  // `condition_noise_seed` restarts the stream per reference, as the
  // reference implementation's does.
  double        condition_noise_aug  = 0.999;
  std::uint64_t condition_noise_seed = 0;

  // ---- P-H3-Image's picture rules (generative-models/minimax-h3/
  // p-h3-image.h), on when `area_min_pixels` > 0; images only. --------
  // A picture keeps its size inside [area_min_pixels, area_max_pixels]
  // (else is scaled to the nearer end at its own aspect), both sides
  // rounded to `canvas_multiple`; the FIRST -- the picture an edit edits
  // -- at least at `first_min_pixels` when that is set, which makes it
  // the edit's canvas. The short-edge rule above does not apply.
  std::int64_t area_min_pixels  = 0;
  std::int64_t area_max_pixels  = 0;
  std::int64_t first_min_pixels = 0;
  // The vision tower reads its OWN copy of each picture, resized from the
  // picture as it arrived to about this many pixels (0: the VAE's copy,
  // MiniMax-H3's rule).
  std::int64_t vision_pixels = 0;
  // The VAE posterior SAMPLED rather than its mean: a fresh torch CPU
  // generator per picture at this seed (the reference's
  // `keyframe_encode_seed`), the sample rounded to float16, then
  // whitened -- encode_vae_condition, bit for bit in the noise. Negative:
  // the mean, as MiniMax-H3's references take it here.
  std::int64_t posterior_seed = -1;

  // ---- MiniMax-H3-Image's picture rules (minimax-h3-image.h), on when
  // `edge_min` > 0; images only. --------------------------------------
  // The VAE's copy keeps its size when its short edge is within
  // [edge_min, edge_max], else is scaled at its aspect so that edge lands
  // on the nearer end (both sides rounded to `canvas_multiple`); it is
  // then CROPPED at the top left to whole VAE cells, and its latent to
  // whole DiT patches. The tower reads its own copy, from the picture as
  // it arrived, at a `vision_edge` short edge (the same rule, both ends
  // that edge). The area and short-edge rules above do not apply.
  int edge_min    = 0;
  int edge_max    = 0;
  int vision_edge = 0;
  // `posterior_seed` seeds ONE generator for the whole request, drawn
  // in reference order -- the request's own, as MiniMax-H3-Image's
  // reference draws it -- where by default each picture takes a fresh
  // one. EncodedReferences::posterior_draws says how much each took.
  bool posterior_one_stream = false;

  // ---- CODEC PRUNING (CodecOPSD; codec-pruning.h), on when `signals`
  // is set; plain picture / video references of a Ref2VA request only
  // (not the image models' rules above, not a carried latent). ---------
  //
  // Each reference's pixels -- the frames the video VAE encodes, a
  // clip cut to them before the tower reads it too, as CodecOPSD cuts
  // its references -- go to `signals`, which returns what an H.264
  // encoder spent on every macroblock (the exact route: an x264
  // re-encode read back, codec-x264.h; or an estimate). From those the
  // masks: the reference's DiT rows not kept leave its video rows
  // (after the condition noise, which is drawn over every row first, as
  // ComfyUI's cut does), and with `vlm_drop` the text encoder reads only
  // the kept vision tokens. EncodedReferences says which rows went.
  struct CodecPruning {
    std::function<bool(const std::uint8_t* rgb, int frames, int h, int w,
                       codecopsd::Kind kind,
                       codecopsd::MacroblockSignals* out,
                       std::string* err)>
        signals;
    // What `signals` holds while it runs, for `frames` of h x w (whole
    // tokens): the route's own working set (the GPU estimate's scratch,
    // or x264 and the reader). Unset: 0.
    std::function<std::size_t(int frames, int h, int w)> scratch_bytes;
    // A video's priority drop: the share of its tokens dropped; < 0 the
    // V1.5 default by the OUTPUT's area (out_h x out_w).
    double video_drop = -1.0;
    int    out_h = 0, out_w = 0;
    bool   select_max = true;          // `select: max`
    bool   vlm_drop = true;
    double vlm_picture_scale = 0.25;
  };
  CodecPruning codec;
};

// The CONDITION NOISE AUGMENTATION on `n` packed values in place:
// `aug*z + (1-aug)*noise`, the noise a stream of its own from `seed`
// (one stream per condition, restarted at the same seed, as ComfyUI's
// is -- so a condition packs the same rows wherever it sits). `aug` at
// or above 1 leaves them. The keyframe anchors generate-video packs and
// the references this encoder packs take the same rule.
void augment_condition_values(float* v, std::size_t n, double aug,
                              std::uint64_t seed);

// What the encoders produced, in packed order.
struct EncodedReferences {
  // One entry per reference, in read order -- what
  // build_ref2va_packed_sequence takes.
  std::vector<Reference> layout;

  // The reference VIDEO rows: [rows, video_channels * patch_h *
  // patch_w] f32, whitened, concatenated in reference order. This is
  // the leading block of the denoise loop's video buffer.
  std::vector<float> video_rows;
  int                video_row_elems = 0;

  // The reference AUDIO rows: [rows, audio_latent_channels] f32,
  // whitened, channel-major within a reference (the stereo pair is the
  // outer axis) and concatenated in reference order.
  //
  // Both widths come from the loaded VAE, so they are set even when a
  // modality packed no rows. 0 only when that VAE was not passed.
  std::vector<float> audio_rows;
  int                audio_row_elems = 0;

  // The conditioning the DiT's text rows read: bf16 [n_tokens,
  // text_dim], the presentation of the whole request. Empty when the
  // caller passed no text encoder.
  metal_compute::SharedBuffer conditioning;
  std::vector<int>            token_tags;
  int                         n_tokens = 0;

  // One per reference, in read order, parallel to `layout`.
  std::vector<ReferenceFit> fits;

  // One per reference, parallel to `layout`: the normal draws its VAE
  // posterior SAMPLE took (its whole latent, before any crop), 0 for the
  // mean. A caller continuing the request's generator after them
  // (ReferencePlan::posterior_one_stream) skips this many.
  std::vector<std::int64_t> posterior_draws;
  // CODEC PRUNING (ReferencePlan::codec). One per reference, parallel
  // to `layout`: a byte per DiT video row of the reference as its
  // geometry gives them (frames x cells, row-major), 1 = in
  // `video_rows`; empty where nothing was dropped. `text_row_keep`: a
  // byte per row of the FULL presentation `token_tags` lists, 1 = in
  // `conditioning` (`n_tokens` of them); empty: every row. The layout
  // is built from the full geometry and tags, then cut by these
  // (prune_packed_layout), so every kept row keeps its position.
  std::vector<std::vector<std::uint8_t>> row_keep;
  std::vector<std::uint8_t>              text_row_keep;
};

// The models. Each may be null when the corresponding work is not
// wanted, which is what makes this testable a piece at a time: an
// audio-only pass needs the audio VAE alone.
struct ReferenceEncoders {
  metal_compute::MetalCompute* mc = nullptr;
  MetalQwenVisionEncoder* vision    = nullptr;
  MetalMiniMaxH3VideoVae* video_vae = nullptr;
  MetalMiniMaxH3AudioVae* audio_vae = nullptr;
  MiniMaxH3TextEncoder*   text      = nullptr;

  // Progress through the request, for a bar: `done` of `total` WORK
  // UNITS, and a line saying what is running. Optional.
  //
  // THE UNIT IS WHAT THE VIDEO VAE WILL COST, because that is where the
  // time goes: MEASURED at 96% of a reference encode, ~1.8 s per frame
  // at 896x512, with the resize, the tower and the audio VAE in
  // milliseconds beside it. So a reference weighs the pixel-frames its
  // VAE encode will run -- planned before anything runs, from the same
  // geometry the resize uses -- plus one frame of its canvas for the
  // rest, and inside it the bar moves per VAE TILE. Counting whole
  // references gave nine stills 90% of the bar and left one clip to
  // spend minutes in the last tenth of it with nothing moving.
  //
  // The CONDITIONER is the exception. It is one call over the whole
  // request, made after the last reference, and its cost cannot be
  // weighed against the VAE's from here -- it depends on the tokens the
  // tower produced and on whether the backbone streams -- so it reports
  // `total == 0`: INDETERMINATE, which a bar draws as motion. Neither a
  // guessed share nor a bar parked at 100% while it runs. A final
  // `done == total` report closes the request.
  std::function<void(std::uint64_t done, std::uint64_t total,
                     const std::string& detail)>
      progress;

  // Per-PHASE timing, one line per reference plus one for the
  // presentation. Optional; nothing is measured when it is unset.
  //
  // A reference encode is four models deep -- the resize, the vision
  // tower, the video VAE and the audio VAE -- and a slow one reported
  // only as a slow STAGE says nothing about which. MEASURED: a 90-frame
  // guide took 20 minutes where a 56-frame one takes under two, on a
  // box with memory to spare, and the stage log could not tell the two
  // apart because it reports whole references.
  std::function<void(const std::string&)> log;

  // A COOPERATIVE STOP. Optional; unset means the request always runs
  // to completion, which is what it did before this existed.
  //
  // Checked at every phase boundary and, through the video VAE's own
  // hook, between its tiles -- which is where it has to reach, because
  // the VAE is 96% of a reference encode and a single long clip can
  // spend minutes inside ONE phase. A stop bounded by "the current
  // reference" would, on the request people actually wait through, be
  // no bound at all.
  //
  // The one phase it does NOT reach into is the conditioner: that is a
  // single call over the whole presentation with no hook to offer, so a
  // stop arriving inside it is served when it returns.
  //
  // A STOP IS NOT A FAILURE. encode_references returns false with `err`
  // left EMPTY, and the caller tells the two apart by asking its own
  // predicate again -- an empty reason is the signal, so nothing has to
  // match on message text.
  std::function<bool()> stopping;
};

// Which frames of a normalized 24 fps reference the CONDITIONER reads,
// and the timestamp of every vision block they merge into.
//
// The stride is `fps / sample_fps` and the cursor walks it in floating
// point, so the indices are not an arithmetic sequence: at 24 -> 2 fps
// they are 0, 12, 24, ..., but a source at a rate that does not divide
// evenly drifts and the DEDUPLICATION (`round(cursor) > last`) is what
// keeps a frame from being read twice.
//
// Qwen3-VL then merges the sampled frames in groups of `temporal_patch`
// -- repeating the last timestamp when the count does not divide -- and
// labels a group with the MEAN of its two timestamps. At 2 fps that
// makes the first block 0.25 s, which "%.1f" renders as "0.2" rather
// than "0.3": both C's and Python's formatting round half to even.
//
// A clip too short to fill one merged group -- ONE frame sampled, under
// 13 at 24 -> 2 fps -- is a group of that frame twice, at its own time
// ("<0.0 seconds>"), as ComfyUI's H3 text encoder repeat-pads it: its
// native reference node takes clips from 5 frames, and a stored latent
// of 2 or 3 frames (a RefMod) decodes to 5 or 9. The tower repeats the
// frame itself (encode_video). False only for arguments out of range.
bool condition_frame_indices(int num_frames, double fps, double sample_fps,
                             int temporal_patch, std::vector<int>* indices,
                             std::vector<float>* block_seconds,
                             std::string* err = nullptr);

// Check a request against the released checkpoint's limits: counts per
// modality and in total, nothing else.
//
// AUDIO ALONE passes. A soundtrack never reaches the vision tower, but
// it is not invisible: the presentation carries its "<Audio j>: " label
// ahead of the prompt and the DiT reads its rows, packed on the shared
// clock before the generated ones -- ComfyUI's MiniMax-H3 reference
// node takes such a request and packs it the same way.
//
// An EMPTY list passes too. It is the prompt-only form of `ref2va`.
// Whether a caller MEANT it is the stage's question (an absent list and
// an explicitly empty one look the same by the time they get here), not
// this one's.
bool validate_reference_request(const std::vector<MediaReference>& refs,
                                const ReferenceLimits& limits,
                                std::string* err = nullptr);

// The seconds a reference's soundtrack is cut to (at its own rate, by
// normalize_audio_reference): `max_seconds`, the generated duration --
// or, kept WHOLE, its own length and a second, so the int() of
// seconds * rate takes every sample.
double audio_reference_seconds(const MediaReference& m, double max_seconds);

// The device bytes of the LARGEST audio-VAE encode a request runs --
// soundtracks are encoded one at a time, each at the length it is kept
// (audio_reference_seconds), and a carried soundtrack latent runs none.
// MetalMiniMaxH3AudioVae::encode_scratch_bytes at that length; 0 with
// no PCM soundtrack or no VAE.
std::size_t audio_encode_bytes(const std::vector<MediaReference>& refs,
                               const ReferencePlan& plan,
                               const MetalMiniMaxH3AudioVae* vae);

// The models' shapes the rest of a request's working set follows, off
// their configs -- so a plan can ask before anything loads. A null
// config is a model the request does not run.
struct ReferenceShapes {
  const MetalMiniMaxH3VideoVae::Config* video_vae = nullptr;
  const MetalQwenVisionEncoder::Config* vision    = nullptr;
  const MiniMaxH3TextEncoder::Config*   text      = nullptr;
  bool matrix_cores = false;
  bool text_dense   = false;   // the encoder's stack loads dense
};

// What encode_references() holds at its peak for `refs`, beside the
// models' weights and the soundtracks' encodes (audio_encode_bytes):
// the request's own pixels, every reference's DiT rows and tower
// output (both held to the end), and the widest of its stretches -- a
// reference's canvas with either the tower's read of it or the video
// VAE's encode (MetalMiniMaxH3VideoVae::encode_video_bytes, its input
// and the posterior sample), and the presentation's encode
// (MiniMaxH3TextEncoder::presentation_bytes). One reference at a time,
// the VAE's activations given back before the presentation. Sized by the
// geometry the encode resolves, so a request's real pictures and clips
// are what it books. `presentation_tokens`: the presentation's length
// when it is known, else < 0 and bounded -- the tower's tokens, a label
// and the block markers each, and `text_tokens` for the prompt.
std::size_t reference_encode_bytes(const std::vector<MediaReference>& refs,
                                   const ReferencePlan& plan,
                                   const ReferenceShapes& shapes,
                                   int presentation_tokens,
                                   int text_tokens = 512);
// The same off the loaded models, the presentation's length counted by
// the conditioner's own builder (MiniMaxH3TextEncoder::
// build_presentation, on the grids the tower will produce).
std::size_t reference_encode_bytes(const std::vector<MediaReference>& refs,
                                   std::string_view prompt,
                                   const ReferencePlan& plan,
                                   const ReferenceEncoders& models);

// Normalize and encode a whole `ref2va` request.
//
// The references are traversed ONCE, in read order, and each is
// normalized onto MiniMax-H3's rates before either model sees it. A
// reference's soundtrack is encoded BEFORE its pixels, mirroring the
// order its rows are packed in.
//
// False on the first failure, with a reason in `err`. Partial output is
// not left behind: `out` is only written on success.
bool encode_references(const std::vector<MediaReference>& refs,
                       std::string_view prompt, const ReferencePlan& plan,
                       const ReferenceEncoders& models,
                       EncodedReferences* out, std::string* err = nullptr);

// ---- internals, exposed so the two packers can be cross-checked ------
//
// A reference's DiT rows are produced two ways -- from the VAE's moments
// (whitening the mean half) or from a latent that is already whitened
// and carried in -- and the whole carried-latent route rests on those
// two agreeing exactly. They are separate loops over the same layout,
// which is precisely the shape of thing that drifts apart silently, so
// the invariant is pinned by a test rather than by inspection.
//
// `moments` is bf16 [2*z, frames, h, w] (mean half first); `latent` is
// f32 [z, frames, h, w], already whitened. Both append to `rows`.
void pack_condition_rows_for_test(const std::uint16_t* moments, int z,
                                  int frames, int h, int w, int patch_h,
                                  int patch_w,
                                  const std::vector<float>& latents_mean,
                                  const std::vector<float>& latents_std,
                                  std::vector<float>* rows);
void pack_latent_rows_for_test(const float* latent, int z, int frames,
                               int h, int w, int patch_h, int patch_w,
                               std::vector<float>* rows);

}  // namespace minimax_h3
}  // namespace genai
}  // namespace vpipe

#endif
