#ifndef GENERATIVE_MODELS_MINIMAX_H3_MINIMAX_H3_LAYOUT_H
#define GENERATIVE_MODELS_MINIMAX_H3_MINIMAX_H3_LAYOUT_H

#include <cstdint>
#include <string>
#include <vector>

namespace vpipe {
namespace genai {
namespace minimax_h3 {

// MiniMax-H3 runs ONE stack of blocks over ONE packed 1-D sequence
// holding the text condition, the keyframe conditioning rows, the audio
// rows and the target video rows. The transformer itself knows none of
// that -- it is handed a row-per-modality tag, a row-per-timestep index
// and a (t, h, w) rotary coordinate per row, and does full
// self-attention over whatever it is given. So the layout below IS the
// model's structure, and everything downstream addresses rows through
// it.
//
// This file is the layout and nothing else: pure arithmetic over ints
// and doubles, no GPU and no weights, which is what makes it testable
// on its own.

// The three modality tags. The AdaLN table row of a sequence row is
// `timestep_index * kModalityNum + tag`, so these values are load-bearing
// and not just labels.
constexpr int kVideoTag    = 0;
constexpr int kTextTag     = 1;
constexpr int kAudioTag    = 2;
constexpr int kModalityNum = 3;

constexpr double kFps                   = 24.0;
constexpr int    kAudioLatentsPerSecond = 40;
constexpr int    kAudioChannels         = 2;

// The rotary grid constants. Spatial coordinates are normalized by the
// canvas aspect and scaled up by 32; the temporal axis advances by
// 5/3 * (1, 4, 4, 4, 4) per latent frame, i.e. NON-uniformly -- the
// first latent of each group of five covers one pixel frame and the
// other four cover four each, which is the video VAE's 17-frames-to-5-
// latents chunking seen from the rotary side.
constexpr double kRopeFrameRescale   = 5.0 / 3.0;
constexpr int    kRopeSpatialScale   = 32;
constexpr int    kRopeFramesPerLatent[5] = {1, 4, 4, 4, 4};

// ---- geometry ---------------------------------------------------------

// Resolve a display aspect ratio to a canvas. The short edge starts at
// `short_edge`, the area is capped at `max_pixels`, then BOTH axes round
// to `multiple` -- so the rounded area can land slightly above the cap.
// Only the ratio of the first two arguments matters. False when the
// ratio is non-positive or outside the trained 1:4 .. 4:1 range.
bool resolve_canvas_size(double aspect_w, double aspect_h, int multiple,
                         int short_edge, std::int64_t max_pixels, int* out_h,
                         int* out_w);

// Snap a frame count UP to the next `frames_per_chunk * n +
// latents_per_chunk` the video VAE can encode (17n + 5 for the released
// checkpoint). 0 when `num_frames` is not positive.
int align_num_frames(int num_frames, int frames_per_chunk,
                     int latents_per_chunk);

// Latent frames produced for an ALIGNED frame count: 5n + 2. 0 when
// `num_frames` is not aligned.
int video_latent_num_frames(int num_frames, int frames_per_chunk,
                            int latents_per_chunk);

// Audio latents covering `num_frames` video frames, rounded at the
// latent grid.
int audio_latent_num_frames(int num_frames, double fps = kFps,
                            int latents_per_second = kAudioLatentsPerSecond);

// ---- rotary grids -----------------------------------------------------

// One aspect-normalized spatial axis: `dim / patch` coordinates centred
// on the unit interval and scaled by 32, with the RIGHT ENDPOINT
// EXCLUDED. Reproduces numpy's `linspace(..., endpoint=False)`, which is
// `start + arange(num) * (stop - start) / num` -- not what torch's
// linspace computes, and the two disagree at every point but the first.
std::vector<double> spatial_position_grid(int dim, int patch,
                                          double sqrt_area);

// The rotary time of every latent frame, starting at `origin`.
std::vector<double> temporal_position_grid(int num_latent_frames,
                                           double origin);

// ---- the packed sequence ----------------------------------------------

// Which end of the clip a keyframe conditioning block is anchored to.
enum class Anchor { kFirst, kLast };

// A GUIDE: a stretch of clip already in the DiT's latent space -- video
// latent frames, a soundtrack's audio latents, or both -- pinned WHERE
// IT LIES in the clip being generated, from pixel frame `frame` on.
//
// The keyframe anchor generalized, as ComfyUI's H3 guides are: one
// keyframe is a guide of one latent frame at frame 0, and a
// continuation is the previous clip's last latent frames and audio at
// frame 0, the new clip generated through them. Each latent frame keeps
// its own rotary time -- `frame` * 5/3 past the text, then the latents'
// own (1, 4, 4, 4, 4) spans -- which the anchor's one-frame block never
// had to say.
//
// The rows are conditioning, never stepped: the video's at the keyframe
// level, the audio's at a reference soundtrack's.
struct Guide {
  int frame             = 0;   // the target's pixel frame it starts at
  int num_latent_frames = 0;   // its video latent frames; 0: audio only
  int num_audio_latents = 0;   // per stereo channel; 0: video only
};

// The pixel frames `num_latent_frames` consecutive latent frames cover,
// starting at a chunk's first: 1 + 4 + 4 + 4 + 4 a chunk (7 -> 22).
int guide_pixel_frames(int num_latent_frames);

// A contiguous destination range of one modality's rows.
//
// `t2va` / `fl2va` give every modality ONE range (video two: the
// conditioning block and the target block), which is why the layout
// below also carries plain start/count fields for them. `ref2va` does
// not: a video reference's soundtrack rows are packed immediately
// before its own video rows, so with several references neither audio
// nor video is a single range any more, and the rows of one modality
// are interleaved with the other's.
//
// A run is still CONTIGUOUS, though, which is what makes this the right
// shape rather than a per-row index: each run is one GEMM with a
// destination offset, exactly as the single-range case already was.
struct RowRun {
  int start = 0;   // first packed row of the run
  int count = 0;   // rows in it
};

struct PackedLayout {
  // Row-major [seq_len, 3] rotary coordinates, in the (t, h, w) order
  // the transformer's rope reads. Kept in DOUBLE all the way to the
  // cos/sin evaluation: these are absolute positions scaled by 32 over
  // sequences tens of thousands long, so the angles are large and
  // accumulating them in float would quantize the grid visibly.
  std::vector<double> position_ids;
  std::vector<int>    token_tags;    // [seq_len], one of the three tags

  // The packed order is [text | keyframe conditions | target audio |
  // target video], so every modality's rows are CONTIGUOUS and the
  // "indices" the reference passes as tensors are ranges here. Video is
  // the one exception: its rows are the conditioning block AND the
  // target block, which are not adjacent, so it takes two ranges.
  int seq_len            = 0;
  int num_text_rows      = 0;
  int condition_start    = 0;   // first keyframe conditioning row
  // Leading VIDEO rows that are conditioning: a COUNT. On a `ref2va`
  // layout they are not one run from condition_start (soundtrack rows
  // sit among them); `video_indices` says where each one is.
  int num_condition_rows = 0;
  int audio_start        = 0;
  int num_audio_rows     = 0;
  int video_start        = 0;   // first GENERATED video row
  int num_video_rows     = 0;   // generated video rows only

  // Positions of the video rows in packed order (conditioning first),
  // i.e. the reference's `video_indices`. Materialized because the two
  // ranges are not adjacent and the output head's row selection needs
  // them in this order.
  std::vector<int> video_indices;

  // The same for audio, conditioning rows first. A `t2va` / `fl2va`
  // request with no guide audio has none, so this is just
  // [audio_start, +num_audio_rows) -- materialized anyway so that
  // everything downstream reads ONE shape whichever task built it.
  std::vector<int> audio_indices;

  // Each modality's rows as contiguous runs, in the order the indices
  // above list them. Video is {conditioning, target} for `fl2va` and
  // one run per image/video reference plus the target for `ref2va`;
  // audio is a single run for `fl2va`, any guide audio leading it.
  std::vector<RowRun> video_runs;
  std::vector<RowRun> audio_runs;

  // How many LEADING entries of the index vectors are conditioning
  // rather than generated rows. `num_condition_video_rows` is
  // `num_condition_rows` under the name the general path uses; audio
  // conditioning is `ref2va`'s soundtracks or an `fl2va` guide's audio.
  int num_condition_video_rows = 0;
  int num_condition_audio_rows = 0;

  // Which builder made this layout. Nothing else in the struct answers
  // it: a `ref2va` request of one image and an `fl2va` request of one
  // keyframe agree on every count and both leave two `video_runs`, so
  // the shapes are genuinely indistinguishable. What differs is what
  // the conditioning rows MEAN, and the readers that have to say so out
  // loud -- the VDN branch reports its keyframe count, and a reference
  // has no frame count to report -- would otherwise have to guess from
  // the partition, which is exactly the thing the Ref2VA-like mode
  // decouples (references on FL2VA weights).
  bool ref2va = false;
};

// One reference of a `ref2va` request, as the LAYOUT sees it: what
// modality it is and the shape of what the encoders made of it. The
// media itself never reaches here.
//
// `num_latent_frames` / `latent_height` / `latent_width` are the video
// conditioning latent's own geometry -- a reference is encoded at a
// resolution of its own and never binds the generated canvas, so these
// are genuinely per-reference and not derivable from the target.
struct Reference {
  enum class Kind { kImage, kVideo, kAudio };

  Kind kind = Kind::kImage;

  // Video geometry, for kImage (one latent frame) and kVideo.
  int num_latent_frames = 0;
  int latent_height     = 0;
  int latent_width      = 0;

  // Audio latents PER CHANNEL, or 0 for a reference with no soundtrack.
  // Always 0 for kImage; a kAudio reference is nothing but this.
  int num_audio_latents = 0;

  bool has_audio() const { return num_audio_latents > 0; }
};

// Build the `[text | keyframe conditions | target audio | target video]`
// layout of the `t2va` / `fl2va` tasks.
//
// `text_token_tags` is the modality tag of every text row -- text is
// tagged 1, EXCEPT the rows of a keyframe's vision block, which
// MiniMax-H3 tags 0 (video). That is why this is a per-row input rather
// than a count: the caller building the prompt is the only thing that
// knows where the vision blocks are.
//
// `guides` are packed after the anchors: every guide's video rows, then
// every guide's audio rows, so the video conditioning stays ONE run
// leading the video buffer and the audio conditioning leads the audio
// buffer beside the generated audio -- the shape the denoise loop
// already steps (TaoMate lays its reference audio the same way). The
// order is [text | anchors | guide video | guide audio | target audio |
// target video]; with no guides, exactly as before.
//
// False on an inconsistent request (non-positive geometry, a latent
// size not divisible by the patch, a guide outside the clip: its frames
// past the last, its audio past the soundtrack's end).
bool build_packed_sequence(const std::vector<int>& text_token_tags,
                           int num_latent_frames, int latent_height,
                           int latent_width, int num_audio_latents,
                           int patch_h, int patch_w, int audio_channels,
                           const std::vector<Anchor>& keyframe_anchors,
                           PackedLayout* out,
                           const std::vector<Guide>& guides = {});

// The buffers' row order, in one place. Every video row of the packed
// sequence -- a keyframe anchor's, a guide's, a reference's, a generated
// frame's -- is one (1, patch_h, patch_w) cell of every latent channel,
// [z, patch_h, patch_w] flattened, and a frame's cells run row-major;
// every audio run is channel-major, stereo channel s's latent i at row
// s * latents + i. generate-video packs its conditioning and reads its
// output through these, so a conditioning row cannot be laid out
// differently from the generated row it stands over.
//
// Frames [first, first + count) of an f32 [z, total_frames, lh, lw]
// latent into `rows`: count * (lh / patch_h) * (lw / patch_w) rows.
void patchify_latent_frames(const float* latent, int z, int total_frames,
                            int first, int count, int lh, int lw,
                            int patch_h, int patch_w, float* rows);

// The inverse: `n_rows` rows back to an f32 [z, frames, lh, lw] grid
// (`out` resized; rows past `frames` frames are not read).
void unpatchify_latent_rows(const float* rows, int n_rows, int z,
                            int frames, int lh, int lw, int patch_h,
                            int patch_w, std::vector<float>* out);

// The first `latents` columns of an f32 [2, channels, stride] audio
// latent -- generate-video's audio_latent oport -- into 2 * latents rows
// of `channels`; and back, rows into [2, channels, latents].
void pack_audio_latent_rows(const float* audio, int channels, int stride,
                            int latents, float* rows);
void unpack_audio_latent_rows(const float* rows, int channels, int latents,
                              std::vector<float>* out);

// Build the `[text | reference blocks | target audio | target video]`
// layout of the `ref2va` task.
//
// `references` is in the order the model READS them, which is load-
// bearing twice over: it numbers the `<Picture i>` / `<Audio j>` /
// `<Video k>` labels of the prompt presentation, and it advances the
// shared audio/video rotary clock. A different order is a different
// request, not a different spelling of one.
//
// The clock starts where the text rows end and every reference pushes
// it forward by the time that reference occupies: an image takes a
// single integer slot (NOT a latent frame's 5/3 units), a soundtrack
// one unit per audio latent, and a video the LONGER of its own two.
// A video reference's soundtrack rows are packed immediately before its
// video rows and share their origin, which is why the two modalities
// interleave and `audio_runs` exists.
//
// An EMPTY `references` is the prompt-only form of `ref2va`, and packs
// the `t2va` layout exactly -- every position, tag, index and run --
// with `ref2va` set, since this builder made it.
//
// `keyframe_anchors` and `guides` (both empty by default) add the
// keyframe layout's anchor and guide blocks to the reference one, after
// the last reference block: an anchor one latent frame on the TARGET's
// spatial grid at the target's own first frame time, or one frame span
// short of its end; a guide its latent frames there at the times of the
// frames they stand for, then its soundtrack from the same origin --
// relative to the target's origin as `build_packed_sequence` places
// them relative to the text's end. They are conditioning rows like the
// references' (in `num_condition_video_rows` and
// `num_condition_audio_rows`, runs after the references' runs), so the
// order is [text | reference blocks | anchors | guides | target audio |
// target video]; with no reference it is build_packed_sequence's,
// row for row. A guide is refused where build_packed_sequence refuses
// it (empty, or past the clip's frames or soundtrack). Neither
// partition was trained on this layout: a last frame and a guide of
// several frames hold, a FIRST frame alone keeps its subject but not
// always its scene.
//
// False on an inconsistent request: a reference whose geometry is not
// positive or not divisible by the patch.
bool build_ref2va_packed_sequence(const std::vector<int>& text_token_tags,
                                  const std::vector<Reference>& references,
                                  int num_latent_frames, int latent_height,
                                  int latent_width, int num_audio_latents,
                                  int patch_h, int patch_w, int audio_channels,
                                  PackedLayout* out,
                                  const std::vector<Anchor>& keyframe_anchors =
                                      {},
                                  const std::vector<Guide>& guides = {});

// ---- codec pruning: rows left out of a built layout -------------------
//
// CodecOPSD's student reads only some of a request's reference tokens
// and of its conditioning rows. Its layout is the FULL one -- every
// reference token and the full presentation's text rows, so positions,
// clocks and labels are what they are with nothing dropped -- with the
// rows not kept left out: every kept row keeps its rotary position,
// tag and modality, the counts and the index vectors shrink, and the
// runs are rebuilt from the kept indices (a cut reference is no longer
// one contiguous run in the FULL sequence, but its kept rows are in
// the pruned one).
//
// `keep` is a byte per row of `full` (1 = kept); `out` may be `full`.
bool prune_packed_layout(const PackedLayout& full,
                         const std::vector<std::uint8_t>& keep,
                         PackedLayout* out, std::string* err = nullptr);

// The `keep` of a `ref2va` layout: `text_keep` over its text rows (empty:
// every row), and per reference in `references` (the list the layout
// was built from) a byte per row of its video run (empty: every row).
// Audio rows, anchors, guides and the generated rows are kept.
bool ref2va_row_keep(const PackedLayout& full,
                     const std::vector<Reference>& references,
                     const std::vector<std::uint8_t>& text_keep,
                     const std::vector<std::vector<std::uint8_t>>& ref_keeps,
                     std::vector<std::uint8_t>* keep,
                     std::string* err = nullptr);

// The ranks of a split DiT each prune their own request (every rank runs
// its own reference encoder), and must cut the same rows. Their RECORD:
// eight small integers as f32 -- a 64-bit digest of every mask in four
// 16-bit pieces, the kept rows in two, the number of masks and whether
// any row was dropped -- exact in f32 however many ranks' records a
// transport adds (each piece < 2^16). Equal masks, equal records.
std::vector<float> codec_pruning_record(
    const std::vector<std::vector<std::uint8_t>>& ref_keeps,
    const std::vector<std::uint8_t>& text_keep);
// Whether `theirs` -- the other ranks' records as a transport hands them
// back: copied (two ranks) or summed (more) -- is `ranks - 1` times
// `mine`, every rank having pruned alike.
bool codec_pruning_records_agree(const std::vector<float>& mine,
                                 const std::vector<float>& theirs,
                                 int ranks);

// Assign a timestep to every row and reduce it to the transformer's
// `(distinct timesteps, per-row index)` pair.
//
// One forward serves rows at DIFFERENT noise levels: the generated video
// and audio rows step down their own schedules while the conditioning
// rows stay pinned at their noise-augmentation level. Text rows never
// reach an output head and inherit the video timestep.
//
// `timesteps_out` comes back sorted and distinct; `row_index_out` is
// per-row into it, which is exactly what the AdaLN table indexes with.
//
// `condition_audio_timestep` is the level a `ref2va` REFERENCE
// soundtrack -- or an `fl2va` guide's audio -- sits at: conditioning
// the model reads rather than a stream it denoises, so it never moves.
// Unused by a layout with no conditioning audio rows.
void build_row_timesteps(const PackedLayout& layout, float video_timestep,
                         float audio_timestep, float condition_video_timestep,
                         std::vector<float>* timesteps_out,
                         std::vector<int>* row_index_out,
                         float condition_audio_timestep = 1.0f);

// build_row_timesteps for a FLOW-MAP adapter (HyperFlow): every row also
// carries the ENDPOINT its step aims at, and the distinct entries are
// (t, r) PAIRS.
//
// Generated video rows (and text, which follows video) step
// (video_timestep, video_endpoint); generated audio rows
// (audio_timestep, audio_endpoint). The conditioning rows have nowhere
// to go, so r == t there -- the video anchors at their noise-
// augmentation level, a reference soundtrack at its own.
//
// Pairs are sorted lexicographically, (t, then r), and deduplicated --
// torch.unique(pairs, dim=0, sorted=True), which is what upstream's
// build_row_time_pairs calls. So two rows at the same t heading to
// different r are DIFFERENT entries, and a caller that deduplicated on
// t alone would hand one of them the other's endpoint.
void build_row_time_pairs(const PackedLayout& layout, float video_timestep,
                          float video_endpoint, float audio_timestep,
                          float audio_endpoint,
                          float condition_video_timestep,
                          std::vector<float>* timesteps_out,
                          std::vector<float>* endpoints_out,
                          std::vector<int>* row_index_out,
                          float condition_audio_timestep = 1.0f);

// `timestep_index * kModalityNum + tag` for every row -- the AdaLN table
// row each sequence row reads its six modulation parameters from.
std::vector<int> build_adaln_indices(const PackedLayout& layout,
                                     const std::vector<int>& row_timestep_index);

// ---- VAE tiling -------------------------------------------------------

// One axis's tile layout, in PIXELS. `overlap` has one entry fewer than
// `start` / `length`: it is the overlap BETWEEN neighbours.
struct TileSplit {
  std::vector<int> start;
  std::vector<int> length;
  std::vector<int> overlap;
};

// Lay `tile_size`-wide tiles over `length` pixels.
//
// The video VAE has to tile -- its decoder is a transformer, so
// attention is quadratic in latent voxels and a full frame is not a slow
// decode but an impossible one. The encoder does not have that problem,
// but it MUST tile the same way regardless: a tile decoded on its own
// sees a rope grid built from its own extent, so an encode and a decode
// that disagree about the boundaries do not merely lose efficiency, they
// evaluate different functions.
//
// The count is the fewest tiles whose union covers `length` while every
// overlap stays at least `min_overlap`. The slack is then spread
// round-robin over the overlaps in whole `ratio` steps, so every tile
// boundary lands on a latent cell -- the leftover under `ratio` is
// absorbed by the tiles themselves rather than by an unaligned overlap.
//
// A `tile_size` at or above `length` gives one tile and no overlaps.
TileSplit split_tiles(int length, int tile_size, int min_overlap, int ratio);

}  // namespace minimax_h3
}  // namespace genai
}  // namespace vpipe

#endif
