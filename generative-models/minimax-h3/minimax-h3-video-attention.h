// MiniMax-H3's VIDEO TOKEN ATTENTION MAP: which generated video frames
// attend which. A square map over temporal CHUNKS of the generated video
// (each a run of latent frames), row i saying which chunks chunk i's
// queries attend; every row that is not generated video -- the prompt,
// the soundtrack, keyframes, guides, references -- stays dense both ways.
//
// Two spellings, one result (a [frames x frames] byte table):
//
//   chunks + guide   the clip cut into `chunks` near-equal runs, each
//                    attending itself, and each pair of neighbours
//                    sharing a GUIDE: the last `guide` latent frames of
//                    chunk k - 1 attend chunk k and chunk k attends them.
//                    A one-pass stand-in for generating the chunks one
//                    after another, each continuing from the last one's
//                    tail. Both ways ON PURPOSE: one-way (the chunk
//                    reading its guide, the guide not reading it) cut to
//                    a new shot a few frames into the next chunk in every
//                    test; both ways it did not.
//   map              an explicit [N x N] 0/1 matrix over N chunks, their
//                    lengths `chunk_frames` (latent frames) or N near-
//                    equal runs. Any pattern: a chunk may attend chunks
//                    far from it (keyframe groups as a reference to the
//                    scene) as well as its neighbours. The diagonal must
//                    be set: a chunk always attends itself.
//
// The map is in LATENT frames, H3's video latent clock (a pixel clip of
// T frames has MetalMiniMaxH3VideoVae::video_latent_frames_for(T)).
#pragma once

#include "common/flex-data.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace vpipe {
namespace genai {
namespace minimax_h3 {

struct VideoAttention {
  int chunks = 0;                        // shorthand: count, 0 = off
  int guide = 0;                         // shorthand: shared latent frames
  std::vector<std::vector<std::uint8_t>> map;   // explicit: N x N
  std::vector<int> chunk_frames;         // explicit: N lengths, or empty
  // PINNED PICTURES (generate-video's pin_latents): by default rows
  // outside the generated video like every conditioning row, so every
  // frame attends them and they attend every frame. `pins_follow` makes
  // each a copy of its own latent frame in the map (with_pins): the
  // frames that may attend that frame attend the pin, and the pin
  // attends what that frame attends -- as the chunk the frame lies in
  // would see it in its own generation. Spelled `pins`: "all" | "chunk".
  bool pins_follow = false;

  bool active() const { return chunks > 0 || !map.empty(); }

  // The model config's `video_attention` object ({chunks, guide} or
  // {map, chunk_frames}). False with `err` on a malformed one; an absent
  // or null value is inactive, not an error.
  static bool from_flex(const FlexData& fd, VideoAttention* out,
                        std::string* err);
  FlexData to_flex() const;

  // The [frames x frames] table, row-major by query frame: nonzero =
  // that query frame attends that key frame. False with `err` where the
  // map does not fit the clip (chunk lengths that do not add up to
  // `frames`, more chunks than frames, a guide past a chunk).
  bool expand(int frames, std::vector<std::uint8_t>* table,
              std::string* err) const;
};

// A picture pinned at pixel frame `pixel_frame`'s latent frame: the one
// whose pixel frames hold it on H3's clock (a chunk of five latents is
// 1 + 4 + 4 + 4 + 4 pixel frames: 17 a chunk), clamped to the clip's
// `frames`.
int pin_latent_frame(int pixel_frame, int frames);

// The table with PINS FOLLOWING THEIR CHUNK: [(frames + P) x (frames + P)]
// where row and column frames + p are a copy of `pin_frames[p]`'s (its
// latent frame) -- a video frame attends pin p iff it attends that
// frame, pin p attends what that frame attends, pin p attends pin q iff
// their frames attend. `t` is [frames x frames].
std::vector<std::uint8_t> with_pins(const std::vector<std::uint8_t>& t,
                                    int frames,
                                    const std::vector<int>& pin_frames);
// ...and back: the [frames x frames] part of a table of `pins` more.
std::vector<std::uint8_t> video_part(const std::vector<std::uint8_t>& t,
                                     int frames, int pins);

// The block-sparse form the steel kernels walk (has_spans + the frame
// map): for each BQ-row query block of a `seq_len` sequence whose
// generated video is rows [video_start, + frames x tokens_per_frame),
// frame-major, the BK-row key blocks it visits, ascending. A query
// block holding any row that is not generated video visits every key
// block; a video block visits every block holding a key that is not
// generated video, and those holding the key frames its rows' frames
// attend.
struct FrameMapSpans {
  std::vector<int> off;      // [num_query_blocks + 1]
  std::vector<int> blocks;   // key block indices
};
FrameMapSpans build_frame_map_spans(int seq_len, int video_start,
                                    int tokens_per_frame, int frames,
                                    const std::vector<std::uint8_t>& table,
                                    int bq, int bk);

// The bytes the transformer holds for one map at one geometry: the
// block list and the table, each a device buffer rounded to whole pages.
// `pins` pictures following their chunk: a table of frames + pins square.
std::size_t frame_map_bytes(const FrameMapSpans& spans, int frames,
                            int pins = 0);

// THE MAP AS SPARSE CALLS (Sol-Attn and Spark-Attn under a map). A RUN is
// a maximal stretch of consecutive query frames whose table rows are the
// same; it attends the globals and the key frames its row allows, so one
// rectangular sparse call serves it, over keys gathered in this order:
// every row outside the generated video, then the allowed frames
// ascending. `keys` the allowed frames as [first, last) ranges;
// `key_frames` their count; `before` the allowed frames ahead of f0 --
// where the run's own queries sit among the gathered video keys (a run's
// own frames are always allowed: the diagonal is).
struct MapRun {
  int f0 = 0, f1 = 0;
  std::vector<std::pair<int, int>> keys;
  int key_frames = 0;
  int before = 0;
};
std::vector<MapRun> map_runs(int frames, const std::vector<std::uint8_t>& t);

}  // namespace minimax_h3
}  // namespace genai
}  // namespace vpipe
