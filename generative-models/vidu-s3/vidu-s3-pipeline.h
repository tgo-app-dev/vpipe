#ifndef VPIPE_GENERATIVE_MODELS_VIDU_S3_VIDU_S3_PIPELINE_H
#define VPIPE_GENERATIVE_MODELS_VIDU_S3_VIDU_S3_PIPELINE_H

// Vidu-S3 Pro's generation, chunk by chunk and window by window, as the
// release drives its models (apps/validate_transformers.py
// generate_low_res and refine_decode, models/moe_backbone.py infer,
// models/dense_refiner.py infer; read as data).
//
// THE LOW-RESOLUTION PASS. Avatar: chunk 0 is the picture itself (its
// latent, committed clean at t = 0 with the first 8 audio tokens), then
// one chunk of 3 latent frames a half second, each from noise by Euler
// over the schedule's times from 1 down to 0, the last evaluation
// committing its keys -- except while the history is still inside the
// sink, where the chunk is committed by one more forward at t = 0 from
// its finished latent. Editing: one chunk a latent frame of the source,
// its first evaluation carrying that source frame. The noise is torch's
// CPU normal stream from the request's seed, drawn [frames * h * w, C] a
// chunk and laid out [C, frames, h, w].
//
// THE REFINE PASS. Windows of the low-resolution chunks (Avatar: chunks 0
// and 1 together, then one a chunk; Editing: one a chunk), each upscaled
// 2x with the previous window's last low-resolution frame ahead of it,
// its first frame replaced by a high-resolution REFERENCE -- Avatar's
// first, the picture encoded at 2x; after that, every window's, the
// previous window's last DECODED frame encoded again -- and refined in one
// step. So the decode runs inside the pass: a window's frames are needed
// before the next window can start.
//
// ONE DIFFERENCE FROM THE RELEASE: its refiner draws each new frame's
// noise from a CUDA generator seeded per frame (sha256 of the seed and the
// frame's index), which no CPU reproduces; this draws torch's CPU stream
// from the same per-frame seed.

#include "generative-models/vidu-s3/metal-vidu-s3-backbone.h"
#include "generative-models/vidu-s3/metal-vidu-s3-refiner.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace vpipe {
namespace genai {

class MetalViduS3Vae;

namespace vidu_s3 {

// A forward's (or a window's) progress: done of total, false to stop.
using Progress = std::function<bool(int done, int total)>;

struct BackboneRequest {
  int h = 0, w = 0;                     // the latent grid
  std::uint64_t seed = 0;
  const float* caption = nullptr;       // [tokens, text_dim]
  int caption_tokens = 0;
  // Avatar: the picture's latent [C, 1, h, w] and the audio conditioning
  // [dac + speech, 8 + 25 N] (N half seconds).
  const float* head = nullptr;
  const float* audio = nullptr;
  int audio_tokens = 0;
  // Editing: the source's latent [C, source_frames, h, w]. Avatar may
  // carry up to 3 references, Editing 1 or 2 (none: the source's first
  // frame).
  const float* source = nullptr;
  int source_frames = 0;
  std::vector<MetalViduS3Backbone::Input::Ref> refs;
  // AVATAR'S TIMELINES (validate_transformers.py generate_low_res): chunk
  // c's body time is max(0, c - 1) / 2 s. The caption is the segment that
  // starts last at or before it (it must cover it), and a new segment's
  // caption is read from that chunk on; empty: `caption` throughout. A
  // reference change applies from the first chunk whose body time reaches
  // its start (the last of several), its references replacing `refs`.
  struct Caption {
    const float* rows = nullptr;        // [tokens, text_dim]
    int tokens = 0;
    double start = 0.0, end = 0.0;      // seconds
  };
  std::vector<Caption> captions;
  struct RefChange {
    double start = 0.0;
    std::vector<MetalViduS3Backbone::Input::Ref> refs;
  };
  std::vector<RefChange> ref_changes;
  Progress progress;
  // A LIVE PREVIEW, both optional: after each Euler step `preview_due`
  // (forwards done, of all, and the latent frames a preview would hold)
  // says whether to render; if so `preview` is handed the clip so far --
  // the chunks committed, then this chunk's clean estimate x - t v -- as
  // one latent [C, frames, h, w] in the backbone's (whitened Wan2.2)
  // space, with the forwards done and all.
  std::function<bool(int done, int total, int frames)> preview_due;
  std::function<void(std::vector<float> latent, int frames, int done,
                     int total)>
      preview;
};

// A LIVE PREVIEW'S PACE, beside its cadence (preview_every): each render
// decodes the whole clip so far, so a long clip's previews are thinned.
// `limit` previews a run at most, the last included (0: no cap), spread
// evenly -- the forwards cut into `limit` equal spans, one a span, so
// none before forward ceil(total / limit) -- and, with `playback`, none
// sooner than the one before takes to play once (the frames it plays at
// `fps`, from when it was offered). The run's last forward is always
// due. One pacer a run; `now` in seconds on any steady clock.
struct PreviewPacer {
  int limit = 0;
  bool playback = false;
  double fps = 24.0;

  bool due(int done, int total, int pixel_frames, double now);
  int shown() const noexcept { return _shown; }

private:
  int _last_done = 0, _last_frames = 0, _shown = 0;
  double _last_at = 0.0;
};

// The chunks a request makes, and the forwards they take.
int backbone_chunks(const Config& cfg, const BackboneRequest& rq);
int backbone_forwards(const MetalViduS3Backbone& m, const BackboneRequest& rq);

// The low-resolution chunks [C, frames, h, w], frames[i] each. False with
// `err` on failure, false with an empty `err` when progress said stop.
bool run_backbone(MetalViduS3Backbone& m, const BackboneRequest& rq,
                  std::vector<std::vector<float>>* chunks,
                  std::vector<int>* frames, std::string* err);

// The seed of a refined frame's noise: the first 8 bytes of
// sha256("astra-windowed-refiner-v1:<seed>:<frame>"), little-endian,
// mod 2^63.
std::uint64_t refiner_noise_seed(std::uint64_t seed, std::int64_t frame);

// Where a refine's time went, and the GPU FLOPs each part counted (the
// models' flops_counted() across it), for a report. Accumulated.
struct RefineTimes {
  double refine_s = 0.0;   // the refiner: upscaler + DiT, its host mixes
  double decode_s = 0.0;   // LightVAE, a latent frame at a time
  double encode_s = 0.0;   // a window's last frame encoded again
  double frames_s = 0.0;   // the frames callback (to u8, the mark)
  double host_s = 0.0;     // the rest: noise, windows, audio rows
  std::uint64_t refine_flops = 0, decode_flops = 0, encode_flops = 0;
  int windows = 0, decoded = 0;
};

struct RefineRequest {
  std::uint64_t seed = 0;
  // Optional: where the time went.
  RefineTimes* times = nullptr;
  // Avatar: the picture encoded at 2x [C, 1, 2h, 2w], and the DAC rows of
  // the audio conditioning [dac, 8 + 25 N].
  const float* hr_ref = nullptr;
  const float* dac = nullptr;
  int dac_tokens = 0;
  // Windows done of total.
  Progress progress;
  // The decoded frames as each window's are made: planar f32 [3, n, H, W]
  // in [-1, 1], frame0 their first index in the clip. Optional: without
  // it the last window is not decoded (nothing needs it).
  std::function<bool(const float* rgb, int frame0, int n, int H, int W)>
      frames;
};

// The windows the low-resolution chunks make.
int refine_windows(const RefinerConfig& cfg, int chunks);

// The refined latent [C, T, 2h, 2w], T the low-resolution frames, in
// `hr` (null: not kept -- the frames callback is the output). `vae` must
// encode and decode.
bool run_refiner(MetalViduS3Refiner& r, MetalViduS3Vae& vae,
                 const RefineRequest& rq,
                 const std::vector<std::vector<float>>& chunks,
                 const std::vector<int>& frames, int h, int w,
                 std::vector<float>* hr, std::string* err);

}  // namespace vidu_s3
}  // namespace genai
}  // namespace vpipe

#endif
