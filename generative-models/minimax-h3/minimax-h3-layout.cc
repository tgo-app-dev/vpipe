#include "generative-models/minimax-h3/minimax-h3-layout.h"

#include <algorithm>
#include <string>
#include <utility>
#include <cmath>

namespace vpipe {
namespace genai {
namespace minimax_h3 {

namespace {

constexpr double kMinAspect = 1.0 / 4.0;
constexpr double kMaxAspect = 4.0;

// Python's round() is banker's rounding (ties to even) and the canvas
// resolver rounds a half-pixel exactly often enough to matter -- a 16:9
// canvas at short edge 768 lands on 1344.0 with no fraction, but an
// arbitrary keyframe aspect does not.
double
round_half_even_(double v)
{
  const double r = std::nearbyint(v);   // FE_TONEAREST is ties-to-even
  return r;
}

}  // namespace

bool
resolve_canvas_size(double aspect_w, double aspect_h, int multiple,
                    int short_edge, std::int64_t max_pixels, int* out_h,
                    int* out_w)
{
  if (out_h == nullptr || out_w == nullptr) { return false; }
  if (!(aspect_w > 0.0) || !(aspect_h > 0.0) || multiple <= 0 ||
      short_edge <= 0 || max_pixels <= 0) {
    return false;
  }
  const double ratio = aspect_w / aspect_h;
  if (!(ratio >= kMinAspect && ratio <= kMaxAspect)) { return false; }

  double width  = 0.0;
  double height = 0.0;
  if (ratio >= 1.0) {
    width  = (double)short_edge * ratio;
    height = (double)short_edge;
  } else {
    width  = (double)short_edge;
    height = (double)short_edge / ratio;
  }
  const double area = width * height;
  if (area > (double)max_pixels) {
    const double scale = std::sqrt((double)max_pixels / area);
    width *= scale;
    height *= scale;
  }
  const double m = (double)multiple;
  *out_h = (int)std::max(m, round_half_even_(height / m) * m);
  *out_w = (int)std::max(m, round_half_even_(width / m) * m);
  return true;
}

int
align_num_frames(int num_frames, int frames_per_chunk, int latents_per_chunk)
{
  if (num_frames < 1 || frames_per_chunk < 1) { return 0; }
  while (num_frames % frames_per_chunk != latents_per_chunk) { ++num_frames; }
  return num_frames;
}

int
video_latent_num_frames(int num_frames, int frames_per_chunk,
                        int latents_per_chunk)
{
  if (frames_per_chunk < 1 ||
      num_frames % frames_per_chunk != latents_per_chunk) {
    return 0;
  }
  return (num_frames - latents_per_chunk) / frames_per_chunk *
             latents_per_chunk +
         2;
}

int
audio_latent_num_frames(int num_frames, double fps, int latents_per_second)
{
  if (num_frames < 0 || !(fps > 0.0)) { return 0; }
  return (int)std::llround((double)num_frames / fps *
                           (double)latents_per_second);
}

std::vector<double>
spatial_position_grid(int dim, int patch, double sqrt_area)
{
  // numpy rounds `i * step` and then `+ start`; a fused multiply-add
  // rounds once, and lands an ulp away on a third of the grid.
#pragma clang fp contract(off)
  std::vector<double> grid;
  if (dim <= 0 || patch <= 0 || !(sqrt_area > 0.0)) { return grid; }
  const int num = dim / patch;
  if (num <= 0) { return grid; }
  const double ratio = (double)dim / sqrt_area;
  const double left  = (1.0 - ratio) / 2.0;
  // numpy linspace(start, stop, num, endpoint=False):
  //   start + arange(num) * ((stop - start) / num). torch.linspace
  //   divides by num-1 and includes the endpoint, so it is a different
  //   grid -- not a rounding difference.
  //
  // The step is (stop - start) as numpy computes it -- from the ROUNDED
  // stop, `left + ratio` -- not `ratio` itself: the two differ in the
  // last bit of a double, which is invisible once the rope rounds the
  // position to float32, but it is what keeps a layout comparable to the
  // reference's bit for bit.
  const double right = left + ratio;
  const double step  = (right - left) / (double)num;
  grid.reserve((std::size_t)num);
  for (int i = 0; i < num; ++i) {
    grid.push_back((left + (double)i * step) * (double)kRopeSpatialScale);
  }
  return grid;
}

std::vector<double>
temporal_position_grid(int num_latent_frames, double origin)
{
  std::vector<double> grid;
  if (num_latent_frames <= 0) { return grid; }
  grid.reserve((std::size_t)num_latent_frames);
  double acc = origin;
  for (int i = 0; i < num_latent_frames; ++i) {
    grid.push_back(acc);
    acc += kRopeFrameRescale * (double)kRopeFramesPerLatent[i % 5];
  }
  return grid;
}

int
guide_pixel_frames(int num_latent_frames)
{
  int frames = 0;
  for (int i = 0; i < num_latent_frames; ++i) {
    frames += kRopeFramesPerLatent[i % 5];
  }
  return frames;
}

void
patchify_latent_frames(const float* latent, int z, int total_frames,
                       int first, int count, int lh, int lw, int patch_h,
                       int patch_w, float* rows)
{
  const int gh = lh / patch_h, gw = lw / patch_w;
  const std::size_t PE = (std::size_t)z * patch_h * patch_w;
  const std::size_t plane = (std::size_t)lh * lw;
  for (int t = 0; t < count; ++t) {
    for (int cell = 0; cell < gh * gw; ++cell) {
      float* row = rows + ((std::size_t)t * gh * gw + cell) * PE;
      const int by = (cell / gw) * patch_h;
      const int bx = (cell % gw) * patch_w;
      for (int ch = 0; ch < z; ++ch) {
        const float* src =
            latent + ((std::size_t)ch * total_frames + (first + t)) * plane;
        for (int y = 0; y < patch_h; ++y) {
          for (int x = 0; x < patch_w; ++x) {
            row[((std::size_t)ch * patch_h + y) * patch_w + x] =
                src[(std::size_t)(by + y) * lw + (bx + x)];
          }
        }
      }
    }
  }
}

void
unpatchify_latent_rows(const float* rows, int n_rows, int z, int frames,
                       int lh, int lw, int patch_h, int patch_w,
                       std::vector<float>* out)
{
  const int gh = lh / patch_h, gw = lw / patch_w;
  const std::size_t PE = (std::size_t)z * patch_h * patch_w;
  const std::size_t plane = (std::size_t)lh * lw;
  out->assign((std::size_t)z * frames * plane, 0.0f);
  for (int r = 0; r < n_rows; ++r) {
    const float* row = rows + (std::size_t)r * PE;
    const int cell = r % (gh * gw);
    const int t    = r / (gh * gw);
    if (t >= frames) { break; }
    const int by = (cell / gw) * patch_h, bx = (cell % gw) * patch_w;
    for (int ch = 0; ch < z; ++ch) {
      for (int y = 0; y < patch_h; ++y) {
        for (int x = 0; x < patch_w; ++x) {
          (*out)[(std::size_t)ch * frames * plane + (std::size_t)t * plane +
                 (std::size_t)(by + y) * lw + (bx + x)] =
              row[((std::size_t)ch * patch_h + y) * patch_w + x];
        }
      }
    }
  }
}

void
pack_audio_latent_rows(const float* audio, int channels, int stride,
                       int latents, float* rows)
{
  for (int s = 0; s < 2; ++s) {
    for (int i = 0; i < latents; ++i) {
      float* row = rows + ((std::size_t)s * latents + i) * channels;
      for (int k = 0; k < channels; ++k) {
        row[k] = audio[((std::size_t)s * channels + k) * stride + i];
      }
    }
  }
}

void
unpack_audio_latent_rows(const float* rows, int channels, int latents,
                         std::vector<float>* out)
{
  out->assign((std::size_t)2 * channels * latents, 0.0f);
  for (int s = 0; s < 2; ++s) {
    for (int i = 0; i < latents; ++i) {
      const float* row = rows + ((std::size_t)s * latents + i) * channels;
      for (int k = 0; k < channels; ++k) {
        (*out)[((std::size_t)s * channels + k) * latents + i] = row[k];
      }
    }
  }
}

// A guide lies INSIDE the clip: its frames end by the last, its audio
// by the soundtrack's end, and it holds something. One that does not is
// a request for rows at times no generated row has, which the model was
// never shown. Both builders take guides through this one check; the
// counts are latent frames and audio latents.
static bool
guides_fit_(const std::vector<Guide>& guides, int num_latent_frames,
            int num_audio_latents, int* video_frames, int* audio_latents)
{
  const int clip_frames = guide_pixel_frames(num_latent_frames);
  *video_frames = 0;
  *audio_latents = 0;
  for (const Guide& g : guides) {
    if (g.frame < 0 || g.num_latent_frames < 0 ||
        g.num_audio_latents < 0 ||
        (g.num_latent_frames == 0 && g.num_audio_latents == 0)) {
      return false;
    }
    if (g.frame + guide_pixel_frames(g.num_latent_frames) > clip_frames) {
      return false;
    }
    const double a0 = kRopeFrameRescale * (double)g.frame;
    if (a0 + (double)g.num_audio_latents >
        (double)num_audio_latents + 1e-9) {
      return false;
    }
    *video_frames += g.num_latent_frames;
    *audio_latents += g.num_audio_latents;
  }
  return true;
}

bool
build_packed_sequence(const std::vector<int>& text_token_tags,
                      int num_latent_frames, int latent_height,
                      int latent_width, int num_audio_latents, int patch_h,
                      int patch_w, int audio_channels,
                      const std::vector<Anchor>& keyframe_anchors,
                      PackedLayout* out, const std::vector<Guide>& guides)
{
  if (out == nullptr) { return false; }
  if (num_latent_frames <= 0 || latent_height <= 0 || latent_width <= 0 ||
      patch_h <= 0 || patch_w <= 0 || audio_channels <= 0 ||
      num_audio_latents < 0) {
    return false;
  }
  if (latent_height % patch_h != 0 || latent_width % patch_w != 0) {
    return false;
  }
  int num_guide_video = 0;
  int num_guide_audio = 0;
  if (!guides_fit_(guides, num_latent_frames, num_audio_latents,
                   &num_guide_video, &num_guide_audio)) {
    return false;
  }

  const int ph = latent_height / patch_h;
  const int pw = latent_width / patch_w;
  const int rows_per_frame = ph * pw;
  const int num_text = (int)text_token_tags.size();
  const int num_cond =
      ((int)keyframe_anchors.size() + num_guide_video) * rows_per_frame;
  const int num_cond_audio = num_guide_audio * audio_channels;
  const int num_audio_rows = num_audio_latents * audio_channels;
  const int num_video_rows = num_latent_frames * rows_per_frame;
  const int seq = num_text + num_cond + num_cond_audio + num_audio_rows +
                  num_video_rows;
  if (seq <= 0) { return false; }

  PackedLayout L;
  L.seq_len            = seq;
  L.num_text_rows      = num_text;
  L.condition_start    = num_text;
  L.num_condition_rows = num_cond;
  const int cond_audio_start = num_text + num_cond;
  L.audio_start        = cond_audio_start + num_cond_audio;
  L.num_audio_rows     = num_audio_rows;
  L.video_start        = L.audio_start + num_audio_rows;
  L.num_video_rows     = num_video_rows;
  L.position_ids.assign((std::size_t)seq * 3, 0.0);
  L.token_tags.assign((std::size_t)seq, kVideoTag);
  auto pos = [&](int row, int axis) -> double& {
    return L.position_ids[(std::size_t)row * 3 + (std::size_t)axis];
  };

  // 1. Text rows sit on the TIME axis at their row index, and every media
  // row's clock starts at `num_text` -- so the prompt length shifts the
  // whole media grid. Their h/w stay 0.
  for (int i = 0; i < num_text; ++i) { pos(i, 0) = (double)i; }

  // 2. The (h, w) grid of one latent frame, shared by the conditioning
  // rows and the target rows.
  const double sqrt_area =
      std::sqrt((double)latent_height * (double)latent_width);
  const std::vector<double> h_grid =
      spatial_position_grid(latent_height, patch_h, sqrt_area);
  const std::vector<double> w_grid =
      spatial_position_grid(latent_width, patch_w, sqrt_area);
  if ((int)h_grid.size() != ph || (int)w_grid.size() != pw) { return false; }
  auto frame_h = [&](int r) { return h_grid[(std::size_t)(r / pw)]; };
  auto frame_w = [&](int r) { return w_grid[(std::size_t)(r % pw)]; };

  // 3. Keyframe conditioning blocks. "first" pins the block at the first
  // latent frame's rotary time; "last" pins it one frame span short of
  // the end of the span the generated frames cover.
  //
  // The reference sums that span with numpy's pairwise summation, which
  // differs from a sequential sum in the LAST ULP of a double from 16
  // latent frames on. That is ~2e-16 relative on a rotary angle whose
  // cosine is then stored as bf16, so this sums sequentially and the
  // difference cannot reach the model.
  double last_anchor = 0.0;
  {
    double span = 0.0;
    for (int i = 0; i < num_latent_frames; ++i) {
      span += kRopeFrameRescale * (double)kRopeFramesPerLatent[i % 5];
    }
    last_anchor = (double)num_text + span - kRopeFrameRescale;
  }
  for (std::size_t k = 0; k < keyframe_anchors.size(); ++k) {
    const double t = (keyframe_anchors[k] == Anchor::kFirst)
                         ? (double)num_text
                         : last_anchor;
    const int base = L.condition_start + (int)k * rows_per_frame;
    for (int r = 0; r < rows_per_frame; ++r) {
      pos(base + r, 0) = t;
      pos(base + r, 1) = frame_h(r);
      pos(base + r, 2) = frame_w(r);
    }
  }

  // 3b. The guides, after the anchors: a guide's latent frames on the
  // target's spatial grid at the rotary times of the target frames they
  // stand for -- `frame` * 5/3 past the text, then their own spans --
  // and its audio latents on the shared clock from the same origin, as
  // a stereo pair pinned to the width grid's extremes like every
  // soundtrack.
  {
    int vrow = L.condition_start +
               (int)keyframe_anchors.size() * rows_per_frame;
    int arow = cond_audio_start;
    for (const Guide& g : guides) {
      const double origin =
          (double)num_text + kRopeFrameRescale * (double)g.frame;
      const std::vector<double> gt =
          temporal_position_grid(g.num_latent_frames, origin);
      for (int f = 0; f < g.num_latent_frames; ++f) {
        for (int r = 0; r < rows_per_frame; ++r) {
          pos(vrow + r, 0) = gt[(std::size_t)f];
          pos(vrow + r, 1) = frame_h(r);
          pos(vrow + r, 2) = frame_w(r);
        }
        vrow += rows_per_frame;
      }
      for (int c = 0; c < audio_channels; ++c) {
        for (int i = 0; i < g.num_audio_latents; ++i) {
          const int row = arow + c * g.num_audio_latents + i;
          pos(row, 0) = origin + (double)i;
          pos(row, 2) = (c == 0) ? w_grid.front() : w_grid.back();
        }
      }
      arow += g.num_audio_latents * audio_channels;
    }
  }

  // 4. Audio rows are CHANNEL-MAJOR and share the video's rotary clock --
  // one unit per latent, since 40 latents/s is exactly 24 fps * 5/3. They
  // carry NO height coordinate and are pinned to the two extremes of the
  // width grid, which is how the model tells the two stereo channels
  // apart positionally.
  for (int c = 0; c < audio_channels; ++c) {
    for (int i = 0; i < num_audio_latents; ++i) {
      const int row = L.audio_start + c * num_audio_latents + i;
      pos(row, 0) = (double)num_text + (double)i;
      pos(row, 2) = (c == 0) ? w_grid.front() : w_grid.back();
    }
  }

  // 5. Target video rows.
  const std::vector<double> t_grid =
      temporal_position_grid(num_latent_frames, (double)num_text);
  for (int f = 0; f < num_latent_frames; ++f) {
    for (int r = 0; r < rows_per_frame; ++r) {
      const int row = L.video_start + f * rows_per_frame + r;
      pos(row, 0) = t_grid[(std::size_t)f];
      pos(row, 1) = frame_h(r);
      pos(row, 2) = frame_w(r);
    }
  }

  // 6. Tags. Assigned text -> audio -> video in that order, matching the
  // reference: a text row that belongs to a keyframe's vision block is
  // tagged VIDEO by the caller, and the video pass must not overwrite the
  // text pass (it does not -- the two index disjoint ranges).
  for (int i = 0; i < num_text; ++i) {
    L.token_tags[(std::size_t)i] = text_token_tags[(std::size_t)i];
  }
  for (int i = 0; i < num_cond_audio + num_audio_rows; ++i) {
    L.token_tags[(std::size_t)(cond_audio_start + i)] = kAudioTag;
  }
  L.video_indices.reserve((std::size_t)(num_cond + num_video_rows));
  for (int i = 0; i < num_cond; ++i) {
    L.video_indices.push_back(L.condition_start + i);
  }
  for (int i = 0; i < num_video_rows; ++i) {
    L.video_indices.push_back(L.video_start + i);
  }
  for (int r : L.video_indices) { L.token_tags[(std::size_t)r] = kVideoTag; }

  // 7. The same rows in the general shape, so that a consumer does not
  // have to know which task built the layout. Here every modality is
  // one range (video two), which is exactly what `ref2va` stops being
  // true.
  // A guide's audio rows lead the audio indices -- conditioning first,
  // as everywhere -- and are adjacent to the generated ones, so the two
  // are one run.
  L.audio_indices.reserve((std::size_t)(num_cond_audio + num_audio_rows));
  for (int i = 0; i < num_cond_audio + num_audio_rows; ++i) {
    L.audio_indices.push_back(cond_audio_start + i);
  }
  if (num_cond > 0) {
    L.video_runs.push_back({L.condition_start, num_cond});
  }
  if (num_video_rows > 0) {
    L.video_runs.push_back({L.video_start, num_video_rows});
  }
  if (num_cond_audio + num_audio_rows > 0) {
    L.audio_runs.push_back({cond_audio_start,
                            num_cond_audio + num_audio_rows});
  }
  L.num_condition_video_rows = num_cond;
  L.num_condition_audio_rows = num_cond_audio;
  L.ref2va                   = false;

  *out = std::move(L);
  return true;
}

bool
build_ref2va_packed_sequence(const std::vector<int>& text_token_tags,
                             const std::vector<Reference>& references,
                             int num_latent_frames, int latent_height,
                             int latent_width, int num_audio_latents,
                             int patch_h, int patch_w, int audio_channels,
                             PackedLayout* out,
                             const std::vector<Anchor>& keyframe_anchors,
                             const std::vector<Guide>& guides)
{
  // An empty list is NOT refused. It is the prompt-only form, and it
  // falls out of the general case with no branch: the reference loop
  // below places nothing, so the generated rows start where the text
  // ends and the layout is `t2va`'s row for row (the test pins that).
  if (out == nullptr) { return false; }
  if (num_latent_frames <= 0 || latent_height <= 0 || latent_width <= 0 ||
      patch_h <= 0 || patch_w <= 0 || audio_channels <= 0 ||
      num_audio_latents < 0) {
    return false;
  }
  if (latent_height % patch_h != 0 || latent_width % patch_w != 0) {
    return false;
  }
  // Every reference's own geometry has to divide the patch too -- it is
  // encoded at a resolution of its own, so the target's divisibility
  // says nothing about it.
  for (const Reference& r : references) {
    const bool visual = r.kind != Reference::Kind::kAudio;
    if (visual) {
      if (r.num_latent_frames <= 0 || r.latent_height <= 0 ||
          r.latent_width <= 0) {
        return false;
      }
      if (r.latent_height % patch_h != 0 || r.latent_width % patch_w != 0) {
        return false;
      }
      if (r.kind == Reference::Kind::kImage && r.num_latent_frames != 1) {
        return false;                    // an image is a single frame
      }
    } else if (r.num_audio_latents <= 0) {
      return false;                      // an audio reference IS its rows
    }
    if (r.kind == Reference::Kind::kImage && r.has_audio()) {
      return false;                      // an image carries no soundtrack
    }
  }

  const int num_text = (int)text_token_tags.size();
  const int tph = latent_height / patch_h;
  const int tpw = latent_width / patch_w;
  const int target_rows_per_frame = tph * tpw;
  const int num_target_video = num_latent_frames * target_rows_per_frame;
  const int num_target_audio = num_audio_latents * audio_channels;

  auto ref_video_rows = [&](const Reference& r) {
    return r.num_latent_frames * (r.latent_height / patch_h) *
           (r.latent_width / patch_w);
  };

  int num_ref_video = 0;
  int num_ref_audio = 0;
  for (const Reference& r : references) {
    if (r.kind != Reference::Kind::kAudio) { num_ref_video += ref_video_rows(r); }
    if (r.has_audio()) { num_ref_audio += r.num_audio_latents * audio_channels; }
  }
  int num_guide_video = 0, num_guide_audio = 0;
  if (!guides_fit_(guides, num_latent_frames, num_audio_latents,
                   &num_guide_video, &num_guide_audio)) {
    return false;
  }
  num_guide_video *= target_rows_per_frame;
  num_guide_audio *= audio_channels;
  const int num_anchor_video =
      (int)keyframe_anchors.size() * target_rows_per_frame + num_guide_video;
  num_ref_audio += num_guide_audio;
  const int seq = num_text + num_ref_video + num_anchor_video +
                  num_ref_audio + num_target_audio + num_target_video;
  if (seq <= 0) { return false; }

  PackedLayout L;
  L.seq_len       = seq;
  L.num_text_rows = num_text;
  L.position_ids.assign((std::size_t)seq * 3, 0.0);
  L.token_tags.assign((std::size_t)seq, kVideoTag);
  auto pos = [&](int row, int axis) -> double& {
    return L.position_ids[(std::size_t)row * 3 + (std::size_t)axis];
  };

  // 1. Text rows on the time axis at their own index, as in every task.
  for (int i = 0; i < num_text; ++i) { pos(i, 0) = (double)i; }

  const double target_sqrt_area =
      std::sqrt((double)latent_height * (double)latent_width);
  const std::vector<double> target_h =
      spatial_position_grid(latent_height, patch_h, target_sqrt_area);
  const std::vector<double> target_w =
      spatial_position_grid(latent_width, patch_w, target_sqrt_area);
  if ((int)target_h.size() != tph || (int)target_w.size() != tpw) {
    return false;
  }

  // Place one channel-major audio block. Audio rows carry no height and
  // are pinned to the two extremes of the width grid of THEIR OWN block
  // -- the target grid for a standalone audio reference, the video's own
  // grid for a soundtrack -- which is how the model tells the two stereo
  // channels apart positionally.
  auto fill_audio = [&](int start, int latents, double clock,
                        const std::vector<double>& w_grid) {
    for (int c = 0; c < audio_channels; ++c) {
      for (int i = 0; i < latents; ++i) {
        const int row = start + c * latents + i;
        pos(row, 0) = clock + (double)i;
        pos(row, 2) = (c == 0) ? w_grid.front() : w_grid.back();
      }
    }
  };

  // 2. The reference blocks, in request order, on the shared clock.
  int    cursor = num_text;
  double clock  = (double)num_text;
  for (const Reference& r : references) {
    if (r.kind == Reference::Kind::kImage) {
      const int rows = ref_video_rows(r);
      const int rpw  = r.latent_width / patch_w;
      const double area =
          std::sqrt((double)r.latent_height * (double)r.latent_width);
      const std::vector<double> rh =
          spatial_position_grid(r.latent_height, patch_h, area);
      const std::vector<double> rw =
          spatial_position_grid(r.latent_width, patch_w, area);
      for (int i = 0; i < rows; ++i) {
        pos(cursor + i, 0) = clock;
        pos(cursor + i, 1) = rh[(std::size_t)(i / rpw)];
        pos(cursor + i, 2) = rw[(std::size_t)(i % rpw)];
      }
      L.video_runs.push_back({cursor, rows});
      cursor += rows;
      // An image is a single frame and takes a single INTEGER slot, not
      // a latent frame's 5/3 units.
      clock += 1.0;
    } else if (r.kind == Reference::Kind::kAudio) {
      const int rows = r.num_audio_latents * audio_channels;
      fill_audio(cursor, r.num_audio_latents, clock, target_w);
      L.audio_runs.push_back({cursor, rows});
      cursor += rows;
      clock += (double)r.num_audio_latents;
    } else {
      // A video reference's soundtrack rows are packed immediately
      // BEFORE its video rows and share their origin, so the two are
      // rotary-aligned exactly as the generated audio and video are.
      const int a_rows = r.num_audio_latents * audio_channels;
      const int v_rows = ref_video_rows(r);
      const int rpw    = r.latent_width / patch_w;
      const double area =
          std::sqrt((double)r.latent_height * (double)r.latent_width);
      const std::vector<double> rh =
          spatial_position_grid(r.latent_height, patch_h, area);
      const std::vector<double> rw =
          spatial_position_grid(r.latent_width, patch_w, area);
      if (a_rows > 0) {
        fill_audio(cursor, r.num_audio_latents, clock, rw);
        L.audio_runs.push_back({cursor, a_rows});
        cursor += a_rows;
      }
      const std::vector<double> t_grid =
          temporal_position_grid(r.num_latent_frames, clock);
      const int rows_per_frame = (r.latent_height / patch_h) * rpw;
      for (int f = 0; f < r.num_latent_frames; ++f) {
        for (int i = 0; i < rows_per_frame; ++i) {
          const int row = cursor + f * rows_per_frame + i;
          pos(row, 0) = t_grid[(std::size_t)f];
          pos(row, 1) = rh[(std::size_t)(i / rpw)];
          pos(row, 2) = rw[(std::size_t)(i % rpw)];
        }
      }
      L.video_runs.push_back({cursor, v_rows});
      cursor += v_rows;
      // The clock advances by the LONGER of the two streams this
      // reference carries. Summed sequentially: the reference sums the
      // same series with numpy's pairwise summation, and the two differ
      // in the last ulp of a double from 16 latent frames on -- ~2e-16
      // relative on an angle whose cosine is then stored as bf16, so it
      // cannot reach the model. Same call as the `fl2va` anchor.
      double span = 0.0;
      for (int i = 0; i < r.num_latent_frames; ++i) {
        span += kRopeFrameRescale * (double)kRopeFramesPerLatent[i % 5];
      }
      clock += std::max((double)r.num_audio_latents, span);
    }
  }

  // 2b. The keyframe anchors, after the references: one latent frame
  // each on the target's grid, at the target's first frame time -- the
  // origin the references left behind -- or one frame span short of the
  // end of the span its frames cover, as the keyframe layout places them.
  if (!keyframe_anchors.empty()) {
    double span = 0.0;
    for (int i = 0; i < num_latent_frames; ++i) {
      span += kRopeFrameRescale * (double)kRopeFramesPerLatent[i % 5];
    }
    const double last_anchor = clock + span - kRopeFrameRescale;
    for (Anchor a : keyframe_anchors) {
      const double t = a == Anchor::kFirst ? clock : last_anchor;
      for (int i = 0; i < target_rows_per_frame; ++i) {
        pos(cursor + i, 0) = t;
        pos(cursor + i, 1) = target_h[(std::size_t)(i / tpw)];
        pos(cursor + i, 2) = target_w[(std::size_t)(i % tpw)];
      }
      L.video_runs.push_back({cursor, target_rows_per_frame});
      cursor += target_rows_per_frame;
    }
  }
  // 2c. The guides, after the anchors: each one's latent frames on the
  // target's grid at the times of the frames they stand for, then its
  // soundtrack on the shared clock from the same origin.
  for (const Guide& g : guides) {
    const double origin = clock + kRopeFrameRescale * (double)g.frame;
    if (g.num_latent_frames > 0) {
      const std::vector<double> gt =
          temporal_position_grid(g.num_latent_frames, origin);
      const int rows = g.num_latent_frames * target_rows_per_frame;
      for (int f = 0; f < g.num_latent_frames; ++f) {
        for (int i = 0; i < target_rows_per_frame; ++i) {
          const int row = cursor + f * target_rows_per_frame + i;
          pos(row, 0) = gt[(std::size_t)f];
          pos(row, 1) = target_h[(std::size_t)(i / tpw)];
          pos(row, 2) = target_w[(std::size_t)(i % tpw)];
        }
      }
      L.video_runs.push_back({cursor, rows});
      cursor += rows;
    }
    if (g.num_audio_latents > 0) {
      fill_audio(cursor, g.num_audio_latents, origin, target_w);
      L.audio_runs.push_back({cursor, g.num_audio_latents * audio_channels});
      cursor += g.num_audio_latents * audio_channels;
    }
  }

  // 3. The generated rows share the origin the references left behind.
  const int audio_start = cursor;
  const int video_start = audio_start + num_target_audio;
  L.audio_start    = audio_start;
  L.num_audio_rows = num_target_audio;
  L.video_start    = video_start;
  L.num_video_rows = num_target_video;
  // The `fl2va` conditioning fields describe a keyframe block that does
  // not exist here; the reference blocks are what a `ref2va` request
  // conditions on and they are addressed through the runs.
  L.condition_start    = num_text;
  L.num_condition_rows = num_ref_video + num_anchor_video;

  if (num_target_audio > 0) {
    fill_audio(audio_start, num_audio_latents, clock, target_w);
    L.audio_runs.push_back({audio_start, num_target_audio});
  }
  const std::vector<double> t_grid =
      temporal_position_grid(num_latent_frames, clock);
  for (int f = 0; f < num_latent_frames; ++f) {
    for (int i = 0; i < target_rows_per_frame; ++i) {
      const int row = video_start + f * target_rows_per_frame + i;
      pos(row, 0) = t_grid[(std::size_t)f];
      pos(row, 1) = target_h[(std::size_t)(i / tpw)];
      pos(row, 2) = target_w[(std::size_t)(i % tpw)];
    }
  }
  L.video_runs.push_back({video_start, num_target_video});

  // 4. Indices, then tags. The reference writes text, then audio, then
  // video, and the video pass must win: a vision block's text rows are
  // tagged VIDEO by the caller and are inside the text range, so the
  // three passes are not disjoint the way they are in `fl2va`.
  L.video_indices.reserve(
      (std::size_t)(num_ref_video + num_anchor_video + num_target_video));
  for (const RowRun& r : L.video_runs) {
    for (int i = 0; i < r.count; ++i) { L.video_indices.push_back(r.start + i); }
  }
  L.audio_indices.reserve((std::size_t)(num_ref_audio + num_target_audio));
  for (const RowRun& r : L.audio_runs) {
    for (int i = 0; i < r.count; ++i) { L.audio_indices.push_back(r.start + i); }
  }
  for (int i = 0; i < num_text; ++i) {
    L.token_tags[(std::size_t)i] = text_token_tags[(std::size_t)i];
  }
  for (int r : L.audio_indices) { L.token_tags[(std::size_t)r] = kAudioTag; }
  for (int r : L.video_indices) { L.token_tags[(std::size_t)r] = kVideoTag; }

  L.num_condition_video_rows = num_ref_video + num_anchor_video;
  L.num_condition_audio_rows = num_ref_audio;
  L.ref2va                   = true;

  *out = std::move(L);
  return true;
}

void
build_row_timesteps(const PackedLayout& layout, float video_timestep,
                    float audio_timestep, float condition_video_timestep,
                    std::vector<float>* timesteps_out,
                    std::vector<int>* row_index_out,
                    float condition_audio_timestep)
{
  if (timesteps_out == nullptr || row_index_out == nullptr) { return; }
  const std::size_t seq = (std::size_t)layout.seq_len;
  std::vector<float> row(seq, video_timestep);
  // Through the INDEX vectors rather than the ranges: a `ref2va` layout
  // interleaves the two modalities, so there is no one range to walk.
  // The reference's order is conditioning video, generated audio, then
  // reference audio, which matters only if those overlapped (they do
  // not) -- it is kept anyway so a future overlap resolves the same way
  // in both.
  const int ncv = layout.num_condition_video_rows;
  const int nca = layout.num_condition_audio_rows;
  for (int i = 0; i < ncv && i < (int)layout.video_indices.size(); ++i) {
    row[(std::size_t)layout.video_indices[(std::size_t)i]] =
        condition_video_timestep;
  }
  for (int i = nca; i < (int)layout.audio_indices.size(); ++i) {
    row[(std::size_t)layout.audio_indices[(std::size_t)i]] = audio_timestep;
  }
  for (int i = 0; i < nca && i < (int)layout.audio_indices.size(); ++i) {
    row[(std::size_t)layout.audio_indices[(std::size_t)i]] =
        condition_audio_timestep;
  }

  // torch.unique(sorted=True, return_inverse=True).
  std::vector<float> uniq = row;
  std::sort(uniq.begin(), uniq.end());
  uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
  std::vector<int> idx(seq, 0);
  for (std::size_t i = 0; i < seq; ++i) {
    idx[i] = (int)(std::lower_bound(uniq.begin(), uniq.end(), row[i]) -
                   uniq.begin());
  }
  *timesteps_out = std::move(uniq);
  *row_index_out = std::move(idx);
}

void
build_row_time_pairs(const PackedLayout& layout, float video_timestep,
                     float video_endpoint, float audio_timestep,
                     float audio_endpoint, float condition_video_timestep,
                     std::vector<float>* timesteps_out,
                     std::vector<float>* endpoints_out,
                     std::vector<int>* row_index_out,
                     float condition_audio_timestep)
{
  if (timesteps_out == nullptr || endpoints_out == nullptr ||
      row_index_out == nullptr) {
    return;
  }
  const std::size_t seq = (std::size_t)layout.seq_len;
  using Pair = std::pair<float, float>;
  std::vector<Pair> row(seq, Pair{video_timestep, video_endpoint});
  // The same three overrides, in the same order, as build_row_timesteps
  // -- the rule for which rows are pinned is unchanged; only what a row
  // carries grew.
  const int ncv = layout.num_condition_video_rows;
  const int nca = layout.num_condition_audio_rows;
  for (int i = 0; i < ncv && i < (int)layout.video_indices.size(); ++i) {
    row[(std::size_t)layout.video_indices[(std::size_t)i]] =
        Pair{condition_video_timestep, condition_video_timestep};
  }
  for (int i = nca; i < (int)layout.audio_indices.size(); ++i) {
    row[(std::size_t)layout.audio_indices[(std::size_t)i]] =
        Pair{audio_timestep, audio_endpoint};
  }
  for (int i = 0; i < nca && i < (int)layout.audio_indices.size(); ++i) {
    row[(std::size_t)layout.audio_indices[(std::size_t)i]] =
        Pair{condition_audio_timestep, condition_audio_timestep};
  }

  std::vector<Pair> uniq = row;
  std::sort(uniq.begin(), uniq.end());
  uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
  std::vector<int> idx(seq, 0);
  for (std::size_t i = 0; i < seq; ++i) {
    idx[i] = (int)(std::lower_bound(uniq.begin(), uniq.end(), row[i]) -
                   uniq.begin());
  }
  timesteps_out->resize(uniq.size());
  endpoints_out->resize(uniq.size());
  for (std::size_t i = 0; i < uniq.size(); ++i) {
    (*timesteps_out)[i] = uniq[i].first;
    (*endpoints_out)[i] = uniq[i].second;
  }
  *row_index_out = std::move(idx);
}

std::vector<int>
build_adaln_indices(const PackedLayout& layout,
                    const std::vector<int>& row_timestep_index)
{
  std::vector<int> out;
  if ((int)row_timestep_index.size() != layout.seq_len) { return out; }
  out.resize((std::size_t)layout.seq_len);
  for (std::size_t i = 0; i < out.size(); ++i) {
    out[i] = row_timestep_index[i] * kModalityNum + layout.token_tags[i];
  }
  return out;
}

TileSplit
split_tiles(int length, int tile_size, int min_overlap, int ratio)
{
  TileSplit out;
  if (length <= 0 || tile_size <= 0) { return out; }
  if (tile_size >= length) {
    out.start.push_back(0);
    out.length.push_back(length);
    return out;                        // one tile, no overlaps
  }
  int n = (length + tile_size - 1) / tile_size;
  // The ceiling can still be one short once the overlaps are paid for,
  // so grow until the union genuinely covers the axis.
  while (tile_size * n - min_overlap * (n - 1) - length < 0) { ++n; }
  out.overlap.assign((std::size_t)(n - 1), min_overlap);
  int total = 0;
  for (int v : out.overlap) { total += v; }
  const int slack = tile_size * n - total - length;
  if (ratio > 0) {
    for (int i = 0; i < slack / ratio; ++i) {
      out.overlap[(std::size_t)(i % (n - 1))] += ratio;
    }
  }
  out.start.push_back(0);
  out.length.push_back(tile_size);
  for (int i = 0; i + 1 < n; ++i) {
    out.start.push_back(out.start.back() + tile_size -
                        out.overlap[(std::size_t)i]);
    out.length.push_back(tile_size);
  }
  return out;
}

namespace {

bool
prune_fail_(std::string* err, std::string m)
{
  if (err != nullptr) { *err = std::move(m); }
  return false;
}

}  // namespace

bool
prune_packed_layout(const PackedLayout& full,
                    const std::vector<std::uint8_t>& keep, PackedLayout* out,
                    std::string* err)
{
  if (out == nullptr) { return prune_fail_(err, "null argument"); }
  const int n = full.seq_len;
  if ((int)keep.size() != n || (int)full.token_tags.size() != n ||
      (int)full.position_ids.size() != 3 * n) {
    return prune_fail_(err, "codec pruning: a keep of " +
                                std::to_string(keep.size()) +
                                " rows for a layout of " + std::to_string(n));
  }
  std::vector<int> new_of((std::size_t)n, -1);
  int m = 0;
  for (int i = 0; i < n; ++i) {
    if (keep[(std::size_t)i] != 0) { new_of[(std::size_t)i] = m++; }
  }
  // Kept rows in [a, a + count): the count, and where the first kept
  // row lands (the end of the kept rows before `a` when none is kept).
  auto kept_in = [&](int a, int count, int* start) {
    int c = 0, s = -1;
    for (int i = a; i < a + count && i < n; ++i) {
      if (new_of[(std::size_t)i] >= 0) {
        if (s < 0) { s = new_of[(std::size_t)i]; }
        ++c;
      }
    }
    if (s < 0) {
      s = 0;
      for (int i = 0; i < a && i < n; ++i) {
        s += new_of[(std::size_t)i] >= 0 ? 1 : 0;
      }
    }
    if (start != nullptr) { *start = s; }
    return c;
  };
  auto remap = [&](const std::vector<int>& idx, int lead, int* new_lead) {
    std::vector<int> o;
    o.reserve(idx.size());
    int nl = 0;
    for (std::size_t k = 0; k < idx.size(); ++k) {
      const int r = idx[k];
      if (r < 0 || r >= n) { continue; }
      const int j = new_of[(std::size_t)r];
      if (j < 0) { continue; }
      o.push_back(j);
      if ((int)k < lead) { ++nl; }
    }
    *new_lead = nl;
    return o;
  };

  PackedLayout p;
  p.ref2va = full.ref2va;
  p.seq_len = m;
  p.position_ids.resize((std::size_t)3 * m);
  p.token_tags.resize((std::size_t)m);
  for (int i = 0; i < n; ++i) {
    const int j = new_of[(std::size_t)i];
    if (j < 0) { continue; }
    p.token_tags[(std::size_t)j] = full.token_tags[(std::size_t)i];
    for (int a = 0; a < 3; ++a) {
      p.position_ids[(std::size_t)3 * j + a] =
          full.position_ids[(std::size_t)3 * i + a];
    }
  }
  p.num_text_rows = kept_in(0, full.num_text_rows, nullptr);
  // Where the conditioning rows start; their COUNT is the index vector's
  // kept lead, below. A `ref2va` layout's conditioning video rows are
  // not one run of the sequence -- a video reference's soundtrack rows
  // sit just ahead of its video rows, a soundtrack alone between two
  // references -- so the kept rows of [condition_start, +count) took in
  // those audio rows and stopped short of the last video ones.
  (void)kept_in(full.condition_start, full.num_condition_rows,
                &p.condition_start);
  p.num_audio_rows =
      kept_in(full.audio_start, full.num_audio_rows, &p.audio_start);
  p.num_video_rows =
      kept_in(full.video_start, full.num_video_rows, &p.video_start);
  p.video_indices = remap(full.video_indices, full.num_condition_video_rows,
                          &p.num_condition_video_rows);
  p.audio_indices = remap(full.audio_indices, full.num_condition_audio_rows,
                          &p.num_condition_audio_rows);
  p.num_condition_rows = p.num_condition_video_rows;
  // Each run's kept rows: renumbered, a contiguous run's kept rows stay
  // contiguous, so every run maps to one run (or none, all dropped).
  auto cut_runs = [&](const std::vector<RowRun>& runs) {
    std::vector<RowRun> o;
    for (const RowRun& r : runs) {
      int start = 0;
      const int c = kept_in(r.start, r.count, &start);
      if (c > 0) { o.push_back({start, c}); }
    }
    return o;
  };
  p.video_runs = cut_runs(full.video_runs);
  p.audio_runs = cut_runs(full.audio_runs);
  *out = std::move(p);
  return true;
}

std::vector<float>
codec_pruning_record(const std::vector<std::vector<std::uint8_t>>& ref_keeps,
                     const std::vector<std::uint8_t>& text_keep)
{
  // FNV-1a over each mask's length and bytes, the text's first.
  std::uint64_t h = 1469598103934665603ull;
  auto mix = [&](std::uint64_t v) {
    for (int b = 0; b < 8; ++b) {
      h ^= (v >> (8 * b)) & 0xffu;
      h *= 1099511628211ull;
    }
  };
  std::uint64_t kept = 0;
  bool dropped = false;
  auto take = [&](const std::vector<std::uint8_t>& k) {
    mix(k.size());
    for (std::uint8_t v : k) {
      const std::uint8_t b = v != 0 ? 1 : 0;
      h ^= b;
      h *= 1099511628211ull;
      kept += b;
      dropped |= b == 0;
    }
  };
  take(text_keep);
  mix(ref_keeps.size());
  for (const auto& k : ref_keeps) { take(k); }
  std::vector<float> r(8, 0.0f);
  for (int i = 0; i < 4; ++i) {
    r[(std::size_t)i] = (float)((h >> (16 * i)) & 0xffffu);
  }
  r[4] = (float)(kept & 0xffffu);
  r[5] = (float)((kept >> 16) & 0xffffu);
  r[6] = (float)(std::min<std::size_t>(ref_keeps.size(), 0xffffu));
  r[7] = dropped ? 1.0f : 0.0f;
  return r;
}

bool
codec_pruning_records_agree(const std::vector<float>& mine,
                            const std::vector<float>& theirs, int ranks)
{
  if (mine.size() != theirs.size()) { return false; }
  const float k = (float)std::max(1, ranks - 1);
  for (std::size_t i = 0; i < mine.size(); ++i) {
    if (theirs[i] != mine[i] * k) { return false; }
  }
  return true;
}

bool
ref2va_row_keep(const PackedLayout& full,
                const std::vector<Reference>& references,
                const std::vector<std::uint8_t>& text_keep,
                const std::vector<std::vector<std::uint8_t>>& ref_keeps,
                std::vector<std::uint8_t>* keep, std::string* err)
{
  if (keep == nullptr) { return prune_fail_(err, "null argument"); }
  keep->assign((std::size_t)full.seq_len, 1);
  if (!text_keep.empty()) {
    if ((int)text_keep.size() != full.num_text_rows) {
      return prune_fail_(err, "codec pruning: a text keep of " +
                                  std::to_string(text_keep.size()) +
                                  " rows for " +
                                  std::to_string(full.num_text_rows) +
                                  " text rows");
    }
    std::copy(text_keep.begin(), text_keep.end(), keep->begin());
  }
  if (!ref_keeps.empty() && ref_keeps.size() != references.size()) {
    return prune_fail_(err, "codec pruning: " +
                                std::to_string(ref_keeps.size()) +
                                " reference keeps for " +
                                std::to_string(references.size()) +
                                " references");
  }
  // The references' video runs lead `video_runs`, one per reference
  // with pixels, in their order.
  std::size_t run = 0;
  for (std::size_t i = 0; i < references.size(); ++i) {
    if (references[i].kind == Reference::Kind::kAudio) { continue; }
    if (run >= full.video_runs.size()) {
      return prune_fail_(err, "codec pruning: the layout has fewer video "
                              "runs than references");
    }
    const RowRun& rr = full.video_runs[run++];
    if (ref_keeps.empty() || ref_keeps[i].empty()) { continue; }
    const std::vector<std::uint8_t>& k = ref_keeps[i];
    if ((int)k.size() != rr.count) {
      return prune_fail_(err, "codec pruning: reference " +
                                  std::to_string(i + 1) + " keeps over " +
                                  std::to_string(k.size()) + " rows of a " +
                                  std::to_string(rr.count) + "-row run");
    }
    std::copy(k.begin(), k.end(), keep->begin() + rr.start);
  }
  return true;
}

}  // namespace minimax_h3
}  // namespace genai
}  // namespace vpipe
