#ifndef VPIPE_COMMON_MEDIA_DECODE_H
#define VPIPE_COMMON_MEDIA_DECODE_H

#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

// One-shot FFmpeg decode helpers for single media items -- the glue
// between a media-line attachment (a file path or an in-memory byte
// payload; see common/media-line.h) and what the model encoders eat:
//   * images -> planar RGB u8 [3,H,W], channel order R,G,B, contiguous
//     (the same layout load-image / video-to-rgb emit and every vision
//     encoder's encode(rgb,H,W) takes);
//   * audio  -> f32 PCM in [-1,1] resampled to `target_sample_rate`
//     (16 kHz for every audio encoder in the tree), mono by default and
//     PLANAR when more than one channel is asked for;
//   * video  -> `num_frames` consecutive planar RGB u8 [3,H,W] planes at
//     the rate the container reports, with the soundtrack alongside.
// Any container/codec FFmpeg can demux+decode works (jpg/png/webp/...,
// wav/mp3/m4a/flac/...). The *_bytes variants read from memory via a
// custom AVIO context, so a base64 web attachment never touches disk.
//
// Pure software decode, synchronous, no session dependency beyond the
// dlopen'ed FFmpegLibraries. On failure returns nullopt and, when
// `error` is non-null, stores a one-line reason.
namespace vpipe {

class FFmpegLibraries;

struct DecodedImage {
  int                       width  = 0;
  int                       height = 0;
  std::vector<std::uint8_t> rgb;   // planar [3,H,W], contiguous
};

// What a media file IS, decided from the file rather than from its name.
//
// A name is a claim and the bytes are the fact, and the two part company
// often enough to matter: a `.mp4` a phone recorded with the camera
// covered is an audio-only container, an animated `.webp` is a video, a
// `.gif` may be either, and a file a browser handed over can carry any
// extension at all. A caller that classifies by extension therefore
// hands a still to a video decoder -- which succeeds, at one frame --
// or a soundtrack to an image decoder, which fails late.
enum class MediaKind { Unknown, Image, Video, Audio };

std::string_view media_kind_name(MediaKind) noexcept;   // "image", ...

struct MediaProbe {
  MediaKind kind = MediaKind::Unknown;
  bool      has_video = false;   // a video stream is present...
  bool      has_audio = false;   // ...which does NOT make it kind Video
  int       width  = 0;
  int       height = 0;
  // The container's reported rate and length. 0 when it does not say --
  // which is normal for a still and for some streamed containers, so
  // neither is a reliable classifier on its own.
  double    fps = 0.0;
  double    duration_seconds = 0.0;
  // Frames the container CLAIMS, 0 when unknown. A claim of 1 is the
  // single strongest still-image signal there is.
  long long nb_frames = 0;
};

// Classify `path` by opening it. nullopt only when it cannot be opened
// or demuxed at all; a file FFmpeg understands but that carries neither
// video nor audio comes back as MediaKind::Unknown rather than a
// failure, so a caller can report it per file instead of aborting a
// batch.
//
// Cheap: it demuxes headers and does not decode a frame.
std::optional<MediaProbe>
probe_media_file(const FFmpegLibraries* libs,
                 const std::string&     path,
                 std::string*           error = nullptr);

struct DecodedAudio {
  int                sample_rate = 0;   // the samples' rate
  // PLANAR f32: `channels` consecutive runs of `pcm.size() / channels`
  // samples. Mono (the default) makes that one run, so a caller that
  // never asks for more sees the flat waveform it always did.
  int                channels    = 1;
  std::vector<float> pcm;
};

struct DecodedVideo {
  int    width      = 0;
  int    height     = 0;
  int    num_frames = 0;
  // The rate the CONTAINER reports. Carried out because a model that
  // resamples a clip onto its own clock (MiniMax-H3's 24 fps) has no
  // other way to know what it is resampling FROM -- a rate lost here is
  // a reference conditioned at the wrong speed, with nothing to raise
  // about it.
  double fps        = 0.0;
  // `num_frames` consecutive planar [3,H,W] u8 planes -- or, from
  // decode_video_frames, one plane for each frame `keep` asked for, in
  // order, `kept` the source index of each (num_frames then counts every
  // frame decoded).
  std::vector<std::uint8_t> rgb;
  std::vector<int> kept;

  // The soundtrack, when the container has one. Planar, like
  // DecodedAudio, and 0 channels when there is none. Decoded WHOLE,
  // whatever stopped the frames.
  int                audio_channels    = 0;
  int                audio_sample_rate = 0;
  std::vector<float> pcm;

  // The frames stopped at a cap -- `max_seconds`, or the backstop
  // (kMaxDecodedVideoFrames) on a whole-file decode -- rather than at
  // the end of the stream, so the soundtrack may run past the last
  // frame. (Also set when the stream happens to end exactly at the cap.)
  bool cut_short = false;
};

std::optional<DecodedImage>
decode_image_file(const FFmpegLibraries* libs,
                  const std::string&     path,
                  std::string*           error = nullptr);

std::optional<DecodedImage>
decode_image_bytes(const FFmpegLibraries*         libs,
                   std::span<const std::uint8_t>  bytes,
                   std::string*                   error = nullptr);

// `channels` is 1 (mono, the historical behaviour) or 2 (stereo,
// PLANAR). A source with a different channel count is downmixed or
// upmixed by swresample, in the one pass that also does the rate
// conversion -- resampling twice is how a waveform ends up filtered
// twice. 0 for `target_sample_rate` and / or `channels` takes the
// source's own (its rate; its channel count, past two in its layout):
// the samples converted to f32 and nothing else, for a caller that
// resamples or mixes by a rule of its own.
std::optional<DecodedAudio>
decode_audio_file(const FFmpegLibraries* libs,
                  const std::string&     path,
                  int                    target_sample_rate,
                  std::string*           error    = nullptr,
                  int                    channels = 1);

// The most frames a video decode reads, whatever `max_seconds` says: the
// backstop for a whole-file decode (planar RGB is 6 MB a 1080p frame).
inline constexpr int kMaxDecodedVideoFrames = 4096;

// Decode a video file's frames, its frame rate and its soundtrack.
//
// `max_seconds` bounds the decode: frames past it are never read, which
// is not an optimization but a memory bound -- 15 seconds of 1080p is
// 2.2 GB of planar RGB, and a caller that truncates the clip afterwards
// would pay for all of it first. 0 or negative means the whole file, up
// to the same internal pixel cap.
//
// `audio_sample_rate` is what the soundtrack is resampled to; pass 0 to
// skip audio entirely (a motion reference conditioned on pixels alone).
// A file with no audio stream is not an error -- `audio_channels` comes
// back 0.
std::optional<DecodedVideo>
decode_video_file(const FFmpegLibraries* libs,
                  const std::string&     path,
                  double                 max_seconds       = 0.0,
                  int                    audio_sample_rate = 0,
                  std::string*           error             = nullptr);
// decode_video_file, storing only the frames `keep(index, fps)` asks for
// (index from 0 in decode order, fps the container's): the rest are
// decoded and dropped, so the frames held are the ones a caller reads,
// not every frame up to the last of them. A training dataset's windows
// over a long clip are the case: their frames, not the clip.
std::optional<DecodedVideo>
decode_video_frames(const FFmpegLibraries* libs, const std::string& path,
                    double max_seconds, int audio_sample_rate,
                    const std::function<bool(int, double)>& keep,
                    std::string* error = nullptr);

// A video file's frames through a libavfilter CHAIN, as `ffmpeg -t
// max_seconds -i path -map 0:V:0 -vf <chain> -pix_fmt rgb24` gives them:
// the decoder's own frames (its pixel format, its timestamps, the first
// frame's at 0) into the chain, turned upright first by their display
// matrix as ffmpeg's autorotation does, -t a `trim` from the first frame,
// RGB out -- the chain's scale filters
// working on the decoded samples, not on an RGB copy. `max_frames` > 0
// stops at that many (ffmpeg's -frames:v). Frames planar [3, H, W] u8 in
// `rgb`, `fps` the container's, no soundtrack.
// A file's first audio stream through a libavfilter CHAIN, as `ffmpeg -t
// max_seconds -i path -map 0:a:0 -af <chain> -ac <out_channels> -ar
// <out_rate> -acodec pcm_f32le` gives it: the decoder's own samples and
// timestamps (ffmpeg's bookkeeping: the file's start at 0, a frame kept
// contiguous with the last where rounding allows -- what `aresample`'s
// async mode reads), the -t cut an `atrim` from the first sample, the
// conversion libavfilter's. PLANAR f32 [out_channels, S].
std::optional<DecodedAudio>
decode_audio_filtered(const FFmpegLibraries* libs, const std::string& path,
                      double max_seconds, const std::string& chain,
                      int out_rate, int out_channels,
                      std::string* error = nullptr);

// The displayed size of the first video stream that is not cover art, as
// `ffmpeg -i` reports it: the coded size, the width scaled by the sample
// aspect ratio, swapped under a 90 / 270 degree display matrix (the
// stream decodes upright through decode_video_filtered).
bool video_display_size(const FFmpegLibraries* libs, const std::string& path,
                        int* width, int* height,
                        std::string* error = nullptr);

std::optional<DecodedVideo>
decode_video_filtered(const FFmpegLibraries* libs, const std::string& path,
                      double max_seconds, const std::string& chain,
                      int max_frames = 0, std::string* error = nullptr);

std::optional<DecodedAudio>
decode_audio_bytes(const FFmpegLibraries*         libs,
                   std::span<const std::uint8_t>  bytes,
                   int                            target_sample_rate,
                   std::string*                   error    = nullptr,
                   int                            channels = 1);

// Resample PLANAR f32 PCM that is ALREADY DECODED onto another rate and
// channel count, through the same swresample every decoder above uses.
//
// The decoders take a target rate because they are the one pass that
// can: a file is demuxed, decoded and resampled together, and a second
// resampler after them filters the waveform twice. This is for the
// waveform that did NOT come through them -- one that arrived on a port
// already at some producer's rate, where the choice is not "one pass or
// two" but "the model's rate or the wrong one".
//
// `pcm` is planar [channels, samples]; `out` receives planar
// [out_channels, *out_samples]. Both counts are 1 or 2. A no-op
// conversion (same rate, same channels) still runs, so a caller need
// not special-case it -- but it is cheap to skip and worth skipping.
bool
resample_pcm(const FFmpegLibraries* libs,
             const float*           pcm,
             int                    channels,
             int                    samples,
             int                    in_sample_rate,
             int                    out_sample_rate,
             int                    out_channels,
             std::vector<float>*    out,
             int*                   out_samples,
             std::string*           error = nullptr);

}

#endif
