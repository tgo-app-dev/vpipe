#include "common/media-decode.h"

#include "common/av-filter-graph.h"
#include "common/ffmpeg-libraries.h"
#include "common/ffmpeg-log-tap.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <cstring>
#include <functional>
#include <memory>
#include <utility>

using namespace std;

namespace vpipe {

namespace {

// Hard cap on decoded audio (samples at the target rate): 20 minutes.
// A runaway/corrupt stream must not balloon host memory; anything a
// chat-attached clip legitimately needs sits far below this.
constexpr size_t kMaxAudioSeconds = 20 * 60;

// The same idea for video, where the cost per unit is far higher:
// planar RGB is 6 MB a 1080p frame, so a whole-file decode of a long
// clip is measured in gigabytes. Callers that know their bound pass
// `max_seconds`; these are the backstop for the ones that do not.
constexpr int64_t kMaxVideoFrames          = kMaxDecodedVideoFrames;
constexpr int64_t kMaxVideoPixelsPerFrame  = 4096LL * 4096LL;

string
av_err_(const FFmpegLibraries* libs, int rc)
{
  char buf[256] = {0};
  libs->avutil().api.strerror(rc, buf, sizeof buf);
  return string(buf);
}

void
set_err_(string* error, string msg)
{
  if (error) {
    *error = std::move(msg);
  }
}

// ---- RAII deleters (mirror load-image-stage's per-resource pattern) --

struct CctxDeleter {
  const FFmpegLibraries* libs;
  void
  operator()(AVCodecContext* p) const noexcept
  {
    if (p) {
      libs->avcodec().api.free_context(&p);
    }
  }
};
using CctxPtr = unique_ptr<AVCodecContext, CctxDeleter>;

struct PktDeleter {
  const FFmpegLibraries* libs;
  void
  operator()(AVPacket* p) const noexcept
  {
    if (p) {
      libs->avcodec().api.packet_free(&p);
    }
  }
};
using PktPtr = unique_ptr<AVPacket, PktDeleter>;

struct FrameDeleter {
  const FFmpegLibraries* libs;
  void
  operator()(AVFrame* p) const noexcept
  {
    if (p) {
      libs->avutil().api.frame_free(&p);
    }
  }
};
using FramePtr = unique_ptr<AVFrame, FrameDeleter>;

struct SwsDeleter {
  const FFmpegLibraries* libs;
  void
  operator()(SwsContext* p) const noexcept
  {
    if (p) {
      libs->swscale().api.free_context(p);
    }
  }
};
using SwsPtr = unique_ptr<SwsContext, SwsDeleter>;

struct SwrDeleter {
  const FFmpegLibraries* libs;
  void
  operator()(SwrContext* p) const noexcept
  {
    if (p) {
      libs->swresample().api.free(&p);
    }
  }
};
using SwrPtr = unique_ptr<SwrContext, SwrDeleter>;

// ---- in-memory AVIO source -------------------------------------------

struct MemReader {
  const uint8_t* data = nullptr;
  size_t         size = 0;
  size_t         pos  = 0;
};

int
mem_read_(void* opaque, uint8_t* buf, int buf_size)
{
  auto* r = static_cast<MemReader*>(opaque);
  if (r->pos >= r->size) {
    return AVERROR_EOF;
  }
  const size_t n = std::min(static_cast<size_t>(buf_size),
                            r->size - r->pos);
  std::memcpy(buf, r->data + r->pos, n);
  r->pos += n;
  return static_cast<int>(n);
}

int64_t
mem_seek_(void* opaque, int64_t offset, int whence)
{
  auto* r = static_cast<MemReader*>(opaque);
  if (whence & AVSEEK_SIZE) {
    return static_cast<int64_t>(r->size);
  }
  int64_t base = 0;
  switch (whence & ~AVSEEK_FORCE) {
  case SEEK_SET: base = 0; break;
  case SEEK_CUR: base = static_cast<int64_t>(r->pos); break;
  case SEEK_END: base = static_cast<int64_t>(r->size); break;
  default:       return AVERROR(EINVAL);
  }
  const int64_t np = base + offset;
  if (np < 0 || np > static_cast<int64_t>(r->size)) {
    return AVERROR(EINVAL);
  }
  r->pos = static_cast<size_t>(np);
  return np;
}

// Demuxer handle over either a path/URL or an in-memory byte span.
// avformat_open_input with a preset custom pb sets AVFMT_FLAG_CUSTOM_IO,
// so close_input never frees the AVIOContext -- the dtor does (its
// buffer via av_freep first: FFmpeg may have reallocated it, so free
// whatever the context currently holds, not the original allocation).
struct OpenedInput {
  const FFmpegLibraries* libs = nullptr;
  AVFormatContext*       fctx = nullptr;
  AVIOContext*           avio = nullptr;
  unique_ptr<MemReader>  mem;

  ~OpenedInput()
  {
    if (fctx) {
      libs->avformat().api.close_input(&fctx);
    }
    if (avio) {
      libs->avutil().api.freep(&avio->buffer);
      libs->avformat().api.avio_context_free(&avio);
    }
  }
};

bool
open_input_(const FFmpegLibraries*  libs,
            const string*           path,
            span<const uint8_t>     bytes,
            OpenedInput*            in,
            string*                 error)
{
  in->libs = libs;
  // A refusal's reason in FFmpeg's own words ("Invalid sample rate: 0"),
  // which it states through av_log and not in its return code.
  FfmpegLogCapture said;
  int rc = 0;
  if (path) {
    rc = libs->avformat().api.open_input(&in->fctx, path->c_str(),
                                         nullptr, nullptr);
  } else {
    in->mem       = make_unique<MemReader>();
    in->mem->data = bytes.data();
    in->mem->size = bytes.size();
    constexpr int kIoBuf = 1 << 16;
    auto* iobuf = static_cast<uint8_t*>(
        libs->avutil().api.malloc(kIoBuf));
    if (!iobuf) {
      set_err_(error, "avio buffer alloc failed");
      return false;
    }
    in->avio = libs->avformat().api.avio_alloc_context(
        iobuf, kIoBuf, /*write_flag=*/0, in->mem.get(),
        &mem_read_, nullptr, &mem_seek_);
    if (!in->avio) {
      libs->avutil().api.freep(&iobuf);
      set_err_(error, "avio_alloc_context failed");
      return false;
    }
    in->fctx = libs->avformat().api.alloc_context();
    if (!in->fctx) {
      set_err_(error, "avformat_alloc_context failed");
      return false;
    }
    in->fctx->pb = in->avio;
    rc = libs->avformat().api.open_input(&in->fctx, nullptr,
                                         nullptr, nullptr);
  }
  if (rc < 0) {
    // On failure open_input freed the AVFormatContext and nulled it.
    set_err_(error, "open_input failed: " + av_err_(libs, rc) +
                        said.suffix());
    return false;
  }
  rc = libs->avformat().api.find_stream_info(in->fctx, nullptr);
  if (rc < 0) {
    set_err_(error, "find_stream_info failed: " + av_err_(libs, rc) +
                        said.suffix());
    return false;
  }
  return true;
}

int
find_stream_(const AVFormatContext* fctx, AVMediaType type)
{
  for (unsigned i = 0; i < fctx->nb_streams; ++i) {
    if (fctx->streams[i]->codecpar->codec_type == type) {
      return static_cast<int>(i);
    }
  }
  return -1;
}

CctxPtr
open_decoder_(const FFmpegLibraries* libs,
              AVStream*              stream,
              string*                error)
{
  const AVCodec* codec =
      libs->avcodec().api.find_decoder(stream->codecpar->codec_id);
  if (!codec) {
    set_err_(error, "no decoder for codec_id "
        + to_string(static_cast<int>(stream->codecpar->codec_id)));
    return CctxPtr(nullptr, CctxDeleter{libs});
  }
  CctxPtr cctx(libs->avcodec().api.alloc_context3(codec),
               CctxDeleter{libs});
  if (!cctx) {
    set_err_(error, "avcodec_alloc_context3 failed");
    return cctx;
  }
  int rc = libs->avcodec().api.parameters_to_context(
      cctx.get(), stream->codecpar);
  if (rc < 0) {
    set_err_(error, "parameters_to_context failed: "
        + av_err_(libs, rc));
    cctx.reset();
    return CctxPtr(nullptr, CctxDeleter{libs});
  }
  FfmpegLogCapture said;
  rc = libs->avcodec().api.open2(cctx.get(), codec, nullptr);
  if (rc < 0) {
    set_err_(error, "avcodec_open2 failed: " + av_err_(libs, rc) +
                        said.suffix());
    cctx.reset();
    return CctxPtr(nullptr, CctxDeleter{libs});
  }
  return cctx;
}

// ---- image -----------------------------------------------------------

optional<DecodedImage>
decode_image_impl_(const FFmpegLibraries*  libs,
                   const string*           path,
                   span<const uint8_t>     bytes,
                   string*                 error)
{
  if (!libs || !libs->valid()) {
    set_err_(error, "FFmpeg libraries unavailable");
    return nullopt;
  }
  OpenedInput in;
  if (!open_input_(libs, path, bytes, &in, error)) {
    return nullopt;
  }
  const int v_idx = find_stream_(in.fctx, AVMEDIA_TYPE_VIDEO);
  if (v_idx < 0) {
    set_err_(error, "no video/image stream");
    return nullopt;
  }
  CctxPtr cctx = open_decoder_(libs, in.fctx->streams[v_idx], error);
  if (!cctx) {
    return nullopt;
  }
  PktPtr pkt(libs->avcodec().api.packet_alloc(), PktDeleter{libs});
  FramePtr frame(libs->avutil().api.frame_alloc(), FrameDeleter{libs});
  if (!pkt || !frame) {
    set_err_(error, "packet/frame alloc failed");
    return nullopt;
  }

  // Read packets until the decoder emits the first frame (stills are
  // one packet; tolerate a few non-video packets first).
  bool got_frame = false;
  bool flushed   = false;
  while (!got_frame) {
    int rc = libs->avformat().api.read_frame(in.fctx, pkt.get());
    if (rc < 0) {
      if (!flushed) {
        libs->avcodec().api.send_packet(cctx.get(), nullptr);
        flushed = true;
      }
    } else {
      if (pkt->stream_index != v_idx) {
        libs->avcodec().api.packet_unref(pkt.get());
        continue;
      }
      const int srp =
          libs->avcodec().api.send_packet(cctx.get(), pkt.get());
      libs->avcodec().api.packet_unref(pkt.get());
      if (srp < 0 && srp != AVERROR(EAGAIN)) {
        set_err_(error, "send_packet failed: " + av_err_(libs, srp));
        return nullopt;
      }
    }
    const int rrf =
        libs->avcodec().api.receive_frame(cctx.get(), frame.get());
    if (rrf == 0) {
      got_frame = true;
    } else if (rrf == AVERROR(EAGAIN)) {
      if (flushed) {
        set_err_(error, "no decoded frame produced");
        return nullopt;
      }
    } else {
      set_err_(error, "receive_frame failed: " + av_err_(libs, rrf));
      return nullopt;
    }
  }

  const int W = frame->width;
  const int H = frame->height;
  if (W <= 0 || H <= 0) {
    set_err_(error, "decoded frame has invalid dimensions");
    return nullopt;
  }
  // Single sws_scale: source pix_fmt -> planar GBRP, then repack to
  // contiguous channel order R,G,B (GBRP plane 2=R, 0=G, 1=B).
  SwsPtr sws(libs->swscale().api.get_context(
                 W, H, static_cast<AVPixelFormat>(frame->format),
                 W, H, AV_PIX_FMT_GBRP,
                 SWS_BILINEAR, nullptr, nullptr, nullptr),
             SwsDeleter{libs});
  if (!sws) {
    set_err_(error, "sws_getContext failed");
    return nullopt;
  }
  FramePtr gbrp(libs->avutil().api.frame_alloc(), FrameDeleter{libs});
  if (!gbrp) {
    set_err_(error, "frame_alloc(gbrp) failed");
    return nullopt;
  }
  gbrp->format = AV_PIX_FMT_GBRP;
  gbrp->width  = W;
  gbrp->height = H;
  int rc = libs->avutil().api.frame_get_buffer(gbrp.get(), 32);
  if (rc < 0) {
    set_err_(error, "frame_get_buffer failed: " + av_err_(libs, rc));
    return nullopt;
  }
  libs->swscale().api.scale(sws.get(), frame->data, frame->linesize,
                            0, H, gbrp->data, gbrp->linesize);

  DecodedImage out;
  out.width  = W;
  out.height = H;
  out.rgb.assign(static_cast<size_t>(3) * H * W, 0);
  const int src_plane_for_channel[3] = {2, 0, 1};
  for (int c = 0; c < 3; ++c) {
    const int      sp        = src_plane_for_channel[c];
    const uint8_t* src       = gbrp->data[sp];
    const int      src_pitch = gbrp->linesize[sp];
    uint8_t*       dst_plane =
        out.rgb.data() + static_cast<size_t>(c) * H * W;
    for (int y = 0; y < H; ++y) {
      std::memcpy(dst_plane + static_cast<size_t>(y) * W,
                  src + static_cast<size_t>(y) * src_pitch,
                  static_cast<size_t>(W));
    }
  }
  return out;
}

// ---- audio -----------------------------------------------------------

optional<DecodedAudio>
decode_audio_impl_(const FFmpegLibraries*  libs,
                   const string*           path,
                   span<const uint8_t>     bytes,
                   int                     target_sample_rate,
                   int                     out_channels,
                   string*                 error)
{
  if (!libs || !libs->valid()) {
    set_err_(error, "FFmpeg libraries unavailable");
    return nullopt;
  }
  // 0 for either: the source's own (its rate, its channels and layout)
  // -- a sample format conversion alone, for a caller that resamples or
  // mixes by its own rule.
  if (out_channels != 0 && out_channels != 1 && out_channels != 2) {
    set_err_(error, "channels must be 0 (the source's), 1 (mono) or 2 "
                    "(stereo)");
    return nullopt;
  }
  if (target_sample_rate != 0 &&
      (target_sample_rate < 1000 || target_sample_rate > 384000)) {
    set_err_(error, "target_sample_rate outside [1000, 384000]");
    return nullopt;
  }
  OpenedInput in;
  if (!open_input_(libs, path, bytes, &in, error)) {
    return nullopt;
  }
  const int a_idx = find_stream_(in.fctx, AVMEDIA_TYPE_AUDIO);
  if (a_idx < 0) {
    set_err_(error, "no audio stream");
    return nullopt;
  }
  CctxPtr cctx = open_decoder_(libs, in.fctx->streams[a_idx], error);
  if (!cctx) {
    return nullopt;
  }
  if (target_sample_rate == 0) {
    target_sample_rate = cctx->sample_rate;
    if (target_sample_rate < 1000 || target_sample_rate > 384000) {
      set_err_(error, "the source's sample rate " +
                          to_string(target_sample_rate) +
                          " is outside [1000, 384000]");
      return nullopt;
    }
  }
  if (out_channels == 0) {
    out_channels = cctx->ch_layout.nb_channels;
    if (out_channels < 1 || out_channels > 64) {
      set_err_(error, "the source states no channel count");
      return nullopt;
    }
  }
  const bool own_layout = out_channels == cctx->ch_layout.nb_channels &&
                          out_channels > 2;
  PktPtr pkt(libs->avcodec().api.packet_alloc(), PktDeleter{libs});
  FramePtr frame(libs->avutil().api.frame_alloc(), FrameDeleter{libs});
  if (!pkt || !frame) {
    set_err_(error, "packet/frame alloc failed");
    return nullopt;
  }

  DecodedAudio out;
  out.sample_rate = target_sample_rate;
  out.channels    = out_channels;
  const size_t max_samples =
      static_cast<size_t>(target_sample_rate) * kMaxAudioSeconds;
  // Accumulated INTERLEAVED and de-interleaved once at the end: the
  // planar form swresample would write needs one contiguous plane per
  // channel up front, which a stream of unknown length has not got.
  vector<float> inter;

  // Resampler to f32 @ target rate, built lazily on the first decoded
  // frame (the true sample format/layout may only be known then) and
  // rebuilt on a mid-stream format change.
  SwrPtr swr(nullptr, SwrDeleter{libs});
  int in_rate = 0, in_ch = 0;
  enum AVSampleFormat in_fmt = AV_SAMPLE_FMT_NONE;

  auto ensure_swr = [&](const AVFrame* f) -> bool {
    const auto ffmt = static_cast<enum AVSampleFormat>(f->format);
    if (swr && f->sample_rate == in_rate
        && f->ch_layout.nb_channels == in_ch && ffmt == in_fmt) {
      return true;
    }
    swr.reset();
    // Past two channels the frame's own layout (ffmpeg_channel_layout):
    // MONO with its count overwritten was refused, so a 5.1 source never
    // decoded.
    AVChannelLayout in_layout =
        ffmpeg_channel_layout(f->ch_layout.nb_channels, &f->ch_layout);
    // The source's own channels past two keep their layout (passed
    // through, nothing mixed); a count that changed mid-stream is mixed
    // by swresample's default as any other.
    AVChannelLayout out_layout =
        own_layout && f->ch_layout.nb_channels == out_channels
            ? ffmpeg_channel_layout(out_channels, &f->ch_layout)
            : ffmpeg_channel_layout(out_channels);
    // What swr was handed, and why it refused in FFmpeg's own words.
    FfmpegLogCapture said;
    auto refused = [&](const char* call, int code) {
      const char* fname = libs->avutil().api.get_sample_fmt_name(ffmt);
      return string(call) + " failed: " + av_err_(libs, code) + " -- in " +
             std::to_string(f->sample_rate) + " Hz, " +
             std::to_string(f->ch_layout.nb_channels) + " channel(s), " +
             (fname != nullptr ? fname : "?") + "; out " +
             std::to_string(target_sample_rate) + " Hz, " +
             std::to_string(out_channels) + " channel(s), flt" +
             said.suffix();
    };
    SwrContext* sw = nullptr;
    int rc = libs->swresample().api.alloc_set_opts2(
        &sw,
        &out_layout, AV_SAMPLE_FMT_FLT, target_sample_rate,
        &in_layout,  ffmt,              f->sample_rate,
        0, nullptr);
    if (rc < 0 || !sw) {
      if (sw) { libs->swresample().api.free(&sw); }
      set_err_(error, refused("swr_alloc_set_opts2", rc));
      return false;
    }
    rc = libs->swresample().api.init(sw);
    if (rc < 0) {
      libs->swresample().api.free(&sw);
      set_err_(error, refused("swr_init", rc));
      return false;
    }
    swr.reset(sw);
    in_rate = f->sample_rate;
    in_ch   = f->ch_layout.nb_channels;
    in_fmt  = ffmt;
    return true;
  };

  auto convert_append = [&](const AVFrame* f) -> bool {
    // Upper bound: swr delay + rate-scaled input + slack.
    const int64_t delay =
        libs->swresample().api.get_delay(swr.get(), in_rate);
    const int64_t max_out = delay
        + (static_cast<int64_t>(f ? f->nb_samples : 0)
           * target_sample_rate) / std::max(1, in_rate)
        + 32;
    const size_t prev = inter.size();
    inter.resize(prev + static_cast<size_t>(max_out) * out_channels);
    float* dst = inter.data() + prev;
    const int n = libs->swresample().api.convert(
        swr.get(), reinterpret_cast<uint8_t**>(&dst),
        static_cast<int>(max_out),
        f ? const_cast<const uint8_t**>(f->extended_data) : nullptr,
        f ? f->nb_samples : 0);
    if (n < 0) {
      inter.resize(prev);
      set_err_(error, "swr_convert failed: " + av_err_(libs, n));
      return false;
    }
    inter.resize(prev + static_cast<size_t>(n) * out_channels);
    if (inter.size() / static_cast<size_t>(out_channels) > max_samples) {
      set_err_(error, "audio longer than the "
          + to_string(kMaxAudioSeconds) + " s decode cap");
      return false;
    }
    return true;
  };

  bool eof = false;
  while (!eof) {
    int rc = libs->avformat().api.read_frame(in.fctx, pkt.get());
    if (rc < 0) {
      libs->avcodec().api.send_packet(cctx.get(), nullptr);  // flush
      eof = true;
    } else {
      if (pkt->stream_index != a_idx) {
        libs->avcodec().api.packet_unref(pkt.get());
        continue;
      }
      const int srp =
          libs->avcodec().api.send_packet(cctx.get(), pkt.get());
      libs->avcodec().api.packet_unref(pkt.get());
      if (srp < 0 && srp != AVERROR(EAGAIN)) {
        set_err_(error, "send_packet failed: " + av_err_(libs, srp));
        return nullopt;
      }
    }
    while (true) {
      const int rrf =
          libs->avcodec().api.receive_frame(cctx.get(), frame.get());
      if (rrf == AVERROR(EAGAIN) || rrf == AVERROR_EOF) {
        break;
      }
      if (rrf < 0) {
        set_err_(error, "receive_frame failed: " + av_err_(libs, rrf));
        return nullopt;
      }
      const bool ok = ensure_swr(frame.get())
          && convert_append(frame.get());
      libs->avutil().api.frame_unref(frame.get());
      if (!ok) {
        return nullopt;
      }
    }
  }
  // Drain the resampler's tail (rate-conversion latency).
  if (swr) {
    if (!convert_append(nullptr)) {
      return nullopt;
    }
  }
  if (inter.empty()) {
    set_err_(error, "no audio samples decoded");
    return nullopt;
  }
  const size_t frames = inter.size() / static_cast<size_t>(out_channels);
  out.pcm.assign(inter.size(), 0.0f);
  for (int c = 0; c < out_channels; ++c) {
    float* dst = out.pcm.data() + static_cast<size_t>(c) * frames;
    for (size_t i = 0; i < frames; ++i) {
      dst[i] = inter[i * static_cast<size_t>(out_channels) + c];
    }
  }
  return out;
}

// ---- video -----------------------------------------------------------

optional<DecodedVideo>
decode_video_impl_(const FFmpegLibraries* libs,
                   const string&          path,
                   double                 max_seconds,
                   int                    audio_sample_rate,
                   string*                error,
                   const std::function<bool(int, double)>* keep = nullptr)
{
  if (!libs || !libs->valid()) {
    set_err_(error, "FFmpeg libraries unavailable");
    return nullopt;
  }
  OpenedInput in;
  if (!open_input_(libs, &path, {}, &in, error)) { return nullopt; }
  const int v_idx = find_stream_(in.fctx, AVMEDIA_TYPE_VIDEO);
  if (v_idx < 0) {
    set_err_(error, "no video stream");
    return nullopt;
  }
  AVStream* vs = in.fctx->streams[v_idx];
  CctxPtr cctx = open_decoder_(libs, vs, error);
  if (!cctx) { return nullopt; }

  DecodedVideo out;
  // avg_frame_rate is what the container reports for the stream as a
  // whole; r_frame_rate is the finest tick it can express, which for a
  // variable-rate file is far above the real rate. Prefer the average
  // and fall back only when it is absent.
  const AVRational fr = (vs->avg_frame_rate.num > 0 &&
                         vs->avg_frame_rate.den > 0)
                            ? vs->avg_frame_rate
                            : vs->r_frame_rate;
  if (fr.num <= 0 || fr.den <= 0) {
    set_err_(error, "the container reports no frame rate");
    return nullopt;
  }
  out.fps = static_cast<double>(fr.num) / static_cast<double>(fr.den);

  // How many frames to read. `max_seconds` is a MEMORY bound, not a
  // nicety: planar RGB is 6 MB a frame at 1080p, so a caller that
  // truncates the clip afterwards would pay for the whole file first.
  int64_t frame_cap = kMaxVideoFrames;
  if (max_seconds > 0.0) {
    const double want = max_seconds * out.fps;
    // Two frames of slack: the rate resample downstream places output
    // slots by rounding, so the last one can fall just past the cut.
    frame_cap = min<int64_t>(frame_cap,
                             static_cast<int64_t>(want) + 2);
  }

  PktPtr pkt(libs->avcodec().api.packet_alloc(), PktDeleter{libs});
  FramePtr frame(libs->avutil().api.frame_alloc(), FrameDeleter{libs});
  FramePtr gbrp(libs->avutil().api.frame_alloc(), FrameDeleter{libs});
  if (!pkt || !frame || !gbrp) {
    set_err_(error, "packet/frame alloc failed");
    return nullopt;
  }
  SwsPtr sws(nullptr, SwsDeleter{libs});
  int sw_w = 0, sw_h = 0, sw_fmt = -1;

  // One decoded frame -> one planar [3,H,W] u8 plane appended to `rgb`
  // (or, under `keep`, only a frame it asks for: `kept` its index).
  auto append_frame = [&](const AVFrame* f) -> bool {
    if (f->width <= 0 || f->height <= 0) {
      set_err_(error, "decoded frame has invalid dimensions");
      return false;
    }
    if (out.num_frames == 0) {
      out.width  = f->width;
      out.height = f->height;
      const int64_t px = static_cast<int64_t>(out.width) * out.height;
      if (px > kMaxVideoPixelsPerFrame) {
        set_err_(error, "frame is larger than the decode cap");
        return false;
      }
    } else if (f->width != out.width || f->height != out.height) {
      // A mid-stream resolution change would make `rgb` ragged, and
      // every consumer here indexes it by a fixed plane size.
      set_err_(error, "the video changes resolution mid-stream");
      return false;
    }
    const int W = out.width, H = out.height;
    if (!sws || sw_w != W || sw_h != H || sw_fmt != f->format) {
      sws.reset(libs->swscale().api.get_context(
          W, H, static_cast<AVPixelFormat>(f->format),
          W, H, AV_PIX_FMT_GBRP, SWS_BILINEAR, nullptr, nullptr,
          nullptr));
      if (!sws) {
        set_err_(error, "sws_getContext failed");
        return false;
      }
      sw_w = W; sw_h = H; sw_fmt = f->format;
      libs->avutil().api.frame_unref(gbrp.get());
      gbrp->format = AV_PIX_FMT_GBRP;
      gbrp->width  = W;
      gbrp->height = H;
      const int rc = libs->avutil().api.frame_get_buffer(gbrp.get(), 32);
      if (rc < 0) {
        set_err_(error, "frame_get_buffer failed: " + av_err_(libs, rc));
        return false;
      }
    }
    if (keep != nullptr && !(*keep)(out.num_frames, out.fps)) {
      ++out.num_frames;   // decoded, not stored
      return true;
    }
    libs->swscale().api.scale(sws.get(), f->data, f->linesize, 0, H,
                              gbrp->data, gbrp->linesize);
    const size_t plane = static_cast<size_t>(3) * H * W;
    const size_t stored = keep != nullptr
                              ? out.kept.size()
                              : static_cast<size_t>(out.num_frames);
    out.rgb.resize(plane * (stored + 1));
    uint8_t* base = out.rgb.data() + plane * stored;
    if (keep != nullptr) { out.kept.push_back(out.num_frames); }
    const int src_plane_for_channel[3] = {2, 0, 1};   // GBRP -> R,G,B
    for (int c = 0; c < 3; ++c) {
      const int      sp    = src_plane_for_channel[c];
      const uint8_t* src   = gbrp->data[sp];
      const int      pitch = gbrp->linesize[sp];
      uint8_t*       dst   = base + static_cast<size_t>(c) * H * W;
      for (int y = 0; y < H; ++y) {
        std::memcpy(dst + static_cast<size_t>(y) * W,
                    src + static_cast<size_t>(y) * pitch,
                    static_cast<size_t>(W));
      }
    }
    ++out.num_frames;
    return true;
  };

  bool eof = false, stop = false;
  while (!eof && !stop) {
    int rc = libs->avformat().api.read_frame(in.fctx, pkt.get());
    if (rc < 0) {
      libs->avcodec().api.send_packet(cctx.get(), nullptr);   // flush
      eof = true;
    } else {
      if (pkt->stream_index != v_idx) {
        libs->avcodec().api.packet_unref(pkt.get());
        continue;
      }
      const int srp = libs->avcodec().api.send_packet(cctx.get(),
                                                      pkt.get());
      libs->avcodec().api.packet_unref(pkt.get());
      if (srp < 0 && srp != AVERROR(EAGAIN)) {
        set_err_(error, "send_packet failed: " + av_err_(libs, srp));
        return nullopt;
      }
    }
    while (true) {
      const int rrf = libs->avcodec().api.receive_frame(cctx.get(),
                                                        frame.get());
      if (rrf == AVERROR(EAGAIN) || rrf == AVERROR_EOF) { break; }
      if (rrf < 0) {
        set_err_(error, "receive_frame failed: " + av_err_(libs, rrf));
        return nullopt;
      }
      const bool ok = append_frame(frame.get());
      libs->avutil().api.frame_unref(frame.get());
      if (!ok) { return nullopt; }
      if (out.num_frames >= frame_cap) { stop = true; break; }
    }
  }
  out.cut_short = stop;
  if (out.num_frames == 0) {
    set_err_(error, "no frames decoded");
    return nullopt;
  }

  // The soundtrack, from the SAME file. A video reference conditions on
  // its own audio, so the two have to come out of one decode -- pairing
  // a clip with a separately-opened waveform is how they end up out of
  // sync.
  if (audio_sample_rate > 0 &&
      find_stream_(in.fctx, AVMEDIA_TYPE_AUDIO) >= 0) {
    string aerr;
    auto a = decode_audio_impl_(libs, &path, {}, audio_sample_rate, 2,
                                &aerr);
    if (a) {
      out.audio_channels    = a->channels;
      out.audio_sample_rate = a->sample_rate;
      out.pcm               = std::move(a->pcm);
    }
    // A soundtrack that fails to decode is NOT an error: the clip still
    // conditions on motion alone, which is a legitimate request.
  }
  return out;
}

// ---- ffmpeg's own timestamp arithmetic (libavutil/mathematics.c) ----

enum class Rnd { kZero = 0, kInf = 1, kDown = 2, kUp = 3, kNearInf = 5 };

int64_t
rescale_rnd_(int64_t a, int64_t b, int64_t c, Rnd rnd)
{
  if (c <= 0 || b < 0) { return INT64_MIN; }
  if (a < 0) {
    const int r = (int)rnd;
    return -rescale_rnd_(-std::max(a, -INT64_MAX), b, c,
                         (Rnd)(r ^ ((r >> 1) & 1)));
  }
  __int128 r = 0;
  if (rnd == Rnd::kNearInf) {
    r = c / 2;
  } else if (((int)rnd & 1) != 0) {
    r = c - 1;
  }
  return (int64_t)(((__int128)a * b + r) / c);
}

int64_t
rescale_q_rnd_(int64_t a, AVRational bq, AVRational cq, Rnd rnd)
{
  return rescale_rnd_(a, (int64_t)bq.num * cq.den, (int64_t)cq.num * bq.den,
                      rnd);
}

int64_t
rescale_q_(int64_t a, AVRational bq, AVRational cq)
{
  return rescale_q_rnd_(a, bq, cq, Rnd::kNearInf);
}

// av_rescale_delta: a timestamp kept contiguous with the last one where
// the rescale's rounding allows.
int64_t
rescale_delta_(AVRational in_tb, int64_t in_ts, AVRational fs_tb,
               int duration, int64_t* last, AVRational out_tb)
{
  if (*last == AV_NOPTS_VALUE || duration == 0 ||
      (int64_t)in_tb.num * out_tb.den <= (int64_t)out_tb.num * in_tb.den) {
    *last = rescale_q_(in_ts, in_tb, fs_tb) + duration;
    return rescale_q_(in_ts, in_tb, out_tb);
  }
  const int64_t a = rescale_q_rnd_(2 * in_ts - 1, in_tb, fs_tb, Rnd::kDown) >>
                    1;
  const int64_t b =
      (rescale_q_rnd_(2 * in_ts + 1, in_tb, fs_tb, Rnd::kUp) + 1) >> 1;
  if (*last < 2 * a - b || *last > 2 * b - a) {
    *last = rescale_q_(in_ts, in_tb, fs_tb) + duration;
    return rescale_q_(in_ts, in_tb, out_tb);
  }
  const int64_t t = std::min(std::max(*last, a), b);
  *last = t + duration;
  return rescale_q_(t, fs_tb, out_tb);
}

// av_display_rotation_get (libavutil/display.c).
double
display_rotation_(const int32_t m[9])
{
  auto fp = [](int32_t x) { return (double)x / (1 << 16); };
  const double s0 = std::hypot(fp(m[0]), fp(m[3]));
  const double s1 = std::hypot(fp(m[1]), fp(m[4]));
  if (s0 == 0.0 || s1 == 0.0) { return NAN; }
  return -(std::atan2(fp(m[1]) / s1, fp(m[0]) / s0) * 180.0 / M_PI);
}

// The filters `ffmpeg` puts ahead of a chain to turn a stream upright
// (fftools/ffmpeg_filter.c, its get_rotation from cmdutils.c), from its
// first frame's display matrix; empty when it is upright.
string
autorotate_chain_(const AVFrame* f)
{
  const int32_t* m = nullptr;
  for (int i = 0; i < f->nb_side_data; ++i) {
    const AVFrameSideData* sd = f->side_data[i];
    if (sd != nullptr && sd->type == AV_FRAME_DATA_DISPLAYMATRIX &&
        sd->size >= 9 * sizeof(int32_t)) {
      m = reinterpret_cast<const int32_t*>(sd->data);
      break;
    }
  }
  if (m == nullptr) { return {}; }
  double theta = -std::round(display_rotation_(m));
  theta -= 360.0 * std::floor(theta / 360.0 + 0.9 / 360.0);
  if (std::fabs(theta - 90.0) < 1.0) {
    return m[3] > 0 ? "transpose=cclock_flip" : "transpose=clock";
  }
  if (std::fabs(theta - 180.0) < 1.0) {
    string c;
    if (m[0] < 0) { c = "hflip"; }
    if (m[4] < 0) { c += c.empty() ? "vflip" : ",vflip"; }
    return c;
  }
  if (std::fabs(theta - 270.0) < 1.0) {
    return m[3] < 0 ? "transpose=clock_flip" : "transpose=cclock";
  }
  if (std::fabs(theta) > 1.0) {
    char b[64];
    std::snprintf(b, sizeof b, "rotate=%f*PI/180", theta);
    return b;
  }
  return m[4] < 0 ? "vflip" : "";
}

optional<DecodedVideo>
decode_video_filtered_impl_(const FFmpegLibraries* libs, const string& path,
                            double max_seconds, const string& chain,
                            int max_frames, string* error)
{
  if (!libs || !libs->valid()) {
    set_err_(error, "FFmpeg libraries unavailable");
    return nullopt;
  }
  OpenedInput in;
  if (!open_input_(libs, &path, {}, &in, error)) { return nullopt; }
  // The first video stream that is not cover art (ffmpeg's 0:V:0).
  int v_idx = -1;
  for (unsigned i = 0; i < in.fctx->nb_streams; ++i) {
    const AVStream* st = in.fctx->streams[i];
    if (st->codecpar->codec_type == AVMEDIA_TYPE_VIDEO &&
        (st->disposition & AV_DISPOSITION_ATTACHED_PIC) == 0) {
      v_idx = (int)i;
      break;
    }
  }
  if (v_idx < 0) {
    set_err_(error, "no video stream");
    return nullopt;
  }
  AVStream* vs = in.fctx->streams[v_idx];
  CctxPtr cctx = open_decoder_(libs, vs, error);
  if (!cctx) { return nullopt; }
  DecodedVideo out;
  const AVRational fr = (vs->avg_frame_rate.num > 0 &&
                         vs->avg_frame_rate.den > 0)
                            ? vs->avg_frame_rate
                            : vs->r_frame_rate;
  if (fr.num <= 0 || fr.den <= 0) {
    set_err_(error, "the container reports no frame rate");
    return nullopt;
  }
  out.fps = (double)fr.num / (double)fr.den;
  const AVRational tb = vs->time_base;
  // ffmpeg shifts a file's timestamps to start at 0 (its input's
  // start_time), and -t cuts at that much from there.
  const int64_t start =
      in.fctx->start_time != AV_NOPTS_VALUE
          ? (int64_t)((double)in.fctx->start_time * tb.den /
                      ((double)AV_TIME_BASE * tb.num))
          : (vs->start_time != AV_NOPTS_VALUE ? vs->start_time : 0);
  // -t is a `trim` of that long from the stream's FIRST frame, ahead
  // of the chain (and behind the autorotation).
  const double cut = max_seconds > 0.0 ? max_seconds * tb.den / tb.num
                                       : -1.0;
  int64_t first = AV_NOPTS_VALUE;
  PktPtr pkt(libs->avcodec().api.packet_alloc(), PktDeleter{libs});
  FramePtr frame(libs->avutil().api.frame_alloc(), FrameDeleter{libs});
  FramePtr got(libs->avutil().api.frame_alloc(), FrameDeleter{libs});
  if (!pkt || !frame || !got) {
    set_err_(error, "packet/frame alloc failed");
    return nullopt;
  }
  AvFilterGraph graph;
  bool done = false;
  bool past_cut = false;
  auto take = [&](const AVFrame* f) -> bool {
    const int W = f->width, H = f->height;
    if (out.num_frames == 0) {
      out.width = W;
      out.height = H;
    } else if (W != out.width || H != out.height) {
      set_err_(error, "the chain's frames change size");
      return false;
    }
    const size_t plane = (size_t)3 * H * W;
    out.rgb.resize(plane * (size_t)(out.num_frames + 1));
    uint8_t* base = out.rgb.data() + plane * (size_t)out.num_frames;
    for (int y = 0; y < H; ++y) {
      const uint8_t* row = f->data[0] + (size_t)y * f->linesize[0];
      for (int x = 0; x < W; ++x) {
        for (int c = 0; c < 3; ++c) {
          base[(size_t)c * H * W + (size_t)y * W + x] = row[3 * x + c];
        }
      }
    }
    ++out.num_frames;
    if (max_frames > 0 && out.num_frames >= max_frames) { done = true; }
    return true;
  };
  auto drain = [&]() -> bool {
    while (!done) {
      string perr;
      const AvFilterGraph::Pull p = graph.pull(got.get(), &perr);
      if (p == AvFilterGraph::Pull::kAgain ||
          p == AvFilterGraph::Pull::kEof) {
        return true;
      }
      if (p == AvFilterGraph::Pull::kError) {
        set_err_(error, perr);
        return false;
      }
      if (!take(got.get())) { return false; }
    }
    return true;
  };
  auto feed = [&](AVFrame* f) -> bool {
    int64_t pts = f->best_effort_timestamp != AV_NOPTS_VALUE
                      ? f->best_effort_timestamp
                      : f->pts;
    if (pts == AV_NOPTS_VALUE) { pts = 0; }
    pts -= start;
    if (first == AV_NOPTS_VALUE) { first = pts; }
    if (cut >= 0.0 && (double)(pts - first) >= cut) {         // past -t
      past_cut = true;
      return true;
    }
    if (!graph.is_open()) {
      AvFilterGraph::VideoIn vin;
      vin.width = f->width;
      vin.height = f->height;
      vin.pix_fmt = f->format;
      vin.frame_rate = fr;
      vin.time_base = tb;
      vin.out_pix_fmt = AV_PIX_FMT_RGB24;
      const string rot = autorotate_chain_(f);
      const string full =
          rot.empty() ? chain : (chain.empty() ? rot : rot + "," + chain);
      string gerr;
      if (!graph.open(libs, vin, full, &gerr)) {
        set_err_(error, gerr);
        return false;
      }
    }
    f->pts = pts;
    string perr;
    if (!graph.push(f, &perr)) {
      set_err_(error, perr);
      return false;
    }
    return drain();
  };
  bool eof = false;
  while (!eof && !done) {
    const int rc = past_cut ? AVERROR_EOF
                            : libs->avformat().api.read_frame(in.fctx,
                                                              pkt.get());
    if (rc < 0) {
      libs->avcodec().api.send_packet(cctx.get(), nullptr);
      eof = true;
    } else {
      if (pkt->stream_index != v_idx) {
        libs->avcodec().api.packet_unref(pkt.get());
        continue;
      }
      const int srp = libs->avcodec().api.send_packet(cctx.get(), pkt.get());
      libs->avcodec().api.packet_unref(pkt.get());
      if (srp < 0 && srp != AVERROR(EAGAIN)) {
        set_err_(error, "send_packet failed: " + av_err_(libs, srp));
        return nullopt;
      }
    }
    while (!done) {
      const int rrf = libs->avcodec().api.receive_frame(cctx.get(),
                                                        frame.get());
      if (rrf == AVERROR(EAGAIN) || rrf == AVERROR_EOF) { break; }
      if (rrf < 0) {
        set_err_(error, "receive_frame failed: " + av_err_(libs, rrf));
        return nullopt;
      }
      const bool ok = feed(frame.get());
      libs->avutil().api.frame_unref(frame.get());
      if (!ok) { return nullopt; }
    }
  }
  if (graph.is_open() && !done) {
    string perr;
    if (!graph.push(nullptr, &perr) || !drain()) {
      if (!perr.empty()) { set_err_(error, perr); }
      return nullopt;
    }
  }
  if (out.num_frames == 0) {
    set_err_(error, "no frames came through the chain");
    return nullopt;
  }
  return out;
}

optional<DecodedAudio>
decode_audio_filtered_impl_(const FFmpegLibraries* libs, const string& path,
                            double max_seconds, const string& chain,
                            int out_rate, int out_channels, string* error)
{
  if (!libs || !libs->valid()) {
    set_err_(error, "FFmpeg libraries unavailable");
    return nullopt;
  }
  OpenedInput in;
  if (!open_input_(libs, &path, {}, &in, error)) { return nullopt; }
  const int a_idx = find_stream_(in.fctx, AVMEDIA_TYPE_AUDIO);
  if (a_idx < 0) {
    set_err_(error, "no audio stream");
    return nullopt;
  }
  AVStream* as = in.fctx->streams[a_idx];
  CctxPtr cctx = open_decoder_(libs, as, error);
  if (!cctx) { return nullopt; }
  const AVRational stb = as->time_base;
  // ffmpeg's input offset: the file's start time, rescaled into each
  // packet's time base (fftools/ffmpeg_demux.c).
  const int64_t offset =
      in.fctx->start_time != AV_NOPTS_VALUE
          ? rescale_q_(in.fctx->start_time, AVRational{1, AV_TIME_BASE}, stb)
          : 0;
  PktPtr pkt(libs->avcodec().api.packet_alloc(), PktDeleter{libs});
  FramePtr frame(libs->avutil().api.frame_alloc(), FrameDeleter{libs});
  FramePtr got(libs->avutil().api.frame_alloc(), FrameDeleter{libs});
  if (!pkt || !frame || !got) {
    set_err_(error, "packet/frame alloc failed");
    return nullopt;
  }
  DecodedAudio out;
  out.channels = out_channels;
  std::vector<float> inter;          // interleaved, as the sink gives it
  AvFilterGraph graph;
  // The decoder's timestamp bookkeeping (fftools/ffmpeg_dec.c's
  // audio_ts_process, one sample rate): a frame's pts kept contiguous
  // with the last where rounding allows, then in 1 / sample_rate.
  AVRational tb{1, 1};
  int last_rate = 0;
  int64_t last_pts = AV_NOPTS_VALUE, last_dur = 0;
  int64_t delta = AV_NOPTS_VALUE;
  int64_t first = AV_NOPTS_VALUE;
  bool past_cut = false;
  auto drain = [&]() -> bool {
    for (;;) {
      string perr;
      const AvFilterGraph::Pull p = graph.pull(got.get(), &perr);
      if (p == AvFilterGraph::Pull::kAgain ||
          p == AvFilterGraph::Pull::kEof) {
        return true;
      }
      if (p == AvFilterGraph::Pull::kError) {
        set_err_(error, perr);
        return false;
      }
      const size_t n = (size_t)got->nb_samples * out_channels;
      const float* d = reinterpret_cast<const float*>(got->data[0]);
      inter.insert(inter.end(), d, d + n);
    }
  };
  auto feed = [&](AVFrame* f) -> bool {
    const int sr = f->sample_rate;
    if (sr <= 0) { return true; }
    if (sr != last_rate) {
      const int prev = tb.den;
      const int64_t g = std::gcd((int64_t)prev, (int64_t)sr);
      AVRational nt{1, (int)(prev / g * sr)};
      if (stb.num == 1 && stb.den > nt.den && stb.den % nt.den == 0) {
        nt = stb;
      }
      if (last_pts != AV_NOPTS_VALUE) {
        last_pts = rescale_q_(last_pts, tb, nt);
      }
      last_dur = rescale_q_(last_dur, tb, nt);
      tb = nt;
      last_rate = sr;
    }
    const AVRational tbf{1, sr};
    const int64_t pred =
        last_pts == AV_NOPTS_VALUE ? 0 : last_pts + last_dur;
    int64_t pts = f->pts;
    AVRational ftb = stb;
    if (pts == AV_NOPTS_VALUE) {
      pts = pred;
      ftb = tb;
    } else {
      pts -= offset;
      if (last_pts != AV_NOPTS_VALUE &&
          pts > rescale_q_rnd_(pred, tb, ftb, Rnd::kUp)) {
        delta = AV_NOPTS_VALUE;      // a gap: start the rounding over
      }
    }
    pts = rescale_delta_(ftb, pts, tb, f->nb_samples, &delta, tb);
    last_pts = pts;
    last_dur = rescale_q_(f->nb_samples, tbf, tb);
    pts = rescale_q_(pts, tb, tbf);
    // -t: an `atrim` of that long from the first sample, ahead of the
    // chain. A frame starting at or past its end is one atrim drops --
    // and once it has, its graph refuses more -- so it is not fed, and
    // reading stops.
    if (first == AV_NOPTS_VALUE) { first = pts; }
    if (max_seconds > 0.0 &&
        (double)(pts - first) >= max_seconds * sr) {
      past_cut = true;
      return true;
    }
    if (!graph.is_open()) {
      AvFilterGraph::AudioIn ain;
      ain.sample_rate = sr;
      ain.channels = f->ch_layout.nb_channels;
      ain.sample_fmt = f->format;
      ain.mask = f->ch_layout.order == AV_CHANNEL_ORDER_NATIVE
                     ? f->ch_layout.u.mask
                     : 0;
      ain.out_sample_rate = out_rate;
      ain.out_channels = out_channels;
      ain.out_sample_fmt = AV_SAMPLE_FMT_FLT;
      string full;
      if (max_seconds > 0.0) {
        // (A duration STRING: a bare number would read as seconds --
        // ffmpeg sets the same option as an integer of microseconds.)
        full = "atrim=durationi=" +
               std::to_string((long long)std::llround(max_seconds * 1e6)) +
               "us";
      }
      if (!chain.empty()) { full += (full.empty() ? "" : ",") + chain; }
      string gerr;
      if (!graph.open(libs, ain, full, &gerr)) {
        set_err_(error, gerr);
        return false;
      }
    }
    f->pts = pts;
    string perr;
    if (!graph.push(f, &perr)) {
      set_err_(error, perr);
      return false;
    }
    return drain();
  };
  bool eof = false;
  while (!eof) {
    const int rc = past_cut ? AVERROR_EOF
                            : libs->avformat().api.read_frame(in.fctx,
                                                              pkt.get());
    if (rc < 0) {
      libs->avcodec().api.send_packet(cctx.get(), nullptr);
      eof = true;
    } else {
      if (pkt->stream_index != a_idx) {
        libs->avcodec().api.packet_unref(pkt.get());
        continue;
      }
      const int srp = libs->avcodec().api.send_packet(cctx.get(), pkt.get());
      libs->avcodec().api.packet_unref(pkt.get());
      if (srp < 0 && srp != AVERROR(EAGAIN) && srp != AVERROR_INVALIDDATA) {
        set_err_(error, "send_packet failed: " + av_err_(libs, srp));
        return nullopt;
      }
    }
    for (;;) {
      const int rrf = libs->avcodec().api.receive_frame(cctx.get(),
                                                        frame.get());
      if (rrf == AVERROR(EAGAIN) || rrf == AVERROR_EOF) { break; }
      if (rrf < 0) {
        set_err_(error, "receive_frame failed: " + av_err_(libs, rrf));
        return nullopt;
      }
      const bool ok = feed(frame.get());
      libs->avutil().api.frame_unref(frame.get());
      if (!ok) { return nullopt; }
    }
  }
  if (graph.is_open()) {
    string perr;
    if (!graph.push(nullptr, &perr) || !drain()) {
      if (!perr.empty()) { set_err_(error, perr); }
      return nullopt;
    }
  }
  const size_t S = inter.size() / (size_t)out_channels;
  if (S == 0) {
    set_err_(error, "no audio samples came through the chain");
    return nullopt;
  }
  out.sample_rate = out_rate;
  out.pcm.resize(inter.size());
  for (size_t i = 0; i < S; ++i) {
    for (int c = 0; c < out_channels; ++c) {
      out.pcm[(size_t)c * S + i] = inter[i * (size_t)out_channels + c];
    }
  }
  return out;
}

bool
video_display_size_impl_(const FFmpegLibraries* libs, const string& path,
                         int* width, int* height, string* error)
{
  if (!libs || !libs->valid()) {
    set_err_(error, "FFmpeg libraries unavailable");
    return false;
  }
  OpenedInput in;
  if (!open_input_(libs, &path, {}, &in, error)) { return false; }
  for (unsigned i = 0; i < in.fctx->nb_streams; ++i) {
    const AVStream* st = in.fctx->streams[i];
    const AVCodecParameters* cp = st->codecpar;
    if (cp->codec_type != AVMEDIA_TYPE_VIDEO ||
        (st->disposition & AV_DISPOSITION_ATTACHED_PIC) != 0) {
      continue;
    }
    int w = cp->width, h = cp->height;
    if (w <= 0 || h <= 0) { break; }
    // `ffmpeg -i`'s report: the SAR (the stream's, else the codec's)...
    AVRational sar = st->sample_aspect_ratio.num > 0
                         ? st->sample_aspect_ratio
                         : cp->sample_aspect_ratio;
    if (sar.num > 0 && sar.den > 0) {
      // Python's round(): half to even.
      w = (int)std::nearbyint((double)w * sar.num / sar.den);
    }
    // ...and the display matrix's rotation.
    for (int k = 0; k < cp->nb_coded_side_data; ++k) {
      const AVPacketSideData& sd = cp->coded_side_data[k];
      if (sd.type == AV_PKT_DATA_DISPLAYMATRIX &&
          sd.size >= 9 * sizeof(int32_t)) {
        const double rot =
            display_rotation_(reinterpret_cast<const int32_t*>(sd.data));
        if (std::isfinite(rot) &&
            ((long long)std::nearbyint(rot)) % 180 != 0) {
          std::swap(w, h);
        }
        break;
      }
    }
    *width = w;
    *height = h;
    return true;
  }
  set_err_(error, "cannot find the video size of " + path);
  return false;
}

}  // namespace

optional<DecodedVideo>
decode_video_filtered(const FFmpegLibraries* libs, const string& path,
                      double max_seconds, const string& chain,
                      int max_frames, string* error)
{
  return decode_video_filtered_impl_(libs, path, max_seconds, chain,
                                     max_frames, error);
}

optional<DecodedAudio>
decode_audio_filtered(const FFmpegLibraries* libs, const string& path,
                      double max_seconds, const string& chain, int out_rate,
                      int out_channels, string* error)
{
  return decode_audio_filtered_impl_(libs, path, max_seconds, chain,
                                     out_rate, out_channels, error);
}

bool
video_display_size(const FFmpegLibraries* libs, const string& path,
                   int* width, int* height, string* error)
{
  return video_display_size_impl_(libs, path, width, height, error);
}

string_view
media_kind_name(MediaKind k) noexcept
{
  switch (k) {
    case MediaKind::Image: return "image";
    case MediaKind::Video: return "video";
    case MediaKind::Audio: return "audio";
    case MediaKind::Unknown: break;
  }
  return "unknown";
}

optional<MediaProbe>
probe_media_file(const FFmpegLibraries* libs, const string& path,
                 string* error)
{
  if (!libs || !libs->valid()) {
    set_err_(error, "FFmpeg libraries unavailable");
    return nullopt;
  }
  OpenedInput in;
  if (!open_input_(libs, &path, {}, &in, error)) { return nullopt; }

  MediaProbe p;
  const int v_idx = find_stream_(in.fctx, AVMEDIA_TYPE_VIDEO);
  const int a_idx = find_stream_(in.fctx, AVMEDIA_TYPE_AUDIO);
  p.has_video = v_idx >= 0;
  p.has_audio = a_idx >= 0;
  if (in.fctx->duration > 0) {
    p.duration_seconds = (double)in.fctx->duration / (double)AV_TIME_BASE;
  }
  if (v_idx >= 0) {
    const AVStream* vs = in.fctx->streams[v_idx];
    p.width  = vs->codecpar->width;
    p.height = vs->codecpar->height;
    p.nb_frames = (long long)vs->nb_frames;
    const AVRational fr = (vs->avg_frame_rate.num > 0 &&
                           vs->avg_frame_rate.den > 0)
                              ? vs->avg_frame_rate
                              : vs->r_frame_rate;
    if (fr.num > 0 && fr.den > 0) {
      p.fps = (double)fr.num / (double)fr.den;
    }
  }

  // A still image IS a one-frame video stream to FFmpeg, so the question
  // is never "is there video" but "does it move". Three signals, in
  // order of how much they can be trusted:
  //
  //   1. The DEMUXER. FFmpeg routes stills through dedicated image
  //      demuxers -- `image2`, `png_pipe`, `jpeg_pipe`, `webp_pipe`,
  //      ... -- and picking one is a statement about the file, not a
  //      guess from its name: it comes from probing the bytes.
  //   2. nb_frames == 1. A container that counted its frames and got 1.
  //   3. No rate and no duration. What is left when the container says
  //      nothing at all, which is the case for a raw single frame.
  //
  // The `_pipe` demuxers are the interesting case: they also serve
  // ANIMATED webp/gif, so the demuxer alone would call a short animation
  // a still. It is therefore only decisive when the frame count agrees
  // -- 0 (not counted) or 1 -- and a demuxer that reports 12 frames wins
  // over its own name.
  if (v_idx >= 0) {
    const char* fmt = (in.fctx->iformat && in.fctx->iformat->name)
                          ? in.fctx->iformat->name : "";
    const string fname(fmt);
    const bool image_demuxer =
        fname == "image2" || fname == "image2pipe" ||
        (fname.size() > 5 &&
         fname.compare(fname.size() - 5, 5, "_pipe") == 0);
    const bool says_one   = p.nb_frames == 1;
    const bool says_none  = p.nb_frames <= 0 && p.duration_seconds <= 0.0;
    p.kind = ((image_demuxer && p.nb_frames <= 1) || says_one || says_none)
                 ? MediaKind::Image
                 : MediaKind::Video;
    // A still with a soundtrack is not a thing; if the container really
    // carries audio, believe the audio and call it a video.
    if (p.kind == MediaKind::Image && p.has_audio) {
      p.kind = MediaKind::Video;
    }
  } else if (a_idx >= 0) {
    p.kind = MediaKind::Audio;
  }
  return p;
}

optional<DecodedImage>
decode_image_file(const FFmpegLibraries* libs,
                  const string&          path,
                  string*                error)
{
  return decode_image_impl_(libs, &path, {}, error);
}

optional<DecodedImage>
decode_image_bytes(const FFmpegLibraries*  libs,
                   span<const uint8_t>     bytes,
                   string*                 error)
{
  return decode_image_impl_(libs, nullptr, bytes, error);
}

optional<DecodedAudio>
decode_audio_file(const FFmpegLibraries* libs,
                  const string&          path,
                  int                    target_sample_rate,
                  string*                error,
                  int                    channels)
{
  return decode_audio_impl_(libs, &path, {}, target_sample_rate,
                            channels, error);
}

optional<DecodedAudio>
decode_audio_bytes(const FFmpegLibraries*  libs,
                   span<const uint8_t>     bytes,
                   int                     target_sample_rate,
                   string*                 error,
                   int                     channels)
{
  return decode_audio_impl_(libs, nullptr, bytes, target_sample_rate,
                            channels, error);
}

bool
resample_pcm(const FFmpegLibraries* libs, const float* pcm, int channels,
             int samples, int in_sample_rate, int out_sample_rate,
             int out_channels, vector<float>* out, int* out_samples,
             string* error)
{
  if (libs == nullptr || !libs->valid() || pcm == nullptr || out == nullptr) {
    set_err_(error, "resample_pcm: null argument");
    return false;
  }
  if (channels < 1 || channels > 2 || out_channels < 1 || out_channels > 2) {
    set_err_(error, "resample_pcm: mono or stereo only");
    return false;
  }
  if (samples <= 0 || in_sample_rate <= 0 || out_sample_rate <= 0) {
    set_err_(error, "resample_pcm: needs positive geometry");
    return false;
  }
  if (static_cast<size_t>(samples) / max(1, in_sample_rate) >
      kMaxAudioSeconds) {
    set_err_(error, "resample_pcm: longer than the "
             + to_string(kMaxAudioSeconds) + " s cap");
    return false;
  }

  AVChannelLayout in_layout = AV_CHANNEL_LAYOUT_MONO;
  if (channels == 2) {
    const AVChannelLayout stereo = AV_CHANNEL_LAYOUT_STEREO;
    in_layout = stereo;
  }
  AVChannelLayout out_layout = AV_CHANNEL_LAYOUT_MONO;
  if (out_channels == 2) {
    const AVChannelLayout stereo = AV_CHANNEL_LAYOUT_STEREO;
    out_layout = stereo;
  }
  // PLANAR both ways, which is what makes this a pointer hand-off: the
  // caller's planes go in as they are and the result needs no
  // de-interleave afterwards.
  SwrContext* sw = nullptr;
  int rc = libs->swresample().api.alloc_set_opts2(
      &sw,
      &out_layout, AV_SAMPLE_FMT_FLTP, out_sample_rate,
      &in_layout,  AV_SAMPLE_FMT_FLTP, in_sample_rate,
      0, nullptr);
  if (rc < 0 || sw == nullptr) {
    set_err_(error, "swr_alloc_set_opts2 failed");
    return false;
  }
  SwrPtr swr(sw, SwrDeleter{libs});
  rc = libs->swresample().api.init(sw);
  if (rc < 0) {
    set_err_(error, "swr_init failed: " + av_err_(libs, rc));
    return false;
  }

  // Ceiling plus the resampler's own delay, which it gives back on the
  // flush pass below. Slack rather than an exact count: a short read is
  // a truncated soundtrack and nothing reports it.
  const int64_t cap =
      (static_cast<int64_t>(samples) * out_sample_rate) / in_sample_rate
      + 1024;
  vector<float> buf(static_cast<size_t>(out_channels)
                    * static_cast<size_t>(cap), 0.0f);
  const uint8_t* src[2] = {
      reinterpret_cast<const uint8_t*>(pcm),
      reinterpret_cast<const uint8_t*>(pcm + static_cast<size_t>(samples))};
  uint8_t* dst[2] = {
      reinterpret_cast<uint8_t*>(buf.data()),
      reinterpret_cast<uint8_t*>(buf.data() + static_cast<size_t>(cap))};
  int n = libs->swresample().api.convert(swr.get(), dst,
                                         static_cast<int>(cap), src, samples);
  if (n < 0) {
    set_err_(error, "swr_convert failed: " + av_err_(libs, n));
    return false;
  }
  // Drain the filter's tail. Without it a short clip loses its last
  // few milliseconds, which is inaudible and still shortens the latent
  // count a model was told to expect.
  if (n < cap) {
    uint8_t* tail[2] = {dst[0] + static_cast<size_t>(n) * sizeof(float),
                        dst[1] + static_cast<size_t>(n) * sizeof(float)};
    const int m = libs->swresample().api.convert(
        swr.get(), tail, static_cast<int>(cap - n), nullptr, 0);
    if (m > 0) { n += m; }
  }
  if (n <= 0) {
    set_err_(error, "resample_pcm: the conversion produced nothing");
    return false;
  }

  // Compact: plane 1 was written at `cap`, and the planes have to end up
  // adjacent at the LENGTH that came back.
  out->assign(static_cast<size_t>(out_channels) * static_cast<size_t>(n),
              0.0f);
  for (int c = 0; c < out_channels; ++c) {
    const float* p = buf.data() + static_cast<size_t>(c)
                                    * static_cast<size_t>(cap);
    copy(p, p + n, out->data() + static_cast<size_t>(c)
                                     * static_cast<size_t>(n));
  }
  if (out_samples != nullptr) { *out_samples = n; }
  return true;
}

optional<DecodedVideo>
decode_video_file(const FFmpegLibraries* libs,
                  const string&          path,
                  double                 max_seconds,
                  int                    audio_sample_rate,
                  string*                error)
{
  return decode_video_impl_(libs, path, max_seconds, audio_sample_rate,
                            error);
}

optional<DecodedVideo>
decode_video_frames(const FFmpegLibraries* libs, const string& path,
                    double max_seconds, int audio_sample_rate,
                    const std::function<bool(int, double)>& keep,
                    string* error)
{
  return decode_video_impl_(libs, path, max_seconds, audio_sample_rate,
                            error, &keep);
}

}
