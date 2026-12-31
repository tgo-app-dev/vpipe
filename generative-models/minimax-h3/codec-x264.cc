#include "generative-models/minimax-h3/codec-x264.h"

#include "common/ffmpeg-libraries.h"
#include "generative-models/minimax-h3/codec-h264-reader.h"

#include <algorithm>
#include <cstring>
#include <string>

extern "C" {
#include <libswscale/swscale.h>
}

namespace vpipe {
namespace genai {
namespace codecopsd {

namespace {

bool
fail_(std::string* err, std::string m)
{
  if (err != nullptr) { *err = std::move(m); }
  return false;
}

std::string
av_err_(const FFmpegLibraries& libs, int rc)
{
  char b[128] = {};
  libs.avutil().api.strerror(rc, b, sizeof b);
  return b;
}

}  // namespace

bool
x264_available(const FFmpegLibraries& libs)
{
  if (!libs.valid()) { return false; }
  return libs.avcodec().api.find_encoder_by_name("libx264") != nullptr;
}

bool
rgb_to_yuv444(const FFmpegLibraries& libs, const std::uint8_t* rgb,
              int frames, int h, int w, std::vector<std::uint8_t>* yuv,
              std::string* err)
{
  if (!libs.valid()) { return fail_(err, "codec pruning: FFmpeg not loaded"); }
  const auto& sws = libs.swscale().api;
  // As the ffmpeg command line's auto-inserted scaler: bicubic, the
  // default (BT.601) matrix, full-range RGB to limited-range YUV.
  SwsContext* s = sws.get_context(w, h, AV_PIX_FMT_RGB24, w, h,
                                  AV_PIX_FMT_YUV444P, SWS_BICUBIC, nullptr,
                                  nullptr, nullptr);
  if (s == nullptr) { return fail_(err, "codec pruning: sws_getContext failed"); }
  const std::size_t plane = (std::size_t)h * w;
  yuv->assign((std::size_t)frames * 3 * plane, 0);
  for (int f = 0; f < frames; ++f) {
    const std::uint8_t* src[4] = {rgb + (std::size_t)f * plane * 3, nullptr,
                                  nullptr, nullptr};
    const int src_stride[4] = {w * 3, 0, 0, 0};
    std::uint8_t* base = yuv->data() + (std::size_t)f * 3 * plane;
    std::uint8_t* dst[4] = {base, base + plane, base + 2 * plane, nullptr};
    const int dst_stride[4] = {w, w, w, 0};
    if (sws.scale(s, src, src_stride, 0, h, dst, dst_stride) != h) {
      sws.free_context(s);
      return fail_(err, "codec pruning: sws_scale failed");
    }
  }
  sws.free_context(s);
  return true;
}

bool
encode_x264(const FFmpegLibraries& libs, const std::uint8_t* rgb, int frames,
            int h, int w, Kind kind, std::vector<std::uint8_t>* annexb,
            std::string* err)
{
  if (!x264_available(libs)) {
    return fail_(err, "codec pruning: the loaded FFmpeg has no libx264");
  }
  std::vector<std::uint8_t> yuv;
  if (!rgb_to_yuv444(libs, rgb, frames, h, w, &yuv, err)) { return false; }
  const auto& av = libs.avcodec().api;
  const auto& util = libs.avutil().api;
  const AVCodec* codec = av.find_encoder_by_name("libx264");
  AVCodecContext* c = av.alloc_context3(codec);
  if (c == nullptr) { return fail_(err, "codec pruning: no codec context"); }
  const Settings cfg = settings_for(kind);
  c->width = w;
  c->height = h;
  c->pix_fmt = AV_PIX_FMT_YUV444P;
  c->time_base = AVRational{1, kEncodeFps};
  c->framerate = AVRational{kEncodeFps, 1};
  c->gop_size = cfg.gop;
  c->thread_count = x264_threads(h);
  AVDictionary* opts = nullptr;
  util.dict_set(&opts, "preset", cfg.preset, 0);
  util.dict_set(&opts, "crf", std::to_string(cfg.crf).c_str(), 0);
  const std::string params = "keyint=" + std::to_string(cfg.gop) +
                             ":min-keyint=" + std::to_string(cfg.gop) + ":" +
                             kX264Params;
  util.dict_set(&opts, "x264-params", params.c_str(), 0);
  int rc = av.open2(c, codec, &opts);
  util.dict_free(&opts);
  if (rc < 0) {
    av.free_context(&c);
    return fail_(err, "codec pruning: libx264 refused to open: " +
                          av_err_(libs, rc));
  }
  AVFrame* fr = util.frame_alloc();
  AVPacket* pkt = av.packet_alloc();
  annexb->clear();
  bool ok = fr != nullptr && pkt != nullptr;
  auto drain = [&]() {
    for (;;) {
      const int r = av.receive_packet(c, pkt);
      if (r == AVERROR(EAGAIN) || r == AVERROR_EOF) { return true; }
      if (r < 0) {
        fail_(err, "codec pruning: libx264 failed: " + av_err_(libs, r));
        return false;
      }
      annexb->insert(annexb->end(), pkt->data, pkt->data + pkt->size);
      av.packet_unref(pkt);
    }
  };
  const std::size_t plane = (std::size_t)h * w;
  for (int f = 0; f < frames && ok; ++f) {
    fr->format = AV_PIX_FMT_YUV444P;
    fr->width = w;
    fr->height = h;
    if (util.frame_get_buffer(fr, 0) < 0) {
      ok = fail_(err, "codec pruning: no frame buffer");
      break;
    }
    const std::uint8_t* base = yuv.data() + (std::size_t)f * 3 * plane;
    for (int p = 0; p < 3; ++p) {
      for (int y = 0; y < h; ++y) {
        std::memcpy(fr->data[p] + (std::size_t)y * fr->linesize[p],
                    base + p * plane + (std::size_t)y * w, (std::size_t)w);
      }
    }
    fr->pts = f;
    rc = av.send_frame(c, fr);
    util.frame_unref(fr);
    if (rc < 0) {
      ok = fail_(err, "codec pruning: libx264 failed: " + av_err_(libs, rc));
      break;
    }
    ok = drain();
  }
  if (ok) {
    rc = av.send_frame(c, nullptr);
    ok = rc >= 0 ? drain()
                 : fail_(err, "codec pruning: libx264 failed: " +
                                  av_err_(libs, rc));
  }
  av.packet_free(&pkt);
  util.frame_free(&fr);
  av.free_context(&c);
  return ok;
}

bool
exact_signals(const FFmpegLibraries& libs, const std::uint8_t* rgb,
              int frames, int h, int w, Kind kind, MacroblockSignals* out,
              std::string* err)
{
  std::vector<std::uint8_t> bs;
  if (!encode_x264(libs, rgb, frames, h, w, kind, &bs, err)) { return false; }
  return read_h264(bs.data(), bs.size(), frames, h, w, out, err);
}

std::size_t
exact_scratch_bytes(int frames, int h, int w)
{
  const std::size_t px = (std::size_t)h * w;
  const std::size_t f = (std::size_t)std::max(frames, 1);
  const std::size_t threads = (std::size_t)x264_threads(h);
  // MEASURED (heap peaks, 7 goldens): ~14-27 bytes a pixel and ~1 MiB
  // of each frame thread's own -- x264 keeps a frame set a thread, even
  // for a one-frame picture -- beside the clip's yuv444p and the stream.
  return f * px * 3 + threads * (px * 20 + (std::size_t(1) << 20)) +
         f * px / 4;
}

}  // namespace codecopsd
}  // namespace genai
}  // namespace vpipe
