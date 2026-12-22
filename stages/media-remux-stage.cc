#include "stages/media-remux-stage.h"

#include "common/ffmpeg-libraries.h"
#include "common/flex-data.h"
#include "common/vpipe-format.h"
#include "interfaces/session-context-intf.h"
#include "interfaces/session-services-intf.h"
#include "pipeline/runtime-context.h"

#include <cstdint>
#include <filesystem>
#include <string>
#include <system_error>
#include <vector>

namespace vpipe {

using std::string;
using std::vector;

namespace {

const PortSpec kOports[] = {
  {.name = "summary",
   .doc  = "FlexData: each source stream -- index, kind, codec -- and "
           "whether it was copied; `text` a report",
   .type = &typeid(FlexDataPayload), .clock_group = 0},
};

constexpr ConfigKey kAttrs[] = {
  {.key = "src_path", .type = ConfigType::String,
   .doc = "the file to read (any container FFmpeg demuxes)",
   .def_str = ""},
  {.key = "dst_path", .type = ConfigType::String,
   .doc = "the file to write; replaced if it is there", .def_str = ""},
  {.key = "format", .type = ConfigType::String,
   .doc = "the output muxer's name: mov (QuickTime, the default), mp4, "
          "matroska ...", .def_str = "mov"},
  {.key = "on_read_error", .type = ConfigType::String,
   .doc = "a read error before the source's end: keep (what was read is "
          "written, the summary's `complete` false) or fail (nothing "
          "written: a host that would import a cut file). Only these two "
          "are accepted -- anything else, an empty string too, fails the "
          "config: leave the key out for keep",
   .def_str = "keep"},
};

const StageSpec kSpec = {
  .type_name = "media-remux",
  .doc       = "One-shot: a media file's video and audio streams copied, "
               "packets unchanged, into another container (mov by "
               "default) -- nothing decoded or encoded. Streams the "
               "output's muxer refuses are left out and said.",
  .display_name = "Media Remux",
  .category  = StageCategory::Visual,
  .iports    = {},
  .oports    = kOports,
  .attrs     = kAttrs,
};

// FFmpeg's message for an error code.
string
av_message(const FFmpegLibraries& ff, int code)
{
  char buf[256] = {};
  ff.avutil().api.strerror(code, buf, sizeof buf);
  return buf;
}

// The contexts a remux holds, freed however it ends (an error throws).
// `partial` is the file being written -- named once it is opened, so a
// refusal before then deletes nothing -- renamed over dst_path only once
// whole: a dst_path already there survives any failure.
struct Contexts {
  const FFmpegLibraries* ff = nullptr;
  AVFormatContext*       in = nullptr;
  AVFormatContext*       out = nullptr;
  AVPacket*              pkt = nullptr;
  string                 partial;

  ~Contexts()
  {
    if (pkt) { ff->avcodec().api.packet_free(&pkt); }
    if (out) {
      if (out->pb) { ff->avformat().api.avio_closep(&out->pb); }
      ff->avformat().api.free_context(out);
    }
    if (in) { ff->avformat().api.close_input(&in); }
    if (!partial.empty()) {
      std::error_code ec;
      std::filesystem::remove(partial, ec);
    }
  }
};

const char*
kind_of(AVMediaType t)
{
  switch (t) {
    case AVMEDIA_TYPE_VIDEO: return "video";
    case AVMEDIA_TYPE_AUDIO: return "audio";
    default: return "other";
  }
}

}  // namespace

MediaRemuxStage::MediaRemuxStage(const SessionContextIntf* s,
                                 string                    id,
                                 vector<InEdge>            iports,
                                 FlexData                  config)
  : TypedStage<MediaRemuxStage>(s, std::move(id), std::move(iports),
                                std::move(config))
{
  _src_path = attr_str("src_path");
  _dst_path = attr_str("dst_path");
  _format   = attr_str("format");
  if (_format.empty()) { _format = "mov"; }
  // Exactly keep or fail: a misspelt "Fail" kept as keep would hand a
  // host the cut file it asked not to get.
  const string on_error = attr_str("on_read_error");
  if (on_error != "keep" && on_error != "fail") {
    fail_config(fmt("MediaRemuxStage('{}'): on_read_error is keep or fail, "
                    "not \"{}\"", this->id(), on_error));
  }
  _fail_on_read_error = on_error == "fail";
}

const StageSpec&
MediaRemuxStage::spec() const noexcept
{
  return kSpec;
}

Job
MediaRemuxStage::process(RuntimeContext& ctx)
{
  const SessionContextIntf* s = session();
  if (_src_path.empty() || _dst_path.empty()) {
    s->error(fmt("MediaRemuxStage('{}'): src_path and dst_path are both "
                 "needed", this->id()));
  }
  const FFmpegLibraries* ff = s->services()->ffmpeg_libraries();
  if (ff == nullptr || !ff->valid()) {
    s->error(fmt("MediaRemuxStage('{}'): FFmpeg is not loaded, so {} "
                 "cannot be read", this->id(), _src_path));
  }
  // Never over its own source: the output's open would truncate what is
  // being read.
  {
    std::error_code eq;
    if (std::filesystem::exists(_dst_path, eq) &&
        std::filesystem::equivalent(_src_path, _dst_path, eq)) {
      s->error(fmt("MediaRemuxStage('{}'): dst_path is src_path ({})",
                   this->id(), _src_path));
    }
  }
  const auto& fmt_api = ff->avformat().api;
  const auto& codec_api = ff->avcodec().api;
  // Not in LibAvFormat's curated set (its layout is the SDK's): asked
  // for by name. Without it every stream is offered to the muxer, which
  // refuses at its header what it cannot carry.
  using QueryCodec = decltype(::avformat_query_codec);
  auto* query = ff->avformat().symbol<QueryCodec>("avformat_query_codec");

  Contexts c;
  c.ff = ff;
  int rc = fmt_api.open_input(&c.in, _src_path.c_str(), nullptr, nullptr);
  if (rc < 0) {
    s->error(fmt("MediaRemuxStage('{}'): cannot open {}: {}", this->id(),
                 _src_path, av_message(*ff, rc)));
  }
  // Missing pts made from dts as packets are read: an AVI's B-frames
  // carry the frame index alone, and a .mov of pts = dts plays them out
  // of order.
  c.in->flags |= AVFMT_FLAG_GENPTS;
  rc = fmt_api.find_stream_info(c.in, nullptr);
  if (rc < 0) {
    s->error(fmt("MediaRemuxStage('{}'): cannot read the streams of {}: "
                 "{}", this->id(), _src_path, av_message(*ff, rc)));
  }
  const string partial = _dst_path + ".partial";
  rc = fmt_api.alloc_output_context2(&c.out, nullptr, _format.c_str(),
                                     partial.c_str());
  if (rc < 0 || c.out == nullptr) {
    s->error(fmt("MediaRemuxStage('{}'): no muxer \"{}\": {}", this->id(),
                 _format, av_message(*ff, rc)));
  }
  const string src_format = c.in->iformat && c.in->iformat->name
                                ? c.in->iformat->name
                                : "";
  vector<string> notes;   // warnings worth the host's summary too

  // Which streams go: video and audio the muxer takes.
  FlexData streams = FlexData::make_array();
  vector<int> to(c.in->nb_streams, -1);
  vector<string> left;
  int copied = 0;
  for (unsigned i = 0; i < c.in->nb_streams; ++i) {
    const AVStream* is = c.in->streams[i];
    const AVCodecParameters* par = is->codecpar;
    const string codec = [&] {
      const AVCodec* dec = codec_api.find_decoder(par->codec_id);
      return dec && dec->name ? string(dec->name)
                              : fmt("codec {}", static_cast<int>(
                                                    par->codec_id))();
    }();
    bool take = (par->codec_type == AVMEDIA_TYPE_VIDEO &&
                 !(is->disposition & AV_DISPOSITION_ATTACHED_PIC)) ||
                par->codec_type == AVMEDIA_TYPE_AUDIO;
    // 0: the muxer refuses it; < 0: it cannot say (no table) -- offered,
    // its header deciding.
    if (take && query != nullptr &&
        query(c.out->oformat, par->codec_id, FF_COMPLIANCE_NORMAL) == 0) {
      take = false;
      left.push_back(fmt("{} {} ({})", kind_of(par->codec_type), i,
                         codec)());
    }
    if (take) {
      AVStream* os = fmt_api.new_stream(c.out, nullptr);
      if (os == nullptr) {
        s->error(fmt("MediaRemuxStage('{}'): cannot add a stream",
                     this->id()));
      }
      rc = codec_api.parameters_copy(os->codecpar, par);
      if (rc < 0) {
        s->error(fmt("MediaRemuxStage('{}'): stream {}: {}", this->id(), i,
                     av_message(*ff, rc)));
      }
      // The muxer's own tag for the codec -- the source's (an AVI's
      // FourCC, Matroska's none) means nothing in another container --
      // HEVC's the one Apple's decoders read.
      os->codecpar->codec_tag =
          par->codec_id == AV_CODEC_ID_HEVC &&
                  (_format == "mov" || _format == "mp4")
              ? MKTAG('h', 'v', 'c', '1')
              : 0;
      os->time_base = is->time_base;
      os->disposition = is->disposition;
      to[i] = copied++;
      // A picture with no parameter sets out of band: a sample entry with
      // none (an hvcC / avcC with no arrays), which Apple's decoders may
      // refuse.
      if ((par->codec_id == AV_CODEC_ID_HEVC ||
           par->codec_id == AV_CODEC_ID_H264) &&
          par->extradata_size == 0) {
        notes.push_back(fmt("stream {} ({}) has no parameter sets out of "
                            "band: a decoder may not read it", i,
                            codec)());
      }
      // DivX's packed B-frames need mpeg4_unpack_bframes, not done here.
      if (par->codec_id == AV_CODEC_ID_MPEG4 &&
          src_format.find("avi") != string::npos) {
        notes.push_back(fmt("stream {} is MPEG-4 Part 2 from an AVI: packed "
                            "B-frames are not unpacked", i)());
      }
    }
    FlexData st = FlexData::make_object();
    auto so = st.as_object();
    so.insert_or_assign("index", FlexData::make_int(i));
    so.insert_or_assign("kind",
                        FlexData::make_string(kind_of(par->codec_type)));
    so.insert_or_assign("codec", FlexData::make_string(codec));
    so.insert_or_assign("copied", FlexData::make_bool(take));
    streams.as_array().push_back(std::move(st));
  }
  if (copied == 0) {
    s->error(fmt("MediaRemuxStage('{}'): {} holds no video or audio stream "
                 "a {} file can carry", this->id(), _src_path, _format));
  }
  if (!left.empty()) {
    string all;
    for (const auto& l : left) { all += (all.empty() ? "" : ", ") + l; }
    s->warn(fmt("MediaRemuxStage('{}'): left out of the {} file, which "
                "cannot carry them: {}", this->id(), _format, all));
  }
  for (const auto& n : notes) {
    s->warn(fmt("MediaRemuxStage('{}'): {}", this->id(), n));
  }

  if (!(c.out->oformat->flags & AVFMT_NOFILE)) {
    rc = fmt_api.avio_open(&c.out->pb, partial.c_str(), AVIO_FLAG_WRITE);
    if (rc < 0) {
      s->error(fmt("MediaRemuxStage('{}'): cannot write {}: {}", this->id(),
                   partial, av_message(*ff, rc)));
    }
    c.partial = partial;
  }
  rc = fmt_api.write_header(c.out, nullptr);
  if (rc < 0) {
    // The muxer said yes to each codec and no to the file (a VP9 or an
    // Opus stream in a .mov): name what it was given; FFmpeg's own reason
    // is in the log above.
    string taken;
    for (unsigned i = 0; i < c.in->nb_streams; ++i) {
      if (to[i] < 0) { continue; }
      const AVCodec* dec =
          codec_api.find_decoder(c.in->streams[i]->codecpar->codec_id);
      taken += (taken.empty() ? "" : ", ") +
               string(dec && dec->name ? dec->name : "?");
    }
    s->error(fmt("MediaRemuxStage('{}'): a {} file cannot carry its "
                 "streams ({}): {}", this->id(), _format, taken,
                 av_message(*ff, rc)));
  }

  // The packets, as they come; progress by where they lie in the file.
  std::error_code ec;
  std::uint64_t size = static_cast<std::uint64_t>(
      std::filesystem::file_size(_src_path, ec));
  if (ec) { size = 0; }   // a URL, a race: no total
  UiProgress bar = s->open_progress(
      fmt("remux {}", std::filesystem::path(_src_path).filename().string())
          ());
  if (size > 0) { bar.update(0, size, ""); }
  c.pkt = codec_api.packet_alloc();
  std::uint64_t at = 0;
  // Each output stream's last dts, and the packets put right: dts that
  // did not move forward pushed on (pts with it), packets with no time at
  // all dropped -- the ffmpeg CLI's guard.
  vector<int64_t> last_dts(copied, AV_NOPTS_VALUE);
  const bool strict = !(c.out->oformat->flags & AVFMT_TS_NONSTRICT);
  int64_t pushed = 0, dropped = 0;
  for (;;) {
    // A stop is no failure: the partial file goes, nothing is said.
    if (ctx.stop_requested()) {
      ctx.signal_done();
      co_return;
    }
    rc = fmt_api.read_frame(c.in, c.pkt);
    if (rc < 0) { break; }   // the end, or a read error (below)
    const int i = c.pkt->stream_index;
    if (i < 0 || static_cast<unsigned>(i) >= to.size() || to[i] < 0) {
      codec_api.packet_unref(c.pkt);
      continue;
    }
    // Where the reading is: the packet's place, else the reader's.
    const int64_t pos = c.pkt->pos > 0 ? c.pkt->pos
                        : c.in->pb   ? c.in->pb->pos
                                     : 0;
    if (pos > 0 && static_cast<std::uint64_t>(pos) > at) {
      at = static_cast<std::uint64_t>(pos);
      if (size > 0) { bar.update(std::min(at, size), size, ""); }
    }
    if (c.pkt->pts == AV_NOPTS_VALUE && c.pkt->dts == AV_NOPTS_VALUE) {
      ++dropped;
      codec_api.packet_unref(c.pkt);
      continue;
    }
    const int o = to[i];
    AVStream* os = c.out->streams[o];
    codec_api.packet_rescale_ts(c.pkt, c.in->streams[i]->time_base,
                                os->time_base);
    // A packet decoded after it is shown (dts past pts, as some AVI and
    // Matroska files have it): the muxer refuses it, the whole remux with
    // it. Both made the later of the two.
    if (c.pkt->pts != AV_NOPTS_VALUE && c.pkt->dts != AV_NOPTS_VALUE &&
        c.pkt->dts > c.pkt->pts) {
      c.pkt->pts = c.pkt->dts;
      ++pushed;
    }
    if (c.pkt->dts != AV_NOPTS_VALUE && last_dts[o] != AV_NOPTS_VALUE &&
        (strict ? c.pkt->dts <= last_dts[o] : c.pkt->dts < last_dts[o])) {
      c.pkt->dts = last_dts[o] + (strict ? 1 : 0);
      if (c.pkt->pts != AV_NOPTS_VALUE && c.pkt->pts < c.pkt->dts) {
        c.pkt->pts = c.pkt->dts;
      }
      ++pushed;
    }
    if (c.pkt->dts != AV_NOPTS_VALUE) { last_dts[o] = c.pkt->dts; }
    c.pkt->stream_index = o;
    c.pkt->pos = -1;
    rc = fmt_api.interleaved_write_frame(c.out, c.pkt);
    if (rc < 0) {
      s->error(fmt("MediaRemuxStage('{}'): writing a packet of stream {}: "
                   "{}", this->id(), i, av_message(*ff, rc)));
    }
  }
  // A read error before the end: what was read kept, said -- or, asked,
  // nothing written.
  bool complete = true;
  string cut;
  if (rc < 0 && rc != AVERROR_EOF) {
    complete = false;
    cut = av_message(*ff, rc);
    if (_fail_on_read_error) {
      s->error(fmt("MediaRemuxStage('{}'): {} could not be read to its "
                   "end: {}", this->id(), _src_path, cut));
    }
    s->warn(fmt("MediaRemuxStage('{}'): {} ended early: {} -- what was "
                "read is kept", this->id(), _src_path, cut));
  }
  if (pushed > 0 || dropped > 0) {
    s->warn(fmt("MediaRemuxStage('{}'): timestamps put right: {} dts "
                "moved on, {} packets with none dropped", this->id(),
                pushed, dropped));
  }
  rc = fmt_api.write_trailer(c.out);
  if (rc < 0) {
    s->error(fmt("MediaRemuxStage('{}'): the {} trailer: {}", this->id(),
                 _format, av_message(*ff, rc)));
  }
  if (c.out->pb) { fmt_api.avio_closep(&c.out->pb); }
  if (!c.partial.empty()) {
    std::filesystem::rename(c.partial, _dst_path, ec);
    if (ec) {
      s->error(fmt("MediaRemuxStage('{}'): cannot put {} in place: {}",
                   this->id(), _dst_path, ec.message()));
    }
    c.partial.clear();
  }
  if (size > 0) { bar.update(size, size, ""); }

  FlexData rec = FlexData::make_object();
  auto ro = rec.as_object();
  ro.insert_or_assign("stage", FlexData::make_string("media-remux"));
  ro.insert_or_assign("streams", std::move(streams));
  ro.insert_or_assign("complete", FlexData::make_bool(complete));
  if (!complete) {
    ro.insert_or_assign("cut", FlexData::make_string(cut));
  }
  ro.insert_or_assign("timestamps_pushed", FlexData::make_int(pushed));
  ro.insert_or_assign("packets_dropped", FlexData::make_int(dropped));
  FlexData said = FlexData::make_array();
  for (const auto& n : notes) {
    said.as_array().push_back(FlexData::make_string(n));
  }
  ro.insert_or_assign("notes", std::move(said));
  ro.insert_or_assign("text", FlexData::make_string(
      fmt("[media-remux] {}\n  -> {}\n  {} stream(s) copied{}", _src_path,
          _dst_path, copied,
          left.empty() ? string() : fmt(", {} left out", left.size())())()));
  if (ctx.has_consumers(0)) {
    co_await ctx.write(0, make_payload<FlexDataPayload>(std::move(rec)));
  }
  ctx.signal_done();
  co_return;
}

VPIPE_REGISTER_STAGE(MediaRemuxStage)
VPIPE_REGISTER_SPEC(MediaRemuxStage, kSpec)

}
