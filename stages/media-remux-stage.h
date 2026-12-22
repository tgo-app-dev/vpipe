#ifndef STAGES_MEDIA_REMUX_STAGE_H
#define STAGES_MEDIA_REMUX_STAGE_H

#include "pipeline/typed-stage.h"

#include <string>

namespace vpipe {

// One-shot stage: a media file's streams COPIED into another container,
// nothing decoded or encoded (FFmpeg's `-c copy`). For a host whose own
// reader cannot open the container -- a Matroska (.mkv, .webm) or AVI file
// on AVFoundation -- but may decode what it holds: an H.264 / HEVC picture
// with AAC sound is the common .mkv, and a QuickTime file of the same
// packets opens anywhere. Lossless and about as fast as the drive.
//
// Every video and audio stream the output's muxer takes is copied (an
// attached picture -- cover art -- and subtitles, data and attachments are
// not); one the muxer refuses is LEFT OUT and said (a warning, and in the
// summary). None copied: an error. HEVC is tagged `hvc1`, the tag Apple's
// decoders read (the mov muxer's default, `hev1`, AVFoundation refuses).
// Whether the copied streams DECODE is the host's to find out: a VP9 or
// Opus stream goes into a .mov the mov muxer accepts and AVFoundation may
// not read.
//
// Written to "<dst_path>.partial" and renamed over dst_path once whole: a
// file already there survives any failure. dst_path the source itself is
// refused. Timestamps as the ffmpeg CLI puts them right: missing pts made
// from dts (AVFMT_FLAG_GENPTS: an AVI's B-frames), a dts that does not
// move forward pushed on, a packet with neither dropped -- counted. An
// H.264 / HEVC stream with no parameter sets out of band, or MPEG-4 Part
// 2 from an AVI (packed B-frames not unpacked), is warned of.
//
// Progress: one report, "remux <file name>", in bytes of the source read.
// A stop ends it at the next packet, the partial file removed, no error
// and no summary. A read error before the end keeps what was read
// (`on_read_error`: keep) or fails (fail).
//
// No iports; one FlexData "summary" oport: {"streams": [{"index",
// "kind" (video | audio | other), "codec", "copied"}], "complete", "cut"
// (when not), "timestamps_pushed", "packets_dropped", "notes", "text"}.
class MediaRemuxStage final : public TypedStage<MediaRemuxStage>
{
public:
  static constexpr const char* kTypeName = "media-remux";

  MediaRemuxStage(const SessionContextIntf* s,
                  std::string               id,
                  std::vector<InEdge>       iports,
                  FlexData                  config);

  Job process(RuntimeContext& ctx) override;

  const StageSpec& spec() const noexcept override;

private:
  std::string _src_path;
  std::string _dst_path;
  std::string _format;   // the muxer's name ("mov")
  bool        _fail_on_read_error = false;
};

}

#endif
