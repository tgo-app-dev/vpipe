#ifndef VPIPE_GENERATIVE_MODELS_VAE_HOST_EXT_H
#define VPIPE_GENERATIVE_MODELS_VAE_HOST_EXT_H

// What the HOST asks of a registered VAE family beyond the installed
// interface. HOST-ONLY: not installed, so a plugin cannot name any of it
// and nothing about the plugin ABI moves.
//
// A decoder's WORKING SET, through VaeDecoder::query_extension:
//
// vae-decode revises its decode arena on every beat to the frames the
// decode emits -- which for a registered decoder was ALL it could book:
// the interface has no way to say what the decoder holds while it runs.
// An in-tree family that knows answers here, and the stage adds it.

#include <cstddef>
#include <string_view>
#include <vector>

namespace vpipe::genai {

inline constexpr std::string_view kVaeWorkingBytesExt =
    "vpipe.vae-working-bytes/1";

class VaeWorkingBytes {
public:
  virtual ~VaeWorkingBytes() = default;
  // Bytes a decode of a latent of this shape allocates beyond the frames
  // it hands back (the beat's shape, as VaeDecodeRequest::shape).
  virtual std::size_t working_bytes(const std::vector<int>& shape) const = 0;
};

// AN ENCODE'S WORKING SET, through VaeModelFamily::query_extension -- the
// FAMILY, so vae-encode can book it at launch, before its encoder loads,
// and revise it per picture: what encoding `frames` pictures of `height`
// x `width` holds beside the encoder's weights (MAGI-2's picture encoder
// runs on the host: its activations and the middle's attention scores,
// which grow with the picture's area squared). 0: cannot say.
inline constexpr std::string_view kVaeEncodeWorkingBytesExt =
    "vpipe.vae-encode-working-bytes/1";

class VaeEncodeWorkingBytes {
public:
  virtual ~VaeEncodeWorkingBytes() = default;
  virtual std::size_t encode_working_bytes(const std::string& root,
                                           int frames, int height,
                                           int width) const = 0;
};

// A STREAMED SOUNDTRACK, through AudioVaeDecoder::query_extension: a
// family whose generator sends one song as several latent beats, each
// joined to the last inside the decoder (ACE-Music's windows), answers
// whether a song is open -- a beat decoded and its end not yet. The
// stage keeps such a decoder loaded between those beats whatever its
// idle policy says: unloading it would drop the join.
//
// What such a decoder hands back is set by set_pieces(): false (the
// default) ONE PCM beat a song -- every piece decoded as it arrives, the
// song's PCM handed back whole at its end, nothing before (a decode of
// 0 samples, which the stage writes no beat for); true each piece's
// stable PCM as it is decoded, for a live player. The two hand back the
// same samples, joined.
inline constexpr std::string_view kAudioStreamStateExt =
    "vpipe.audio-stream-state/1";

class AudioStreamState {
public:
  virtual ~AudioStreamState() = default;
  virtual bool stream_open() const = 0;
  virtual void set_pieces(bool pieces) = 0;
};

}  // namespace vpipe::genai

#endif  // VPIPE_GENERATIVE_MODELS_VAE_HOST_EXT_H
