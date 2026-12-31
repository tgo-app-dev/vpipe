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

#include "common/flex-data.h"
#include "generative-models/vae-model-registry.h"

#include <cstddef>
#include <memory>
#include <string>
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

// THE PARTS A STAGE NAMES APART, through VaeModelFamily::query_extension
// -- a family whose parts need not sit beside its checkpoint (MAGI-2's
// base model, feature magi2-parts/1: turbo decoder, EAR VAE and Wan2.2
// encoder are each another repository) reads them where the stage's own
// keys say. `parts` is an object of the stage's part keys, a models-DB
// key already resolved to its path (video_vae_dir, audio_vae_dir,
// text_encoder_dir -- the keys of stages/minimax-h3-parts.h); `role`
// (kRoleVideo, kRoleAudio, kRoleVideoEncode) says which one the stage's
// `video_vae_dir` / `audio_vae_dir` names. The answer is THIS family
// reading its parts there -- claims, holdings, paths and loads alike --
// or null when no key speaks for `root`, and the family is used as is.
// A named path that holds no such part is never answered from a copy
// beside the root: the part is then absent (claimed nothing, refused at
// load by name).
inline constexpr std::string_view kVaeFamilyPartsExt =
    "vpipe.vae-family-parts/1";

class VaeFamilyParts {
public:
  virtual ~VaeFamilyParts() = default;
  virtual std::shared_ptr<VaeModelFamily>
  with_parts(const std::string& root, std::string_view role,
             const FlexData& parts) const = 0;
};

// The family the registry claims for `root`, reading the parts `parts`
// names where it takes them (above); null when none claims it. A family
// without the extension, or with no key speaking for `root`, comes back
// as the registry's own (not owned: registered families live as long as
// the process).
inline std::shared_ptr<VaeModelFamily>
claim_with_parts(const SessionContextIntf* session, const std::string& root,
                 const std::string& vae_dir, const std::string& model_type,
                 std::string_view role, const FlexData& parts)
{
  VaeModelFamily* f =
      VaeModelRegistry::get().claim_for(session, root, vae_dir, model_type);
  if (f == nullptr) { return {}; }
  if (parts.is_object()) {
    if (auto* x = static_cast<VaeFamilyParts*>(
            f->query_extension(kVaeFamilyPartsExt))) {
      if (auto bound = x->with_parts(root, role, parts)) { return bound; }
    }
  }
  return std::shared_ptr<VaeModelFamily>(f, [](VaeModelFamily*) {});
}

}  // namespace vpipe::genai

#endif  // VPIPE_GENERATIVE_MODELS_VAE_HOST_EXT_H
