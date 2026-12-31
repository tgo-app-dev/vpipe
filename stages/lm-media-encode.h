#ifndef VPIPE_STAGES_LM_MEDIA_ENCODE_H
#define VPIPE_STAGES_LM_MEDIA_ENCODE_H

// A language model's media towers, as the chat stages reach them: one
// decoded picture or clip of sound through whichever tower the loaded
// checkpoint carries, its rows ready for a TokenRef splice. Shared by
// text-chat and multi-chat.

#ifdef VPIPE_BUILD_APPLE_SILICON
#include "apple-silicon/metal-compute/shared-buffer.h"
#include "generative-models/chat-template.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace vpipe::genai {
class MetalQwenVisionEncoder;
class MetalGemma4VisionEncoder;
class Gemma4UnifiedEmbedder;
class MetalPixtralVisionEncoder;
class MetalDeepseekV41Vision;
class MetalLfm3VisionEncoder;
class LmVisionTower;
class MetalAudioEncoder;
class MetalGemma4AudioEncoder;
}

namespace vpipe::lm_media {

// One encoded media attachment of a media-line turn, in chunk order.
// Vision towers hand back native-f16 GPU rows (`embeddings`); the
// gemma4_unified embedder and every audio tower hand back host-f32
// rows (`embeddings_host`). TokenRef borrows whichever is set.
struct MediaItem {
  genai::MediaChunk::Kind     kind = genai::MediaChunk::Kind::Image;
  metal_compute::SharedBuffer embeddings;        // native f16
  std::vector<float>          embeddings_host;   // host f32
  int n_tokens = 0;
  int mh       = 0;   // post-merger grid (images; mROPE)
  int mw       = 0;
};

std::optional<MediaItem>
encode_image_item_(genai::MetalQwenVisionEncoder*    mvis,
                   genai::MetalGemma4VisionEncoder*  mgvis,
                   genai::Gemma4UnifiedEmbedder*     mguni,
                   genai::MetalPixtralVisionEncoder* mpix,
                   genai::MetalDeepseekV41Vision*    mds,
                   genai::MetalLfm3VisionEncoder*    mlfm,
                   genai::LmVisionTower*             tower,
                   const std::uint8_t*               rgb,
                   int                               H,
                   int                               W,
                   int                               max_tokens);

std::optional<MediaItem>
encode_audio_item_(genai::MetalAudioEncoder*       ma,
                   genai::MetalGemma4AudioEncoder* mga,
                   genai::Gemma4UnifiedEmbedder*   mguni,
                   const float*                    pcm,
                   std::size_t                     n_samples,
                   int                             sample_rate);

}  // namespace vpipe::lm_media

#endif
#endif
