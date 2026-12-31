#include "stages/lm-media-encode.h"

#ifdef VPIPE_BUILD_APPLE_SILICON
#include "generative-models/deepseek-v41/metal-deepseek-v41-vision.h"
#include "generative-models/gemma4/gemma4-unified-embedder.h"
#include "generative-models/gemma4/metal-gemma4-audio.h"
#include "generative-models/gemma4/metal-gemma4-vision.h"
#include "generative-models/lfm3/metal-lfm3-vision.h"
#include "generative-models/lm-vision-tower.h"
#include "generative-models/mistral3/metal-pixtral-vision.h"
#include "generative-models/qwen3/metal-audio-encoder.h"
#include "generative-models/qwen3/metal-qwen-vision.h"

#include <algorithm>

using namespace std;

namespace vpipe::lm_media {
// Encode one decoded RGB image through whichever vision tower the LM
// carries. Tower priority mirrors visual-qa (gemma-4 e4b tower, then
// the encoder-less 12B unified embedder, then the Qwen metal tower);
// the Pixtral tower is its family's only one.
optional<MediaItem>
encode_image_item_(genai::MetalQwenVisionEncoder*    mvis,
                   genai::MetalGemma4VisionEncoder*  mgvis,
                   genai::Gemma4UnifiedEmbedder*     mguni,
                   genai::MetalPixtralVisionEncoder* mpix,
                   genai::MetalDeepseekV41Vision*    mds,
                   genai::MetalLfm3VisionEncoder*    mlfm,
                   genai::LmVisionTower*             tower,
                   const uint8_t*                    rgb,
                   int                               H,
                   int                               W,
                   int                               max_tokens)
{
  MediaItem m;
  m.kind = genai::MediaChunk::Kind::Image;
  // `max_tokens` (> 0) as pixels for the towers that take a pixel bound:
  // a token covers a cell of `cell` pixels a side.
  auto bound = [max_tokens](std::int64_t cell) -> std::int64_t {
    return max_tokens > 0 ? (std::int64_t)max_tokens * cell * cell : 0;
  };
  if (tower) {
    // A tower behind the generic interface: one f16 row a placeholder.
    auto r = tower->encode(rgb, H, W, bound(tower->cell_pixels()));
    m.embeddings = std::move(r.embeddings);
    m.n_tokens   = r.n_tokens;
    m.mh         = r.grid_h;
    m.mw         = r.grid_w;
  } else if (mlfm) {
    // LFM3-VL: one row an <|image|> placeholder (f16), 1-D positions;
    // the processor's own pixel bounds, under max_tokens' area.
    auto r = mlfm->encode(
        rgb, H, W,
        bound((std::int64_t)mlfm->config().patch * mlfm->config().merge));
    m.embeddings = std::move(r.embeddings);
    m.n_tokens   = r.n_tokens;
    m.mh         = r.grid_h;
    m.mw         = r.grid_w;
  } else if (mds) {
    // DeepSeek-V4.1: the image's whole span (start, cells and row breaks,
    // end) as host rows; 1-D positions.
    auto r            = mds->encode(rgb, H, W);
    m.embeddings_host = std::move(r.rows);
    m.n_tokens        = r.n_tokens;
    m.mh              = r.grid_h;
    m.mw              = r.grid_w;
  } else if (mpix) {
    // Rows include the image's [IMG_BREAK] / [IMG_END] rows; the grid
    // is informational (1-D RoPE family).
    auto r = mpix->encode(rgb, H, W, max_tokens > 0 ? max_tokens : -1);
    m.embeddings = std::move(r.embeddings);
    m.n_tokens   = r.n_tokens;
    m.mh         = r.grid_h;
    m.mw         = r.grid_w;
  } else if (mgvis) {
    // Its budget is what a picture is scaled TO, up as well as down: held
    // to the still budget, so the bound never grows a picture.
    const int still = mgvis->config().out_length;
    auto r = mgvis->encode(
        rgb, H, W, max_tokens > 0 ? std::min(max_tokens, still) : -1);
    m.embeddings = std::move(r.embeddings);
    m.n_tokens   = r.n_tokens;
    m.mh         = r.grid_h;
    m.mw         = r.grid_w;
  } else if (mguni && mguni->has_vision()) {
    auto r = mguni->encode_image(rgb, H, W);
    if (!r) {
      return nullopt;
    }
    m.n_tokens        = r->n_tokens;
    m.mh              = r->grid_h;
    m.mw              = r->grid_w;
    m.embeddings_host = std::move(r->rows);
  } else if (mvis) {
    // The Qwen metal tower reports the PRE-merger patch grid.
    const int S  = std::max(1, mvis->config().spatial_merge);
    auto      r  = mvis->encode(
        rgb, H, W, bound((std::int64_t)mvis->config().patch_size * S));
    m.embeddings = std::move(r.embeddings);
    m.n_tokens   = r.n_tokens;
    m.mh         = r.grid_h / S;
    m.mw         = r.grid_w / S;
  } else {
    return nullopt;
  }
  if (m.n_tokens <= 0
      || (m.embeddings.empty() && m.embeddings_host.empty())) {
    return nullopt;
  }
  return m;
}

// Encode one decoded mono-f32 PCM clip through whichever audio tower
// the LM carries. All towers expect 16 kHz.
optional<MediaItem>
encode_audio_item_(genai::MetalAudioEncoder*       ma,
                   genai::MetalGemma4AudioEncoder* mga,
                   genai::Gemma4UnifiedEmbedder*   mguni,
                   const float*                    pcm,
                   size_t                          n_samples,
                   int                             sample_rate)
{
  MediaItem m;
  m.kind = genai::MediaChunk::Kind::Audio;
  if (mga) {
    auto r            = mga->encode(pcm, n_samples, sample_rate);
    m.embeddings_host = std::move(r.embeddings);
    m.n_tokens        = r.n_tokens;
  } else if (mguni && mguni->has_audio()) {
    auto r = mguni->encode_audio(pcm, n_samples);
    if (!r) {
      return nullopt;
    }
    m.embeddings_host = std::move(r->rows);
    m.n_tokens        = r->n_tokens;
  } else if (ma) {
    auto r            = ma->encode(pcm, n_samples, sample_rate);
    m.embeddings_host = std::move(r.embeddings);
    m.n_tokens        = r.n_tokens;
  } else {
    return nullopt;
  }
  if (m.n_tokens <= 0 || m.embeddings_host.empty()) {
    return nullopt;
  }
  return m;
}

}  // namespace vpipe::lm_media
#endif
