#ifndef GENERATIVE_MODELS_MINIMAX_H3_MINIMAX_H3_CONTROL_ROWS_H
#define GENERATIVE_MODELS_MINIMAX_H3_MINIMAX_H3_CONTROL_ROWS_H

#include <cstdint>
#include <string>
#include <vector>

namespace vpipe {
namespace genai {
namespace minimax_h3 {
namespace control {

// The host half of MiniMax-H3's ControlNet condition (alibaba-pai's
// Fun-Controlnet-Union; the DiT half is attach_control /
// control_embedding): the inpaint mask fitted to the clip, its
// visibility map on the latent grid, and the rows control_proj_in reads.
// No GPU, no weights -- vae-encode and generate-video both call it, and
// a test holds it to the reference's own arithmetic.
//
// THE ROWS, one a video row of the packed sequence, in its order (frame
// major, then the cells row-major): [control | visibility | masked
// latent | zeros], each part a (1, patch_h, patch_w) cell of its
// channels, [channel, patch_h, patch_w] flattened -- the order every
// video row of this model takes (patchify_latent_frames). The control
// part is the control video's latent (z channels), the visibility map
// one channel (trilinear(1 - mask) on the latent grid), the masked
// latent z channels (the inpaint video's latent with the masked pixels
// zeroed after the pixel normalization: the release's `post_norm`).

// The sideband key vae-encode sets on an inpaint condition (a clip
// encoded with a `mask`): [1 + z, T, h, w], the visibility map first.
constexpr const char* kInpaintConditionKey = "inpaint_condition";
// ... and the recipe its masked pixels took: "post_norm" (zeroed after
// the pixel normalization, the holes at the dataset's mean colour:
// Union 2.0's) or "pre_norm" (zeroed in [0, 1] before it, the holes
// black: the first release's). Nothing in a checkpoint says which it
// was trained on; the releases tie it to their block count.
constexpr const char* kMaskedPixelsKey = "masked_pixels";
// The recipe a release of `file_blocks` control blocks was trained on
// (10: Union 2.0, post_norm; 5: the first release, pre_norm), or null.
inline const char*
release_masked_pixels(int file_blocks)
{
  return file_blocks == 10 ? "post_norm"
       : file_blocks == 5  ? "pre_norm" : nullptr;
}

// The mask's binary value, 1 to regenerate, for the source's (frame, y,
// x): `src` u8 [src_frames][src_h][src_w], 0 or 1.
//
// Fitted to `frames` x h x w as the reference fits every conditioning
// video to the canvas: a short clip's last frame repeated, a long one's
// tail dropped; a frame of another size resized bilinearly (half-pixel
// centres, no antialias -- torch's default) and binarized again above
// 0.5. The source returned as is when it already fits.
std::vector<std::uint8_t> fit_mask(const std::uint8_t* src, int src_frames,
                                   int src_h, int src_w, int frames, int h,
                                   int w);

// trilinear(1 - mask) from [frames, h, w] to [lt, lh, lw] (half-pixel
// centres on every axis, torch's align_corners=False): f32 [lt][lh][lw].
// Empty when a size is not positive.
std::vector<float> visibility_map(const std::uint8_t* mask, int frames,
                                  int h, int w, int lt, int lh, int lw);

// The condition rows, f32 [n, cols], n = lt (lh / patch_h) (lw /
// patch_w): `control` f32 [z, lt, lh, lw] (null: its columns 0, the
// layout the release trains when it drops the control video), `inpaint`
// f32 [1 + z, lt, lh, lw] -- the visibility map, then the masked latent,
// as vae-encode emits it (null: its columns 0, pure control). `cols` the
// checkpoint's control_proj_in width; columns past what is given are 0.
// False with *err when neither is given, a grid does not divide into
// patches, or the checkpoint has too few columns to read what is given
// (a checkpoint without the mask channels and an inpaint condition).
bool build_rows(const float* control, const float* inpaint, int z, int lt,
                int lh, int lw, int patch_h, int patch_w, int cols,
                std::vector<float>* rows, std::string* err);

}  // namespace control
}  // namespace minimax_h3
}  // namespace genai
}  // namespace vpipe

#endif  // GENERATIVE_MODELS_MINIMAX_H3_MINIMAX_H3_CONTROL_ROWS_H
