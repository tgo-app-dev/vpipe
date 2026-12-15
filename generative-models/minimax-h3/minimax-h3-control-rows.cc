#include "generative-models/minimax-h3/minimax-h3-control-rows.h"

#include "generative-models/minimax-h3/minimax-h3-layout.h"

#include <algorithm>
#include <cstddef>
#include <cstring>

namespace vpipe {
namespace genai {
namespace minimax_h3 {
namespace control {

namespace {

// One axis of torch's linear resize with align_corners=False: output o
// reads inputs i0 and i1 at weights (1 - l, l). The scale and the source
// coordinate in f32, as torch's CPU kernels compute them.
struct Tap {
  int   i0 = 0, i1 = 0;
  float l0 = 1.0f, l1 = 0.0f;
};

std::vector<Tap>
taps(int in, int out)
{
  std::vector<Tap> t((std::size_t)out);
  const float scale = (float)in / (float)out;
  for (int o = 0; o < out; ++o) {
    float src = scale * ((float)o + 0.5f) - 0.5f;
    if (src < 0.0f) { src = 0.0f; }
    Tap& k = t[(std::size_t)o];
    k.i0 = std::min((int)src, in - 1);
    k.i1 = k.i0 + (k.i0 < in - 1 ? 1 : 0);
    k.l1 = src - (float)k.i0;
    k.l0 = 1.0f - k.l1;
  }
  return t;
}

}  // namespace

std::vector<std::uint8_t>
fit_mask(const std::uint8_t* src, int src_frames, int src_h, int src_w,
         int frames, int h, int w)
{
  if (src == nullptr || src_frames <= 0 || src_h <= 0 || src_w <= 0 ||
      frames <= 0 || h <= 0 || w <= 0) {
    return {};
  }
  const std::size_t splane = (std::size_t)src_h * src_w;
  const std::size_t plane = (std::size_t)h * w;
  std::vector<std::uint8_t> out((std::size_t)frames * plane);
  if (src_h == h && src_w == w) {
    for (int f = 0; f < frames; ++f) {
      const int sf = std::min(f, src_frames - 1);
      std::memcpy(out.data() + (std::size_t)f * plane,
                  src + (std::size_t)sf * splane, plane);
    }
    return out;
  }
  const std::vector<Tap> ty = taps(src_h, h);
  const std::vector<Tap> tx = taps(src_w, w);
  for (int f = 0; f < frames; ++f) {
    const std::uint8_t* s = src + (std::size_t)std::min(f, src_frames - 1) *
                                      splane;
    std::uint8_t* d = out.data() + (std::size_t)f * plane;
    for (int y = 0; y < h; ++y) {
      const Tap& a = ty[(std::size_t)y];
      const std::uint8_t* r0 = s + (std::size_t)a.i0 * src_w;
      const std::uint8_t* r1 = s + (std::size_t)a.i1 * src_w;
      for (int x = 0; x < w; ++x) {
        const Tap& b = tx[(std::size_t)x];
        const float v =
            a.l0 * (b.l0 * r0[b.i0] + b.l1 * r0[b.i1]) +
            a.l1 * (b.l0 * r1[b.i0] + b.l1 * r1[b.i1]);
        d[(std::size_t)y * w + x] = v > 0.5f ? 1 : 0;
      }
    }
  }
  return out;
}

std::vector<float>
visibility_map(const std::uint8_t* mask, int frames, int h, int w, int lt,
               int lh, int lw)
{
  if (mask == nullptr || frames <= 0 || h <= 0 || w <= 0 || lt <= 0 ||
      lh <= 0 || lw <= 0) {
    return {};
  }
  // Separable: across the width, then the height, then time -- the
  // trilinear weights' product, the sums in another association than
  // torch's eight-corner one (~1e-7 apart).
  const std::vector<Tap> tx = taps(w, lw);
  const std::vector<Tap> ty = taps(h, lh);
  const std::vector<Tap> tt = taps(frames, lt);
  std::vector<float> a((std::size_t)frames * h * lw);
  for (std::size_t r = 0; r < (std::size_t)frames * h; ++r) {
    const std::uint8_t* s = mask + r * (std::size_t)w;
    float* d = a.data() + r * (std::size_t)lw;
    for (int x = 0; x < lw; ++x) {
      const Tap& k = tx[(std::size_t)x];
      d[x] = k.l0 * (float)(1 - s[k.i0]) + k.l1 * (float)(1 - s[k.i1]);
    }
  }
  std::vector<float> b((std::size_t)frames * lh * lw);
  for (int f = 0; f < frames; ++f) {
    for (int y = 0; y < lh; ++y) {
      const Tap& k = ty[(std::size_t)y];
      const float* r0 = a.data() + ((std::size_t)f * h + k.i0) * lw;
      const float* r1 = a.data() + ((std::size_t)f * h + k.i1) * lw;
      float* d = b.data() + ((std::size_t)f * lh + y) * lw;
      for (int x = 0; x < lw; ++x) { d[x] = k.l0 * r0[x] + k.l1 * r1[x]; }
    }
  }
  a = std::vector<float>();
  const std::size_t lplane = (std::size_t)lh * lw;
  std::vector<float> out((std::size_t)lt * lplane);
  for (int t = 0; t < lt; ++t) {
    const Tap& k = tt[(std::size_t)t];
    const float* p0 = b.data() + (std::size_t)k.i0 * lplane;
    const float* p1 = b.data() + (std::size_t)k.i1 * lplane;
    float* d = out.data() + (std::size_t)t * lplane;
    for (std::size_t i = 0; i < lplane; ++i) {
      d[i] = k.l0 * p0[i] + k.l1 * p1[i];
    }
  }
  return out;
}

bool
build_rows(const float* control, const float* inpaint, int z, int lt,
           int lh, int lw, int patch_h, int patch_w, int cols,
           std::vector<float>* rows, std::string* err)
{
  auto fail = [&](const std::string& why) {
    if (err != nullptr) { *err = why; }
    if (rows != nullptr) { rows->clear(); }
    return false;
  };
  if (rows == nullptr) { return fail("no output"); }
  if (control == nullptr && inpaint == nullptr) {
    return fail("neither a control latent nor an inpaint condition");
  }
  if (z <= 0 || lt <= 0 || patch_h <= 0 || patch_w <= 0 || lh <= 0 ||
      lw <= 0 || lh % patch_h != 0 || lw % patch_w != 0) {
    return fail("the latent grid does not divide into patches");
  }
  const int pp = patch_h * patch_w;
  const int cc = z * pp;                      // the control part
  const int ic = (1 + z) * pp;                // visibility + masked latent
  const int need = cc + (inpaint != nullptr ? ic : 0);
  if (cols < cc) {
    return fail("the checkpoint reads " + std::to_string(cols) +
                " columns a row, fewer than a latent's " +
                std::to_string(cc));
  }
  if (cols < need) {
    return fail("an inpaint condition needs " + std::to_string(need) +
                " columns a row and this checkpoint reads " +
                std::to_string(cols) + " -- it was not trained with the "
                "mask channels");
  }
  const std::size_t n =
      (std::size_t)lt * (lh / patch_h) * (lw / patch_w);
  rows->assign(n * (std::size_t)cols, 0.0f);
  std::vector<float> part;
  // One part's rows into its columns of every row.
  auto place = [&](const float* lat, int ch, int col0) {
    part.resize(n * (std::size_t)ch * pp);
    patchify_latent_frames(lat, ch, lt, 0, lt, lh, lw, patch_h, patch_w,
                           part.data());
    const std::size_t w = (std::size_t)ch * pp;
    for (std::size_t r = 0; r < n; ++r) {
      std::memcpy(rows->data() + r * (std::size_t)cols + col0,
                  part.data() + r * w, w * sizeof(float));
    }
  };
  if (control != nullptr) { place(control, z, 0); }
  if (inpaint != nullptr) {
    place(inpaint, 1, cc);
    place(inpaint + (std::size_t)lt * lh * lw, z, cc + pp);
  }
  return true;
}

bool
lay_beside_conditions(const std::vector<float>& clip, int cols, int lt,
                      const std::vector<ConditionRun>& runs,
                      std::vector<float>* rows, std::string* err)
{
  auto fail = [&](const std::string& why) {
    if (err != nullptr) { *err = why; }
    return false;
  };
  if (rows == nullptr || cols <= 0 || lt <= 0 ||
      clip.size() % ((std::size_t)cols * lt) != 0 || clip.empty()) {
    return fail("the clip's control rows are not lt frames of rows");
  }
  const std::size_t per = clip.size() / ((std::size_t)cols * lt);
  std::size_t n = 0;
  for (const ConditionRun& r : runs) {
    if (r.rows < 0) { return fail("a condition run of negative rows"); }
    if (r.frame >= 0) {
      if (r.frame >= lt) {
        return fail("a condition stands for latent frame " +
                    std::to_string(r.frame) + " of a clip of " +
                    std::to_string(lt));
      }
      if ((std::size_t)r.rows != per) {
        return fail("a framed condition of " + std::to_string(r.rows) +
                    " rows, not a frame's " + std::to_string(per));
      }
    }
    n += (std::size_t)r.rows;
  }
  const std::size_t w = (std::size_t)cols;
  rows->assign((n + per * lt) * w, 0.0f);
  std::size_t at = 0;
  for (const ConditionRun& r : runs) {
    if (r.frame >= 0) {
      std::memcpy(rows->data() + at * w,
                  clip.data() + (std::size_t)r.frame * per * w,
                  per * w * sizeof(float));
    }
    at += (std::size_t)r.rows;
  }
  std::memcpy(rows->data() + at * w, clip.data(),
              clip.size() * sizeof(float));
  return true;
}

int
latent_of_pixel_frame(int frame)
{
  int k = 0;
  while (guide_pixel_frames(k + 1) <= frame) { ++k; }
  return k;
}

}  // namespace control
}  // namespace minimax_h3
}  // namespace genai
}  // namespace vpipe
