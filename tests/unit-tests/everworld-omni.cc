// everworld-omni.cc -- EverWorld-Omni-1.0 (EverWorld/EverWorld-Omni-1.0-
// ComfyUI): MiniMax-H3 with one fine-tuned DiT for every mode, saved as
// ComfyUI single files. Their headers read as H3 DiTs, the pruned ones
// with a 12-wide AdaLN curve (adaln_t_table [1025, 12]).
//
// Env: VPIPE_EVERWORLD_OMNI_PATH -- a folder holding any of the ten
// `everworld_omni_1.0_*.safetensors` (the release's diffusion_models/;
// a header-only copy -- the header and a sparse body of the file's size
// -- reads the same). Each present file is checked; none present skips.

#include "minitest.h"

#include "generative-models/minimax-h3/metal-minimax-h3-transformer.h"
#include "generative-models/minimax-h3/minimax-h3-layout.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

using namespace vpipe;
using namespace vpipe::genai;

TEST(everworld_omni, the_releases_headers_read_as_h3)
{
  namespace fs = std::filesystem;
  const char* env = std::getenv("VPIPE_EVERWORLD_OMNI_PATH");
  if (env == nullptr || !fs::is_directory(env)) {
    std::printf("[everworld_omni] VPIPE_EVERWORLD_OMNI_PATH unset: skipped\n");
    return;
  }
  int seen = 0;
  for (const char* v : {"turbo", ""}) {
    for (const char* form : {"pruned_int8_convrot", "pruned_fp8_scaled",
                             "int8_convrot", "fp8_scaled", "bf16"}) {
      const std::string name = std::string("everworld_omni_1.0_") +
                               (*v != 0 ? std::string(v) + "_" : "") + form +
                               ".safetensors";
      const fs::path p = fs::path(env) / name;
      if (!fs::is_regular_file(p)) { continue; }
      ++seen;
      MetalMiniMaxH3Transformer::Config c;
      std::string err;
      const bool ok =
          MetalMiniMaxH3Transformer::config_from_json(p.string(), c, &err);
      const bool pruned = std::string(form).starts_with("pruned");
      std::printf("[everworld_omni] %s: %s; hidden %d, %d + %d blocks, "
                  "heads %d, ffn %d, qkv %s, AdaLN %s%s\n", name.c_str(),
                  ok ? "read" : err.c_str(), c.hidden, c.n_layers,
                  c.n_refiner, c.n_heads, c.ffn,
                  c.qkv_per_head ? "per head" : "flat",
                  c.pruned() ? "pruned, curve " : "released, width ",
                  c.pruned() ? (std::to_string(c.curve_grid) + " x " +
                                std::to_string(c.time_dim)).c_str()
                             : std::to_string(c.time_dim).c_str());
      EXPECT_TRUE(ok);
      EXPECT_TRUE(c.hidden == 5376 && c.n_layers == 50 && c.n_refiner == 2 &&
                  c.n_heads == 56 && c.ffn == 14336 && !c.qkv_per_head);
      EXPECT_TRUE(c.pruned() == pruned);
      if (pruned) {
        EXPECT_TRUE(c.curve_grid == 1025 && c.time_dim == 12);
      } else {
        EXPECT_TRUE(c.time_dim == 2688);
      }
    }
  }
  std::printf("[everworld_omni] %d file(s) checked\n", seen);
}

// ---- Compose2VA: references and keyframes at ComfyUI's positions ------
//
// EverWorld-Omni's Compose2VA (its ComfyUI workflow: MiniMaxH3Reference
// ToVideo + MiniMaxH3AddGuide) packs references AND keyframes / guides
// in one sequence. ComfyUI's PackedLayout (comfy/ldm/minimax/model.py,
// read as data, restated below) puts them in the order [text | keyframes
// (each its video, then its audio) | references | target audio | target
// video], every keyframe at `cursor + FRAME_RESCALE * frame`, cursor the
// text's end plus every reference's span. vpipe's
// build_ref2va_packed_sequence orders [text | references | anchors |
// guide video | guide audio | target audio | target video]. Under full
// attention the order is a permutation; what must agree is every row's
// (t, h, w) and tag. Checked here row for row, ComfyUI's segments
// carried to vpipe's order.

namespace {

constexpr double kRescale = 5.0 / 3.0;

std::vector<double>
cf_axis_(int dim, double area)
{
  const double ratio = dim / area;
  const int n = dim / 2;
  std::vector<double> v((std::size_t)n);
  for (int i = 0; i < n; ++i) {
    v[(std::size_t)i] = ((double)i * (ratio / n) + (1.0 - ratio) / 2.0) * 32;
  }
  return v;
}

// [rows, 2] (h, w) of one latent frame; and the w axis.
void
cf_frame_(int h, int w, std::vector<double>* hw, std::vector<double>* wax)
{
  const double area = std::sqrt((double)h * w);
  const auto ha = cf_axis_(h, area), wa = cf_axis_(w, area);
  hw->clear();
  for (double y : ha) {
    for (double x : wa) { hw->push_back(y); hw->push_back(x); }
  }
  *wax = wa;
}

double
cf_span_(int k)
{
  return kRescale * (k % 5 == 0 ? 1.0 : 4.0);
}

void
cf_video_(int vt, const std::vector<double>& hw, double cursor,
          std::vector<double>* out)
{
  double t = cursor;
  for (int k = 0; k < vt; ++k) {
    for (std::size_t r = 0; r < hw.size() / 2; ++r) {
      out->push_back(t);
      out->push_back(hw[2 * r]);
      out->push_back(hw[2 * r + 1]);
    }
    t += cf_span_(k);
  }
}

void
cf_audio_(double cursor, int rt, double wl, double wh,
          std::vector<double>* out)
{
  for (int ch = 0; ch < 2; ++ch) {
    for (int i = 0; i < rt; ++i) {
      out->push_back(cursor + i);
      out->push_back(0.0);
      out->push_back(ch == 0 ? wl : wh);
    }
  }
}

}  // namespace

TEST(everworld_omni, compose2va_positions_are_comfyuis)
{
  namespace h3 = vpipe::genai::minimax_h3;
  const int text = 23;
  const int F = 73;                      // 17 * 4 + 5 pixel frames
  const int LT = h3::video_latent_num_frames(F, 17, 5);
  const int AT = h3::audio_latent_num_frames(F);
  const int lh = 24, lw = 40;            // the target's latent grid
  const int rh = 32, rw = 48;            // the picture reference's
  const int ra = 50;                     // a reference soundtrack
  const int gf = 22, gl = 7, ga = 30;    // the guide: frame, latents, audio
  std::vector<h3::Reference> refs(2);
  refs[0].kind = h3::Reference::Kind::kImage;
  refs[0].num_latent_frames = 1;
  refs[0].latent_height = rh;
  refs[0].latent_width = rw;
  refs[1].kind = h3::Reference::Kind::kAudio;
  refs[1].num_audio_latents = ra;
  h3::Guide g;
  g.frame = gf;
  g.num_latent_frames = gl;
  g.num_audio_latents = ga;
  h3::PackedLayout lay;
  const std::vector<int> tags((std::size_t)text, h3::kTextTag);
  const bool ok = h3::build_ref2va_packed_sequence(
      tags, refs, LT, lh, lw, AT, 2, 2, h3::kAudioChannels, &lay,
      {h3::Anchor::kFirst, h3::Anchor::kLast}, {g});
  ASSERT_TRUE(ok);
  if (!ok) { return; }

  // ComfyUI's, in vpipe's order.
  std::vector<double> hw, wax, rhw, rwax;
  cf_frame_(lh, lw, &hw, &wax);
  cf_frame_(rh, rw, &rhw, &rwax);
  const double wl = wax.front(), wh = wax.back();
  std::vector<double> want;
  for (int i = 0; i < text; ++i) {
    want.push_back(i); want.push_back(0.0); want.push_back(0.0);
  }
  double cursor = text;
  // References: the picture one slot, the soundtrack its latents.
  {
    for (std::size_t r = 0; r < rhw.size() / 2; ++r) {
      want.push_back(cursor);
      want.push_back(rhw[2 * r]);
      want.push_back(rhw[2 * r + 1]);
    }
    cursor += 1.0;
    cf_audio_(cursor, ra, wl, wh, &want);
    cursor += ra;
  }
  // Keyframes: first (frame 0), last (frame F - 1), the guide's video,
  // then the guide's audio -- each at cursor + 5/3 * frame.
  cf_video_(1, hw, cursor + kRescale * 0, &want);
  cf_video_(1, hw, cursor + kRescale * (F - 1), &want);
  cf_video_(gl, hw, cursor + kRescale * gf, &want);
  cf_audio_(cursor + kRescale * gf, ga, wl, wh, &want);
  // Targets.
  cf_audio_(cursor, AT, wl, wh, &want);
  cf_video_(LT, hw, cursor, &want);

  const std::size_t rows = lay.position_ids.size() / 3;
  std::size_t off = 0, first_off = rows;
  double worst = 0.0;
  if (want.size() == lay.position_ids.size()) {
    for (std::size_t i = 0; i < want.size(); ++i) {
      const double d = std::fabs(want[i] - lay.position_ids[i]);
      worst = std::max(worst, d);
      if (d > 1e-9) {
        ++off;
        first_off = std::min(first_off, i / 3);
      }
    }
  }
  std::printf("[everworld_omni] Compose2VA layout: %zu rows (ComfyUI's "
              "%zu), %zu coordinates off (first at row %zu), worst %.3g\n",
              rows, want.size() / 3, off, first_off, worst);
  EXPECT_TRUE(want.size() == lay.position_ids.size() && off == 0);
}
