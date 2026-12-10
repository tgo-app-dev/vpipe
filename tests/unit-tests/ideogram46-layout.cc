// Ideogram 4.6's sequence, rotary table, schedule and packings against
// the reference's own (tools/dump_ideogram46_golden.py `dit`, `sched`,
// `pack`). No model is read.
//
// Env: VPIPE_IDEOGRAM46_GOLDEN -> the dumper's --out dir (holding
// small_manifest.json, wide_manifest.json, sched.json, pack_manifest
// .json). Unset, the golden tests skip vacuously -- check that they RAN.

#include "minitest.h"

#include "common/flex-data.h"
#include "generative-models/flux2/metal-flux2-vae.h"
#include "generative-models/ideogram46/ideogram46-layout.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace vpipe;
namespace ig = vpipe::genai::ideogram46;

namespace {

namespace fs = std::filesystem;

fs::path
golden_dir_()
{
  const char* v = std::getenv("VPIPE_IDEOGRAM46_GOLDEN");
  return (v == nullptr || *v == '\0') ? fs::path() : fs::path(v);
}

bool
read_json_(const fs::path& p, FlexData* out)
{
  std::ifstream in(p);
  if (!in) { return false; }
  try {
    *out = FlexData::from_json(in);
  } catch (...) {
    return false;
  }
  return out->is_object();
}

template <typename T>
std::vector<T>
read_raw_(const fs::path& p)
{
  std::vector<T> v;
  std::ifstream in(p, std::ios::binary);
  if (!in) { return v; }
  in.seekg(0, std::ios::end);
  const std::streamoff n = in.tellg();
  in.seekg(0, std::ios::beg);
  v.resize((std::size_t)n / sizeof(T));
  in.read(reinterpret_cast<char*>(v.data()), n);
  return v;
}

// Accessors over a FlexData the caller holds (the views it hands out
// point into it).
FlexData
at_(const FlexData& o, const char* key)
{
  return o.as_object().at(key);
}

FlexData
el_(const FlexData& a, std::size_t i)
{
  return a.as_array().at(i);
}

std::size_t
len_(const FlexData& a)
{
  return a.as_array().size();
}

bool
has_(const FlexData& o, const char* key)
{
  return o.as_object().contains(key);
}

fs::path
file_(const fs::path& dir, const FlexData& man, const char* key)
{
  const FlexData files = at_(man, "files");
  const FlexData f = at_(files, key);
  return dir / std::string(at_(f, "file").as_string());
}

}  // namespace

TEST(ideogram46_layout, the_sequence_is_the_references)
{
  const fs::path dir = golden_dir_();
  if (dir.empty()) {
    std::printf("  [skip] VPIPE_IDEOGRAM46_GOLDEN unset\n");
    return;
  }
  for (const char* tag : {"small", "wide"}) {
    FlexData man;
    ASSERT_TRUE(read_json_(dir / (std::string(tag) + "_manifest.json"),
                           &man));
    if (!man.is_object()) { continue; }
    const int text = (int)at_(man, "text").as_int();
    const FlexData grid = at_(man, "grid");
    const int gh = (int)el_(grid, 0).as_int(), gw = (int)el_(grid, 1).as_int();
    std::vector<ig::RefGrid> refs;
    const FlexData rl = at_(man, "refs");
    for (std::size_t i = 0; i < len_(rl); ++i) {
      const FlexData r = el_(rl, i);
      refs.push_back({(int)el_(r, 0).as_int(), (int)el_(r, 1).as_int()});
    }
    ig::Layout lay;
    std::string err;
    ASSERT_TRUE(ig::build_layout(text, refs, gh, gw, &lay, &err));
    EXPECT_TRUE(lay.rows() == (int)at_(man, "L").as_int());
    EXPECT_TRUE(lay.img0() == (int)at_(man, "cond").as_int());
    const auto pos = read_raw_<std::int32_t>(file_(dir, man, "pos"));
    const auto ind = read_raw_<std::int32_t>(file_(dir, man, "ind"));
    ASSERT_TRUE(pos.size() == lay.pos.size());
    ASSERT_TRUE(ind.size() == lay.ind.size());
    if (pos.size() != lay.pos.size() || ind.size() != lay.ind.size()) {
      continue;
    }
    int bad_pos = 0, bad_ind = 0;
    for (std::size_t i = 0; i < pos.size(); ++i) {
      bad_pos += pos[i] != lay.pos[i];
    }
    for (std::size_t i = 0; i < ind.size(); ++i) {
      bad_ind += ind[i] != lay.ind[i];
    }
    std::printf("  %s: %d rows, positions off %d, indicators off %d\n",
                tag, lay.rows(), bad_pos, bad_ind);
    EXPECT_TRUE(bad_pos == 0);
    EXPECT_TRUE(bad_ind == 0);

    // The rotary table: the reference's f32 cos / sin (cat(f, f), so
    // the first half of each row is the table), and rounded to bf16.
    // (Its two halves are not always equal bit for bit: torch's
    // vectorized cos and its scalar tail round differently.)
    const int section[3] = {24, 20, 20};
    std::vector<float> c, s, cb, sb;
    ig::mrope_tables(lay, 256, 5000000.0, section, false, &c, &s);
    ig::mrope_tables(lay, 256, 5000000.0, section, true, &cb, &sb);
    const auto rc = read_raw_<float>(file_(dir, man, "cos"));
    const auto rs = read_raw_<float>(file_(dir, man, "sin"));
    ASSERT_TRUE(rc.size() == (std::size_t)lay.rows() * 256);
    if (rc.size() != (std::size_t)lay.rows() * 256) { continue; }
    // torch's CPU cosf is a few 1e-5 off at the image rows' angles (past
    // 65536 rad; the f32 angles are the same values -- an angle an ulp
    // apart there would be ~4e-3 off), so the bar is split: the text and
    // reference rows to a few ulp, the image rows to torch's large-
    // argument error. The table is the exact cos of the f32 angle.
    double worst_small = 0.0, worst_large = 0.0;
    int bf_off = 0;
    for (int r = 0; r < lay.rows(); ++r) {
      const bool large = lay.ind[(std::size_t)r] == ig::kImageIndicator;
      double& worst = large ? worst_large : worst_small;
      for (int i = 0; i < 128; ++i) {
        const float wc = rc[(std::size_t)r * 256 + i];
        const float ws = rs[(std::size_t)r * 256 + i];
        const float gc = c[(std::size_t)r * 128 + i];
        const float gs = s[(std::size_t)r * 128 + i];
        worst = std::max(worst, (double)std::fabs(gc - wc));
        worst = std::max(worst, (double)std::fabs(gs - ws));
        // The bf16 table against the reference's values rounded: the
        // large-argument error crosses a bf16 tie now and then.
        auto bf = [](float x) {
          std::uint32_t u;
          std::memcpy(&u, &x, 4);
          u += 0x7fffu + ((u >> 16) & 1u);
          u &= 0xffff0000u;
          float o;
          std::memcpy(&o, &u, 4);
          return o;
        };
        bf_off += bf(wc) != cb[(std::size_t)r * 128 + i];
        bf_off += bf(ws) != sb[(std::size_t)r * 128 + i];
      }
    }
    std::printf("  %s: rotary worst %.3g (text, refs) %.3g (image), "
                "bf16 entries off %d of %d\n",
                tag, worst_small, worst_large, bf_off, lay.rows() * 256);
    EXPECT_TRUE(worst_small < 1e-6);
    EXPECT_TRUE(worst_large < 2e-4);
    EXPECT_TRUE(bf_off <= lay.rows() * 256 / 500);
  }
}

TEST(ideogram46_layout, the_schedule_is_the_references)
{
  const fs::path dir = golden_dir_();
  if (dir.empty()) {
    std::printf("  [skip] VPIPE_IDEOGRAM46_GOLDEN unset\n");
    return;
  }
  FlexData d;
  ASSERT_TRUE(read_json_(dir / "sched.json", &d));
  const FlexData cases = at_(d, "cases");
  int n_cases = 0, off = 0, total = 0;
  double worst_mean = 0.0;
  for (std::size_t k = 0; k < len_(cases); ++k) {
    const FlexData c = el_(cases, k);
    const int n = (int)at_(c, "n").as_int();
    const int h = (int)at_(c, "h").as_int(), w = (int)at_(c, "w").as_int();
    const double mu =
        has_(c, "mu") ? at_(c, "mu").as_real() : ig::kDefaultMu;
    const double sd =
        has_(c, "std") ? at_(c, "std").as_real() : ig::kDefaultStd;
    const double al =
        has_(c, "alpha") ? at_(c, "alpha").as_real() : ig::kDefaultAlpha;
    worst_mean = std::max(
        worst_mean,
        std::fabs(ig::schedule_mean(h, w, mu, al) - at_(c, "mean").as_real()));
    const auto got = ig::schedule(n, h, w, mu, sd, al);
    const FlexData want = at_(c, "steps");
    ASSERT_TRUE(got.size() == len_(want));
    if (got.size() != len_(want)) { continue; }
    for (std::size_t i = 0; i < got.size(); ++i) {
      const FlexData st = el_(want, i);
      const float wt = (float)el_(st, 0).as_real();
      const float ws = (float)el_(st, 1).as_real();
      off += got[i].t != wt;
      off += got[i].s != ws;
      total += 2;
      if (got[i].t != wt || got[i].s != ws) {
        std::printf("    n %d %dx%d step %zu: (%.9g, %.9g) want "
                    "(%.9g, %.9g)\n",
                    n, h, w, i, got[i].t, got[i].s, wt, ws);
      }
    }
    ++n_cases;
  }
  std::printf("  %d cases, %d of %d times off, mean worst %.3g\n", n_cases,
              off, total, worst_mean);
  EXPECT_TRUE(n_cases > 50);
  EXPECT_TRUE(off == 0);
  EXPECT_TRUE(worst_mean < 1e-15);
}

TEST(ideogram46_layout, the_packings_are_the_references)
{
  const fs::path dir = golden_dir_();
  if (dir.empty()) {
    std::printf("  [skip] VPIPE_IDEOGRAM46_GOLDEN unset\n");
    return;
  }
  FlexData man;
  ASSERT_TRUE(read_json_(dir / "pack_manifest.json", &man));
  const auto mean = read_raw_<float>(file_(dir, man, "mean"));
  const auto var = read_raw_<float>(file_(dir, man, "var"));
  const auto z = read_raw_<float>(file_(dir, man, "ref_latent"));
  const auto tok = read_raw_<float>(file_(dir, man, "ref_tokens"));
  const auto dt = read_raw_<float>(file_(dir, man, "dec_tokens"));
  const auto dl = read_raw_<float>(file_(dir, man, "dec_latent"));
  const int LH = (int)at_(man, "LH").as_int();
  const int LW = (int)at_(man, "LW").as_int();
  const int gh2 = (int)at_(man, "gh2").as_int();
  const int gw2 = (int)at_(man, "gw2").as_int();
  ASSERT_TRUE(mean.size() == 128 && var.size() == 128);
  if (mean.size() != 128 || var.size() != 128) { return; }

  // The VAE's whitening as MetalFlux2Vae applies it (channel c*4 + py*2
  // + px of the patchified latent), with the statistics read the way
  // this model reads them: index (py*2 + px)*32 + c.
  // (MetalFlux2Vae::bn_source: the index the VAE's fold reads.)
  genai::MetalFlux2Vae::Config vc;
  vc.patch = 2;
  vc.latent_channels = 32;
  vc.bn_token_order = true;
  auto stat = [&](const std::vector<float>& v, int cc) {
    return v[(std::size_t)genai::MetalFlux2Vae::bn_source(cc, vc)];
  };
  // Reference encode: whiten the patchified latent, then 4x4 tokens.
  const int h2 = LH / 2, w2 = LW / 2;
  std::vector<float> pat((std::size_t)128 * h2 * w2);
  for (int cc = 0; cc < 128; ++cc) {
    const int c = cc / 4, py = (cc % 4) / 2, px = cc % 2;
    const float m = stat(mean, cc);
    const float sd = std::sqrt(stat(var, cc) + 1e-4f);
    for (int i = 0; i < h2; ++i) {
      for (int j = 0; j < w2; ++j) {
        const float x =
            z[((std::size_t)c * LH + 2 * i + py) * LW + 2 * j + px];
        pat[((std::size_t)cc * h2 + i) * w2 + j] = (x - m) / sd;
      }
    }
  }
  std::vector<float> got(tok.size());
  ig::patchified_to_ref_tokens(pat.data(), h2, w2, got.data());
  double worst = 0.0;
  for (std::size_t i = 0; i < tok.size(); ++i) {
    worst = std::max(worst, (double)std::fabs(got[i] - tok[i]));
  }
  std::printf("  reference tokens worst %.3g\n", worst);
  EXPECT_TRUE(worst < 1e-5);

  // Decode: tokens -> patchified (a permutation), de-whitened by the
  // same statistics, unpatchified -> the reference's latent plane.
  std::vector<float> dp((std::size_t)128 * gh2 * gw2);
  ig::tokens_to_patchified(dt.data(), gh2, gw2, dp.data());
  double worst_d = 0.0;
  for (int cc = 0; cc < 128; ++cc) {
    const int c = cc / 4, py = (cc % 4) / 2, px = cc % 2;
    const float m = stat(mean, cc);
    const float sd = std::sqrt(stat(var, cc) + 1e-4f);
    for (int i = 0; i < gh2; ++i) {
      for (int j = 0; j < gw2; ++j) {
        const float x = dp[((std::size_t)cc * gh2 + i) * gw2 + j] * sd + m;
        const float w = dl[((std::size_t)c * 2 * gh2 + 2 * i + py) *
                               (2 * gw2) +
                           2 * j + px];
        worst_d = std::max(worst_d, (double)std::fabs(x - w));
      }
    }
  }
  std::printf("  decoded latent worst %.3g\n", worst_d);
  EXPECT_TRUE(worst_d < 1e-5);

  // tokens -> patchified -> tokens is the identity.
  std::vector<float> back(dt.size());
  ig::patchified_to_tokens(dp.data(), gh2, gw2, back.data());
  EXPECT_TRUE(std::memcmp(back.data(), dt.data(), dt.size() * 4) == 0);
}

TEST(ideogram46_layout, sizes_and_templates)
{
  std::string why;
  EXPECT_TRUE(ig::check_image_size(1024, 1024, &why));
  EXPECT_TRUE(ig::check_image_size(256, 1536, &why));
  EXPECT_TRUE(!ig::check_image_size(255, 1024, &why));
  EXPECT_TRUE(!ig::check_image_size(256, 1537, &why));     // aspect > 6
  EXPECT_TRUE(!ig::check_image_size(4112, 4096, &why));    // > 4096^2
  EXPECT_TRUE(ig::check_image_size(8192, 2048, &why));
  int w = 0, h = 0;
  ig::snap_reference_size(1000, 750, &w, &h);
  EXPECT_TRUE(w == 992 && h == 736);
  ig::snap_reference_size(8000, 6000, &w, &h);
  // scale sqrt(4096^2 / 48e6) = 0.59119..: 4729.5 -> 4704, 3547 -> 3520.
  EXPECT_TRUE(w == 4704 && h == 3520);
  ig::snap_reference_size(20, 10, &w, &h);
  EXPECT_TRUE(w == 32 && h == 32);
  EXPECT_TRUE(ig::prompt_template("a cat", false) ==
              "<|im_start|>user\na cat<|im_end|>\n<|im_start|>assistant\n");
  EXPECT_TRUE(ig::prompt_template("a cat", true) ==
              "<|im_start|>user\na cat<|im_end|>\n");
  EXPECT_TRUE(std::isinf(ig::probit(0.0)) && ig::probit(0.0) < 0);
  EXPECT_TRUE(std::fabs(ig::probit(0.975) - 1.959963984540054) < 1e-14);
  EXPECT_TRUE(std::fabs(ig::probit(1e-10) + 6.361340902404056) < 1e-12);
}
