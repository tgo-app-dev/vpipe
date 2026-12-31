// CodecOPSD codec pruning: vpipe's port against the authors' code.
//
// VPIPE_CODECOPSD_GOLDEN: a dir of cases written by
// tools/dump_codecopsd_golden.py (the authors' x264 re-encode, their
// reader's per-macroblock signals, and codec.py's per-token signals and
// masks). Unset, the golden tests skip.

#include "minitest.h"

#include "common/ffmpeg-libraries.h"
#include "common/flex-data.h"
#include "common/session.h"
#include "apple-silicon/metal-compute/metal-compute.h"
#include "generative-models/minimax-h3/codec-estimate.h"
#include "heap-peak.h"
#include "generative-models/minimax-h3/codec-h264-reader.h"
#include "generative-models/minimax-h3/codec-pruning.h"
#include "generative-models/minimax-h3/codec-x264.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace vpipe;
namespace cp = vpipe::genai::codecopsd;
namespace fs = std::filesystem;

namespace {

template <typename T>
std::vector<T>
read_all_(const fs::path& p)
{
  std::ifstream f(p, std::ios::binary);
  std::vector<char> b((std::istreambuf_iterator<char>(f)),
                      std::istreambuf_iterator<char>());
  std::vector<T> v(b.size() / sizeof(T));
  if (!v.empty()) { std::memcpy(v.data(), b.data(), v.size() * sizeof(T)); }
  return v;
}

struct Case {
  std::string name;
  bool video = false;
  int frames = 0, h = 0, w = 0, hp = 0, wp = 0;
  double drop = 0.0;
  int out_h = 0, out_w = 0;
  cp::MacroblockSignals mb;
  std::vector<float> tok_motion, tok_residual;
  std::vector<std::uint8_t> keep, vlm_keep, frames_u8;
  int tt = 0, th = 0, tw = 0;
  struct Vision { int gh, gw; std::vector<std::uint8_t> keep; };
  std::vector<Vision> vision;
};

bool
load_case_(const fs::path& d, Case* c)
{
  std::ifstream mf(d / "meta.json");
  if (!mf) { return false; }
  std::stringstream ss;
  ss << mf.rdbuf();
  const FlexData meta = FlexData::from_json(ss.str());
  auto O = [&](const char* k) { return meta.as_object().at(k); };
  c->name = d.filename().string();
  c->video = O("kind").as_string() == "video";
  c->frames = (int)O("frames").as_int();
  c->h = (int)O("height").as_int();
  c->w = (int)O("width").as_int();
  c->hp = (int)O("pad_height").as_int();
  c->wp = (int)O("pad_width").as_int();
  c->drop = O("drop").is_null() ? 0.0 : O("drop").as_real();
  c->out_h = (int)O("out_h").as_int();
  c->out_w = (int)O("out_w").as_int();
  const FlexData ts = O("token_shape");
  c->tt = (int)ts.as_array()[0].as_int();
  c->th = (int)ts.as_array()[1].as_int();
  c->tw = (int)ts.as_array()[2].as_int();
  c->mb.frames = c->frames;
  c->mb.mb_h = c->hp / 16;
  c->mb.mb_w = c->wp / 16;
  c->mb.motion = read_all_<std::int32_t>(d / "motion.i32");
  c->mb.residual = read_all_<std::int32_t>(d / "residual.i32");
  c->mb.skip = read_all_<std::uint8_t>(d / "skip.u8");
  c->tok_motion = read_all_<float>(d / "tok_motion.f32");
  c->tok_residual = read_all_<float>(d / "tok_residual.f32");
  c->keep = read_all_<std::uint8_t>(d / "keep.u8");
  c->vlm_keep = read_all_<std::uint8_t>(d / "vlm_keep.u8");
  c->frames_u8 = read_all_<std::uint8_t>(d / "frames.u8");
  if (meta.as_object().contains("vision")) {
    const FlexData vis = O("vision");
    for (std::size_t vi = 0; vi < vis.as_array().size(); ++vi) {
      const FlexData vv = vis.as_array()[vi];
      Case::Vision x;
      x.gh = (int)vv.as_array()[0].as_int();
      x.gw = (int)vv.as_array()[1].as_int();
      x.keep = read_all_<std::uint8_t>(d / vv.as_array()[2].as_string());
      c->vision.push_back(std::move(x));
    }
  }
  return true;
}

std::vector<Case>
cases_()
{
  std::vector<Case> out;
  const char* g = std::getenv("VPIPE_CODECOPSD_GOLDEN");
  if (g == nullptr) { return out; }
  std::vector<fs::path> dirs;
  for (const auto& e : fs::directory_iterator(g)) {
    if (e.is_directory() && fs::exists(e.path() / "meta.json")) {
      dirs.push_back(e.path());
    }
  }
  std::sort(dirs.begin(), dirs.end());
  for (const fs::path& d : dirs) {
    Case c;
    if (load_case_(d, &c)) { out.push_back(std::move(c)); }
  }
  return out;
}

std::size_t
differ_(const std::vector<std::uint8_t>& a, const std::vector<std::uint8_t>& b)
{
  if (a.size() != b.size()) { return (std::size_t)-1; }
  std::size_t n = 0;
  for (std::size_t i = 0; i < a.size(); ++i) { n += a[i] != b[i] ? 1 : 0; }
  return n;
}

}  // namespace

TEST(codecopsd, frame_groups_follow_the_vae)
{
  // 17n + 5 frames -> 5n + 2 token frames; one frame -> one.
  EXPECT_TRUE(cp::frame_groups(1).size() == 1);
  EXPECT_TRUE(cp::frame_groups(22).size() == 7);
  EXPECT_TRUE(cp::frame_groups(124).size() == 37);
  const std::vector<int> g = cp::frame_groups(22);
  const std::vector<int> want = {0, 1, 5, 9, 13, 17, 18};
  EXPECT_TRUE(g == want);
  // V1.5's drop by the output's area.
  EXPECT_TRUE(std::fabs(cp::v15_video_drop(480, 832) - 0.66) < 1e-12);
  EXPECT_TRUE(std::fabs(cp::v15_video_drop(768, 1344) - 0.70) < 1e-12);
  EXPECT_TRUE(std::fabs(cp::v15_video_drop(320, 576) - 0.66) < 1e-12);
  EXPECT_TRUE(std::fabs(cp::v15_video_drop(1088, 1920) - 0.70) < 1e-12);
}

// From the reader's signals: codec.py's per-token signals and masks bit
// for bit.
TEST(codecopsd, the_policy_is_codec_py)
{
  const std::vector<Case> cs = cases_();
  if (cs.empty()) {
    std::printf("  SKIP: VPIPE_CODECOPSD_GOLDEN unset\n");
    return;
  }
  for (const Case& c : cs) {
    cp::TokenSignals ts;
    std::string err;
    ASSERT_TRUE(cp::token_signals(c.mb, &ts, &err));
    const bool shape = ts.t == c.tt && ts.h == c.th && ts.w == c.tw;
    std::size_t dm = 0, dr = 0;
    if (shape && ts.motion.size() == c.tok_motion.size()) {
      for (std::size_t i = 0; i < ts.motion.size(); ++i) {
        dm += ts.motion[i] != c.tok_motion[i] ? 1 : 0;
        dr += ts.residual[i] != c.tok_residual[i] ? 1 : 0;
      }
    }
    cp::Masks m;
    ASSERT_TRUE(cp::masks_from_signals(
        ts, c.video ? cp::Kind::kVideo : cp::Kind::kImage, c.hp, c.wp,
        c.drop, true, 0.25, &m, &err));
    const std::size_t dk = differ_(m.keep, c.keep);
    const std::size_t dv = differ_(m.vlm_keep, c.vlm_keep);
    std::printf("[codecopsd] %-14s %dx%dx%d tokens: signals %zu / %zu off, "
                "keep %zu off (kept %zu of %zu, drop %.4f), vlm %zu off\n",
                c.name.c_str(), ts.t, ts.h, ts.w, dm, dr, dk, m.kept(),
                m.keep.size(), c.drop, dv);
    EXPECT_TRUE(shape && dm == 0 && dr == 0 && dk == 0 && dv == 0);
  }
}

// The reflect pad is codec.py's to_rgb24, byte for byte, and its sides
// the golden's.
TEST(codecopsd, the_pad_is_to_rgb24)
{
  const std::vector<Case> cs = cases_();
  for (const Case& c : cs) {
    // frames.u8 is interleaved [T, h, w, 3]; to planar first.
    const int T = c.video ? c.frames : 1;
    std::vector<std::uint8_t> planar(c.frames_u8.size());
    const std::size_t plane = (std::size_t)c.h * c.w;
    for (int f = 0; f < T; ++f) {
      for (std::size_t i = 0; i < plane; ++i) {
        for (int k = 0; k < 3; ++k) {
          planar[((std::size_t)f * 3 + k) * plane + i] =
              c.frames_u8[((std::size_t)f * plane + i) * 3 + k];
        }
      }
    }
    std::vector<std::uint8_t> out;
    int H = 0, W = 0;
    cp::pad_to_tokens(planar.data(), T, c.h, c.w, &out, &H, &W);
    EXPECT_TRUE(H == c.hp && W == c.wp);
    // Inside the picture the bytes are the frame's; past it, mirrored.
    bool ok = true;
    for (int y = 0; y < H && ok; ++y) {
      for (int x = 0; x < W && ok; ++x) {
        const int sy = y < c.h ? y : 2 * (c.h - 1) - y;
        const int sx = x < c.w ? x : 2 * (c.w - 1) - x;
        for (int k = 0; k < 3; ++k) {
          ok = ok && out[((std::size_t)y * W + x) * 3 + k] ==
                         c.frames_u8[((std::size_t)sy * c.w + sx) * 3 + k];
        }
      }
    }
    EXPECT_TRUE(ok);
  }
}

// The text encoder's vision tokens from a reference's mask: the authors'
// vision_token_keep bit for bit (pictures resampled; a video's blocks at
// 2 fps in pairs of sampled frames).
TEST(codecopsd, vision_tokens_follow_the_mask)
{
  const std::vector<Case> cs = cases_();
  if (cs.empty()) { return; }
  for (const Case& c : cs) {
    cp::Masks m;
    m.t = c.tt;
    m.h = c.th;
    m.w = c.tw;
    m.keep = c.keep;
    m.vlm_keep = c.vlm_keep;
    for (const Case::Vision& v : c.vision) {
      std::vector<std::uint8_t> got;
      std::string err;
      bool ok = false;
      if (c.video) {
        std::vector<int> picked;
        std::vector<float> secs;
        const int blocks = (int)(std::ceil(
            (double)(c.frames / 12 + 1) / 2.0));
        (void)blocks;
        // the blocks the tower makes: ceil(sampled / 2)
        int nsampled = 0;
        for (double cur = 0.0; std::nearbyint(cur) < c.frames; cur += 12.0) {
          ++nsampled;
        }
        ok = cp::vision_keep_video(m, c.frames, 24.0, 2.0, 2,
                                   (nsampled + 1) / 2, v.gh, v.gw, &got,
                                   &err);
      } else {
        ok = cp::vision_keep_picture(m, v.gh, v.gw, &got, &err);
      }
      const std::size_t d = ok ? differ_(got, v.keep) : (std::size_t)-1;
      std::printf("[codecopsd] %-14s vision grid %dx%d: %zu tokens, %zu off "
                  "%s\n", c.name.c_str(), v.gh, v.gw, v.keep.size(), d,
                  err.c_str());
      EXPECT_TRUE(ok && d == 0);
    }
  }
}

// vpipe's reader against the authors' on the same bitstream: the three
// per-macroblock signals bit for bit.
TEST(codecopsd, the_reader_reads_as_the_authors)
{
  const std::vector<Case> cs = cases_();
  const char* g = std::getenv("VPIPE_CODECOPSD_GOLDEN");
  for (const Case& c : cs) {
    const fs::path p = fs::path(g) / c.name / "condition.h264";
    if (!fs::exists(p)) { continue; }
    const std::vector<std::uint8_t> bs = read_all_<std::uint8_t>(p);
    cp::MacroblockSignals mb;
    std::string err;
    const bool ok = cp::read_h264(bs.data(), bs.size(), c.mb.frames, c.hp,
                                  c.wp, &mb, &err);
    if (ok && std::getenv("VPIPE_CODECOPSD_DUMP") != nullptr) {
      std::ofstream(fs::path(std::getenv("VPIPE_CODECOPSD_DUMP")) /
                        (c.name + ".res.i32"), std::ios::binary)
          .write((const char*)mb.residual.data(),
                 (std::streamsize)(mb.residual.size() * 4));
    }
    std::size_t dm = 0, dr = 0, ds = 0, first = (std::size_t)-1;
    if (ok) {
      for (std::size_t i = 0; i < mb.motion.size(); ++i) {
        const bool d = mb.motion[i] != c.mb.motion[i] ||
                       mb.residual[i] != c.mb.residual[i] ||
                       mb.skip[i] != c.mb.skip[i];
        dm += mb.motion[i] != c.mb.motion[i];
        dr += mb.residual[i] != c.mb.residual[i];
        ds += mb.skip[i] != c.mb.skip[i];
        if (d && first == (std::size_t)-1) { first = i; }
      }
    }
    std::printf("[codecopsd] %-14s reader %s: motion %zu / residual %zu / "
                "skip %zu of %zu off%s\n", c.name.c_str(),
                ok ? "ok" : err.c_str(), dm, dr, ds, c.mb.motion.size(),
                first == (std::size_t)-1 ? "" :
                (" (first at frame " +
                 std::to_string(first / (c.mb.mb_h * c.mb.mb_w)) + " mb " +
                 std::to_string(first % (c.mb.mb_h * c.mb.mb_w)) + ": " +
                 std::to_string(mb.residual[first]) + " vs " +
                 std::to_string(c.mb.residual[first]) + ")").c_str());
    EXPECT_TRUE(ok && dm == 0 && dr == 0 && ds == 0);
  }
}

// The exact route end to end: the frames re-encoded by the libx264 the
// loaded FFmpeg carries (as the authors' command line does) and read by
// vpipe's reader, against the signals the authors' pipeline read.
TEST(codecopsd, the_exact_route_is_the_authors)
{
  const std::vector<Case> cs = cases_();
  if (cs.empty()) { return; }
  Session s;
  const FFmpegLibraries* libs = nullptr;
  try {
    libs = s.ffmpeg_libraries();
  } catch (...) {
    libs = nullptr;
  }
  if (libs == nullptr || !cp::x264_available(*libs)) {
    std::printf("[codecopsd] SKIP: the loaded FFmpeg has no libx264\n");
    return;
  }
  for (const Case& c : cs) {
    const int T = c.video ? c.frames : 1;
    const std::size_t plane = (std::size_t)c.h * c.w;
    std::vector<std::uint8_t> planar(c.frames_u8.size());
    for (int f = 0; f < T; ++f) {
      for (std::size_t i = 0; i < plane; ++i) {
        for (int k = 0; k < 3; ++k) {
          planar[((std::size_t)f * 3 + k) * plane + i] =
              c.frames_u8[((std::size_t)f * plane + i) * 3 + k];
        }
      }
    }
    std::vector<std::uint8_t> rgb;
    int H = 0, W = 0;
    cp::pad_to_tokens(planar.data(), T, c.h, c.w, &rgb, &H, &W);
    cp::MacroblockSignals mb;
    std::string err;
    bool ok = false;
    const std::size_t grew = vpipe::test::heap_peak_growth([&] {
      ok = cp::exact_signals(*libs, rgb.data(), T, H, W,
                             c.video ? cp::Kind::kVideo : cp::Kind::kImage,
                             &mb, &err);
    });
    const std::size_t booked = cp::exact_scratch_bytes(T, H, W);
    std::printf("[codecopsd] %-14s exact heap %.1f of %.1f MB booked\n",
                c.name.c_str(), grew / 1048576.0, booked / 1048576.0);
    EXPECT_TRUE(grew <= booked);
    std::size_t off = 0;
    if (ok) {
      for (std::size_t i = 0; i < mb.motion.size(); ++i) {
        off += mb.motion[i] != c.mb.motion[i] ||
               mb.residual[i] != c.mb.residual[i] ||
               mb.skip[i] != c.mb.skip[i];
      }
    }
    std::printf("[codecopsd] %-14s exact %s: %zu of %zu macroblocks off\n",
                c.name.c_str(), ok ? "ok" : err.c_str(), off,
                c.mb.motion.size());
    EXPECT_TRUE(ok && off == 0);
  }
}

// THE GPU ESTIMATE: its signals are tools/dump_codecopsd_estimate.py's
// (est_*.i32 / .u8 beside each golden) bit for bit, and its masks are
// reported against the reader's -- the estimate's quality, held to a
// floor well under what it measured (pictures 0.76-0.91, videos
// 0.56-0.83 Jaccard of the DiT's tokens).
TEST(codecopsd, the_gpu_estimate_is_its_reference)
{
  const std::vector<Case> cs = cases_();
  if (cs.empty()) { return; }
  const char* g = std::getenv("VPIPE_CODECOPSD_GOLDEN");
  Session s;
  std::string err;
  auto est = cp::GpuEstimator::create(s.metal_compute(), &err);
  ASSERT_TRUE(est != nullptr);
  if (est == nullptr) {
    std::printf("[codecopsd] %s\n", err.c_str());
    return;
  }
  int ran = 0;
  for (const Case& c : cs) {
    const fs::path d = fs::path(g) / c.name;
    if (!fs::exists(d / "est_motion.i32")) { continue; }
    const int T = c.video ? c.frames : 1;
    const std::size_t plane = (std::size_t)c.h * c.w;
    std::vector<std::uint8_t> planar(c.frames_u8.size());
    for (int f = 0; f < T; ++f) {
      for (std::size_t i = 0; i < plane; ++i) {
        for (int k = 0; k < 3; ++k) {
          planar[((std::size_t)f * 3 + k) * plane + i] =
              c.frames_u8[((std::size_t)f * plane + i) * 3 + k];
        }
      }
    }
    std::vector<std::uint8_t> rgb;
    int H = 0, W = 0;
    cp::pad_to_tokens(planar.data(), T, c.h, c.w, &rgb, &H, &W);
    const cp::Kind kind = c.video ? cp::Kind::kVideo : cp::Kind::kImage;
    cp::MacroblockSignals mb;
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = est->run(rgb.data(), T, H, W, kind, &mb, &err);
    const double ms = 1e3 * std::chrono::duration<double>(
                                std::chrono::steady_clock::now() - t0)
                                .count();
    ASSERT_TRUE(ok);
    if (!ok) {
      std::printf("[codecopsd] %s: %s\n", c.name.c_str(), err.c_str());
      continue;
    }
    // It holds what the plan books for it, to the byte.
    const std::uint64_t held = est->held_bytes();
    const std::uint64_t booked = cp::GpuEstimator::scratch_bytes(T, H, W);
    EXPECT_TRUE(held == booked);
    est->release_scratch();
    EXPECT_TRUE(est->held_bytes() == 0);
    const auto rm = read_all_<std::int32_t>(d / "est_motion.i32");
    const auto rr = read_all_<std::int32_t>(d / "est_residual.i32");
    const auto rs = read_all_<std::uint8_t>(d / "est_skip.u8");
    const auto rq = read_all_<std::int32_t>(d / "est_qp.i32");
    std::size_t off = 0;
    const bool sized = rm.size() == mb.motion.size() &&
                       rr.size() == mb.residual.size() &&
                       rs.size() == mb.skip.size();
    if (sized) {
      for (std::size_t i = 0; i < rm.size(); ++i) {
        off += rm[i] != mb.motion[i] || rr[i] != mb.residual[i] ||
               rs[i] != mb.skip[i];
      }
    }
    const bool qps = std::vector<int>(rq.begin(), rq.end()) == est->qps();
    // The masks the estimate gives, against the reader's.
    cp::TokenSignals ts;
    cp::Masks m;
    double jac = 0.0;
    if (cp::token_signals(mb, &ts, &err) &&
        cp::masks_from_signals(ts, kind, H, W, c.drop, true, 0.25, &m,
                               &err) &&
        m.keep.size() == c.keep.size()) {
      std::size_t a = 0, u = 0;
      for (std::size_t i = 0; i < m.keep.size(); ++i) {
        a += m.keep[i] && c.keep[i];
        u += m.keep[i] || c.keep[i];
      }
      jac = u == 0 ? 1.0 : (double)a / (double)u;
    }
    std::printf("[codecopsd] %-14s estimate %.1f ms: %zu of %zu macroblocks "
                "off the reference, qps %s; masks Jaccard %.3f against the "
                "reader's (kept %zu / %zu); held %.1f of %.1f MB booked\n",
                c.name.c_str(), ms, off, rm.size(), qps ? "equal" : "DIFFER",
                jac, m.kept(),
                (std::size_t)std::count(c.keep.begin(), c.keep.end(), 1),
                held / 1048576.0, booked / 1048576.0);
    EXPECT_TRUE(sized && off == 0 && qps);
    EXPECT_TRUE(jac >= (c.video ? 0.45 : 0.65));
    ++ran;
  }
  std::printf("[codecopsd] estimate: %d case(s) held to the reference\n",
              ran);
  EXPECT_TRUE(ran > 0);
}

// ---- the layout's cut (model-free) -------------------------------------

#include "generative-models/minimax-h3/minimax-h3-layout.h"

namespace {

namespace h3l = vpipe::genai::minimax_h3;

bool
same_layout_(const h3l::PackedLayout& a, const h3l::PackedLayout& b)
{
  auto runs_eq = [](const std::vector<h3l::RowRun>& x,
                    const std::vector<h3l::RowRun>& y) {
    if (x.size() != y.size()) { return false; }
    for (std::size_t i = 0; i < x.size(); ++i) {
      if (x[i].start != y[i].start || x[i].count != y[i].count) {
        return false;
      }
    }
    return true;
  };
  return a.position_ids == b.position_ids && a.token_tags == b.token_tags &&
         a.seq_len == b.seq_len && a.num_text_rows == b.num_text_rows &&
         a.condition_start == b.condition_start &&
         a.num_condition_rows == b.num_condition_rows &&
         a.audio_start == b.audio_start &&
         a.num_audio_rows == b.num_audio_rows &&
         a.video_start == b.video_start &&
         a.num_video_rows == b.num_video_rows &&
         a.video_indices == b.video_indices &&
         a.audio_indices == b.audio_indices &&
         runs_eq(a.video_runs, b.video_runs) &&
         runs_eq(a.audio_runs, b.audio_runs) &&
         a.num_condition_video_rows == b.num_condition_video_rows &&
         a.num_condition_audio_rows == b.num_condition_audio_rows &&
         a.ref2va == b.ref2va;
}

}  // namespace

// A pruned layout is the full one with the rows left out: every kept row
// at its own position and tag, the index vectors the kept ones renumbered
// -- what CodecOPSD's ComfyUI patch builds (pruned_layout: the full
// PackedLayout, then position_ids[keep], indices through a cumsum).
TEST(codecopsd, a_pruned_layout_is_the_full_one_cut)
{
  // [text 40 rows, a vision block tagged video] + an image, a soundtrack
  // alone, a clip with its soundtrack; target 7 x 8 x 12, 120 latents.
  std::vector<int> tags(40, h3l::kTextTag);
  for (int i = 10; i < 22; ++i) { tags[(std::size_t)i] = h3l::kVideoTag; }
  std::vector<h3l::Reference> refs(3);
  refs[0].kind = h3l::Reference::Kind::kImage;
  refs[0].num_latent_frames = 1;
  refs[0].latent_height = 8;
  refs[0].latent_width = 6;
  refs[1].kind = h3l::Reference::Kind::kAudio;
  refs[1].num_audio_latents = 30;
  refs[2].kind = h3l::Reference::Kind::kVideo;
  refs[2].num_latent_frames = 7;
  refs[2].latent_height = 6;
  refs[2].latent_width = 10;
  refs[2].num_audio_latents = 60;
  h3l::PackedLayout full;
  ASSERT_TRUE(h3l::build_ref2va_packed_sequence(tags, refs, 7, 8, 12, 120,
                                                2, 2, 2, &full));
  if (full.seq_len == 0) { return; }

  // Every row kept: the layout itself.
  std::vector<std::uint8_t> ones((std::size_t)full.seq_len, 1);
  h3l::PackedLayout same;
  std::string err;
  ASSERT_TRUE(h3l::prune_packed_layout(full, ones, &same, &err));
  EXPECT_TRUE(same_layout_(full, same));

  // A cut: some text rows of the vision block, half the image's rows,
  // the clip's rows by a pattern.
  std::vector<std::uint8_t> text_keep(40, 1);
  for (int i = 12; i < 20; i += 2) { text_keep[(std::size_t)i] = 0; }
  std::vector<std::vector<std::uint8_t>> rk(3);
  rk[0].assign(12, 1);
  for (int i = 0; i < 12; i += 2) { rk[0][(std::size_t)i] = 0; }
  rk[2].assign(7 * 3 * 5, 0);
  for (std::size_t i = 0; i < rk[2].size(); ++i) {
    rk[2][i] = (i * 7 % 10) < 3 ? 1 : 0;
  }
  std::vector<std::uint8_t> keep;
  ASSERT_TRUE(h3l::ref2va_row_keep(full, refs, text_keep, rk, &keep, &err));
  if (keep.size() != (std::size_t)full.seq_len) { return; }
  // The image's run and the clip's run carry their keeps at their starts.
  ASSERT_TRUE(full.video_runs.size() == 3);
  if (full.video_runs.size() != 3) { return; }
  bool placed = true;
  for (int j = 0; j < 12; ++j) {
    placed = placed && keep[(std::size_t)(full.video_runs[0].start + j)] ==
                           rk[0][(std::size_t)j];
  }
  for (std::size_t j = 0; j < rk[2].size(); ++j) {
    placed = placed &&
             keep[(std::size_t)full.video_runs[1].start + j] == rk[2][j];
  }
  EXPECT_TRUE(placed);

  h3l::PackedLayout cut;
  ASSERT_TRUE(h3l::prune_packed_layout(full, keep, &cut, &err));
  std::vector<int> new_of((std::size_t)full.seq_len, -1);
  int m = 0;
  for (int i = 0; i < full.seq_len; ++i) {
    if (keep[(std::size_t)i] != 0) { new_of[(std::size_t)i] = m++; }
  }
  EXPECT_TRUE(cut.seq_len == m);
  bool rows = (int)cut.token_tags.size() == m;
  for (int i = 0; rows && i < full.seq_len; ++i) {
    const int j = new_of[(std::size_t)i];
    if (j < 0) { continue; }
    rows = cut.token_tags[(std::size_t)j] ==
               full.token_tags[(std::size_t)i] &&
           cut.position_ids[(std::size_t)3 * j] ==
               full.position_ids[(std::size_t)3 * i] &&
           cut.position_ids[(std::size_t)3 * j + 1] ==
               full.position_ids[(std::size_t)3 * i + 1] &&
           cut.position_ids[(std::size_t)3 * j + 2] ==
               full.position_ids[(std::size_t)3 * i + 2];
  }
  EXPECT_TRUE(rows);
  // The indices: the full ones kept and renumbered, conditioning first.
  std::vector<int> vi;
  int lead = 0;
  for (std::size_t k = 0; k < full.video_indices.size(); ++k) {
    const int j = new_of[(std::size_t)full.video_indices[k]];
    if (j < 0) { continue; }
    vi.push_back(j);
    if ((int)k < full.num_condition_video_rows) { ++lead; }
  }
  EXPECT_TRUE(cut.video_indices == vi);
  EXPECT_TRUE(cut.num_condition_video_rows == lead);
  // The conditioning COUNT is the video rows', whatever soundtrack rows
  // sit among them (a clip's ahead of it, one alone between references):
  // the generated rows start there in video_indices order, which is how
  // generate-video reads them back. Counted over the sequence it had
  // taken in the audio rows and left the clip's last rows out -- a roll
  // of the decoded clip.
  EXPECT_TRUE(full.num_condition_rows == full.num_condition_video_rows);
  EXPECT_TRUE(cut.num_condition_rows == lead);
  auto generated_at_lead = [](const h3l::PackedLayout& L) {
    const std::size_t k = (std::size_t)L.num_condition_rows;
    return k < L.video_indices.size() && L.video_indices[k] == L.video_start;
  };
  EXPECT_TRUE(generated_at_lead(full) && generated_at_lead(cut));
  // The same with the clip's last latent frame dropped whole, and its
  // first kept: rows left out at the end of the conditioning block.
  {
    std::vector<std::vector<std::uint8_t>> rk2 = rk;
    const std::size_t per = 3 * 5;
    for (std::size_t i = 0; i < rk2[2].size(); ++i) {
      rk2[2][i] = i >= rk2[2].size() - per ? 0 : (i < per ? 1 : rk2[2][i]);
    }
    std::vector<std::uint8_t> keep2;
    ASSERT_TRUE(
        h3l::ref2va_row_keep(full, refs, text_keep, rk2, &keep2, &err));
    h3l::PackedLayout cut2;
    ASSERT_TRUE(h3l::prune_packed_layout(full, keep2, &cut2, &err));
    int lead2 = 0;
    for (int k = 0; k < full.num_condition_video_rows; ++k) {
      lead2 += keep2[(std::size_t)full.video_indices[(std::size_t)k]] ? 1 : 0;
    }
    EXPECT_TRUE(cut2.num_condition_video_rows == lead2);
    EXPECT_TRUE(cut2.num_condition_rows == lead2);
    EXPECT_TRUE(generated_at_lead(cut2));
  }
  EXPECT_TRUE(cut.num_text_rows == 40 - 4);
  EXPECT_TRUE(cut.num_video_rows == full.num_video_rows);
  EXPECT_TRUE(cut.num_audio_rows == full.num_audio_rows);
  EXPECT_TRUE(cut.audio_indices.size() == full.audio_indices.size());
  // The runs cover the indices, in order, contiguous each.
  std::vector<int> from_runs;
  for (const auto& r : cut.video_runs) {
    for (int k = 0; k < r.count; ++k) { from_runs.push_back(r.start + k); }
  }
  EXPECT_TRUE(from_runs == cut.video_indices);
  // The generated rows are one run at the end, untouched.
  EXPECT_TRUE(!cut.video_runs.empty() &&
              cut.video_runs.back().count == full.num_video_rows &&
              cut.video_runs.back().start == cut.video_start);

  // A keep of the wrong length is refused by name.
  std::vector<std::vector<std::uint8_t>> bad(3);
  bad[2].assign(5, 1);
  EXPECT_TRUE(!h3l::ref2va_row_keep(full, refs, {}, bad, &keep, &err));
  EXPECT_TRUE(err.find("reference 3") != std::string::npos);
}

// ---- a split clip's ranks prune alike (model-free) ----------------------

#include "generative-models/tensor-parallel.h"

// Each rank of a split DiT runs its own reference encoder; where the
// share says so (tp_extra::kCodecPruning) the ranks exchange their masks'
// record before the first block and refuse a clip they cut differently.
TEST(codecopsd, a_split_clips_ranks_check_they_pruned_alike)
{
  const std::vector<std::vector<std::uint8_t>> keeps = {
      {1, 0, 1, 1, 0, 0, 1, 1}, {}, {1, 1, 0, 1}};
  const std::vector<std::uint8_t> text = {1, 1, 0, 1, 1};
  const auto a = h3l::codec_pruning_record(keeps, text);
  EXPECT_TRUE(a.size() == 8);
  EXPECT_TRUE(a == h3l::codec_pruning_record(keeps, text));
  EXPECT_TRUE(a[4] == 12.0f && a[5] == 0.0f && a[6] == 3.0f &&
              a[7] == 1.0f);
  // Two ranks: the peer's record copied; three or more: the others'
  // summed -- exact in f32 either way.
  for (int ranks : {2, 3, 8, 64}) {
    std::vector<float> theirs(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
      float sum = 0.0f;
      for (int r = 1; r < ranks; ++r) { sum += a[i]; }
      theirs[i] = sum;
    }
    EXPECT_TRUE(h3l::codec_pruning_records_agree(a, theirs, ranks));
  }
  // Any difference a rank could make: a row flipped, the same count kept
  // in other places, the masks moved to another reference, no pruning.
  auto flipped = keeps;
  flipped[0][1] = 1;
  auto moved = keeps;
  moved[0] = {0, 1, 1, 1, 0, 0, 1, 1};
  const std::vector<std::vector<std::uint8_t>> shifted = {
      keeps[0], keeps[2], {}};
  for (const auto& b :
       {h3l::codec_pruning_record(flipped, text),
        h3l::codec_pruning_record(moved, text),
        h3l::codec_pruning_record(shifted, text),
        h3l::codec_pruning_record(keeps, {}),
        h3l::codec_pruning_record({}, {})}) {
    EXPECT_FALSE(h3l::codec_pruning_records_agree(a, b, 2));
  }
  // Nothing pruned: a record all the same, saying none dropped.
  const auto none = h3l::codec_pruning_record({}, {});
  EXPECT_TRUE(none[7] == 0.0f &&
              none == h3l::codec_pruning_record({}, {}));
  // The share's key: read as said, a non-bool refused.
  {
    auto fd = FlexData::make_object();
    fd.as_object().insert_or_assign("rank", FlexData::make_int(0));
    fd.as_object().insert_or_assign("ranks", FlexData::make_int(2));
    fd.as_object().insert_or_assign("codec_pruning",
                                    FlexData::make_bool(true));
    vpipe::genai::TpShare s;
    std::string err;
    EXPECT_TRUE(vpipe::genai::TpShare::from_flex(fd, 48, 14336, &s, &err));
    EXPECT_TRUE(s.extra.is_object() &&
                s.extra.as_object()
                    .at(vpipe::genai::tp_extra::kCodecPruning)
                    .as_bool(false));
    fd.as_object().insert_or_assign("codec_pruning",
                                    FlexData::make_int(1));
    EXPECT_FALSE(vpipe::genai::TpShare::from_flex(fd, 48, 14336, &s, &err));
  }
}
