// `media-remux`: a file's streams copied into another container, packets
// unchanged. Driven by a WAV the test writes itself (a container FFmpeg
// demuxes like any other, PCM a codec every muxer here names): copied into
// a QuickTime file and back into a WAV, its samples must come back to the
// byte; a muxer that carries none of its streams refuses it and leaves no
// file.

#include "minitest.h"

#include "common/flex-data.h"
#include "common/session.h"
#include "pipeline/pipeline-runtime.h"
#include "pipeline/pipeline.h"
#include "stages/media-remux-stage.h"

#include <sys/stat.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

using namespace vpipe;
namespace fs = std::filesystem;

namespace {

std::string
write_wav_(int rate, int n, const char* name)
{
  const fs::path p = fs::temp_directory_path() / name;
  std::ofstream f(p, std::ios::binary);
  if (!f) { return {}; }
  auto u32 = [&](std::uint32_t v) { f.write((const char*)&v, 4); };
  auto u16 = [&](std::uint16_t v) { f.write((const char*)&v, 2); };
  const std::uint32_t data_bytes = (std::uint32_t)n * 2;
  f.write("RIFF", 4);
  u32(36 + data_bytes);
  f.write("WAVE", 4);
  f.write("fmt ", 4);
  u32(16);
  u16(1);
  u16(1);
  u32((std::uint32_t)rate);
  u32((std::uint32_t)rate * 2);
  u16(2);
  u16(16);
  f.write("data", 4);
  u32(data_bytes);
  for (int i = 0; i < n; ++i) {
    const double t = (double)i / rate;
    const auto s = (std::int16_t)(12000.0 * std::sin(2.0 * M_PI * 440.0 * t));
    u16((std::uint16_t)s);
  }
  return p.string();
}

// The samples of a canonical WAV: what follows its "data" chunk's header.
std::vector<char>
samples_(const std::string& path)
{
  std::ifstream f(path, std::ios::binary);
  std::vector<char> all((std::istreambuf_iterator<char>(f)),
                        std::istreambuf_iterator<char>());
  const std::string tag = "data";
  for (std::size_t i = 12; i + 8 <= all.size(); ++i) {
    if (std::equal(tag.begin(), tag.end(), all.begin() + i)) {
      return {all.begin() + i + 8, all.end()};
    }
  }
  return {};
}

// One remux; whether the pipeline ran to its end without an error.
bool
remux_(const std::string& src, const std::string& dst,
       const std::string& format)
{
  Session sess;
  auto pl = std::make_unique<Pipeline>("p", &sess);
  auto cfg = FlexData::make_object();
  auto o = cfg.as_object();
  o.insert_or_assign("src_path", FlexData::make_string(src));
  o.insert_or_assign("dst_path", FlexData::make_string(dst));
  o.insert_or_assign("format", FlexData::make_string(format));
  pl->insert_stage(std::make_unique<MediaRemuxStage>(
      &sess, "remux", std::vector<InEdge>{}, cfg));
  PipelineRuntime rt(pl.get(), &sess);
  if (!rt.launch()) { return false; }
  rt.wait_idle();
  rt.stop();
  return fs::exists(dst);
}

}  // namespace

TEST(media_remux, a_files_packets_come_through_unchanged)
{
  const int kRate = 16000;
  const std::string wav =
      write_wav_(kRate, kRate * 2, "vpipe-ut-remux-src.wav");
  if (wav.empty()) { return; }
  const std::string mov =
      (fs::temp_directory_path() / "vpipe-ut-remux.mov").string();
  const std::string back =
      (fs::temp_directory_path() / "vpipe-ut-remux-back.wav").string();
  fs::remove(mov);
  fs::remove(back);
  EXPECT_TRUE(remux_(wav, mov, "mov"));
  EXPECT_TRUE(fs::file_size(mov) > (std::uintmax_t)kRate * 2 * 2);
  EXPECT_TRUE(remux_(mov, back, "wav"));
  const auto a = samples_(wav);
  const auto b = samples_(back);
  EXPECT_TRUE(a.size() == (std::size_t)kRate * 2 * 2);
  EXPECT_TRUE(a == b);
  fs::remove(wav);
  fs::remove(mov);
  fs::remove(back);
}

TEST(media_remux, a_muxer_that_carries_none_of_its_streams_refuses_it)
{
  const std::string wav =
      write_wav_(16000, 16000, "vpipe-ut-remux-none.wav");
  if (wav.empty()) { return; }
  // The MP3 muxer carries MP3 alone: no PCM, so nothing to copy.
  const std::string mp3 =
      (fs::temp_directory_path() / "vpipe-ut-remux-none.mp3").string();
  fs::remove(mp3);
  EXPECT_FALSE(remux_(wav, mp3, "mp3"));
  EXPECT_FALSE(fs::exists(mp3));
  fs::remove(wav);
}

// A refusal deletes nothing it did not write: a file already at dst_path
// survives it whole (the output is written beside it, renamed over it only
// once finished).
TEST(media_remux, a_file_already_at_dst_survives_a_refusal)
{
  const std::string wav =
      write_wav_(16000, 16000, "vpipe-ut-remux-keep.wav");
  if (wav.empty()) { return; }
  const std::string mp3 =
      (fs::temp_directory_path() / "vpipe-ut-remux-keep.mp3").string();
  {
    std::ofstream f(mp3, std::ios::binary);
    f << "already here";
  }
  EXPECT_TRUE(remux_(wav, mp3, "mp3"));   // still there: not ours
  std::ifstream f(mp3, std::ios::binary);
  std::string got((std::istreambuf_iterator<char>(f)),
                  std::istreambuf_iterator<char>());
  EXPECT_TRUE(got == "already here");
  EXPECT_FALSE(fs::exists(mp3 + ".partial"));
  fs::remove(mp3);
  fs::remove(wav);
}

// A file is never remuxed over itself (its output's open would truncate
// it as it is read).
// on_read_error is exactly keep or fail: anything else refused at config.
TEST(media_remux, on_read_error_is_keep_or_fail)
{
  Session sess;
  for (const char* v : {"keep", "fail", "Fail", ""}) {
    auto cfg = FlexData::make_object();
    auto o = cfg.as_object();
    o.insert_or_assign("src_path", FlexData::make_string("/tmp/a.mkv"));
    o.insert_or_assign("dst_path", FlexData::make_string("/tmp/a.mov"));
    o.insert_or_assign("on_read_error", FlexData::make_string(v));
    MediaRemuxStage st(&sess, "remux", std::vector<InEdge>{}, cfg);
    const bool good = std::string(v) == "keep" || std::string(v) == "fail";
    EXPECT_TRUE(st.config_error().empty() == good);
  }
}

TEST(media_remux, a_file_is_not_remuxed_over_itself)
{
  const int kRate = 16000;
  const std::string wav =
      write_wav_(kRate, kRate, "vpipe-ut-remux-self.wav");
  if (wav.empty()) { return; }
  // Its inode: a remux renamed over it would be another file in its place
  // (its samples alone would come back the same).
  struct stat st0 {};
  if (::stat(wav.c_str(), &st0) != 0) { EXPECT_TRUE(false); return; }
  const auto before = samples_(wav);
  remux_(wav, wav, "wav");
  struct stat st1 {};
  if (::stat(wav.c_str(), &st1) != 0) { EXPECT_TRUE(false); return; }
  EXPECT_TRUE(st1.st_ino == st0.st_ino);
  EXPECT_TRUE(samples_(wav) == before);
  EXPECT_TRUE(before.size() == (std::size_t)kRate * 2);
  EXPECT_FALSE(fs::exists(wav + ".partial"));
  fs::remove(wav);
}
