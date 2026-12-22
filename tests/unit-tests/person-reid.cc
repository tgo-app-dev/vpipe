// PERSON RE-IDENTIFICATION: the identity gallery (stages/vision/
// reid-gallery.h, no model), PersonViT on the GPU (generative-models/
// personvit/) against tools/dump_personvit_golden.py -- a restatement of
// hustvl/personvit's TransReID inference read as data, fp32 the truth and
// every op in bf16 the bar -- and the person-reid stage in a pipeline.
//
// VPIPE_PERSONVIT_GOLDEN names the goldens' dir (one dir a case:
// s-reel1-a, s-reel1-b, s-reel2 and b-* the same with ViT-B; *-reel1-a
// carries the decoded picture); each case's meta.json names its
// checkpoint. VPIPE_PERSONVIT_TEST_MODEL_PATH the lakeAGI/PersonViTReID
// root (its variant folders).

#include "minitest.h"

#include "apple-silicon/metal-compute/metal-compute.h"
#include "apple-silicon/tensor-beat.h"
#include "common/flex-bag.h"
#include "common/flex-data.h"
#include "common/job.h"
#include "common/session.h"
#include "common/vpipe-format.h"
#include "generative-models/generative-model-manager.h"
#include "generative-models/personvit/metal-personvit.h"
#include "generative-models/pil-resize.h"
#include "generative-models/weight-set.h"
#include "interfaces/session-services-intf.h"
#include "pipeline/pipeline-runtime.h"
#include "pipeline/pipeline.h"
#include "pipeline/runtime-context.h"
#include "pipeline/typed-stage.h"
#include "stages/model-detect.h"
#include "stages/vision/person-reid-stage.h"
#include "stages/vision/pose-estimate-stage.h"
#include "stages/vision/pose-record.h"
#include "stages/vision/reid-family.h"
#include "stages/vision/reid-gallery.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <streambuf>
#include <thread>
#include <vector>

#include <malloc/malloc.h>
#include <unistd.h>

using namespace vpipe;
using genai::MetalPersonVit;
using metal_compute::MetalCompute;
namespace fs = std::filesystem;

namespace {

const char*
env_(const char* k)
{
  const char* v = std::getenv(k);
  return v != nullptr && *v != '\0' ? v : nullptr;
}

std::vector<float>
unit_(std::vector<float> v)
{
  double s = 0;
  for (float x : v) { s += (double)x * x; }
  const float inv = (float)(1.0 / std::sqrt(std::max(s, 1e-24)));
  for (float& x : v) { x *= inv; }
  return v;
}

// A random unit vector, and one near it (cosine about 1 - eps).
std::vector<float>
rnd_(std::mt19937& g, int d)
{
  std::normal_distribution<float> n;
  std::vector<float> v((std::size_t)d);
  for (float& x : v) { x = n(g); }
  return unit_(v);
}

std::vector<float>
near_(std::mt19937& g, const std::vector<float>& a, float noise)
{
  std::normal_distribution<float> n;
  std::vector<float> v = a;
  for (float& x : v) { x += noise * n(g) / std::sqrt((float)a.size()); }
  return unit_(v);
}

double
rel_(const float* a, const float* b, std::size_t n)
{
  double d = 0, s = 0;
  for (std::size_t i = 0; i < n; ++i) {
    d += ((double)a[i] - b[i]) * ((double)a[i] - b[i]);
    s += (double)b[i] * b[i];
  }
  return std::sqrt(d / std::max(s, 1e-30));
}

template <typename T>
std::vector<T>
read_raw_(const fs::path& p)
{
  std::ifstream f(p, std::ios::binary);
  std::vector<char> b((std::istreambuf_iterator<char>(f)),
                      std::istreambuf_iterator<char>());
  std::vector<T> v(b.size() / sizeof(T));
  std::memcpy(v.data(), b.data(), v.size() * sizeof(T));
  return v;
}

FlexData
read_json_(const fs::path& p)
{
  std::ifstream f(p);
  std::stringstream ss;
  ss << f.rdbuf();
  return FlexData::from_json(ss.str());
}

}  // namespace

// ---- the gallery ----------------------------------------------------------

// THE ASSIGNMENT: random rectangular costs, some pairs forbidden, against
// every assignment brute force -- the same summed cost, nothing forbidden
// made, a pair left out only where making it would not lower the sum.
TEST(reid_gallery, hungarian_is_the_optimum)
{
  std::mt19937 g(7);
  std::uniform_real_distribution<float> u(0.0f, 1.0f);
  int checked = 0;
  for (int trial = 0; trial < 300; ++trial) {
    const int R = 1 + (int)(g() % 5), C = 1 + (int)(g() % 5);
    const float forbid = 0.5f + 0.4f * u(g);
    std::vector<float> cost((std::size_t)R * C);
    for (float& c : cost) { c = u(g); }
    const std::vector<int> m = reid::hungarian(cost, R, C, forbid);
    // Its value: matched pairs' cost + forbid / 2 for each row and column
    // left alone.
    auto value = [&](const std::vector<int>& a) {
      double v = 0;
      std::vector<char> col((std::size_t)C, 0);
      for (int r = 0; r < R; ++r) {
        if (a[(std::size_t)r] < 0) {
          v += forbid / 2;
        } else {
          v += cost[(std::size_t)r * C + a[(std::size_t)r]];
          col[(std::size_t)a[(std::size_t)r]] = 1;
        }
      }
      for (int c = 0; c < C; ++c) { v += col[(std::size_t)c] ? 0 : forbid / 2; }
      return v;
    };
    bool legal = true;
    std::vector<char> used((std::size_t)C, 0);
    for (int r = 0; r < R; ++r) {
      const int c = m[(std::size_t)r];
      if (c < 0) { continue; }
      legal = legal && !used[(std::size_t)c] &&
              cost[(std::size_t)r * C + c] < forbid;
      used[(std::size_t)c] = 1;
    }
    EXPECT_TRUE(legal);
    // Brute force over every partial assignment.
    double best = 1e30;
    std::vector<int> a((std::size_t)R, -1);
    std::function<void(int)> go = [&](int r) {
      if (r == R) {
        best = std::min(best, value(a));
        return;
      }
      a[(std::size_t)r] = -1;
      go(r + 1);
      for (int c = 0; c < C; ++c) {
        if (cost[(std::size_t)r * C + c] >= forbid) { continue; }
        bool taken = false;
        for (int q = 0; q < r; ++q) { taken = taken || a[(std::size_t)q] == c; }
        if (taken) { continue; }
        a[(std::size_t)r] = c;
        go(r + 1);
      }
      a[(std::size_t)r] = -1;
    };
    go(0);
    EXPECT_TRUE(std::fabs(value(m) - best) < 1e-5);
    ++checked;
  }
  EXPECT_TRUE(checked == 300);
}

// THE RULES: a box's track keeps its identity; a new track (or no track)
// is matched by appearance against identities not present, one each; a
// stranger becomes a new identity only when its crop may be remembered;
// two boxes claiming one identity by their tracks, the closer keeps it.
TEST(reid_gallery, tracks_keep_strangers_match)
{
  std::mt19937 g(11);
  const int D = 64;
  const auto A = rnd_(g, D), B = rnd_(g, D), C = rnd_(g, D);
  reid::GalleryOptions o;
  o.match_threshold = 0.6f;
  reid::Gallery gal(D, o);
  // Frame 1: A (track 1) and B (track 2) arrive.
  auto as = gal.assign({{A.data(), 1, true}, {B.data(), 2, true}});
  ASSERT_TRUE(as.size() == 2);
  EXPECT_TRUE(as[0].person_id == 1 && as[0].is_new);
  EXPECT_TRUE(as[1].person_id == 2 && as[1].is_new);
  // Frame 2: the same tracks keep their ids, a crop too poor to judge
  // whatever it looks like (the tracker's word is taken)...
  const auto An = near_(g, A, 0.3f);
  as = gal.assign({{An.data(), 1, true}, {C.data(), 2, false}});
  EXPECT_TRUE(as[0].person_id == 1 && as[0].by_track);
  EXPECT_TRUE(as[1].person_id == 2 && as[1].by_track);
  // ...but a good crop of someone else on track 2 breaks the link: a new
  // identity, the track tied to it from now on.
  as = gal.assign({{An.data(), 1, true}, {C.data(), 2, true}});
  EXPECT_TRUE(as[1].track_broken && as[1].is_new && as[1].person_id == 3);
  as = gal.assign({{C.data(), 2, true}, {B.data(), 9, true}});
  EXPECT_TRUE(as[0].person_id == 3 && as[0].by_track);
  EXPECT_TRUE(as[1].person_id == 2 && !as[1].by_track);
  // Frame 3: A comes back on a NEW track 7, B is not in view, a stranger
  // arrives on track 8: A is named 1 by appearance, the stranger is new.
  const auto Ab = near_(g, A, 0.4f), S = rnd_(g, D);
  as = gal.assign({{S.data(), 8, true}, {Ab.data(), 7, true}});
  EXPECT_TRUE(as[1].person_id == 1 && !as[1].by_track && !as[1].is_new);
  EXPECT_TRUE(as[1].similarity >= 0.6f);
  EXPECT_TRUE(as[0].person_id == 4 && as[0].is_new);
  // Frame 4: no tracker -- two boxes both resembling A: only one is A.
  const auto A1 = near_(g, A, 0.2f), A2 = near_(g, A, 0.5f);
  as = gal.assign({{A2.data(), -1, false}, {A1.data(), -1, false}});
  EXPECT_TRUE(as[1].person_id == 1);
  EXPECT_TRUE(as[0].person_id != 1);
  // A box that may not be remembered never makes an identity.
  const auto T = rnd_(g, D);
  const std::size_t before = gal.size();
  as = gal.assign({{T.data(), -1, false}});
  EXPECT_TRUE(as[0].person_id == -1 && gal.size() == before);
  // Two tracks claiming one identity (a revived track 1 beside track 7,
  // both A's): the closer in appearance keeps it, the other is matched
  // elsewhere or left new.
  as = gal.assign({{S.data(), 1, true}, {A1.data(), 7, true}});
  EXPECT_TRUE(as[1].person_id == 1);
  EXPECT_TRUE(as[0].person_id != 1);
  // The bank keeps novel views only: a near-copy adds nothing.
  const std::size_t bank = gal.bank(1).size();
  gal.assign({{A1.data(), 7, true}});
  EXPECT_TRUE(gal.bank(1).size() == bank);
}

TEST(reid_gallery, remembers_through_json_and_forgets)
{
  std::mt19937 g(3);
  const int D = 32;
  const auto A = rnd_(g, D), B = rnd_(g, D);
  reid::GalleryOptions o;
  o.match_threshold = 0.6f;
  o.forget_after = 5;
  o.bank_size = 4;
  reid::Gallery gal(D, o);
  gal.assign({{A.data(), 1, true}, {B.data(), 2, true}});
  for (int i = 0; i < 6; ++i) {
    const auto v = near_(g, A, 0.9f);
    gal.assign({{v.data(), 1, true}});
  }
  EXPECT_TRUE(gal.bank(1).size() <= 4 && gal.bank(1).size() >= 2);
  // B unseen for 6 frames: forgotten.
  EXPECT_TRUE(gal.bank(2).empty());
  EXPECT_TRUE(gal.size() == 1);
  // JSON round trip; a name typed into the file rides the boxes.
  FlexData d = gal.to_flex();
  {
    FlexData ids = d.as_object().at("identities");
    FlexData e = ids.as_array().at(0);
    e.as_object().insert_or_assign("name", FlexData::make_string("ann"));
    ids.as_array().set(0, std::move(e));
    d.as_object().insert_or_assign("identities", std::move(ids));
  }
  reid::Gallery back(D, o);
  std::string err;
  ASSERT_TRUE(back.from_flex(FlexData::from_json(d.to_json()), &err));
  EXPECT_TRUE(back.size() == 1 && back.bank(1).size() == gal.bank(1).size());
  const auto Ab = near_(g, A, 0.3f);
  auto as = back.assign({{Ab.data(), 40, true}});
  EXPECT_TRUE(as[0].person_id == 1 && as[0].name == "ann");
  // ...and new identities continue after the file's.
  const auto C = rnd_(g, D);
  as = back.assign({{C.data(), 41, true}});
  EXPECT_TRUE(as[0].person_id == 3);   // next_id was 3
  // Another model's gallery is refused.
  reid::Gallery wide(D + 1, o);
  EXPECT_TRUE(!wide.from_flex(d, &err));
  EXPECT_TRUE(err.find("another model") != std::string::npos);
  // A cap: the longest unseen leaves.
  reid::GalleryOptions c = o;
  c.forget_after = 0;
  c.max_identities = 2;
  reid::Gallery cap(D, c);
  for (int i = 0; i < 4; ++i) {
    const auto v = rnd_(g, D);
    cap.assign({{v.data(), i, true}});
  }
  EXPECT_TRUE(cap.size() == 2 && cap.bank(1).empty() && !cap.bank(4).empty());
}

// THE FILE: a bank entry is base64 of its float32s and reads back EXACTLY;
// write_json is to_flex's text; a bank of numbers (a hand-written file) is
// read too; a file of more identities than the gallery keeps keeps its
// last ones; a bad entry is refused by name.
TEST(reid_gallery, the_file_is_exact_and_bounded)
{
  std::mt19937 g(5);
  const int D = 37;   // not a multiple of 3: base64 padding
  reid::GalleryOptions o;
  o.match_threshold = 0.6f;
  reid::Gallery gal(D, o);
  std::vector<std::vector<float>> want;
  for (int i = 0; i < 5; ++i) {
    want.push_back(rnd_(g, D));
    gal.assign({{want.back().data(), i, true}});
  }
  std::ostringstream text;
  ASSERT_TRUE(gal.write_json(text));
  const FlexData a = FlexData::from_json(text.str());
  EXPECT_TRUE(a.to_json() == gal.to_flex().to_json());
  reid::Gallery back(D, o);
  std::string err;
  ASSERT_TRUE(back.from_flex(a, &err));
  for (int id = 1; id <= 5; ++id) {
    ASSERT_TRUE(back.bank(id).size() == 1);
    EXPECT_TRUE(back.bank(id)[0] == gal.bank(id)[0]);   // bit for bit
  }
  // Numbers in place of base64.
  FlexData d = gal.to_flex();
  {
    FlexData ids = d.as_object().at("identities");
    FlexData e = ids.as_array().at(0);
    FlexData nums = FlexData::make_array();
    const auto b1 = gal.bank(1);
    for (float x : b1[0]) { nums.as_array().push_back((double)x); }
    FlexData bank = FlexData::make_array();
    bank.as_array().push_back(std::move(nums));
    e.as_object().insert_or_assign("bank", std::move(bank));
    ids.as_array().set(0, std::move(e));
    d.as_object().insert_or_assign("identities", std::move(ids));
  }
  reid::Gallery nums(D, o);
  ASSERT_TRUE(nums.from_flex(d, &err));
  const auto b1 = gal.bank(1);
  EXPECT_TRUE(nums.similarity(1, b1[0].data()) > 0.99999f);
  // A smaller gallery keeps the file's last identities.
  reid::GalleryOptions c = o;
  c.max_identities = 2;
  reid::Gallery cap(D, c);
  ASSERT_TRUE(cap.from_flex(a, &err));
  EXPECT_TRUE(cap.size() == 2 && !cap.bank(5).empty() &&
              cap.bank(1).empty());
  // A truncated entry.
  FlexData bad = gal.to_flex();
  {
    FlexData ids = bad.as_object().at("identities");
    FlexData e = ids.as_array().at(0);
    FlexData bank = FlexData::make_array();
    bank.as_array().push_back(FlexData::make_string("AAAA"));
    e.as_object().insert_or_assign("bank", std::move(bank));
    ids.as_array().set(0, std::move(e));
    bad.as_object().insert_or_assign("identities", std::move(ids));
  }
  reid::Gallery b2(D, o);
  EXPECT_TRUE(!b2.from_flex(bad, &err));
  EXPECT_TRUE(err.find("base64") != std::string::npos);
}

namespace {

std::size_t
heap_in_use_()
{
  malloc_zone_pressure_relief(nullptr, 0);
  malloc_statistics_t st{};
  malloc_zone_statistics(nullptr, &st);
  return (std::size_t)st.size_in_use;
}

}  // namespace

// MEMORY: a gallery filled to its cap (every identity a full bank) holds
// no more than bytes_for() on the host; writing it costs one identity's
// text, not the gallery's.
TEST(reid_gallery, a_full_gallery_holds_what_it_books)
{
  std::mt19937 g(9);
  const int D = 768;
  reid::GalleryOptions o;
  o.match_threshold = 0.99f;   // every view new
  o.bank_novelty = 0.999f;
  o.max_identities = 64;
  o.bank_size = 16;
  // The views first, so the measurement holds the gallery alone.
  std::vector<std::vector<float>> base, views;
  for (int i = 0; i < o.max_identities; ++i) { base.push_back(rnd_(g, D)); }
  for (int k = 0; k < o.bank_size; ++k) {
    for (int i = 0; i < o.max_identities; ++i) {
      views.push_back(near_(g, base[(std::size_t)i], 0.6f));
    }
  }
  const std::size_t h0 = heap_in_use_();
  reid::Gallery gal(D, o);
  for (int k = 0; k < o.bank_size; ++k) {
    for (int i = 0; i < o.max_identities; ++i) {
      gal.assign({{views[(std::size_t)k * o.max_identities + i].data(), i,
                   true}});
    }
  }
  const std::size_t held = heap_in_use_() - h0;
  std::size_t full = 0;
  for (int id = 1; id <= o.max_identities; ++id) {
    full += gal.bank(id).size() == (std::size_t)o.bank_size;
  }
  const std::uint64_t booked = reid::Gallery::bytes_for(D, o);
  // Writing: the stream's own buffer aside, one identity at a time.
  std::size_t peak = 0;
  {
    struct Tally : std::streambuf {
      std::size_t n = 0;
      int overflow(int c) override { ++n; return c; }
      std::streamsize xsputn(const char*, std::streamsize k) override
      {
        n += (std::size_t)k;
        return k;
      }
    } sink;
    std::ostream out(&sink);
    // The peak over `work` with a thread sampling the heap; the sampler's
    // own allocator (a thread's caches, ~4 MB, whatever is written) is
    // measured alone first and taken off.
    auto peak_of = [&](auto&& work) {
      const std::size_t w0 = heap_in_use_();
      std::atomic<std::size_t> top{w0};
      std::atomic<bool> done{false};
      std::thread sampler([&] {
        while (!done.load()) {
          malloc_statistics_t st{};
          malloc_zone_statistics(nullptr, &st);
          if (st.size_in_use > top.load()) { top.store(st.size_in_use); }
        }
      });
      work();
      done.store(true);
      sampler.join();
      return top.load() - w0;
    };
    const std::size_t idle = peak_of([] {
      std::this_thread::sleep_for(std::chrono::milliseconds(200));
    });
    bool ok = false;
    const std::size_t wrote = peak_of([&] {
      for (int rep = 0; rep < 3; ++rep) { ok = gal.write_json(out); }
    });
    ASSERT_TRUE(ok);
    peak = wrote > idle ? wrote - idle : 0;
    std::printf("[reid_gallery] the file %.2f MB (x3)\n",
                sink.n / 1048576.0);
  }
  std::printf("[reid_gallery] %d identities, %zu full banks: held %.2f MB, "
              "booked %.2f; writing it peaked %.3f MB more\n",
              (int)gal.size(), full, held / 1048576.0, booked / 1048576.0,
              peak / 1048576.0);
  EXPECT_TRUE(gal.size() == (std::size_t)o.max_identities);
  EXPECT_TRUE(full == (std::size_t)o.max_identities);
  EXPECT_TRUE(held <= booked);
  EXPECT_TRUE(peak < 1048576u);
}

// ---- PersonViT ------------------------------------------------------------

namespace {

std::vector<fs::path>
golden_cases_()
{
  std::vector<fs::path> out;
  const char* g = env_("VPIPE_PERSONVIT_GOLDEN");
  if (g == nullptr) { return out; }
  std::error_code ec;
  for (auto& e : fs::directory_iterator(g, ec)) {
    if (fs::exists(e.path() / "meta.json")) { out.push_back(e.path()); }
  }
  std::sort(out.begin(), out.end());
  return out;
}

std::string
ckpt_of_(const FlexData& meta)
{
  return std::string(meta.as_object().at("ckpt").as_string(""));
}

}  // namespace

TEST(personvit, reads_its_checkpoints)
{
  const char* root = env_("VPIPE_PERSONVIT_TEST_MODEL_PATH");
  if (root == nullptr) {
    std::printf("[personvit] SKIP: VPIPE_PERSONVIT_TEST_MODEL_PATH unset\n");
    return;
  }
  std::string err;
  // The repository's root holds several: refused, naming them.
  EXPECT_TRUE(MetalPersonVit::checkpoint_file(root, &err).empty());
  EXPECT_TRUE(err.find("msmt.vits") != std::string::npos);
  int seen = 0;
  for (auto& e : fs::directory_iterator(root)) {
    if (!e.is_directory()) { continue; }
    err.clear();
    const std::string f = MetalPersonVit::checkpoint_file(e.path(), &err);
    ASSERT_TRUE(!f.empty());
    MetalPersonVit::Config c;
    ASSERT_TRUE(MetalPersonVit::config_from_file(f, &c, &err));
    const bool small = e.path().filename().string().find("vits") !=
                       std::string::npos;
    EXPECT_TRUE(c.dim == (small ? 384 : 768));
    EXPECT_TRUE(c.heads == (small ? 6 : 12) && c.depth == 12);
    EXPECT_TRUE(c.ffn == 4 * c.dim && c.has_bnneck);
    EXPECT_TRUE(reid::family_for(e.path().string()) ==
                &reid::personvit_family());
    // Detected as person-reid, folder and file alike.
    for (const std::string& p : {e.path().string(), f}) {
      const DetectedModel d = detect_model_dir(p);
      EXPECT_TRUE(d.model_type == "person-reid");
    }
    ++seen;
  }
  EXPECT_TRUE(seen > 0);
  std::printf("[personvit] %d checkpoint folders read\n", seen);
}

// THE CROP: each box rounded outward, cut and resized by Pillow's
// BILINEAR (torchvision's T.Resize on a PIL picture) -- byte for byte the
// golden's crops off its decoded picture.
TEST(personvit, crops_are_pillows)
{
  int ran = 0;
  for (const fs::path& c : golden_cases_()) {
    if (!fs::exists(c / "picture.u8")) { continue; }
    const FlexData m = read_json_(c / "meta.json");
    const int W = (int)m.as_object().at("width").as_int();
    const int H = (int)m.as_object().at("height").as_int();
    const auto pic = read_raw_<std::uint8_t>(c / "picture.u8");
    const auto want = read_raw_<std::uint8_t>(c / "crops.u8");
    ASSERT_TRUE(pic.size() == (std::size_t)3 * W * H);
    const FlexData bx = m.as_object().at("boxes");
    const std::size_t crop = (std::size_t)3 * 256 * 128;
    for (std::size_t i = 0; i < bx.as_array().size(); ++i) {
      const FlexData b = bx.as_array().at(i);
      reid::Box box{(float)b.as_array().at(0).as_real(),
                    (float)b.as_array().at(1).as_real(),
                    (float)b.as_array().at(2).as_real(),
                    (float)b.as_array().at(3).as_real()};
      int x0, y0, x1, y1;
      ASSERT_TRUE(reid::crop_rect(box, W, H, &x0, &y0, &x1, &y1));
      const int bw = x1 - x0, bh = y1 - y0;
      std::vector<std::uint8_t> reg((std::size_t)3 * bw * bh), out(crop);
      for (int ch = 0; ch < 3; ++ch) {
        for (int y = 0; y < bh; ++y) {
          std::memcpy(reg.data() + ((std::size_t)ch * bh + y) * bw,
                      pic.data() + (std::size_t)ch * W * H +
                          (std::size_t)(y0 + y) * W + x0,
                      (std::size_t)bw);
        }
      }
      genai::pil_resize_u8(reg.data(), 3, bh, bw, out.data(), 256, 128,
                           genai::PilFilter::kBilinear, 1);
      std::size_t off = 0;
      for (std::size_t k = 0; k < crop; ++k) {
        off += out[k] != want[i * crop + k];
      }
      std::printf("[personvit] %s crop %zu: %zu of %zu bytes off\n",
                  c.filename().c_str(), i, off, crop);
      EXPECT_TRUE(off == 0);
      ++ran;
    }
  }
  if (ran == 0) {
    std::printf("[personvit] SKIP: no golden with its picture\n");
  }
}

// THE NETWORK: the golden crops through the model, the backbone feature
// against the restatement's fp32 under its own bf16 distance; the BNNeck's
// affine against torch's batch_norm; block 0's stream; a batch the same as
// crops one at a time; the flip test the mean of the crop's and its
// mirror's features.
TEST(personvit, matches_reference)
{
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  int ran = 0;
  for (const fs::path& c : golden_cases_()) {
    const FlexData m = read_json_(c / "meta.json");
    const std::string file = ckpt_of_(m);
    if (mc == nullptr || !fs::exists(file)) { continue; }
    const int N = (int)m.as_object().at("count").as_int();
    const int D = (int)m.as_object().at("dim").as_int();
    const double bar = m.as_object().at("ref_bf16_rel").as_real();
    MetalPersonVit::Config cfg;
    std::string err;
    ASSERT_TRUE(MetalPersonVit::config_from_file(file, &cfg, &err));
    cfg.batch = 16;
    auto model = MetalPersonVit::load(genai::WeightSet::open(file, nullptr),
                                      mc, cfg, &err);
    ASSERT_TRUE(model != nullptr);
    if (!model) { continue; }
    const auto crops = read_raw_<std::uint8_t>(c / "crops.u8");
    const std::size_t crop = (std::size_t)3 * 256 * 128;
    std::vector<const std::uint8_t*> in;
    for (int i = 0; i < N; ++i) { in.push_back(crops.data() + i * crop); }
    std::vector<float> f;
    ASSERT_TRUE(model->features(in, &f, &err));
    const auto want = read_raw_<float>(c / "feat.f32");
    const auto bn = read_raw_<float>(c / "feat_bn.f32");
    ASSERT_TRUE(f.size() == (std::size_t)N * D && want.size() == f.size());
    const double r = rel_(f.data(), want.data(), f.size());
    // BNNeck: ours finished from our feature against torch's from fp32,
    // both normalized.
    double rb = 0;
    for (int i = 0; i < N; ++i) {
      std::vector<float> ours(f.begin() + i * D, f.begin() + (i + 1) * D);
      model->finish(ours.data(), MetalPersonVit::Feature::kBnNeck, true);
      const auto ref = unit_(std::vector<float>(bn.begin() + i * D,
                                                bn.begin() + (i + 1) * D));
      rb = std::max(rb, rel_(ours.data(), ref.data(), (std::size_t)D));
    }
    // Block 0's stream, the first crop alone.
    std::vector<float> l0;
    ASSERT_TRUE(model->probe_layer0(in[0], &l0, &err));
    const auto wl0 = read_raw_<float>(c / "layer0.f32");
    const double r0 = rel_(l0.data(), wl0.data(), l0.size());
    // One at a time.
    std::vector<float> one;
    for (int i = 0; i < N; ++i) {
      ASSERT_TRUE(model->features({in[(std::size_t)i]}, &one, &err));
    }
    const double rbatch = rel_(one.data(), f.data(), f.size());
    std::printf("[personvit] %s: %s, feature %.5f from fp32 (ref bf16 "
                "%.5f, f16 %.5f), BNNeck %.5f, block 0 %.6f, batch vs one "
                "%.2e\n",
                c.filename().c_str(), MetalPersonVit::arch_name(D).c_str(),
                r, bar, m.as_object().at("ref_f16_rel").as_real(), rb, r0,
                rbatch);
    EXPECT_TRUE(r < bar);
    EXPECT_TRUE(rb < 2.0 * bar);
    EXPECT_TRUE(r0 < 2e-3);
    EXPECT_TRUE(rbatch < 1e-3);
    // The flip test: the crop's and its mirror's features averaged.
    if (c.filename().string().find("reel1-a") != std::string::npos) {
      std::vector<std::uint8_t> mir(crop);
      for (int ch = 0; ch < 3; ++ch) {
        for (int y = 0; y < 256; ++y) {
          for (int x = 0; x < 128; ++x) {
            mir[((std::size_t)ch * 256 + y) * 128 + x] =
                in[0][((std::size_t)ch * 256 + y) * 128 + (127 - x)];
          }
        }
      }
      std::vector<float> fm;
      ASSERT_TRUE(model->features({mir.data()}, &fm, &err));
      MetalPersonVit::Config fc = cfg;
      fc.flip_test = true;
      auto flip = MetalPersonVit::load(
          genai::WeightSet::open(file, nullptr), mc, fc, &err);
      ASSERT_TRUE(flip != nullptr);
      std::vector<float> ff;
      ASSERT_TRUE(flip->features({in[0]}, &ff, &err));
      std::vector<float> mean((std::size_t)D);
      for (int k = 0; k < D; ++k) {
        mean[(std::size_t)k] = 0.5f * (f[(std::size_t)k] + fm[(std::size_t)k]);
      }
      const double rf = rel_(ff.data(), mean.data(), (std::size_t)D);
      std::printf("[personvit]   flip test %.2e from the mean of the two\n",
                  rf);
      EXPECT_TRUE(rf < 1e-3);
    }
    ++ran;
  }
  if (ran == 0) {
    std::printf("[personvit] SKIP: VPIPE_PERSONVIT_GOLDEN unset\n");
  }
}

namespace {

template <typename Fn>
std::size_t
device_peak_of_(MetalCompute* mc, Fn&& fn)
{
  const std::size_t base = mc->memory_budget_settled().allocated;
  std::atomic<std::size_t> peak{base};
  std::atomic<bool> done{false};
  std::thread sampler([&] {
    while (!done.load()) {
      const std::size_t a = mc->memory_budget().allocated;
      if (a > peak.load()) { peak.store(a); }
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
  });
  fn();
  done.store(true);
  sampler.join();
  const std::size_t top =
      std::max(peak.load(), mc->memory_budget().allocated);
  return top > base ? top - base : 0;
}

}  // namespace

// MEMORY: a load holds what weight_bytes() books off the checkpoint's
// index, and a forward's device growth stays within scratch_bytes().
TEST(personvit, a_run_holds_what_it_books)
{
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  int ran = 0;
  std::vector<std::string> done;
  for (const fs::path& c : golden_cases_()) {
    const std::string file = ckpt_of_(read_json_(c / "meta.json"));
    if (mc == nullptr || !fs::exists(file) ||
        std::find(done.begin(), done.end(), file) != done.end()) {
      continue;
    }
    done.push_back(file);
    MetalPersonVit::Config cfg;
    std::string err;
    ASSERT_TRUE(MetalPersonVit::config_from_file(file, &cfg, &err));
    const std::uint64_t booked = MetalPersonVit::weight_bytes(file, -1,
                                                              &err);
    const std::uint64_t brief =
        MetalPersonVit::load_transient_bytes(file, -1, &err);
    std::vector<std::uint8_t> crop((std::size_t)3 * 256 * 128);
    for (std::size_t i = 0; i < crop.size(); ++i) {
      crop[i] = (std::uint8_t)((i * 31) & 255);
    }
    for (bool flip : {false, true}) {
      cfg.flip_test = flip;
      cfg.batch = 8;
      {
        auto t = MetalPersonVit::load(genai::WeightSet::open(file, nullptr),
                                      mc, cfg, &err);
        ASSERT_TRUE(t != nullptr);
        std::vector<float> f;
        if (t) { t->features({crop.data(), crop.data()}, &f, &err); }
      }
      std::unique_ptr<MetalPersonVit> m;
      const std::size_t base = mc->memory_budget_settled().allocated;
      const std::size_t grew = device_peak_of_(mc, [&] {
        m = MetalPersonVit::load(genai::WeightSet::open(file, nullptr), mc,
                                 cfg, &err);
      });
      const std::size_t now = mc->memory_budget_settled().allocated;
      const std::size_t kept = now > base ? now - base : 0;
      ASSERT_TRUE(m != nullptr);
      if (!m) { continue; }
      EXPECT_TRUE(m->held_bytes() == booked);
      EXPECT_TRUE(kept <= booked);
      EXPECT_TRUE(grew <= booked + brief);
      for (int persons : {1, 5, 20}) {
        std::vector<const std::uint8_t*> in((std::size_t)persons,
                                            crop.data());
        std::vector<float> f;
        bool ok = true;
        auto run = [&] {
          f.clear();
          ok = m->features(in, &f, &err);
        };
        run();
        m->release_scratch();
        const std::uint64_t want = MetalPersonVit::scratch_bytes(cfg,
                                                                 persons);
        const std::size_t g = device_peak_of_(mc, run);
        ASSERT_TRUE(ok);
        std::printf("[personvit] %s flip %d: held %.2f MB = booked %.2f; "
                    "%d person(s) grew %.2f MB, booked %.2f\n",
                    MetalPersonVit::arch_name(cfg.dim).c_str(), (int)flip,
                    m->held_bytes() / 1048576.0, booked / 1048576.0,
                    persons, g / 1048576.0, want / 1048576.0);
        EXPECT_TRUE(g <= want);
        EXPECT_TRUE(m->scratch_held() <= want);
      }
      ++ran;
    }
  }
  if (ran == 0) {
    std::printf("[personvit] SKIP: VPIPE_PERSONVIT_GOLDEN unset\n");
  }
}

// ---- the stage ------------------------------------------------------------

namespace {

struct Frame {
  std::vector<std::uint8_t> px;
  int h = 0, w = 0;
  FlexData boxes;   // null: not sent
  int row_pitch = 0;   // > w: rows that far apart, alpha plane after
  bool f32 = false;    // sent as f32 in [0, 1]
};

class ReidSource : public TypedStage<ReidSource> {
public:
  static constexpr const char* kTypeName = "ut-reid-src";
  using TypedStage::TypedStage;
  std::vector<Frame> frames;
  std::size_t next = 0;

  void reset_run_state() override { next = 0; }

  Job
  process(RuntimeContext& ctx) override
  {
    if (next >= frames.size()) {
      ctx.signal_done();
      co_return;
    }
    const Frame& f = frames[next];
    auto b = std::make_unique<TensorBeatPayload>();
    if (f.f32) {
      b->dtype = TensorBeat::DType::F32;
      b->shape = {3, f.h, f.w};
      b->resize_contiguous(f.px.size());
      for (std::size_t i = 0; i < f.px.size(); ++i) {
        b->as_f32()[i] = f.px[i] / 255.0f;
      }
    } else if (f.row_pitch > 0) {
      // RGBA, rows row_pitch apart: [4, h, w] at strides (h p, p, 1).
      const std::size_t p = (std::size_t)f.row_pitch;
      b->dtype = TensorBeat::DType::U8;
      b->shape = {4, f.h, f.w};
      b->resize_contiguous(4 * (std::size_t)f.h * p);
      std::memset(b->as_u8(), 0x5A, 4 * (std::size_t)f.h * p);
      for (int r = 0; r < 3 * f.h; ++r) {
        std::memcpy(b->as_u8() + (std::size_t)r * p,
                    f.px.data() + (std::size_t)r * f.w, (std::size_t)f.w);
      }
      b->strides = {(std::int64_t)(f.h * p), (std::int64_t)p, 1};
    } else {
      b->dtype = TensorBeat::DType::U8;
      b->shape = {3, f.h, f.w};
      b->resize_contiguous(f.px.size());
      std::memcpy(b->as_u8(), f.px.data(), f.px.size());
    }
    FlexData sb = FlexData::make_object();
    bag::set_integer(sb, "tag", (std::int64_t)(100 + next));
    b->sideband = std::move(sb);
    co_await ctx.write(0, std::move(b));
    if (ctx.has_consumers(1)) {
      co_await ctx.write(1, make_payload<FlexDataPayload>(
                                f.boxes.is_null() ? FlexData::make_object()
                                                  : f.boxes));
    }
    ++next;
  }

  const StageSpec&
  spec() const noexcept override
  {
    static const PortSpec op[] = {
      {.name = "image", .doc = "", .type = &typeid(TensorBeatPayload)},
      {.name = "boxes", .doc = "", .type = &typeid(FlexDataPayload)}};
    static const StageSpec s = {.type_name = kTypeName, .doc = "",
                                .display_name = "", .oports = op};
    return s;
  }
};

class ReidSink : public TypedStage<ReidSink> {
public:
  static constexpr const char* kTypeName = "ut-reid-sink";
  using TypedStage::TypedStage;
  std::vector<FlexData> records;
  std::vector<std::vector<float>> tensors;
  std::vector<std::vector<std::int64_t>> shapes;
  std::string label;
  std::size_t booked = 0;

  void reset_run_state() override
  {
    records.clear();
    tensors.clear();
    shapes.clear();
  }

  Job
  process(RuntimeContext& ctx) override
  {
    auto in = co_await ctx.read(0);
    if (!in) { ctx.signal_done(); co_return; }
    if (const auto* fd = dynamic_cast<const FlexDataPayload*>(in.get())) {
      records.push_back(fd->data);
    } else if (const auto* tb =
                   dynamic_cast<const TensorBeatPayload*>(in.get())) {
      shapes.emplace_back(tb->shape.begin(), tb->shape.end());
      if (tb->dtype == TensorBeat::DType::F32) {
        const float* p = tb->as_f32();
        std::size_t n = 1;
        for (auto d : tb->shape) { n *= (std::size_t)d; }
        tensors.emplace_back(p, p + n);
      }
    }
    if (auto* mgr = session()->services()->generative_model_manager()) {
      booked = mgr->declared_scratch(label);
    }
  }

  const StageSpec&
  spec() const noexcept override
  {
    static const PortSpec ip[] = {{.name = "in", .doc = "", .type = nullptr}};
    static const StageSpec s = {.type_name = kTypeName, .doc = "",
                                .display_name = "", .iports = ip};
    return s;
  }
};

struct ReidRun {
  bool ok = false;
  std::vector<FlexData> records;
  std::vector<std::vector<float>> embeddings;
  std::vector<std::vector<std::int64_t>> overlay_shapes;
  std::size_t booked = 0, after = 0;
  std::uint64_t run_bytes = 0;
  std::size_t identities = 0;
};

FlexData
cfg_(std::initializer_list<std::pair<const char*, FlexData>> kv)
{
  FlexData c = FlexData::make_object();
  for (const auto& [k, v] : kv) { c.as_object().insert_or_assign(k, v); }
  return c;
}

ReidRun
run_reid_(const std::vector<Frame>& frames, FlexData cfg, bool boxed)
{
  ReidRun r;
  Session sess;
  if (sess.metal_compute() == nullptr) { return r; }
  auto* mgr = sess.services()->generative_model_manager();
  auto pl = std::make_unique<Pipeline>("p", &sess);
  auto src_u = std::make_unique<ReidSource>(&sess, "src",
                                            std::vector<InEdge>{},
                                            FlexData::make_object());
  src_u->frames = frames;
  src_u->allocate_oports(2);
  auto* src = pl->insert_stage(std::move(src_u));
  std::vector<InEdge> ins{{src, 0}};
  ins.push_back(boxed ? InEdge{src, 1} : InEdge{nullptr, 0});
  auto* st = static_cast<PersonReidStage*>(pl->insert_stage(
      std::make_unique<PersonReidStage>(&sess, "reid", ins,
                                        std::move(cfg))));
  ReidSink* sinks[3];
  for (unsigned o = 0; o < 3; ++o) {
    sinks[o] = static_cast<ReidSink*>(pl->insert_stage(
        std::make_unique<ReidSink>(&sess, fmt("sink{}", o)(),
                                   std::vector<InEdge>{{st, o}},
                                   FlexData::make_object())));
    sinks[o]->label = "person-reid:reid";
  }
  {
    PipelineRuntime rt(pl.get(), &sess);
    r.ok = rt.launch();
    if (r.ok) {
      rt.wait_idle();
      rt.stop();
    }
  }
  r.records = sinks[0]->records;
  r.embeddings = sinks[1]->tensors;
  r.overlay_shapes = sinks[2]->shapes;
  r.booked = sinks[0]->booked;
  r.after = mgr->declared_scratch("person-reid:reid");
  if (!frames.empty()) {
    r.run_bytes = st->run_bytes(frames[0].h, frames[0].w);
  }
  r.identities = st->identities();
  return r;
}

FlexData
det_(double x1, double y1, double x2, double y2, double score,
     std::int64_t track, const char* cls = "person")
{
  FlexData d = FlexData::make_object();
  auto o = d.as_object();
  o.insert("class_name", FlexData::make_string(cls));
  o.insert("class_id", FlexData::make_int(std::string(cls) == "person" ? 0
                                                                       : 2));
  o.insert("score", FlexData::make_real(score));
  o.insert("x1", FlexData::make_real(x1));
  o.insert("y1", FlexData::make_real(y1));
  o.insert("x2", FlexData::make_real(x2));
  o.insert("y2", FlexData::make_real(y2));
  if (track >= 0) { o.insert("track_id", FlexData::make_int(track)); }
  return d;
}

FlexData
record_(int w, int h, std::vector<FlexData> dets)
{
  FlexData r = FlexData::make_object();
  r.as_object().insert("frame_width", FlexData::make_int(w));
  r.as_object().insert("frame_height", FlexData::make_int(h));
  FlexData a = FlexData::make_array();
  for (auto& d : dets) { a.as_array().push_back(std::move(d)); }
  r.as_object().insert("detections", std::move(a));
  return r;
}

std::int64_t
pid_(const FlexData& rec, const char* key, std::size_t i)
{
  const FlexData a = rec.as_object().at(key);
  const FlexData e = a.as_array().at(i);
  return e.as_object().contains("person_id")
             ? e.as_object().at("person_id").as_int()
             : -1;
}

// The golden case's picture: [3, H, W] and its first three boxes.
bool
golden_picture_(Frame* f, std::vector<std::array<double, 4>>* boxes,
                std::string* ckpt_dir, const char* prefix)
{
  for (const fs::path& c : golden_cases_()) {
    if (c.filename().string().rfind(prefix, 0) != 0 ||
        !fs::exists(c / "picture.u8")) {
      continue;
    }
    const FlexData m = read_json_(c / "meta.json");
    const std::string file = ckpt_of_(m);
    if (!fs::exists(file)) { return false; }
    *ckpt_dir = fs::path(file).parent_path().string();
    f->w = (int)m.as_object().at("width").as_int();
    f->h = (int)m.as_object().at("height").as_int();
    f->px = read_raw_<std::uint8_t>(c / "picture.u8");
    const FlexData bx = m.as_object().at("boxes");
    for (std::size_t i = 0; i < bx.as_array().size(); ++i) {
      const FlexData b = bx.as_array().at(i);
      boxes->push_back({b.as_array().at(0).as_real(),
                        b.as_array().at(1).as_real(),
                        b.as_array().at(2).as_real(),
                        b.as_array().at(3).as_real()});
    }
    return true;
  }
  return false;
}

}  // namespace

// THE STAGE: the golden's picture through a pipeline, a frame's boxes from
// a tracker's record -- each embedding the family's runner's own
// (BNNeck, normalized) BIT FOR BIT, its distance to the golden's BNNeck
// feature under the bar; the person and its upper half named apart from
// the background; a car's box and a low score left out and handed on
// untouched; a second frame with NEW track ids named by appearance; the
// arena booked at the picture's size while it runs and nothing after.
TEST(person_reid, the_stage_names_people)
{
  Frame f;
  std::vector<std::array<double, 4>> bx;
  std::string dir;
  if (!golden_picture_(&f, &bx, &dir, "s-reel1-a") || bx.size() < 3) {
    std::printf("[person_reid] SKIP: VPIPE_PERSONVIT_GOLDEN unset\n");
    return;
  }
  auto boxes_of = [&](std::int64_t t0) {
    return record_(f.w, f.h,
                   {det_(bx[0][0], bx[0][1], bx[0][2], bx[0][3], 0.9, t0),
                    det_(10, 10, 300, 300, 0.95, t0 + 1, "car"),
                    det_(bx[2][0], bx[2][1], bx[2][2], bx[2][3], 0.8,
                         t0 + 2),
                    det_(0, 0, 50, 50, 0.1, t0 + 3)});
  };
  Frame f1 = f, f2 = f;
  f1.boxes = boxes_of(1);
  f2.boxes = boxes_of(11);
  const ReidRun r = run_reid_({f1, f2},
                              cfg_({{"hf_dir", FlexData::make_string(dir)},
                                    {"max_overlap",
                                     FlexData::make_real(1.0)}}),
                              true);
  ASSERT_TRUE(r.ok);
  ASSERT_TRUE(r.records.size() == 2 && r.embeddings.size() == 2);
  if (r.records.size() != 2 || r.embeddings.size() != 2) { return; }
  // Frame 1: the person and the background are two identities; the car
  // and the low score untouched.
  EXPECT_TRUE(pid_(r.records[0], "detections", 0) == 1);
  EXPECT_TRUE(pid_(r.records[0], "detections", 2) == 2);
  EXPECT_TRUE(pid_(r.records[0], "detections", 1) == -1);
  EXPECT_TRUE(pid_(r.records[0], "detections", 3) == -1);
  {
    const FlexData a = r.records[0].as_object().at("detections");
    const FlexData car = a.as_array().at(1);
    EXPECT_TRUE(!car.as_object().contains("reid_similarity"));
    const FlexData p = a.as_array().at(0);
    EXPECT_TRUE(p.as_object().at("new_person").as_bool());
    EXPECT_TRUE(p.as_object().at("embedding").as_array().size() == 384);
  }
  // Frame 2: new track ids, the same people by appearance.
  EXPECT_TRUE(pid_(r.records[1], "detections", 0) == 1);
  EXPECT_TRUE(pid_(r.records[1], "detections", 2) == 2);
  EXPECT_TRUE(r.identities == 2);
  // The embeddings: the runner's own, bit for bit.
  Session sess;
  std::string err;
  auto run = reid::personvit_family().load(&sess, dir, reid::Options{},
                                           &err);
  ASSERT_TRUE(run != nullptr);
  std::vector<float> want;
  ASSERT_TRUE(run->embed(f.px.data(), f.w, f.h, (std::size_t)f.w,
                         {reid::Box{(float)bx[0][0], (float)bx[0][1],
                                    (float)bx[0][2], (float)bx[0][3]},
                          reid::Box{(float)bx[2][0], (float)bx[2][1],
                                    (float)bx[2][2], (float)bx[2][3]}},
                         &want, &err));
  EXPECT_TRUE(r.embeddings[0] == want);
  EXPECT_TRUE(r.overlay_shapes.size() == 2 &&
              r.overlay_shapes[0] ==
                  (std::vector<std::int64_t>{3, f.h, f.w}));
  std::printf("[person_reid] booked %.1f MB while running (run_bytes "
              "%.1f), %.1f after\n", r.booked / 1048576.0,
              r.run_bytes / 1048576.0, r.after / 1048576.0);
  EXPECT_TRUE(r.booked == r.run_bytes && r.after == 0);
}

// CROPS JUDGED: with a pose record, a person whose torso is not visible
// is matched but not remembered (no identity made); a box covered by
// another's, or too small, likewise. Unwired boxes: the whole picture.
TEST(person_reid, a_crop_is_remembered_only_when_good)
{
  Frame f;
  std::vector<std::array<double, 4>> bx;
  std::string dir;
  if (!golden_picture_(&f, &bx, &dir, "s-reel1-a") || bx.size() < 3) {
    std::printf("[person_reid] SKIP: VPIPE_PERSONVIT_GOLDEN unset\n");
    return;
  }
  // A COCO pose record: person 0 with every keypoint visible, person 1
  // (the background box) with its hips unseen.
  pose::Record pr;
  pr.frame_width = f.w;
  pr.frame_height = f.h;
  pr.skeleton = pose::layout_named("coco");
  ASSERT_TRUE(pr.skeleton != nullptr);
  for (int i = 0; i < 2; ++i) {
    const auto& b = bx[i == 0 ? 0 : 2];
    pose::Person p;
    p.box = {(float)b[0], (float)b[1], (float)b[2], (float)b[3]};
    p.box_score = 0.9f;
    p.track_id = 5 + i;
    p.keypoints.assign(17, pose::Keypoint{(float)b[0], (float)b[1], 0.9f});
    if (i == 1) {
      p.keypoints[11].score = 0.05f;   // left_hip
      p.keypoints[12].score = 0.05f;   // right_hip
    }
    pr.persons.push_back(p);
  }
  Frame f1 = f;
  f1.boxes = pose::to_flex(pr);
  const ReidRun r = run_reid_(
      {f1}, cfg_({{"hf_dir", FlexData::make_string(dir)},
                  {"emit_embeddings", FlexData::make_bool(false)}}),
      true);
  ASSERT_TRUE(r.ok && r.records.size() == 1);
  if (r.records.size() != 1) { return; }
  EXPECT_TRUE(pid_(r.records[0], "persons", 0) == 1);
  EXPECT_TRUE(pid_(r.records[0], "persons", 1) == -1);
  {
    const FlexData a = r.records[0].as_object().at("persons");
    const FlexData p = a.as_array().at(0);
    EXPECT_TRUE(!p.as_object().contains("embedding"));
    EXPECT_TRUE(p.as_object().contains("keypoints"));   // still a pose
    pose::Record back;
    std::string err;
    EXPECT_TRUE(pose::from_flex(r.records[0], &back, &err));
  }
  // The stage's own judgement, without a model.
  Session sess;
  PersonReidStage st(&sess, "j",
                     std::vector<InEdge>{{nullptr, 0}, {nullptr, 0}},
                     cfg_({{"hf_dir", FlexData::make_string(dir)}}));
  std::string key;
  auto cs = st.candidates(
      record_(1000, 1000, {det_(0, 0, 100, 400, 0.9, -1),
                           det_(20, 0, 120, 400, 0.9, -1),
                           det_(500, 500, 540, 540, 0.9, -1),
                           det_(600, 100, 700, 500, 0.4, -1)}),
      1000, 1000, &key);
  ASSERT_TRUE(cs.size() == 4 && key == "detections");
  // Sorted by score: the three at 0.9 first.
  const auto ok = st.rememberable(cs);
  int good = 0;
  for (std::size_t i = 0; i < cs.size(); ++i) {
    const reid::Box& b = cs[i].box;
    const bool overlapped = b.x2 <= 130;          // the two overlapping
    const bool small = b.y2 - b.y1 < 64;          // 40 px tall
    const bool weak = cs[i].score < 0.5f;         // under update_min_score
    EXPECT_TRUE(ok[i] == !(overlapped || small || weak));
    good += ok[i] ? 1 : 0;
  }
  EXPECT_TRUE(good == 0);
  // Unwired: one person, the whole picture.
  cs = st.candidates(FlexData{}, 640, 480, &key);
  EXPECT_TRUE(cs.size() == 1 && cs[0].box.x2 == 640 && key.empty());
}

// A GALLERY FILE carries identities from one launch to the next: written
// at the end of the stream, read at the next launch's first picture.
TEST(person_reid, a_gallery_file_carries_identities)
{
  Frame f;
  std::vector<std::array<double, 4>> bx;
  std::string dir;
  if (!golden_picture_(&f, &bx, &dir, "s-reel1-a")) {
    std::printf("[person_reid] SKIP: VPIPE_PERSONVIT_GOLDEN unset\n");
    return;
  }
  const fs::path gp = fs::temp_directory_path() /
                      fmt("person-reid-gallery-{}.json", ::getpid())();
  fs::remove(gp);
  Frame f1 = f;
  f1.boxes = record_(f.w, f.h,
                     {det_(bx[0][0], bx[0][1], bx[0][2], bx[0][3], 0.9, 3)});
  const FlexData cfg = cfg_({{"hf_dir", FlexData::make_string(dir)},
                             {"gallery_path",
                              FlexData::make_string(gp.string())}});
  const ReidRun a = run_reid_({f1}, cfg, true);
  ASSERT_TRUE(a.ok && fs::exists(gp));
  // Name identity 1 in the file, as a user would.
  {
    FlexData g = read_json_(gp);
    FlexData ids = g.as_object().at("identities");
    FlexData e = ids.as_array().at(0);
    e.as_object().insert_or_assign("name", FlexData::make_string("runner"));
    ids.as_array().set(0, std::move(e));
    g.as_object().insert_or_assign("identities", std::move(ids));
    std::ofstream(gp) << g.to_json();
  }
  // Another launch, another track id: the same identity, named.
  Frame f2 = f;
  f2.boxes = record_(f.w, f.h,
                     {det_(bx[0][0], bx[0][1], bx[0][2], bx[0][3], 0.9, 1)});
  const ReidRun b = run_reid_({f2}, cfg, true);
  ASSERT_TRUE(b.ok && b.records.size() == 1);
  if (b.records.size() == 1) {
    EXPECT_TRUE(pid_(b.records[0], "detections", 0) == 1);
    const FlexData e =
        b.records[0].as_object().at("detections").as_array().at(0);
    EXPECT_TRUE(e.as_object().at("person_name").as_string() == "runner");
    EXPECT_TRUE(!e.as_object().contains("new_person"));
  }
  fs::remove(gp);
}

// THE HAND-OFF to pose-estimate: person-reid's record as its boxes, each
// pose person carrying the box's person_id, reid_similarity and track id.
// VPIPE_RTMW_TEST_MODEL_PATH: the dir holding akore's rtmw-* folders.
TEST(person_reid, pose_estimate_carries_the_identity)
{
  Frame f;
  std::vector<std::array<double, 4>> bx;
  std::string dir;
  const char* rt = env_("VPIPE_RTMW_TEST_MODEL_PATH");
  const std::string rtmw = rt != nullptr
                               ? (fs::path(rt) / "rtmw-m-256x192").string()
                               : std::string();
  if (rtmw.empty() || !fs::exists(rtmw) ||
      !golden_picture_(&f, &bx, &dir, "s-reel1-a")) {
    std::printf("[person_reid] SKIP: VPIPE_RTMW_TEST_MODEL_PATH or "
                "VPIPE_PERSONVIT_GOLDEN unset\n");
    return;
  }
  f.boxes = record_(f.w, f.h,
                    {det_(bx[0][0], bx[0][1], bx[0][2], bx[0][3], 0.9, 4)});
  Session sess;
  ASSERT_TRUE(sess.metal_compute() != nullptr);
  auto pl = std::make_unique<Pipeline>("p", &sess);
  auto src_u = std::make_unique<ReidSource>(&sess, "src",
                                            std::vector<InEdge>{},
                                            FlexData::make_object());
  src_u->frames = {f, f};
  src_u->allocate_oports(2);
  auto* src = pl->insert_stage(std::move(src_u));
  auto* reid = pl->insert_stage(std::make_unique<PersonReidStage>(
      &sess, "reid", std::vector<InEdge>{{src, 0}, {src, 1}},
      cfg_({{"hf_dir", FlexData::make_string(dir)}})));
  auto* pe = pl->insert_stage(std::make_unique<PoseEstimateStage>(
      &sess, "pe", std::vector<InEdge>{{src, 0}, {reid, 0}},
      cfg_({{"hf_dir", FlexData::make_string(rtmw)}})));
  auto* sink = static_cast<ReidSink*>(pl->insert_stage(
      std::make_unique<ReidSink>(&sess, "sink",
                                 std::vector<InEdge>{{pe, 0}},
                                 FlexData::make_object())));
  {
    PipelineRuntime run(pl.get(), &sess);
    ASSERT_TRUE(run.launch());
    run.wait_idle();
    run.stop();
  }
  ASSERT_TRUE(sink->records.size() == 2);
  for (const FlexData& r : sink->records) {
    pose::Record back;
    std::string err;
    ASSERT_TRUE(pose::from_flex(r, &back, &err));
    ASSERT_TRUE(back.persons.size() == 1);
    const pose::Person& p = back.persons[0];
    EXPECT_TRUE(p.track_id == 4 && p.keypoints.size() == 133);
    EXPECT_TRUE(p.extra.is_object() &&
                p.extra.as_object().at("person_id").as_int() == 1);
    EXPECT_TRUE(p.extra.as_object().contains("reid_similarity"));
    EXPECT_TRUE(p.extra.as_object().contains("embedding"));
  }
}

// THE INT8 TIERS (matrix cores only): the blocks' projections on each
// tier, engaged, the features within a gross bar of the f16 forward and
// the BNNeck cosine to it near 1; held == booked at each tier.
TEST(personvit, int8_tiers_stay_close)
{
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr || !mc->supports_matrix_cores()) {
    std::printf("[personvit] SKIP: no matrix cores\n");
    return;
  }
  int ran = 0;
  for (const fs::path& c : golden_cases_()) {
    if (c.filename().string().find("reel1-a") == std::string::npos) {
      continue;
    }
    const FlexData m = read_json_(c / "meta.json");
    const std::string file = ckpt_of_(m);
    if (!fs::exists(file)) { continue; }
    const int N = (int)m.as_object().at("count").as_int();
    const int D = (int)m.as_object().at("dim").as_int();
    const double bar = m.as_object().at("ref_bf16_rel").as_real();
    const auto crops = read_raw_<std::uint8_t>(c / "crops.u8");
    const auto feat = read_raw_<float>(c / "feat.f32");
    const std::size_t crop = (std::size_t)3 * 256 * 128;
    // The crops repeated to a forward of 16 (2064 rows): the accurate
    // tier takes int8 from 1024 rows only.
    std::vector<const std::uint8_t*> in;
    std::vector<float> want;
    for (int i = 0; i < 16; ++i) {
      in.push_back(crops.data() + (i % N) * crop);
      want.insert(want.end(), feat.begin() + (i % N) * D,
                  feat.begin() + (i % N + 1) * D);
    }
    static const char* const kTier[] = {"accurate", "fast", "token",
                                        "token_plain"};
    for (int tier = 0; tier < 4; ++tier) {
      MetalPersonVit::Config cfg;
      std::string err;
      ASSERT_TRUE(MetalPersonVit::config_from_file(file, &cfg, &err));
      cfg.i8_tier = tier;
      cfg.autotune = false;
      cfg.batch = 16;
      auto model = MetalPersonVit::load(
          genai::WeightSet::open(file, nullptr), mc, cfg, &err);
      ASSERT_TRUE(model != nullptr);
      if (!model) { continue; }
      std::vector<float> f;
      ASSERT_TRUE(model->features(in, &f, &err));
      const double r = rel_(f.data(), want.data(), f.size());
      const std::uint64_t booked =
          MetalPersonVit::weight_bytes(file, tier, &err);
      std::printf("[personvit] %s %s: %ld int8 / %ld dense GEMMs, feature "
                  "%.4f from fp32 (%.1fx the ref bf16), held %.2f MB = "
                  "booked %.2f\n",
                  MetalPersonVit::arch_name(D).c_str(), kTier[tier],
                  model->i8_gemms(), model->dense_gemms(), r, r / bar,
                  model->held_bytes() / 1048576.0, booked / 1048576.0);
      EXPECT_TRUE(model->i8_gemms() > 0);
      EXPECT_TRUE(r < 8.0 * bar);
      EXPECT_TRUE(model->held_bytes() == booked);
      ++ran;
    }
  }
  if (ran == 0) {
    std::printf("[personvit] SKIP: VPIPE_PERSONVIT_GOLDEN unset\n");
  }
}

// SPEED (VPIPE_PERSONVIT_BENCH=1): ms a person at 1, 8 and 32 persons a
// call, batch 16, from the goldens' checkpoints.
TEST(personvit, bench)
{
  if (env_("VPIPE_PERSONVIT_BENCH") == nullptr) {
    std::printf("[personvit] SKIP: VPIPE_PERSONVIT_BENCH unset\n");
    return;
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  std::vector<std::string> done;
  for (const fs::path& c : golden_cases_()) {
    const std::string file = ckpt_of_(read_json_(c / "meta.json"));
    if (mc == nullptr || !fs::exists(file) ||
        std::find(done.begin(), done.end(), file) != done.end()) {
      continue;
    }
    done.push_back(file);
    for (int tier : {-1, 2}) {
      if (tier >= 0 && !mc->supports_matrix_cores()) { continue; }
      MetalPersonVit::Config cfg;
      std::string err;
      ASSERT_TRUE(MetalPersonVit::config_from_file(file, &cfg, &err));
      cfg.i8_tier = tier;
      cfg.autotune = false;
      auto m = MetalPersonVit::load(genai::WeightSet::open(file, nullptr),
                                    mc, cfg, &err);
      ASSERT_TRUE(m != nullptr);
      std::vector<std::uint8_t> crop((std::size_t)3 * 256 * 128, 128);
      for (int n : {1, 8, 32}) {
        std::vector<const std::uint8_t*> in((std::size_t)n, crop.data());
        std::vector<float> f;
        m->features(in, &f, &err);   // warm
        const std::uint64_t f0 = m->flops_counted();
        const auto t0 = std::chrono::steady_clock::now();
        const int reps = 10;
        for (int k = 0; k < reps; ++k) {
          f.clear();
          m->features(in, &f, &err);
        }
        const double s = std::chrono::duration<double>(
                             std::chrono::steady_clock::now() - t0)
                             .count();
        std::printf("[personvit] bench %s%s: %d person(s) a call, %.2f ms a "
                    "person, %.2f TFLOP/s\n",
                    MetalPersonVit::arch_name(cfg.dim).c_str(),
                    tier >= 0 ? " token" : "", n, s * 1e3 / (reps * n),
                    (m->flops_counted() - f0) * 1e-12 / s);
      }
    }
  }
}

// THE PICTURE AS IT COMES: a strided RGBA beat and an f32 beat read row by
// row into the stage's one packed buffer -- the same embeddings as the
// packed u8 picture, bit for bit; the booking the same in each.
TEST(person_reid, a_strided_or_float_picture_reads_the_same)
{
  Frame f;
  std::vector<std::array<double, 4>> bx;
  std::string dir;
  if (!golden_picture_(&f, &bx, &dir, "s-reel1-a") || bx.size() < 3) {
    std::printf("[person_reid] SKIP: VPIPE_PERSONVIT_GOLDEN unset\n");
    return;
  }
  f.boxes = record_(f.w, f.h,
                    {det_(bx[0][0], bx[0][1], bx[0][2], bx[0][3], 0.9, 1),
                     det_(bx[2][0], bx[2][1], bx[2][2], bx[2][3], 0.8, 2)});
  const FlexData cfg = cfg_({{"hf_dir", FlexData::make_string(dir)}});
  Frame strided = f, flt = f;
  strided.row_pitch = f.w + 72;
  flt.f32 = true;
  const ReidRun a = run_reid_({f}, cfg, true);
  const ReidRun b = run_reid_({strided}, cfg, true);
  const ReidRun c = run_reid_({flt}, cfg, true);
  ASSERT_TRUE(a.embeddings.size() == 1 && b.embeddings.size() == 1 &&
              c.embeddings.size() == 1);
  if (a.embeddings.size() != 1 || b.embeddings.size() != 1 ||
      c.embeddings.size() != 1) {
    return;
  }
  EXPECT_TRUE(a.embeddings[0] == b.embeddings[0]);
  EXPECT_TRUE(a.embeddings[0] == c.embeddings[0]);
  EXPECT_TRUE(a.booked == a.run_bytes && b.booked == b.run_bytes &&
              c.booked == c.run_bytes && a.after == 0);
  std::printf("[person_reid] packed / strided RGBA / f32 alike; booked "
              "%.1f MB at %dx%d\n", a.booked / 1048576.0, f.w, f.h);
}
