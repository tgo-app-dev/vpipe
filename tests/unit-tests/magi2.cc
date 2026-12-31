// MAGI-2-preview (sand-ai/MAGI-2-preview) -- the preview DiT against
// tools/dump_magi2_golden.py's restatement of the release's
// inference/model/magi2_preview.py.
//
//   VPIPE_MAGI2_GOLDEN   a `small` golden (its model.safetensors and the
//                        t2v / i2v / text1 cases): a synthetic DiT of the
//                        release's structure (mm, MoE, MoE, mm)
//   VPIPE_MAGI2_REAL_GOLDEN + VPIPE_MAGI2_TEST_MODEL_PATH
//                        a `real` golden over the release's preview/ (a
//                        subset of its layers) and that directory

#include "minitest.h"
#include <array>

#include "apple-silicon/metal-compute/metal-compute.h"
#include "common/flex-bag.h"
#include "common/flex-data.h"
#include "common/fs-scan.h"
#include "common/perf-flops.h"
#include "common/session.h"
#include "common/vpipe-format.h"
#include "generative-models/magi2/magi2-text.h"
#include "generative-models/magi2/metal-magi2-dit.h"
#include "generative-models/magi2/metal-magi2-refiner.h"
#include "generative-models/magi2/magi2-refine.h"
#include "generative-models/magi2/metal-magi2-turbo.h"
#include "generative-models/magi2/magi2-audio.h"
#include "generative-models/magi2/magi2-base.h"
#include "generative-models/magi2/magi2-ear.h"
#include "generative-models/magi2/magi2-references.h"
#include "generative-models/vidu-s3/metal-vidu-s3-vae.h"
#include "generative-models/qwen3/metal-qwen-vision.h"
#include "generative-models/muse-glimmer/metal-muse-glimmer-vision.h"
#include "generative-models/magi2/magi2-schedule.h"
#include "generative-models/magi2/magi2-preview.h"
#include "generative-models/magi2/magi2-family.h"
#include "generative-models/magi2/magi2-accel.h"
#include "generative-models/magi2/magi2-image-encoder.h"
#include "generative-models/shared/metal-tae-decoder.h"
#include "generative-models/vae-host-ext.h"
#include "generative-models/video-host-ext.h"
#include "generative-models/shared/accel-settings.h"
#include "generative-models/magi2/magi2-layout.h"
#include "generative-models/magi2/magi2-quantize.h"
#include "generative-models/shared/fp8.h"
#include "generative-models/video-model-registry.h"
#include "generative-models/vae-model-registry.h"
#include "generative-models/yue2/metal-oobleck-decoder.h"
#include "generative-models/context-manager.h"
#include "generative-models/generative-model-manager.h"
#include "generative-models/model-loader.h"
#include "generative-models/qwen3/metal-qwen-model.h"
#include "generative-models/tensor-parallel.h"
#include "generative-models/tokenizer.h"
#include "generative-models/weight-set.h"
#include "pipeline/memory-plan.h"
#include "pipeline/resource-plan.h"
#include "stages/diffusion-conditioner-stage.h"
#include "stages/generate-video-stage.h"
#include "stages/magi2-model-config-stage.h"
#include "stages/model-memory.h"
#include "stages/model-memory-host.h"
#include "stages/model-detect.h"
#include "stages/model-quantize-stage.h"
#include "pipeline/stage-registry.h"
#include "plugin/plugin-abi.h"
#include "plugin/plugin-context.h"
#include "generative-models/llama3/metal-llama-weights.h"
#include "generative-models/quantize/model-quantizer.h"
#include "generative-models/quantize/safetensors-writer.h"

#include <algorithm>
#include <malloc/malloc.h>
#include <chrono>
#include <random>
#include <thread>
#include <atomic>
#include <condition_variable>
#include <map>
#include <set>
#include <mutex>
#include <cmath>
#include <tuple>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
#include <unistd.h>

using namespace vpipe;
namespace fs = std::filesystem;
using vpipe::metal_compute::SharedBuffer;

namespace {

std::vector<float>
read_f32(const fs::path& p)
{
  std::ifstream in(p, std::ios::binary);
  std::vector<float> v;
  if (!in) { return v; }
  in.seekg(0, std::ios::end);
  const std::size_t n = (std::size_t)in.tellg() / 4;
  in.seekg(0);
  v.resize(n);
  in.read(reinterpret_cast<char*>(v.data()), (std::streamsize)(n * 4));
  return v;
}

FlexData
read_json(const fs::path& p)
{
  std::ifstream in(p);
  return in ? FlexData::from_json(in) : FlexData();
}

double
rel(const std::vector<float>& a, const std::vector<float>& b)
{
  if (a.size() != b.size() || a.empty()) { return 1e30; }
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double d = (double)a[i] - (double)b[i];
    num += d * d;
    den += (double)b[i] * b[i];
  }
  return std::sqrt(num / std::max(den, 1e-30));
}

struct Case {
  FlexData meta;
  std::vector<float> video, audio, text;
  std::vector<std::vector<float>> images, specials;
  std::vector<float> vv32, va32, vvbf, vabf;
};

bool
load_case(const fs::path& d, Case* c)
{
  c->meta = read_json(d / "meta.json");
  if (!c->meta.is_object()) { return false; }
  c->video = read_f32(d / "video.bin");
  c->audio = read_f32(d / "audio.bin");
  c->text = read_f32(d / "text.bin");
  c->vv32 = read_f32(d / "vel_video_fp32.bin");
  c->va32 = read_f32(d / "vel_audio_fp32.bin");
  c->vvbf = read_f32(d / "vel_video_bf16.bin");
  c->vabf = read_f32(d / "vel_audio_bf16.bin");
  const FlexData imgs = c->meta.as_object().at("images");
  auto ia = imgs.as_array();
  for (std::size_t k = 0; k < ia.size(); ++k) {
    c->images.push_back(read_f32(d / fmt("image{}.bin", k)()));
    c->specials.push_back(read_f32(d / fmt("special{}.bin", k)()));
  }
  return true;
}

genai::MetalMagi2Dit::Sample
sample_of(const Case& c, const genai::MetalMagi2Dit::Config& cfg)
{
  auto o = c.meta.as_object();
  genai::MetalMagi2Dit::Sample s;
  s.T = (int)o.at("T").as_int(0);
  s.H = (int)o.at("H").as_int(0);
  s.W = (int)o.at("W").as_int(0);
  s.video = c.video.data();
  s.audio_len = (int)o.at("audio").as_int(0);
  s.audio = c.audio.data();
  s.text_len = (int)o.at("text").as_int(0);
  s.text = c.text.data();
  s.t = (float)o.at("t").as_real(0.0);
  const FlexData imgs_fd = o.at("images");
  auto imgs = imgs_fd.as_array();
  for (std::size_t k = 0; k < imgs.size(); ++k) {
    genai::MetalMagi2Dit::Image im;
    im.latent = c.images[k].data();
    const FlexData one = imgs.at(k);
    auto oo = one.as_object();
    im.h = (int)oo.at("H").as_int(0);
    im.w = (int)oo.at("W").as_int(0);
    im.special = c.specials[k].data();
    s.images.push_back(im);
  }
  (void)cfg;
  return s;
}

// Run every case of a golden dir through `dit`; each forward held to
// within `factor` x the reference's own bf16 distance from its fp32.
// False on a failed forward or a case over its bar.
// This port's row of each of the release's (its order: video, audio,
// text, then per image its special token and latent tokens).
std::vector<int>
release_rows(const genai::MetalMagi2Dit::Sample& s)
{
  const int nvg = s.T * s.H * s.W;
  int nimg = 0;
  for (const auto& im : s.images) { nimg += im.h * im.w; }
  const int n = nvg + nimg + s.audio_len + s.text_len + (int)s.images.size();
  std::vector<int> ours_of_ref(n);
  int rr = 0;
  for (int i = 0; i < nvg; ++i) { ours_of_ref[rr++] = i; }
  const int a0 = nvg + nimg;
  for (int i = 0; i < s.audio_len + s.text_len; ++i) {
    ours_of_ref[rr++] = a0 + i;
  }
  int img = nvg;
  const int sp0 = a0 + s.audio_len + s.text_len;
  for (std::size_t k = 0; k < s.images.size(); ++k) {
    ours_of_ref[rr++] = sp0 + (int)k;
    for (int i = 0; i < s.images[k].h * s.images[k].w; ++i) {
      ours_of_ref[rr++] = img++;
    }
  }
  return ours_of_ref;
}

// The golden's fp32 picks [heads, tokens, k] in the release's order, as
// [tokens, heads, k] in this port's.
void
force_golden_routes(genai::MetalMagi2Dit& dit, const fs::path& d,
                    const genai::MetalMagi2Dit::Sample& s)
{
  const FlexData meta = read_json(d / "meta.json");
  const FlexData ml = meta.as_object().at("moe_layers");
  auto la = ml.as_array();
  const auto& c = dit.config();
  const std::vector<int> ours = release_rows(s);
  const int n = (int)ours.size();
  // Every head of the checkpoint (a rank's config runs its own alone).
  const int Hm = c.moe_heads_total();
  for (std::size_t i = 0; i < la.size(); ++i) {
    const int li = (int)la.at(i).as_int(0);
    std::ifstream in(d / fmt("routes_{}.bin", li)(), std::ios::binary);
    std::vector<int> ref((std::size_t)Hm * n * c.top_k);
    in.read(reinterpret_cast<char*>(ref.data()),
            (std::streamsize)(ref.size() * 4));
    std::vector<int> picks(ref.size());
    for (int h = 0; h < Hm; ++h) {
      for (int r = 0; r < n; ++r) {
        for (int j = 0; j < c.top_k; ++j) {
          picks[((std::size_t)ours[r] * Hm + h) * c.top_k + j] =
              ref[((std::size_t)h * n + r) * c.top_k + j];
        }
      }
    }
    dit.force_routes(li, std::move(picks));
  }
}

bool
check_cases(genai::MetalMagi2Dit& dit, const fs::path& root,
            const std::vector<std::string>& names, double factor,
            bool forced = true)
{
  bool ok = true;
  for (const std::string& nm : names) {
    Case c;
    if (!load_case(root / nm, &c)) { continue; }
    const genai::MetalMagi2Dit::Sample s = sample_of(c, dit.config());
    if (forced) { force_golden_routes(dit, root / nm, s); }
    std::vector<float> vv, va;
    std::string err;
    if (!dit.forward(s, &vv, &va, &err)) {
      std::printf("[magi2] %s: %s\n", nm.c_str(), err.c_str());
      ok = false;
      continue;
    }
    const double dv = rel(vv, c.vv32), da = rel(va, c.va32);
    const double bv = rel(c.vvbf, c.vv32), ba = rel(c.vabf, c.va32);
    std::printf("[magi2] %s: video %.5f (ref bf16 %.5f)  audio %.5f "
                "(ref bf16 %.5f)\n", nm.c_str(), dv, bv, da, ba);
    ok = ok && dv <= factor * bv && da <= factor * ba;
  }
  return ok;
}

}  // namespace

// THE SEQUENCE: the host's layout -- coordinates and the rope table --
// against the release's data proxy (the golden's coords / rope_sin /
// rope_cos, in ITS token order: video, audio, text, then per image its
// special token and its latent tokens) mapped into this port's order.
// The device's peak allocation over its settled level while `fn` runs,
// sampled from a thread.
template <class Fn>
std::size_t
device_peak_of_(metal_compute::MetalCompute* mc, Fn&& fn)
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

// The host heap's peak growth over `fn` (malloc's bytes in use), sampled
// from a thread.
template <class Fn>
std::size_t
host_peak_of_(Fn&& fn)
{
  auto in_use = []() {
    malloc_statistics_t st{};
    malloc_zone_statistics(nullptr, &st);
    return (std::size_t)st.size_in_use;
  };
  const std::size_t base = in_use();
  std::atomic<std::size_t> peak{base};
  std::atomic<bool> done{false};
  std::thread sampler([&] {
    while (!done.load()) {
      const std::size_t u = in_use();
      if (u > peak.load()) { peak.store(u); }
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
  });
  fn();
  done.store(true);
  sampler.join();
  return peak.load() > base ? peak.load() - base : 0;
}

TEST(magi2, the_sequence_is_the_release_s)
{
  const char* g = std::getenv("VPIPE_MAGI2_GOLDEN");
  if (g == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  auto ws = genai::WeightSet::open(g, nullptr);
  ASSERT_TRUE(ws != nullptr);
  genai::MetalMagi2Dit::Config cfg;
  std::string err;
  ASSERT_TRUE(genai::MetalMagi2Dit::config_from_weights(*ws, &cfg, &err));
  const auto bands_buf =
      ws->read("pre_adapter.rope.bands", mc,
               genai::WeightSet::Residency::Copied);
  std::vector<float> bands(bands_buf.byte_size() / 4);
  std::memcpy(bands.data(), bands_buf.contents(), bands.size() * 4);
  for (const char* nm : {"t2v", "i2v", "text1"}) {
    Case c;
    ASSERT_TRUE(load_case(fs::path(g) / nm, &c));
    const auto s = sample_of(c, cfg);
    const auto L = genai::MetalMagi2Dit::layout(s, bands);
    const std::vector<float> rc = read_f32(fs::path(g) / nm / "coords.bin");
    const std::vector<float> rsn = read_f32(fs::path(g) / nm / "rope_sin.bin");
    ASSERT_TRUE((int)rc.size() == L.n * 9);
    // The release's row of each of ours.
    std::vector<int> ref_row(L.n);
    const int nvg = s.T * s.H * s.W;
    int r = 0, rr = 0;
    for (int i = 0; i < nvg; ++i) { ref_row[r++] = rr++; }
    const int ra = rr;                       // audio, then text
    rr += s.audio_len + s.text_len;
    std::vector<int> spec_ref;
    for (const auto& im : s.images) {
      spec_ref.push_back(rr++);
      for (int i = 0; i < im.h * im.w; ++i) { ref_row[r++] = rr++; }
    }
    for (int i = 0; i < s.audio_len + s.text_len; ++i) {
      ref_row[r++] = ra + i;
    }
    for (int sref : spec_ref) { ref_row[r++] = sref; }
    ASSERT_TRUE(r == L.n);
    const int R = (int)L.sin.size() / L.n;
    int bad = 0;
    for (int i = 0; i < L.n; ++i) {
      for (int j = 0; j < 9; ++j) {
        bad += L.coords[(std::size_t)i * 9 + j] !=
               rc[(std::size_t)ref_row[i] * 9 + j];
      }
      for (int j = 0; j < R; ++j) {
        bad += std::fabs(L.sin[(std::size_t)i * R + j] -
                         rsn[(std::size_t)ref_row[i] * R + j]) > 2e-6f;
      }
    }
    std::printf("[magi2] %s: %d tokens, %d coordinate / rope entries off\n",
                nm, L.n, bad);
    EXPECT_TRUE(bad == 0);
  }
}

// THE PREVIEW DiT on the small golden: every case within 1.5x the
// release's own bf16 distance from its fp32 (the same routes).
TEST(magi2, preview_dit_matches_reference)
{
  const char* g = std::getenv("VPIPE_MAGI2_GOLDEN");
  if (g == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  auto ws = genai::WeightSet::open(g, nullptr);
  ASSERT_TRUE(ws != nullptr);
  genai::MetalMagi2Dit::Config cfg;
  std::string err;
  ASSERT_TRUE(genai::MetalMagi2Dit::config_from_weights(*ws, &cfg, &err));
  if (!err.empty()) { std::printf("[magi2] %s\n", err.c_str()); }
  auto dit = genai::MetalMagi2Dit::load(ws, mc, cfg, &err);
  if (!dit) { std::printf("[magi2] %s\n", err.c_str()); }
  ASSERT_TRUE(dit != nullptr);
  EXPECT_TRUE(check_cases(*dit, g, {"t2v", "i2v", "text1"}, 1.5));
  // On matrix cores the f32 GEMMs ran there (unless the A/B keeps them).
  if (mc->supports_matrix_cores() &&
      std::getenv("VPIPE_MAGI2_G32_F32") == nullptr) {
    std::printf("[magi2] f32 GEMMs on the matrix cores: %ld dispatches\n",
                dit->nax_f32_gemm_dispatches());
    EXPECT_TRUE(dit->uses_nax_f32_gemms());
    EXPECT_TRUE(dit->nax_f32_gemm_dispatches() > 0);
  }
}

// MAGI-2 ITSELF (sand-ai/MAGI-2): tools/dump_magi2_base_golden.py's
// `small` golden (VPIPE_MAGI2_BASE_GOLDEN) -- a synthetic DiT of the
// release's structure (mm, mm, MoE, MoE, mm, mm; GQA, 2 MoE heads of 512).
// The coordinates the release's data proxy writes, exactly; each case's
// velocities with fp32's picks forced, within 1.25x the reference's own
// bf16 distance from its fp32.
namespace {

struct BaseCase {
  FlexData meta;
  std::vector<float> video, audio, text, coords, tvals;
  std::vector<float> vv32, va32, vvbf, vabf;
  // The references (a r2v case): meta.refs's shapes, their latents.
  std::vector<std::vector<float>> ref_audio, ref_image, ref_video;
  std::vector<int> audio_n, audio_parent;
  std::vector<std::array<int, 3>> image_thw, video_thw;
};

bool
load_base_case(const fs::path& d, BaseCase* c)
{
  c->ref_audio.clear();
  c->ref_image.clear();
  c->ref_video.clear();
  c->audio_n.clear();
  c->audio_parent.clear();
  c->image_thw.clear();
  c->video_thw.clear();
  c->meta = read_json(d / "meta.json");
  if (!c->meta.is_object()) { return false; }
  c->video = read_f32(d / "video.f32");
  c->audio = read_f32(d / "audio.f32");
  c->text = read_f32(d / "text.f32");
  c->coords = read_f32(d / "coords.f32");
  c->tvals = read_f32(d / "tvals.f32");
  c->vv32 = read_f32(d / "vel_video_fp32.f32");
  c->va32 = read_f32(d / "vel_audio_fp32.f32");
  c->vvbf = read_f32(d / "vel_video_bf16.f32");
  c->vabf = read_f32(d / "vel_audio_bf16.f32");
  auto o = c->meta.as_object();
  if (o.contains("refs")) {
    const FlexData refs(o.at("refs"));
    auto r = refs.as_object();
    const FlexData au(r.at("audios")), im(r.at("images")),
        vi(r.at("videos"));
    int k = 0;
    for (const FlexData& e : au.as_array()) {
      c->audio_n.push_back((int)e.as_array()[0].as_int(0));
      c->audio_parent.push_back((int)e.as_array()[1].as_int(-1));
      c->ref_audio.push_back(read_f32(d / fmt("ref_audio_{}.f32", k++)()));
    }
    k = 0;
    for (const FlexData& e : im.as_array()) {
      c->image_thw.push_back({1, (int)e.as_array()[0].as_int(0),
                              (int)e.as_array()[1].as_int(0)});
      c->ref_image.push_back(read_f32(d / fmt("ref_image_{}.f32", k++)()));
    }
    k = 0;
    for (const FlexData& e : vi.as_array()) {
      c->video_thw.push_back({(int)e.as_array()[0].as_int(0),
                              (int)e.as_array()[1].as_int(0),
                              (int)e.as_array()[2].as_int(0)});
      c->ref_video.push_back(read_f32(d / fmt("ref_video_{}.f32", k++)()));
    }
  }
  return true;
}

// This model's row r -> the release's row: [video][pictures][clips]
// [audio][soundtracks][text] against the release's [video][audio][text]
// [soundtracks][pictures][clips] (identity without references).
std::vector<int>
base_release_rows(const genai::MetalMagi2Dit::Sample& s)
{
  const int V = s.T * s.H * s.W, A = s.audio_len, L = s.text_len;
  const int RA = s.ref_audio_rows();
  int RI = 0;
  for (const auto& v : s.ref_images) { RI += v.t * v.h * v.w; }
  const int RV = s.ref_video_rows() - RI;
  // The release's offsets.
  const int rA = V, rL = V + A, rRA = V + A + L, rRI = rRA + RA,
            rRV = rRI + RI;
  std::vector<int> m;
  for (int i = 0; i < V; ++i) { m.push_back(i); }
  for (int i = 0; i < RI; ++i) { m.push_back(rRI + i); }
  for (int i = 0; i < RV; ++i) { m.push_back(rRV + i); }
  for (int i = 0; i < A; ++i) { m.push_back(rA + i); }
  for (int i = 0; i < RA; ++i) { m.push_back(rRA + i); }
  for (int i = 0; i < L; ++i) { m.push_back(rL + i); }
  return m;
}

genai::MetalMagi2Dit::Sample
base_sample_of(const BaseCase& c)
{
  auto o = c.meta.as_object();
  genai::MetalMagi2Dit::Sample s;
  s.T = (int)o.at("T").as_int(0);
  s.H = (int)o.at("H").as_int(0);
  s.W = (int)o.at("W").as_int(0);
  s.video = c.video.data();
  s.audio_len = (int)o.at("A").as_int(0);
  s.audio = c.audio.data();
  s.text_len = (int)o.at("L").as_int(0);
  s.text = c.text.data();
  s.t = (float)o.at("t").as_real(0.0);
  s.fps = (float)o.at("fps").as_real(25.0);
  s.stride = (int)o.at("stride").as_int(4);
  const int hw = s.H * s.W, nvg = s.T * hw;
  s.frame_t.resize((std::size_t)s.T);
  for (int f = 0; f < s.T; ++f) {
    s.frame_t[(std::size_t)f] = c.tvals[(std::size_t)f * hw];
  }
  s.t_audio = s.audio_len > 0 ? c.tvals[(std::size_t)nvg] : -1.0f;
  for (std::size_t k = 0; k < c.ref_audio.size(); ++k) {
    s.ref_audios.push_back({c.ref_audio[k].data(), c.audio_n[k],
                            c.audio_parent[k]});
  }
  for (std::size_t k = 0; k < c.ref_image.size(); ++k) {
    s.ref_images.push_back({c.ref_image[k].data(), c.image_thw[k][0],
                            c.image_thw[k][1], c.image_thw[k][2]});
  }
  for (std::size_t k = 0; k < c.ref_video.size(); ++k) {
    s.ref_videos.push_back({c.ref_video[k].data(), c.video_thw[k][0],
                            c.video_thw[k][1], c.video_thw[k][2]});
  }
  return s;
}

// The golden's picks (release row order), in this model's (`rows`: this
// model's row -> the release's; empty: the same order).
void
force_base_routes(genai::MetalMagi2Dit& dit, const fs::path& d,
                  const std::vector<int>& rows = {})
{
  for (int li : dit.config().layers) {
    std::ifstream in(d / fmt("routes_{}.i32", li)(), std::ios::binary);
    if (!in) { continue; }
    in.seekg(0, std::ios::end);
    std::vector<int> picks((std::size_t)in.tellg() / 4);
    in.seekg(0);
    in.read(reinterpret_cast<char*>(picks.data()),
            (std::streamsize)(picks.size() * 4));
    if (!rows.empty() && picks.size() % rows.size() == 0) {
      const std::size_t per = picks.size() / rows.size();
      std::vector<int> p(picks.size());
      for (std::size_t i = 0; i < rows.size(); ++i) {
        std::copy_n(picks.begin() + (long)((std::size_t)rows[i] * per),
                    per, p.begin() + (long)(i * per));
      }
      picks = std::move(p);
    }
    dit.force_routes(li, std::move(picks));
  }
}

}  // namespace

// Each case of a base golden through `dit`: the layout's coordinates
// exact, the velocities within `bar` x the reference's bf16 distance
// from fp32 (fp32's routes forced).
static bool
run_base_cases(genai::MetalMagi2Dit& dit_ref,
               const genai::MetalMagi2Dit::Config& cfg,
               const fs::path& dir,
               std::initializer_list<const char*> names, double bar,
               std::vector<float>* all = nullptr,
               std::vector<double>* errs = nullptr)
{
  genai::MetalMagi2Dit* dit = &dit_ref;
  std::string err;
  bool ok = true;
  const std::vector<float> bands = genai::MetalMagi2Dit::base_bands(cfg);
  for (const char* nm : names) {
    BaseCase c;
    if (!load_base_case(dir / nm, &c)) { continue; }
    const genai::MetalMagi2Dit::Sample s = base_sample_of(c);
    const genai::MetalMagi2Dit::Layout L =
        genai::MetalMagi2Dit::layout_base(s, cfg, bands);
    const std::vector<int> rows = base_release_rows(s);
    std::size_t off = 0;
    const std::size_t cd = (std::size_t)L.cdim;
    const bool sized = L.coords.size() == c.coords.size() &&
                       rows.size() * cd == c.coords.size();
    for (std::size_t i = 0; sized && i < rows.size(); ++i) {
      for (std::size_t j = 0; j < cd; ++j) {
        if (L.coords[i * cd + j] != c.coords[(std::size_t)rows[i] * cd + j]) {
          ++off;
        }
      }
    }
    std::printf("[magi2] %s: %d rows, %zu of %zu coordinates off\n", nm,
                L.n, sized ? off : c.coords.size(), c.coords.size());
    ok = ok && off == 0 && sized;
    force_base_routes(*dit, dir / nm, rows);
    std::vector<float> vv, va;
    if (!dit->forward(s, &vv, &va, &err)) {
      std::printf("[magi2] %s: %s\n", nm, err.c_str());
      ok = false;
      continue;
    }
    const double dv = rel(vv, c.vv32), da = rel(va, c.va32);
    const double bv = rel(c.vvbf, c.vv32), ba = rel(c.vabf, c.va32);
    if (all != nullptr) {
      all->insert(all->end(), vv.begin(), vv.end());
      all->insert(all->end(), va.begin(), va.end());
    }
    if (errs != nullptr) {
      errs->push_back(dv / bv);
      errs->push_back(da / ba);
    }
    std::printf("[magi2] %s: video %.5f (ref bf16 %.5f, %.2fx)  audio "
                "%.5f (ref bf16 %.5f, %.2fx)\n", nm, dv, bv, dv / bv, da,
                ba, da / ba);
    ok = ok && dv <= bar * bv && da <= bar * ba;
  }
  return ok;
}

TEST(magi2, base_dit_matches_reference)
{
  const char* g = std::getenv("VPIPE_MAGI2_BASE_GOLDEN");
  if (g == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  auto ws = genai::WeightSet::open(g, nullptr);
  ASSERT_TRUE(ws != nullptr);
  genai::MetalMagi2Dit::Config cfg;
  std::string err;
  ASSERT_TRUE(genai::MetalMagi2Dit::config_from_weights(*ws, &cfg, &err));
  if (!err.empty()) { std::printf("[magi2] %s\n", err.c_str()); }
  ASSERT_TRUE(cfg.base);
  std::printf("[magi2] base config: hidden %d, q/kv %d/%d, mid %d, %d "
              "heads x %d experts top %d, expert %d, rope R %d\n",
              cfg.hidden, cfg.n_q, cfg.n_kv, cfg.moe_mid(), cfg.moe_heads,
              cfg.moe_experts, cfg.top_k, cfg.expert_inter, cfg.rope_r());
  auto dit = genai::MetalMagi2Dit::load(ws, mc, cfg, &err);
  if (!dit) { std::printf("[magi2] %s\n", err.c_str()); }
  ASSERT_TRUE(dit != nullptr);
  if (dit == nullptr) { return; }
  EXPECT_TRUE(run_base_cases(*dit, cfg, g, {"t2v", "i2v", "t2v_12"},
                             1.25));
}

// MAGI-2 WITH REFERENCES (R2V) against the dumper's `r2v` case of the
// small golden model: a standalone soundtrack, two pictures, a clip with
// its own track and one without -- data_proxy.py's slots, each a second
// past the last on the time axis and one position on the text axis. The
// coordinates exact (row for row, this model's spans against the
// release's order), the velocities within 1.25x the reference's bf16
// distance with fp32's picks forced. And the references MATTER: the
// same request without them moves the velocity far past that bar.
//   VPIPE_MAGI2_BASE_REFS_GOLDEN  dump_magi2_base_golden.py small (r2v)
TEST(magi2, base_references_match_reference)
{
  const char* g = std::getenv("VPIPE_MAGI2_BASE_REFS_GOLDEN");
  if (g == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  auto ws = genai::WeightSet::open(g, nullptr);
  ASSERT_TRUE(ws != nullptr);
  genai::MetalMagi2Dit::Config cfg;
  std::string err;
  ASSERT_TRUE(genai::MetalMagi2Dit::config_from_weights(*ws, &cfg, &err));
  auto dit = genai::MetalMagi2Dit::load(ws, mc, cfg, &err);
  ASSERT_TRUE(dit != nullptr);
  if (dit == nullptr) { return; }
  EXPECT_TRUE(run_base_cases(*dit, cfg, g, {"r2v"}, 1.25));
  // Without the references (the clip's own rows, the same text).
  BaseCase c;
  ASSERT_TRUE(load_base_case(fs::path(g) / "r2v", &c));
  genai::MetalMagi2Dit::Sample s = base_sample_of(c);
  // A forward with references grows within the figure the family books
  // for their ROWS (its sample: the references as one picture of that
  // many rows -- their shapes do not move the figure).
  {
    int rv = 0, ra = 0;
    for (const auto* refs : {&s.ref_images, &s.ref_videos}) {
      for (const auto& v : *refs) { rv += v.t * v.h * v.w; }
    }
    for (const auto& a : s.ref_audios) { ra += a.n; }
    genai::MetalMagi2Dit::Sample d = s;
    d.ref_images = {{nullptr, 1, rv, 1}};
    d.ref_videos.clear();
    d.ref_audios = {{nullptr, ra, -1}};
    const genai::MetalMagi2Dit::Layout L = genai::MetalMagi2Dit::
        layout_base(d, cfg, genai::MetalMagi2Dit::base_bands(cfg));
    const int inputs = cfg.video_c * (d.T * d.H * d.W + rv) +
                       cfg.audio_c * (d.audio_len + ra) +
                       cfg.text_c * d.text_len;
    const std::size_t booked =
        genai::MetalMagi2Dit::scratch_bytes(cfg, L.n, 1, inputs);
    dit->release_scratch();
    std::vector<float> v0, a0;
    bool ok = false;
    const std::size_t grew = device_peak_of_(
        mc, [&] { ok = dit->forward(s, &v0, &a0, &err); });
    ASSERT_TRUE(ok);
    std::printf("[magi2] r2v forward (%d tokens, %d + %d reference rows) "
                "allocated %.3f MB, booked %.3f MB\n", L.n, rv, ra,
                grew / 1048576.0, booked / 1048576.0);
    EXPECT_TRUE(grew <= booked);
  }
  EXPECT_TRUE(!s.ref_audios.empty() && !s.ref_images.empty() &&
              !s.ref_videos.empty());
  s.ref_audios.clear();
  s.ref_images.clear();
  s.ref_videos.clear();
  std::vector<float> vv, va;
  ASSERT_TRUE(dit->forward(s, &vv, &va, &err));
  const double mv = rel(vv, c.vv32), ma = rel(va, c.va32);
  const double bv = rel(c.vvbf, c.vv32), ba = rel(c.vabf, c.va32);
  std::printf("[magi2] r2v without its references: video %.4f, audio "
              "%.4f (%.0fx / %.0fx the bar)\n", mv, ma, mv / bv, ma / ba);
  EXPECT_TRUE(mv > 4.0 * bv && ma > 4.0 * ba);
}

// MAGI-2's REFERENCE SOUNDTRACK ENCODER (EAR_VAE.encode + the latent
// statistics) against the dumper's `ear-encode`: two 6 s waveforms read as
// the release reads them (music, speech), fp32 on the host. The bar is the
// float32 summation order: the encoder multiplies a rounding error ~10x a
// block (f16 activations land 0.31 / 0.61 from fp32 -- recorded in the
// golden), so ours is held to a small fraction of that. And held ==
// booked.
//   VPIPE_MAGI2_EAR_ENCODE_GOLDEN  dump_magi2_base_golden.py ear-encode
//   VPIPE_MAGI2_EAR_DIR            earlab/EAR_VAE
//   VPIPE_MAGI2_BASE_TEST_MODEL_PATH  sand-ai/MAGI-2 (the statistics)
// The JOINT prompt of an R2V request (Qwen3.5's processor, transformers
// 5.17, over a picture, a clip and a soundtrack): the media prepared as
// the release does, ids and 3-D rotary positions identical, the vision
// tower's features at the reference's bf16 distance from fp32.
//   VPIPE_MAGI2_BASE_JOINT_GOLDEN  dump_magi2_base_golden.py joint
//   VPIPE_MAGI2_BASE_TEXT_ENCODER  Qwen/Qwen3.5-27B (tokenizer + tower)
TEST(magi2, base_joint_prompt_matches_the_processor)
{
  const char* g = std::getenv("VPIPE_MAGI2_BASE_JOINT_GOLDEN");
  const char* m = std::getenv("VPIPE_MAGI2_BASE_TEXT_ENCODER");
  if (g == nullptr || m == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  const FFmpegLibraries* libs = sess.ffmpeg_libraries();
  ASSERT_TRUE(mc != nullptr && libs != nullptr);
  if (mc == nullptr || libs == nullptr) { return; }
  auto tok = genai::Tokenizer::from_huggingface_json(
      (fs::path(m) / "tokenizer.json").string(), nullptr);
  genai::ModelLoader loader(&sess);
  const auto mcfg = loader.load_config(m);
  ASSERT_TRUE(tok != nullptr && mcfg.has_value());
  if (tok == nullptr || !mcfg) { return; }
  auto vcfg = genai::MetalQwenVisionEncoder::config_from(*mcfg);
  vcfg.weight_prefix = "model.visual.";
  vcfg.use_bf16 = true;
  auto tower = genai::MetalQwenVisionEncoder::load(m, mc, vcfg);
  ASSERT_TRUE(tower != nullptr);
  if (tower == nullptr) { return; }
  const auto& vc = tower->config();
  const int factor = vc.patch_size * vc.spatial_merge;
  const FlexData meta = read_json(fs::path(g) / "meta.json");
  auto mo = meta.as_object();
  int cases = 0;
  for (const auto& kv : mo) {
    const std::string name(kv.first);
    const FlexData cm = kv.second;
    auto c = cm.as_object();
    const fs::path d = fs::path(g) / name;
    std::vector<genai::magi2::refs::Group> groups;
    std::string err;
    ASSERT_TRUE(genai::magi2::refs::parse_groups(libs, c.at("groups"),
                                                 &groups, &err));
    if (!err.empty()) { std::printf("[magi2] %s\n", err.c_str()); }
    std::vector<genai::magi2::BaseReference> refs;
    std::vector<genai::MetalQwenVisionEncoder::Result> enc;
    const FlexData vis = c.at("visuals");
    auto va = vis.as_array();
    std::size_t vi = 0;
    for (const auto& G : groups) {
      genai::magi2::BaseReference b;
      using K = genai::magi2::BaseReference::Kind;
      if (G.image.empty() && G.video.empty()) {
        b.kind = K::kAudio;
        refs.push_back(b);
        continue;
      }
      const FlexData v = va.at(vi);
      auto vo = v.as_object();
      const FlexData grid = vo.at("grid");
      auto ga = grid.as_array();
      std::vector<std::uint8_t> rgb;
      int H = 0, W = 0, F = 1;
      double fps = 0.0;
      bool prep = false;
      if (!G.image.empty()) {
        b.kind = K::kImage;
        prep = genai::magi2::refs::qwen_image(
            libs, G.image, factor, vc.min_pixels, vc.max_pixels, &rgb, &H,
            &W, &err);
      } else {
        b.kind = K::kVideo;
        prep = genai::magi2::refs::qwen_video_frames(
            libs, G.video, factor, vc.temporal_patch, vc.video_min_pixels,
            vc.video_max_pixels, &rgb, &F, &H, &W, &fps, &err);
        // The clip's frames as the processor got them, byte for byte.
        std::ifstream in(d / fmt("vis{}_rgb.u8", vi)(), std::ios::binary);
        std::vector<std::uint8_t> want(
            (std::istreambuf_iterator<char>(in)),
            std::istreambuf_iterator<char>());
        std::size_t off = 0;
        for (std::size_t k = 0; k < std::min(want.size(), rgb.size()); ++k) {
          off += want[k] != rgb[k];
        }
        std::printf("[magi2] %s clip: %d frames %dx%d at %.3f fps (want "
                    "%d at %.3f), %zu of %zu bytes off\n", name.c_str(), F,
                    W, H, fps, (int)vo.at("frames").as_int(0),
                    vo.at("fps").as_real(0.0), off, want.size());
        EXPECT_TRUE(want.size() == rgb.size() && off == 0);
      }
      ASSERT_TRUE(prep);
      if (!prep) {
        std::printf("[magi2] %s\n", err.c_str());
        return;
      }
      const std::vector<float> want =
          read_f32(d / fmt("vis{}_fp32.f32", vi)());
      const double bar = vo.at("bf16").as_real(1.0);
      auto features = [&](const genai::MetalQwenVisionEncoder::Result& r) {
        std::vector<float> f((std::size_t)r.n_tokens * r.out_hidden);
        const std::uint16_t* e =
            static_cast<const std::uint16_t*>(r.embeddings.contents());
        for (std::size_t k = 0; k < f.size(); ++k) {
          std::uint32_t u = (std::uint32_t)e[k] << 16;
          std::memcpy(&f[k], &u, 4);
        }
        return f;
      };
      if (b.kind == K::kImage) {
        // Our decode is FFmpeg's, the release's Pillow's: the tower moves
        // ~0.17 for 0.4 of a level on this photo (the release's own tower
        // reads its FFmpeg decode 0.171 from its Pillow one). Said, not
        // held; the tower is held on the picture Pillow decoded.
        auto ours = tower->encode(rgb.data(), H, W);
        std::printf("[magi2] %s picture through FFmpeg's decode: %.5f from "
                    "fp32 (the decoders' difference)\n", name.c_str(),
                    rel(features(ours), want));
        const int sh = (int)vo.at("height").as_int(0);
        const int sw = (int)vo.at("width").as_int(0);
        std::ifstream in(d / fmt("vis{}_rgb.u8", vi)(), std::ios::binary);
        std::vector<std::uint8_t> src(
            (std::istreambuf_iterator<char>(in)),
            std::istreambuf_iterator<char>());
        ASSERT_TRUE(src.size() == (std::size_t)3 * sh * sw);
        if (src.size() != (std::size_t)3 * sh * sw) { return; }
        genai::MetalMuseGlimmerVisionEncoder::resize_u8(src.data(), sh, sw,
                                                        rgb.data(), H, W);
      }
      auto r = b.kind == K::kImage ? tower->encode(rgb.data(), H, W)
                                   : tower->encode_video(rgb.data(), F, H,
                                                         W);
      // The Result's grid is the patches'; the prompt's the merged one.
      const bool grid_ok = r.grid_t == (int)ga.at(0).as_int(0) &&
                           r.grid_h == (int)ga.at(1).as_int(0) &&
                           r.grid_w == (int)ga.at(2).as_int(0);
      EXPECT_TRUE(grid_ok);
      b.mh = r.grid_h / vc.spatial_merge;
      b.mw = r.grid_w / vc.spatial_merge;
      b.cells = r.grid_t;
      if (b.kind == K::kVideo) {
        b.cell_seconds = genai::magi2::base_cell_seconds(F, fps);
      }
      // The tower against fp32.
      const double rr = rel(features(r), want);
      std::printf("[magi2] %s tower %zu: grid %dx%dx%d, %.5f from fp32 (ref "
                  "bf16 %.5f, %.2fx)\n", name.c_str(), vi, r.grid_t,
                  r.grid_h, r.grid_w, rr, bar, rr / bar);
      EXPECT_TRUE(rr <= 1.25 * bar);
      refs.push_back(b);
      enc.push_back(std::move(r));
      ++vi;
    }
    genai::magi2::BasePrompt bp;
    ASSERT_TRUE(genai::magi2::base_prompt(
        *tok, std::string(c.at("prompt").as_string()), refs, &bp, &err));
    std::vector<std::int32_t> want_ids;
    {
      std::ifstream in(d / "ids.i32", std::ios::binary);
      std::int32_t x;
      while (in.read(reinterpret_cast<char*>(&x), 4)) { want_ids.push_back(x); }
    }
    std::vector<std::int32_t> want_pos;
    {
      std::ifstream in(d / "positions.i32", std::ios::binary);
      std::int32_t x;
      while (in.read(reinterpret_cast<char*>(&x), 4)) { want_pos.push_back(x); }
    }
    std::size_t first = 0;
    while (first < want_ids.size() && first < bp.ids.size() &&
           want_ids[first] == bp.ids[first]) {
      ++first;
    }
    std::size_t pos_off = 0;
    for (std::size_t k = 0; k < std::min(want_pos.size(),
                                         bp.positions.size()); ++k) {
      pos_off += want_pos[k] != bp.positions[k];
    }
    std::printf("[magi2] %s: %zu ids (want %zu, first difference %zu), "
                "start %d (want %d), %zu of %zu positions off\n",
                name.c_str(), bp.ids.size(), want_ids.size(), first,
                bp.prompt_start, (int)c.at("prompt_start").as_int(0),
                pos_off, want_pos.size());
    EXPECT_TRUE(bp.ids == want_ids);
    EXPECT_TRUE(bp.prompt_start == (int)c.at("prompt_start").as_int(0));
    EXPECT_TRUE(bp.positions.size() == want_pos.size() && pos_off == 0);
    ++cases;
  }
  EXPECT_TRUE(cases == 2);
}

// The DiT's references as the release prepares and encodes them: the
// picture on its bucket (Pillow LANCZOS) and the clip at 12.5 fps on its
// grid, byte for byte; their Wan2.2 latents (vae2_2.py in f32) at the
// reference's bf16 distance from fp64.
//   VPIPE_MAGI2_BASE_REFS_ENCODE_GOLDEN  dump_magi2_base_golden.py
//                                        refs-encode
//   VPIPE_MAGI2_WAN22_VAE                Wan2.2_VAE.pth
// A rotated clip and a clip whose own track starts late or skips, against
// the release's ffmpeg lines (references.py: prepare_reference_video,
// load_reference_audio with own_track both ways). The frames turned
// upright by the display matrix (90 degrees, and 180 with a flip), at the
// displayed size -- BYTE-EXACT; the soundtracks with aresample's async
// padding at the start and across a gap, sample for sample in length and
// within resampler rounding in value. The golden's ffmpeg is the release's
// (imageio's); ours is the libraries this build loads.
//   VPIPE_MAGI2_BASE_ROTALIGN_GOLDEN  dump_magi2_base_golden.py rotalign
TEST(magi2, base_rotated_clips_and_late_tracks_match_the_release)
{
  const char* g = std::getenv("VPIPE_MAGI2_BASE_ROTALIGN_GOLDEN");
  if (g == nullptr) { return; }
  namespace R = genai::magi2::refs;
  Session sess;
  const FFmpegLibraries* libs = sess.ffmpeg_libraries();
  ASSERT_TRUE(libs != nullptr);
  if (libs == nullptr) { return; }
  const FlexData meta = read_json(fs::path(g) / "meta.json");
  auto mo = meta.as_object();
  auto file = [&](const std::string& f) {
    std::ifstream in(fs::path(g) / f, std::ios::binary);
    return std::vector<char>((std::istreambuf_iterator<char>(in)),
                             std::istreambuf_iterator<char>());
  };
  const FlexData vids = mo.at("videos");
  int k = 0;
  for (const FlexData& v : vids.as_array()) {
    auto o = v.as_object();
    const std::string path(o.at("path").as_string());
    const int T = (int)o.at("T").as_int(0), H = (int)o.at("H").as_int(0),
              W = (int)o.at("W").as_int(0);
    const std::vector<char> want = file(fmt("video{}.u8", k++)());
    std::vector<std::uint8_t> rgb;
    int t = 0, h = 0, w = 0;
    std::string err;
    const bool ok = R::prepare_video(libs, path, &rgb, &t, &h, &w, &err);
    if (!ok) { std::printf("[magi2] %s: %s\n", path.c_str(), err.c_str()); }
    ASSERT_TRUE(ok);
    if (!ok) { continue; }
    std::size_t off = rgb.size() == want.size() ? 0 : rgb.size();
    for (std::size_t i = 0; rgb.size() == want.size() && i < rgb.size();
         ++i) {
      off += rgb[i] != (std::uint8_t)want[i];
    }
    std::printf("[magi2] %s: %dx%dx%d (release %dx%dx%d), %zu of %zu "
                "bytes off\n", fs::path(path).filename().c_str(), t, w, h, T,
                W, H, off, want.size());
    EXPECT_TRUE(t == T && h == H && w == W && off == 0);
  }
  const FlexData auds = mo.at("audios");
  for (const FlexData& a : auds.as_array()) {
    auto o = a.as_object();
    const std::string path(o.at("path").as_string());
    const bool own = o.at("own").as_bool(false);
    const int S = (int)o.at("S").as_int(0);
    const std::vector<char> raw = file(std::string(o.at("file").as_string()));
    std::vector<float> want(raw.size() / 4);
    std::memcpy(want.data(), raw.data(), want.size() * 4);
    std::vector<float> pcm;
    int n = 0;
    std::string err;
    const double sec = o.at("seconds").as_real(R::kMaxSeconds);
    const bool ok = R::load_audio(libs, path, own, &pcm, &n, &err, sec);
    if (!ok) { std::printf("[magi2] %s: %s\n", path.c_str(), err.c_str()); }
    ASSERT_TRUE(ok);
    if (!ok) { continue; }
    double num = 0.0, den = 0.0;
    float worst = 0.0f;
    if (n == S) {
      for (std::size_t i = 0; i < want.size(); ++i) {
        const double d = (double)pcm[i] - want[i];
        num += d * d;
        den += (double)want[i] * want[i];
        worst = std::max(worst, std::fabs((float)d));
      }
    }
    // Where the release pads, the head is silence: count the leading
    // silent samples on each side.
    auto lead = [&](const std::vector<float>& x, int len) {
      int z = 0;
      while (z < len && x[z] == 0.0f && x[len + z] == 0.0f) { ++z; }
      return z;
    };
    const double r = den > 0.0 ? std::sqrt(num / den) : 1.0;
    std::printf("[magi2] %s %s, %g s: %d samples (release %d), leading "
                "silence %d (release %d), rel-L2 %.2e, worst %.2e\n",
                fs::path(path).filename().c_str(),
                own ? "own track" : "plain", sec, n, S,
                n == S ? lead(pcm, n) : -1, lead(want, S), r, worst);
    EXPECT_TRUE(n == S && r < 2e-4);
  }
}

TEST(magi2, base_reference_media_match_the_release)
{
  const char* g = std::getenv("VPIPE_MAGI2_BASE_REFS_ENCODE_GOLDEN");
  const char* v = std::getenv("VPIPE_MAGI2_WAN22_VAE");
  if (g == nullptr || v == nullptr) { return; }
  namespace R = genai::magi2::refs;
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  const FFmpegLibraries* libs = sess.ffmpeg_libraries();
  ASSERT_TRUE(mc != nullptr && libs != nullptr);
  if (mc == nullptr || libs == nullptr) { return; }
  const FlexData meta = read_json(fs::path(g) / "meta.json");
  auto mo = meta.as_object();
  auto bytes = [&](const char* f) {
    std::ifstream in(fs::path(g) / f, std::ios::binary);
    return std::vector<std::uint8_t>((std::istreambuf_iterator<char>(in)),
                                     std::istreambuf_iterator<char>());
  };
  auto off = [](const std::vector<std::uint8_t>& a,
                const std::vector<std::uint8_t>& b) {
    std::size_t n = a.size() == b.size() ? 0 : std::max(a.size(), b.size());
    for (std::size_t k = 0; k < std::min(a.size(), b.size()); ++k) {
      n += a[k] != b[k];
    }
    return n;
  };
  // The picture, from Pillow's decode (ours is FFmpeg's: said).
  const FlexData im = mo.at("image");
  auto io = im.as_object();
  const int sh = (int)io.at("src_h").as_int(0);
  const int sw = (int)io.at("src_w").as_int(0);
  const std::vector<std::uint8_t> src = bytes("img_src.u8");
  const std::vector<std::uint8_t> want_img = bytes("img_prep.u8");
  ASSERT_TRUE(src.size() == (std::size_t)3 * sh * sw);
  if (src.size() != (std::size_t)3 * sh * sw) { return; }
  std::vector<std::uint8_t> img;
  int H = 0, W = 0;
  R::prepare_image_pixels(src.data(), sh, sw, &img, &H, &W);
  std::printf("[magi2] picture %dx%d (want %dx%d), %zu of %zu bytes off\n",
              W, H, (int)io.at("W").as_int(0), (int)io.at("H").as_int(0),
              off(img, want_img), want_img.size());
  EXPECT_TRUE(off(img, want_img) == 0);
  {
    std::vector<std::uint8_t> ff;
    int fh = 0, fw = 0;
    std::string err;
    ASSERT_TRUE(R::prepare_image(libs, std::string(io.at("path").as_string()),
                                 &ff, &fh, &fw, &err));
    double mad = 0.0;
    for (std::size_t k = 0; k < std::min(ff.size(), img.size()); ++k) {
      mad += std::abs((int)ff[k] - (int)img[k]);
    }
    std::printf("[magi2] the same through FFmpeg's decode: %.3f levels "
                "apart on average\n", mad / std::max<std::size_t>(1,
                                                                  img.size()));
  }
  // The clip.
  const FlexData vm = mo.at("video");
  auto vo = vm.as_object();
  std::vector<std::uint8_t> vid;
  int T = 0, vh = 0, vw = 0;
  std::string err;
  ASSERT_TRUE(R::prepare_video(libs, std::string(vo.at("path").as_string()),
                               &vid, &T, &vh, &vw, &err));
  const std::vector<std::uint8_t> want_vid = bytes("vid_prep.u8");
  std::printf("[magi2] clip %d frames %dx%d (want %d %dx%d), %zu of %zu "
              "bytes off\n", T, vw, vh, (int)vo.at("T").as_int(0),
              (int)vo.at("W").as_int(0), (int)vo.at("H").as_int(0),
              off(vid, want_vid), want_vid.size());
  EXPECT_TRUE(off(vid, want_vid) == 0);
  // The encodes, from the release's pixels.
  auto ws = genai::WeightSet::open(v, nullptr);
  ASSERT_TRUE(ws != nullptr);
  if (ws == nullptr) { return; }
  auto vae = genai::MetalViduS3Vae::load(ws, nullptr, mc, &err, true);
  ASSERT_TRUE(vae != nullptr);
  if (vae == nullptr) {
    std::printf("[magi2] %s\n", err.c_str());
    return;
  }
  auto to_f = [](const std::uint8_t* p, std::size_t n) {
    std::vector<float> f(n);
    for (std::size_t k = 0; k < n; ++k) { f[k] = p[k] / 127.5f - 1.0f; }
    return f;
  };
  {
    const std::vector<float> x = to_f(want_img.data(), want_img.size());
    const int h = H / 16, w = W / 16;
    std::vector<float> lat((std::size_t)48 * h * w);
    ASSERT_TRUE(vae->encode_image(x.data(), H, W, lat.data(), &err));
    const double r = rel(lat, read_f32(fs::path(g) / "img_lat_fp64.f32"));
    const double bar = io.at("bf16").as_real(1.0);
    std::printf("[magi2] picture latent %.5f from fp64 (ref bf16 %.5f, "
                "%.2fx)\n", r, bar, r / bar);
    EXPECT_TRUE(r <= 1.25 * bar);
  }
  {
    const int Tw = (int)vo.at("T").as_int(0);
    const int h = vh / 16, w = vw / 16, Tz = (Tw - 1) / 4 + 1;
    const std::size_t plane = (std::size_t)vh * vw;
    std::vector<float> lat((std::size_t)48 * Tz * h * w);
    ASSERT_TRUE(vae->encode_begin(vh, vw, &err));
    std::vector<float> chunk, out((std::size_t)48 * h * w);
    for (int t0 = 0, z = 0; t0 < Tw; ++z) {
      const int n = t0 == 0 ? 1 : 4;
      chunk.assign((std::size_t)3 * n * plane, 0.0f);
      for (int c = 0; c < 3; ++c) {
        for (int f = 0; f < n; ++f) {
          const std::uint8_t* p =
              want_vid.data() + ((std::size_t)(t0 + f) * 3 + c) * plane;
          float* q = chunk.data() + ((std::size_t)c * n + f) * plane;
          for (std::size_t k = 0; k < plane; ++k) {
            q[k] = p[k] / 127.5f - 1.0f;
          }
        }
      }
      ASSERT_TRUE(vae->encode_chunk(chunk.data(), n, out.data(), &err));
      for (int c = 0; c < 48; ++c) {
        std::memcpy(lat.data() + ((std::size_t)c * Tz + z) * h * w,
                    out.data() + (std::size_t)c * h * w,
                    (std::size_t)h * w * 4);
      }
      t0 += n;
    }
    vae->encode_end();
    const double r = rel(lat, read_f32(fs::path(g) / "vid_lat_fp64.f32"));
    const double bar = vo.at("bf16").as_real(1.0);
    std::printf("[magi2] clip latent [48, %d, %d, %d] %.5f from fp64 (ref "
                "bf16 %.5f, %.2fx)\n", Tz, h, w, r, bar, r / bar);
    EXPECT_TRUE(r <= 1.25 * bar);
  }
}

TEST(magi2, the_ear_encoder_matches_the_release)
{
  const char* g = std::getenv("VPIPE_MAGI2_EAR_ENCODE_GOLDEN");
  const char* ed = std::getenv("VPIPE_MAGI2_EAR_DIR");
  const char* md = std::getenv("VPIPE_MAGI2_BASE_TEST_MODEL_PATH");
  if (g == nullptr || ed == nullptr || md == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  const fs::path ck = fs::path(ed) / "pretrained_weight" / "ear_vae_44k.pyt";
  auto ws = genai::WeightSet::open(ck.string(), nullptr);
  ASSERT_TRUE(ws != nullptr);
  if (ws == nullptr) { return; }
  std::string err;
  auto enc = genai::magi2::EarEncoder::load(
      ws, (fs::path(md) / "audio_latent_stats.safetensors").string(), mc,
      &err);
  if (!enc) { std::printf("[magi2] %s\n", err.c_str()); }
  ASSERT_TRUE(enc != nullptr);
  if (!enc) { return; }
  const std::size_t held = enc->resident_bytes();
  const std::size_t booked = genai::magi2::EarEncoder::held_bytes(ws->src());
  std::printf("[magi2] EAR encoder held %zu, booked %zu\n", held, booked);
  EXPECT_TRUE(held == booked);
  const FlexData meta = read_json(fs::path(g) / "meta.json");
  for (const char* nm : {"music", "speech"}) {
    const fs::path d = fs::path(g) / nm;
    auto o = FlexData(meta.as_object().at(nm));
    const auto pcm = read_f32(d / "pcm.f32");
    const int S = (int)o.as_object().at("samples").as_int(0);
    std::vector<float> lat;
    const auto t0 = std::chrono::steady_clock::now();
    ASSERT_TRUE(enc->encode(pcm.data(), S, &lat, &err));
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    const auto f32 = read_f32(d / "latent_fp32.f32");
    const double e = rel(lat, f32);
    const double b16 = o.as_object().at("bar_f16").as_real(0.0);
    std::printf("[magi2] EAR encode %s: %d frames, %.6f from fp32 (f16 "
                "activations %.4f), %.0f ms\n", nm,
                genai::magi2::EarEncoder::encoded_frames(S), e, b16, ms);
    EXPECT_TRUE(lat.size() == f32.size() && e < 0.01);
    // The soundtrack as references.py loads it (ffmpeg's resample to
    // 44.1 kHz stereo, -31 dB RMS at most), from the file.
    auto mo = meta.as_object();
    if (o.as_object().contains("path") && mo.contains("seconds")) {
      Session s2;
      std::vector<float> mine;
      int ms2 = 0;
      ASSERT_TRUE(genai::magi2::refs::load_audio(
          s2.ffmpeg_libraries(),
          std::string(o.as_object().at("path").as_string()), false, &mine,
          &ms2, &err, mo.at("seconds").as_real(0.0)));
      const double ea = rel(mine, pcm);
      double worst = 0.0;
      for (std::size_t k = 0; k < std::min(mine.size(), pcm.size()); ++k) {
        worst = std::max(worst, (double)std::fabs(mine[k] - pcm[k]));
      }
      std::printf("[magi2] the soundtrack loaded from %s: %d samples (want "
                  "%d), %.2e from the release's, worst %.2e\n", nm, ms2, S,
                  ea, worst);
      // Not bit for bit: the release's ffmpeg stops reading at the cut
      // (its resampler flushes there), this resamples the file and cuts,
      // and a resample from 48 kHz reads a few 1e-5 apart.
      EXPECT_TRUE(ms2 == S && ea < 2e-4);
    }
  }
}

// MAGI-2's WHOLE LOOP (magi2::base::run) against the dumper's `loop`: 3
// Euler steps on the small golden model from the release's seeded noise,
// text- and image-to-video (frame 0 held clean at t 0), fp32's picks
// forced each step; the final latents within 1.25x the reference's bf16
// distance, and the held frame the picture to the bit. And the live
// preview's hooks: asked each step, built where wanted, the last one the
// clip to the bit.
//   VPIPE_MAGI2_BASE_GOLDEN       the small golden (the model)
//   VPIPE_MAGI2_BASE_LOOP_GOLDEN  dump_magi2_base_golden.py loop
TEST(magi2, base_loop_is_the_releases)
{
  const char* g = std::getenv("VPIPE_MAGI2_BASE_GOLDEN");
  const char* lg = std::getenv("VPIPE_MAGI2_BASE_LOOP_GOLDEN");
  if (g == nullptr || lg == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  auto ws = genai::WeightSet::open(g, nullptr);
  ASSERT_TRUE(ws != nullptr);
  genai::MetalMagi2Dit::Config cfg;
  std::string err;
  ASSERT_TRUE(genai::MetalMagi2Dit::config_from_weights(*ws, &cfg, &err));
  auto dit = genai::MetalMagi2Dit::load(ws, mc, cfg, &err);
  ASSERT_TRUE(dit != nullptr);
  if (dit == nullptr) { return; }
  for (const char* nm : {"t2v", "i2v"}) {
    const fs::path d = fs::path(lg) / nm;
    const FlexData meta = read_json(d / "meta.json");
    auto o = meta.as_object();
    genai::magi2::base::Run r;
    r.T = (int)o.at("T").as_int(0);
    r.h = (int)o.at("H").as_int(0);
    r.w = (int)o.at("W").as_int(0);
    r.audio_len = (int)o.at("A").as_int(0);
    r.steps = (int)o.at("steps").as_int(0);
    r.fps = o.at("fps").as_real(25.0);
    r.seed = (std::uint64_t)o.at("seed").as_int(0);
    const std::vector<float> text = read_f32(d / "text.f32");
    r.text = text.data();
    r.text_len = (int)o.at("L").as_int(0);
    std::vector<float> ff;
    if (o.at("i2v").as_bool(false)) {
      ff = read_f32(d / "first_frame.f32");
      r.first_frame = ff.data();
    }
    r.before_step = [&](int i) {
      for (int li : dit->config().layers) {
        std::ifstream in(d / fmt("routes_{}_{}.i32", i, li)(),
                         std::ios::binary);
        if (!in) { continue; }
        in.seekg(0, std::ios::end);
        std::vector<int> picks((std::size_t)in.tellg() / 4);
        in.seekg(0);
        in.read(reinterpret_cast<char*>(picks.data()),
                (std::streamsize)(picks.size() * 4));
        dit->force_routes(li, std::move(picks));
      }
    };
    // The live preview: asked once a step (every other answered no), each
    // yes handed the step's clean estimate; the last step's IS the clip
    // (x - t v at the final t is the step to 0), its frame 0 the picture.
    std::vector<int> asked, built;
    std::vector<float> last;
    r.preview_wanted = [&](int s, int n) {
      asked.push_back(s);
      return s % 2 == 0 || s == n;
    };
    r.preview = [&](int s, int, const std::vector<float>& x0) {
      built.push_back(s);
      last = x0;
    };
    std::vector<float> vid, aud;
    ASSERT_TRUE(genai::magi2::base::run(*dit, r, &vid, &aud, &err));
    std::vector<int> want_asked, want_built;
    for (int s = 1; s <= r.steps; ++s) {
      want_asked.push_back(s);
      if (s % 2 == 0 || s == r.steps) { want_built.push_back(s); }
    }
    EXPECT_TRUE(asked == want_asked && built == want_built);
    EXPECT_TRUE(last == vid);
    const auto v32 = read_f32(d / "video_fp32.f32");
    const auto a32 = read_f32(d / "audio_fp32.f32");
    const auto vbf = read_f32(d / "video_bf16.f32");
    const auto abf = read_f32(d / "audio_bf16.f32");
    const double dv = rel(vid, v32), da = rel(aud, a32);
    const double bv = rel(vbf, v32), ba = rel(abf, a32);
    bool held = true;
    if (!ff.empty()) {
      const std::size_t HW = (std::size_t)r.h * r.w;
      for (int ch = 0; held && ch < cfg.video_c; ++ch) {
        held = std::equal(ff.begin() + (long)(ch * HW),
                          ff.begin() + (long)((ch + 1) * HW),
                          vid.begin() + (long)(ch * r.T * HW));
      }
    }
    std::printf("[magi2] loop %s: video %.5f (ref bf16 %.5f, %.2fx)  audio "
                "%.5f (ref bf16 %.5f, %.2fx)%s\n", nm, dv, bv, dv / bv, da,
                ba, da / ba, ff.empty() ? "" : held ? ", frame 0 held"
                                                     : ", frame 0 MOVED");
    EXPECT_TRUE(dv <= 1.25 * bv && da <= 1.25 * ba && held);
  }
}

// MAGI-2's ROOT and its parts, in both layouts: the release's ckpt/
// siblings and model-fetch's <org>/<repo> -- built from empty files (the
// root's index naming its tensors), so no weights are needed.
TEST(magi2, base_layout_finds_its_parts)
{
  const fs::path t =
      fs::temp_directory_path() / fmt("magi2-layout-{}", ::getpid())();
  fs::remove_all(t);
  auto touch = [](const fs::path& p, const std::string& body = "") {
    fs::create_directories(p.parent_path());
    std::ofstream(p) << body;
  };
  const std::string index =
      "{\"weight_map\": {\"pre_adapter.video_embedder.weight\": \"a\", "
      "\"block.layers.0.mhc_attn.proj.weight\": \"a\"}}";
  // The release's ckpt/ layout.
  const fs::path ck = t / "ckpt";
  touch(ck / "base" / "model.safetensors.index.json", index);
  touch(ck / "base" / "audio_latent_stats.safetensors");
  touch(ck / "turbo_vae" / "model.safetensors");
  touch(ck / "ear_vae" / "pretrained_weight" / "ear_vae_44k.pyt");
  touch(ck / "text_encoder" / "model.safetensors.index.json");
  touch(ck / "vae" / "Wan2.2_VAE.pth");
  genai::magi2::BaseLayout l;
  EXPECT_TRUE(genai::magi2::resolve_base_layout((ck / "base").string(), &l));
  EXPECT_TRUE(l.turbo == (ck / "turbo_vae").string() &&
              l.ear == (ck / "ear_vae" / "pretrained_weight" /
                        "ear_vae_44k.pyt").string() &&
              l.text_encoder == (ck / "text_encoder").string() &&
              l.wan_vae == (ck / "vae" / "Wan2.2_VAE.pth").string());
  // model-fetch's layout; the encoder's tokenizer alone does not count.
  const fs::path m = t / "models";
  touch(m / "sand-ai" / "MAGI-2" / "model.safetensors.index.json", index);
  touch(m / "sand-ai" / "MAGI-2" / "audio_latent_stats.safetensors");
  touch(m / "sand-ai" / "MAGI-2-TurboVAED" / "model.safetensors");
  touch(m / "earlab" / "EAR_VAE" / "pretrained_weight" / "ear_vae_44k.pyt");
  touch(m / "Qwen" / "Qwen3.5-27B" / "tokenizer.json");
  genai::magi2::BaseLayout l2;
  EXPECT_TRUE(genai::magi2::resolve_base_layout(
      (m / "sand-ai" / "MAGI-2").string(), &l2));
  EXPECT_TRUE(l2.turbo == (m / "sand-ai" / "MAGI-2-TurboVAED").string() &&
              !l2.ear.empty() && l2.text_encoder.empty() &&
              l2.wan_vae.empty());
  // Neither a preview root nor a stats-less copy is MAGI-2's.
  touch(t / "bare" / "model.safetensors.index.json", index);
  EXPECT_TRUE(!genai::magi2::is_base_root((t / "bare").string()));
  EXPECT_TRUE(!genai::magi2::is_root((ck / "base").string()));
  fs::remove_all(t);
}

// MAGI-2's PARTS GIVEN APART (feature magi2-parts/1): a host keeping
// models in two places -- the checkpoint on one drive, a part on another
// -- names where each part is. Named, a part is read from there and never
// searched for beside the checkpoint (a copy there is passed over); a
// named path holding nothing leaves the part absent and says so; unnamed,
// the search is as it was. Empty files: no weights anywhere.
TEST(magi2, base_parts_given_apart_are_read_there)
{
  const fs::path t =
      fs::temp_directory_path() / fmt("magi2-parts-{}", ::getpid())();
  fs::remove_all(t);
  auto touch = [](const fs::path& p, const std::string& body = "") {
    fs::create_directories(p.parent_path());
    std::ofstream(p) << body;
  };
  const std::string index =
      "{\"weight_map\": {\"pre_adapter.video_embedder.weight\": \"a\", "
      "\"block.layers.0.mhc_attn.proj.weight\": \"a\"}}";
  // The slow drive: the checkpoint, beside it its own copies of the turbo
  // decoder, the EAR VAE and the text encoder -- no Wan2.2 VAE, no
  // refiner.
  const fs::path a = t / "dock" / "models";
  const fs::path root = a / "sand-ai" / "MAGI-2";
  touch(root / "model.safetensors.index.json", index);
  touch(root / "audio_latent_stats.safetensors");
  touch(a / "sand-ai" / "MAGI-2-TurboVAED" / "model.safetensors");
  touch(a / "earlab" / "EAR_VAE" / "pretrained_weight" / "ear_vae_44k.pyt");
  touch(a / "Qwen" / "Qwen3.5-27B" / "model.safetensors.index.json");
  // The internal drive: every part.
  const fs::path b = t / "internal" / "models";
  const fs::path b_turbo = b / "sand-ai" / "MAGI-2-TurboVAED";
  const fs::path b_ear_dir = b / "earlab" / "EAR_VAE";
  const fs::path b_ear = b_ear_dir / "pretrained_weight" / "ear_vae_44k.pyt";
  const fs::path b_wan_dir = b / "Wan-AI" / "Wan2.2-TI2V-5B";
  const fs::path b_wan = b_wan_dir / "Wan2.2_VAE.pth";
  const fs::path b_te = b / "Qwen" / "Qwen3.5-27B";
  const fs::path b_ref = b / "sand-ai" / "MAGI-2-preview";
  touch(b_turbo / "model.safetensors");
  touch(b_ear);
  touch(b_wan);
  touch(b_te / "model.safetensors.index.json");
  touch(b_ref / "refiner" / "model.safetensors.index.json");
  namespace M = genai::magi2;
  const std::string r = root.string();

  // None named: the search, as before.
  M::BaseLayout l0, l0b;
  EXPECT_TRUE(M::resolve_base_layout(r, M::BaseParts{}, &l0) &&
              M::resolve_base_layout(r, &l0b));
  EXPECT_TRUE(l0.turbo == l0b.turbo && l0.ear == l0b.ear &&
              l0.text_encoder == l0b.text_encoder &&
              l0.wan_vae == l0b.wan_vae && l0.refiner == l0b.refiner);
  EXPECT_TRUE(l0.turbo == (a / "sand-ai" / "MAGI-2-TurboVAED").string() &&
              l0.wan_vae.empty() && l0.refiner.empty());

  // Every part named on the other drive, as folders: each from there,
  // the checkpoint's own copies passed over.
  M::BaseParts g;
  g.text_encoder = b_te.string();
  g.turbo = b_turbo.string();
  g.ear = b_ear_dir.string();
  g.wan_vae = b_wan_dir.string();
  g.refiner = b_ref.string();
  M::BaseLayout l1;
  EXPECT_TRUE(M::resolve_base_layout(r, g, &l1));
  EXPECT_TRUE(l1.turbo == b_turbo.string() && l1.ear == b_ear.string() &&
              l1.text_encoder == b_te.string() &&
              l1.wan_vae == b_wan.string() &&
              l1.refiner == (b_ref / "refiner").string() &&
              l1.stats == (root / "audio_latent_stats.safetensors")
                              .string());
  EXPECT_TRUE(M::base_parts_problem(g).empty());
  // As files: the turbo decoder's weights, the EAR and Wan files.
  M::BaseParts gf;
  gf.turbo = (b_turbo / "model.safetensors").string();
  gf.ear = b_ear.string();
  gf.wan_vae = b_wan.string();
  M::BaseLayout l2;
  EXPECT_TRUE(M::resolve_base_layout(r, gf, &l2));
  EXPECT_TRUE(l2.turbo == b_turbo.string() && l2.ear == b_ear.string() &&
              l2.wan_vae == b_wan.string() &&
              l2.text_encoder == l0.text_encoder);

  // A named path holding nothing: the part absent, never the copy
  // beside the checkpoint; the problem names each key and its path.
  M::BaseParts bad;
  bad.turbo = (t / "nowhere").string();
  bad.ear = b_wan_dir.string();  // a folder, but no EAR VAE in it
  M::BaseLayout l3;
  EXPECT_TRUE(M::resolve_base_layout(r, bad, &l3));
  EXPECT_TRUE(l3.turbo.empty() && l3.ear.empty() &&
              l3.text_encoder == l0.text_encoder);
  const std::string why = M::base_parts_problem(bad);
  std::printf("[magi2] parts: %s\n", why.c_str());
  EXPECT_TRUE(why.find("turbo_vae_dir") != std::string::npos &&
              why.find(bad.turbo) != std::string::npos &&
              why.find("ear_vae") != std::string::npos &&
              why.find(bad.ear) != std::string::npos);

  // Off a config object: strings only, empty is not named.
  {
    FlexData c = FlexData::make_object();
    auto o = c.as_object();
    o.insert("wan_vae", FlexData::make_string(b_wan.string()));
    o.insert("refiner_dir", FlexData::make_string(""));
    o.insert("ear_vae", FlexData::make_int(3));
    const M::BaseParts p = M::base_parts_of(&c);
    EXPECT_TRUE(p.wan_vae == b_wan.string() && p.refiner.empty() &&
                p.ear.empty() && p.any());
    EXPECT_TRUE(!M::base_parts_of(nullptr).any());
  }

  // The VAE family reads a stage's own keys (genai::claim_with_parts):
  // video_vae_dir is the turbo decoder for the video role, the Wan2.2 VAE
  // for the encoder's, audio_vae_dir the EAR VAE.
  {
    using genai::VaeModelFamily;
    auto bag = [](const char* k, const std::string& v) {
      FlexData c = FlexData::make_object();
      c.as_object().insert(k, FlexData::make_string(v));
      return c;
    };
    auto path = [&](std::string_view role, const FlexData& parts) {
      const auto f = genai::claim_with_parts(nullptr, r, r, "", role, parts);
      return f ? f->vae_path(r, role) : std::string("<unclaimed>");
    };
    const FlexData none = FlexData::make_object();
    const std::string a_turbo = genai::MetalMagi2Turbo::weights_file(
        (a / "sand-ai" / "MAGI-2-TurboVAED").string());
    EXPECT_TRUE(path(VaeModelFamily::kRoleVideo, none) == a_turbo);
    EXPECT_TRUE(path(VaeModelFamily::kRoleVideo,
                     bag("video_vae_dir", b_turbo.string())) ==
                genai::MetalMagi2Turbo::weights_file(b_turbo.string()));
    EXPECT_TRUE(path(VaeModelFamily::kRoleVideoEncode,
                     bag("video_vae_dir", b_wan_dir.string())) ==
                b_wan.string());
    EXPECT_TRUE(path(VaeModelFamily::kRoleVideoEncode, none).empty());
    EXPECT_TRUE(path(VaeModelFamily::kRoleAudio,
                     bag("audio_vae_dir", b_ear_dir.string())) ==
                b_ear.string());
    // Named where none is: nothing, not the copy beside the checkpoint.
    EXPECT_TRUE(path(VaeModelFamily::kRoleVideo,
                     bag("video_vae_dir", (t / "nowhere").string()))
                    .empty());
  }

  // The launch's decode arena is sized from the decoder the model config
  // names (VideoConfigPlan::decode_working_bytes): with a real turbo
  // decoder (VPIPE_MAGI2_TURBO_DIR) named on the other drive, a figure;
  // from the empty copy beside the checkpoint, none.
  if (const char* td = std::getenv("VPIPE_MAGI2_TURBO_DIR");
      td != nullptr && *td != '\0') {
    const fs::path real = b / "real-turbo";
    fs::create_directory_symlink(td, real);
    genai::VideoModelFamily* fam =
        genai::VideoModelRegistry::get().find("magi2-base");
    auto* cplan = fam != nullptr
                      ? static_cast<genai::VideoConfigPlan*>(
                            fam->query_extension(genai::kVideoConfigPlanExt))
                      : nullptr;
    ASSERT_TRUE(cplan != nullptr);
    if (cplan != nullptr) {
      FlexData c = FlexData::make_object();
      c.as_object().insert("turbo_vae_dir",
                           FlexData::make_string(real.string()));
      const std::size_t named =
          cplan->decode_working_bytes(r, &c, 896, 512, 121);
      const std::size_t beside =
          cplan->decode_working_bytes(r, nullptr, 896, 512, 121);
      std::printf("[magi2] parts: decode working set %.1f MB named, %.1f "
                  "MB beside\n", named / 1048576.0, beside / 1048576.0);
      EXPECT_TRUE(named > 0 && beside == 0);
    }
  }

  // The stages claim the part where it is named, and not the copy beside
  // the checkpoint.
  {
    Session sess;
    auto claims = [&](const char* type,
                      std::vector<std::pair<std::string, std::string>> kv) {
      FlexData cfg = FlexData::make_object();
      cfg.as_object().insert("hf_dir", FlexData::make_string(r));
      for (auto& [k, v] : kv) {
        cfg.as_object().insert_or_assign(k, FlexData::make_string(v));
      }
      StagePtr st = StageRegistry::get().create(type, &sess, "s", {},
                                                std::move(cfg));
      std::vector<std::string> keys;
      if (!st) { return keys; }
      for (const ResourceClaim& c : st->declare_resources()) {
        keys.push_back(c.key);
      }
      std::printf("[magi2] parts: %s claims", type);
      for (const std::string& k : keys) { std::printf(" %s", k.c_str()); }
      std::printf("\n");
      return keys;
    };
    auto has = [](const std::vector<std::string>& ks, const fs::path& p) {
      for (const std::string& k : ks) {
        std::error_code ec;
        if (fs::equivalent(k, p, ec)) { return true; }
      }
      return false;
    };
    const auto ad0 = claims("audio-vae-decode", {});
    const auto ad1 =
        claims("audio-vae-decode", {{"audio_vae_dir", b_ear_dir.string()}});
    EXPECT_TRUE(
        has(ad0, a / "earlab" / "EAR_VAE" / "pretrained_weight" /
                     "ear_vae_44k.pyt") &&
        has(ad1, b_ear) &&
        !has(ad1, a / "earlab" / "EAR_VAE" / "pretrained_weight" /
                      "ear_vae_44k.pyt"));
    const auto ve1 =
        claims("vae-encode", {{"video_vae_dir", b_wan.string()}});
    EXPECT_TRUE(has(ve1, b_wan));
    // magi2-references books its encoders where they are named, and
    // nothing at all when a named one is not there.
    const auto mr1 = claims("magi2-references",
                            {{"wan_vae", b_wan.string()},
                             {"ear_vae", b_ear.string()}});
    const auto mr2 = claims("magi2-references",
                            {{"wan_vae", (t / "nowhere").string()}});
    EXPECT_TRUE(!mr1.empty() && mr2.empty());
    const auto dc0 = claims("diffusion-conditioner", {});
    const auto dc1 = claims("diffusion-conditioner",
                            {{"text_encoder_dir", b_te.string()}});
    EXPECT_TRUE(has(dc0, a / "Qwen" / "Qwen3.5-27B") && has(dc1, b_te) &&
                !has(dc1, a / "Qwen" / "Qwen3.5-27B"));
  }

  // magi2-model-config hands the five keys on for the base (empty: left
  // out), and refuses them for the preview.
  {
    Session sess;
    FlexData c = FlexData::make_object();
    auto o = c.as_object();
    o.insert("model", FlexData::make_string("base"));
    o.insert("wan_vae", FlexData::make_string(b_wan.string()));
    o.insert("refiner_dir", FlexData::make_string(b_ref.string()));
    o.insert("turbo_vae_dir", FlexData::make_string(""));
    Magi2ModelConfigStage s(&sess, "m", std::vector<InEdge>{}, c);
    EXPECT_TRUE(s.config_error().empty());
    FlexData out = s.resolved_config();
    const M::BaseParts p = M::base_parts_of(&out);
    EXPECT_TRUE(p.wan_vae == b_wan.string() && p.refiner == b_ref.string() &&
                p.turbo.empty() && !out.as_object().contains("turbo_vae_dir"));
    FlexData pc = FlexData::make_object();
    pc.as_object().insert("wan_vae", FlexData::make_string(b_wan.string()));
    Magi2ModelConfigStage sp(&sess, "p", std::vector<InEdge>{}, pc);
    EXPECT_TRUE(!sp.config_error().empty());
  }

  EXPECT_TRUE(std::string_view(VPIPE_FEATURE_MAGI2_PARTS) ==
              "magi2-parts/1");
  EXPECT_TRUE(host_has_feature("magi2-parts/1"));
  fs::remove_all(t);
}

// MAGI-2's REQUEST AND SAMPLING against the dumper's `sampling` (the
// release's latent_lengths, _shift and sample_noise restated): latent
// lengths exact, every grid point and every noise value to the bit, and
// the sizes table's corners.
//   VPIPE_MAGI2_BASE_SAMPLING_GOLDEN  the golden dir (sampling.json)
TEST(magi2, base_sampling_is_the_releases)
{
  namespace mb = genai::magi2::base;
  int w = 0, h = 0;
  EXPECT_TRUE(mb::size_of("540p", "16:9", &w, &h) && w == 896 && h == 512);
  EXPECT_TRUE(mb::size_of("720p", "21:9", &w, &h) && w == 1472 &&
              h == 640);
  EXPECT_TRUE(!mb::size_of("1080p", "16:9", &w, &h));
  const char* g = std::getenv("VPIPE_MAGI2_BASE_SAMPLING_GOLDEN");
  if (g == nullptr) { return; }
  const FlexData d = read_json(fs::path(g) / "sampling.json");
  auto o = d.as_object();
  int bad = 0, n = 0;
  {
    const FlexData L = o.at("lengths");
    auto la = L.as_array();
    for (std::size_t i = 0; i < la.size(); ++i) {
      const FlexData e = la.at(i);
      auto ea = e.as_array();
      int T = 0, A = 0;
      const bool ok = mb::latent_lengths(ea.at(0).as_real(0.0),
                                         ea.at(1).as_real(0.0), &T, &A);
      bad += ok && T == (int)ea.at(2).as_int(0) &&
                     A == (int)ea.at(3).as_int(0)
                 ? 0 : 1;
      ++n;
    }
  }
  {
    const FlexData G = o.at("grids");
    auto ga = G.as_array();
    for (std::size_t i = 0; i < ga.size(); ++i) {
      const FlexData e = ga.at(i);
      auto ea = e.as_array();
      const std::vector<float> t = mb::grid((int)ea.at(0).as_int(0),
                                            ea.at(1).as_real(0.0));
      const FlexData v = ea.at(2);
      auto va = v.as_array();
      bool same = t.size() == va.size();
      for (std::size_t k = 0; same && k < t.size(); ++k) {
        same = t[k] == (float)va.at(k).as_real(0.0);
      }
      bad += same ? 0 : 1;
      ++n;
    }
  }
  {
    const FlexData N = o.at("noise");
    auto na = N.as_array();
    for (std::size_t i = 0; i < na.size(); ++i) {
      const FlexData e = na.at(i);
      auto ea = e.as_array();
      const std::vector<float> z = mb::noise(
          (std::uint64_t)ea.at(0).as_int(0),
          std::string(ea.at(1).as_string()),
          (std::size_t)ea.at(2).as_int(0));
      const FlexData v = ea.at(3);
      auto va = v.as_array();
      bool same = z.size() == va.size();
      for (std::size_t k = 0; same && k < z.size(); ++k) {
        same = z[k] == (float)va.at(k).as_real(0.0);
      }
      bad += same ? 0 : 1;
      ++n;
    }
  }
  std::printf("[magi2] sampling: %d of %d cases off\n", bad, n);
  EXPECT_TRUE(bad == 0 && n == 17);
}

// MAGI-2's PROMPT as its text encoder reads it, against the dumper's
// `prompt` cases (the repo's chat template through transformers, the
// release's tail rebuild): every id and the condition's first row.
//   VPIPE_MAGI2_BASE_PROMPT_GOLDEN  the golden dir (prompts.json)
//   VPIPE_MAGI2_BASE_TOKENIZER      Qwen3.5-27B's dir (tokenizer.json)
TEST(magi2, base_prompt_is_the_releases)
{
  const char* g = std::getenv("VPIPE_MAGI2_BASE_PROMPT_GOLDEN");
  const char* t = std::getenv("VPIPE_MAGI2_BASE_TOKENIZER");
  if (g == nullptr || t == nullptr) { return; }
  auto tok = genai::Tokenizer::from_huggingface_json(
      (fs::path(t) / "tokenizer.json").string(), nullptr);
  ASSERT_TRUE(tok != nullptr);
  if (tok == nullptr) { return; }
  const FlexData cases = read_json(fs::path(g) / "prompts.json");
  auto arr = cases.as_array();
  ASSERT_TRUE(arr.size() > 0);
  int good = 0, cases_run = 0;
  for (std::size_t i = 0; i < arr.size(); ++i) {
    const FlexData c = arr.at(i);
    auto o = c.as_object();
    const std::string name(o.at("name").as_string());
    std::vector<genai::magi2::BaseReference> refs;
    const FlexData rf = o.at("refs");
    auto ra = rf.as_array();
    // A clip is one run of pads in this golden; the processor gives it a
    // run a cell behind timestamps -- the joint golden checks clips
    // (base_joint_prompt_matches_the_processor).
    bool clip = false;
    for (std::size_t r = 0; r < ra.size(); ++r) {
      const FlexData e = ra.at(r);
      clip = clip || e.as_array().at(0).as_string() == "video";
    }
    if (clip) { continue; }
    ++cases_run;
    for (std::size_t r = 0; r < ra.size(); ++r) {
      const FlexData e = ra.at(r);
      auto ea = e.as_array();
      const std::string k(ea.at(0).as_string());
      genai::magi2::BaseReference b;
      b.kind = k == "image"   ? genai::magi2::BaseReference::Kind::kImage
               : k == "video" ? genai::magi2::BaseReference::Kind::kVideo
                              : genai::magi2::BaseReference::Kind::kAudio;
      b.mh = 1;
      b.mw = (int)ea.at(1).as_int(0);
      refs.push_back(b);
    }
    std::vector<std::int32_t> want;
    const FlexData idf = o.at("ids");
    auto ia = idf.as_array();
    for (std::size_t k = 0; k < ia.size(); ++k) {
      want.push_back((std::int32_t)ia.at(k).as_int(0));
    }
    genai::magi2::BasePrompt bp;
    std::string err;
    const bool ok = genai::magi2::base_prompt(
        *tok, std::string(o.at("prompt").as_string()), refs, &bp, &err);
    std::size_t first = 0;
    while (first < want.size() && first < bp.ids.size() &&
           want[first] == bp.ids[first]) {
      ++first;
    }
    const bool same = ok && bp.ids == want &&
                      bp.prompt_start == (int)o.at("prompt_start").as_int(0);
    std::printf("[magi2] prompt %s: %zu ids (want %zu), start %d (want "
                "%d), %s%s\n", name.c_str(), bp.ids.size(), want.size(),
                bp.prompt_start, (int)o.at("prompt_start").as_int(0),
                same ? "IDENTICAL" : "first difference at ",
                same ? "" : std::to_string(first).c_str());
    if (!ok) { std::printf("[magi2]   %s\n", err.c_str()); }
    good += same ? 1 : 0;
    // Each visual reference's pads where the slot says.
    for (const auto& sl : bp.slots) {
      const std::int32_t pad = tok->special_token_id(
          sl.kind == genai::magi2::BaseReference::Kind::kImage
              ? "<|image_pad|>" : "<|video_pad|>");
      bool run = sl.row0 + sl.count <= (int)bp.ids.size();
      for (int k = 0; run && k < sl.count; ++k) {
        run = bp.ids[(std::size_t)(sl.row0 + k)] == pad;
      }
      EXPECT_TRUE(run);
    }
  }
  EXPECT_TRUE(cases_run > 0 && good == cases_run);
}

// MAGI-2's RELEASE, a subset of its layers (the golden's: 0, 1, 2, 38,
// 39 -- the mm layers and one MoE layer, 26 GB of experts streamed a head
// group at a time):
//   VPIPE_MAGI2_BASE_REAL_GOLDEN      dump_magi2_base_golden.py real
//   VPIPE_MAGI2_BASE_TEST_MODEL_PATH  sand-ai/MAGI-2
TEST(magi2, base_dit_matches_reference_on_the_release)
{
  const char* g = std::getenv("VPIPE_MAGI2_BASE_REAL_GOLDEN");
  const char* m = std::getenv("VPIPE_MAGI2_BASE_TEST_MODEL_PATH");
  if (g == nullptr || m == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  const FlexData gc = read_json(fs::path(g) / "config.json");
  ASSERT_TRUE(gc.is_object());
  std::vector<int> layers;
  const FlexData lf = gc.as_object().at("layers");
  auto la = lf.as_array();
  for (std::size_t i = 0; i < la.size(); ++i) {
    layers.push_back((int)la.at(i).as_int(0));
  }
  auto ws = genai::WeightSet::open(m, nullptr);
  ASSERT_TRUE(ws != nullptr);
  genai::MetalMagi2Dit::Config cfg;
  std::string err;
  ASSERT_TRUE(
      genai::MetalMagi2Dit::config_from_weights(*ws, &cfg, &err, layers));
  ASSERT_TRUE(cfg.base);
  std::printf("[magi2] release: hidden %d, q/kv %d/%d, mid %d, %d heads x "
              "%d experts top %d (scale %.2f), audio %.3f latents/s, %zu "
              "layers\n", cfg.hidden, cfg.n_q, cfg.n_kv, cfg.moe_mid(),
              cfg.moe_heads, cfg.moe_experts, cfg.top_k, cfg.route_scale,
              cfg.audio_fps, cfg.layers.size());
  cfg.resident_moe = 0;
  auto dit = genai::MetalMagi2Dit::load(ws, mc, cfg, &err);
  if (!dit) { std::printf("[magi2] %s\n", err.c_str()); }
  ASSERT_TRUE(dit != nullptr);
  if (dit == nullptr) { return; }
  std::printf("[magi2] release streamed by head groups of %d\n",
              dit->streamed_head_group());
  // An int8 ConvRot pack (magi2-quantize.h) sits at its quantization's
  // floor, not bf16's.
  EXPECT_TRUE(run_base_cases(*dit, cfg, g, {"t2v", "i2v"},
                             cfg.expert_convrot > 0 ? 2.0 : 1.25));
}

// MAGI-2 FULLY RESIDENT (a bench; VPIPE_MAGI2_BASE_BENCH=1 with
// VPIPE_MAGI2_BASE_TEST_MODEL_PATH): a subset of the release's layers
// (VPIPE_MAGI2_BASE_BENCH_LAYERS, default "0,4,5,6") every one HELD, at
// a geometry of latents (VPIPE_MAGI2_BASE_BENCH_GRID "T,H,W", default
// 896x512x250 frames' 63,32,56; audio 10 s, 512 text rows), random
// inputs, one forward to warm, one measured under the section profile:
// each section's ms, FLOPs and TOP/s, per arm (VPIPE_MAGI2_BENCH_ARMS:
// bf16 | accurate | fast | token | token_plain, each with +sage / +pv8),
// and the whole model's step from it (dense and MoE layers scaled to the
// release's counts).
TEST(magi2, base_bench)
{
  const char* on = std::getenv("VPIPE_MAGI2_BASE_BENCH");
  const char* m = std::getenv("VPIPE_MAGI2_BASE_TEST_MODEL_PATH");
  if (on == nullptr || m == nullptr) { return; }
  // VPIPE_MAGI2_BENCH_NOPROF=1: no section profile (its commits cost the
  // wall time); VPIPE_MAGI2_BENCH_REPS=<n>: the best of n timed forwards.
  const bool prof = std::getenv("VPIPE_MAGI2_BENCH_NOPROF") == nullptr;
  if (prof) { setenv("VPIPE_MAGI2_DIT_PROFILE", "1", 1); }
  const int reps = std::max(1, std::getenv("VPIPE_MAGI2_BENCH_REPS")
                                   ? std::atoi(std::getenv(
                                         "VPIPE_MAGI2_BENCH_REPS"))
                                   : 1);
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  auto ints = [](const char* e, std::vector<int> d) {
    if (e == nullptr) { return d; }
    std::vector<int> v;
    std::string str = e;
    std::size_t i = 0;
    while (i < str.size()) {
      const std::size_t j = str.find(',', i);
      v.push_back(std::atoi(str.substr(i, j - i).c_str()));
      if (j == std::string::npos) { break; }
      i = j + 1;
    }
    return v;
  };
  const std::vector<int> layers =
      ints(std::getenv("VPIPE_MAGI2_BASE_BENCH_LAYERS"), {0, 4, 5, 6});
  const std::vector<int> grid =
      ints(std::getenv("VPIPE_MAGI2_BASE_BENCH_GRID"), {63, 32, 56});
  ASSERT_TRUE(grid.size() == 3);
  auto ws = genai::WeightSet::open(m, nullptr);
  ASSERT_TRUE(ws != nullptr);
  genai::MetalMagi2Dit::Config base;
  std::string err;
  ASSERT_TRUE(
      genai::MetalMagi2Dit::config_from_weights(*ws, &base, &err, layers));
  genai::MetalMagi2Dit::Config whole;
  ASSERT_TRUE(genai::MetalMagi2Dit::config_from_weights(*ws, &whole, &err));
  genai::MetalMagi2Dit::Sample smp;
  smp.T = grid[0];
  smp.H = grid[1];
  smp.W = grid[2];
  smp.audio_len = (int)std::lround(10.0 * base.audio_fps);
  smp.text_len = 512;
  std::mt19937 rng(7);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  auto fill = [&](std::size_t nn) {
    std::vector<float> v(nn);
    for (float& x : v) { x = nd(rng); }
    return v;
  };
  const std::vector<float> vid = fill((std::size_t)base.video_c * smp.T *
                                      smp.H * smp.W);
  const std::vector<float> aud =
      fill((std::size_t)smp.audio_len * base.audio_c);
  std::vector<float> txt = fill((std::size_t)smp.text_len * base.text_c);
  for (float& x : txt) { x *= 0.05f; }
  smp.video = vid.data();
  smp.audio = aud.data();
  smp.text = txt.data();
  smp.t = 0.6f;
  // MoE or dense, a layer of the subset and of the whole release.
  int dense = 0, moe = 0, wd = 0, wm = 0;
  for (char f : base.moe) { (f != 0 ? moe : dense) += 1; }
  for (char f : whole.moe) { (f != 0 ? wm : wd) += 1; }
  std::vector<float> v0, a0;
  std::string arm0;
  const char* arms_e = std::getenv("VPIPE_MAGI2_BENCH_ARMS");
  std::string arms = arms_e != nullptr ? arms_e : "bf16,token+sage+pv8";
  std::size_t i0 = 0;
  while (i0 < arms.size()) {
    std::size_t j = arms.find(',', i0);
    const std::string arm =
        arms.substr(i0, j == std::string::npos ? std::string::npos
                                               : j - i0);
    i0 = j == std::string::npos ? arms.size() : j + 1;
    genai::MetalMagi2Dit::Config cfg = base;
    int tier = -1;
    for (const auto& [nm, t] : std::vector<std::pair<std::string, int>>{
             {"accurate", 0}, {"fast", 1}, {"token_plain", 3},
             {"token", 2}}) {
      if (arm.rfind(nm, 0) == 0) { tier = t; break; }
    }
    cfg.i8_tier = genai::magi2::effective_i8_tier(tier, true);
    {
      const char* e = std::getenv("VPIPE_MAGI2_BENCH_ALL_ROWS");
      cfg.i8_all_rows = (e != nullptr && e[0] == '1') ||
                        arm.find("+allrows") != std::string::npos;
    }
    // "+nofuse" / "+split8" / "+down64": the A/B switches for this arm.
    struct ArmEnv {
      const char* tag;
      const char* var;
      const char* val;
    };
    const ArmEnv ae[] = {{"+nofuse", "VPIPE_MAGI2_FUSE_QUANT", "0"},
                         {"+split8", "VPIPE_MAGI2_SPLIT_I8", "1"},
                         {"+down64", "VPIPE_MAGI2_OM_DOWN64", "1"},
                         {"+first", "VPIPE_MAGI2_SPREAD_HELD", "0"}};
    for (const ArmEnv& x : ae) {
      if (arm.find(x.tag) != std::string::npos) { setenv(x.var, x.val, 1); }
    }
    struct Unset {
      const ArmEnv* b;
      const ArmEnv* e;
      ~Unset()
      {
        for (const ArmEnv* x = b; x != e; ++x) { unsetenv(x->var); }
      }
    } unset_{ae, ae + 4};
    cfg.sage.enabled = arm.find("sage") != std::string::npos;
    cfg.sage.pv8 = arm.find("pv8") != std::string::npos;
    // "+sol<tau>" / "+spark<top-k share>", e.g. token+sage+pv8+sol1.
    if (std::size_t p = arm.find("sol"); p != std::string::npos) {
      cfg.sol.enabled = true;
      cfg.sol.tau = (float)std::atof(arm.c_str() + p + 3);
    }
    if (std::size_t p = arm.find("spark"); p != std::string::npos) {
      cfg.spark.enabled = true;
      cfg.spark.topk_ratio = (float)std::atof(arm.c_str() + p + 5);
    }
    cfg.resident_moe = -1;
    auto dit = genai::MetalMagi2Dit::load(ws, mc, cfg, &err);
    if (!dit) { std::printf("[magi2] %s: %s\n", arm.c_str(), err.c_str()); }
    ASSERT_TRUE(dit != nullptr);
    if (dit == nullptr) { return; }
    std::vector<float> v, a;
    ASSERT_TRUE(dit->forward(smp, &v, &a, &err));   // warm
    double wall = 1e30;
    for (int r = 0; r < reps; ++r) {
      const auto t0 = std::chrono::steady_clock::now();
      ASSERT_TRUE(dit->forward(smp, &v, &a, &err));
      wall = std::min(wall, std::chrono::duration<double>(
                                std::chrono::steady_clock::now() - t0)
                                .count());
    }
    std::printf("[magi2] bench %s: %zu layers (%d dense, %d MoE) all held "
                "(%d), %d x %d x %d latents; experts %s; forward %.2f s\n",
                arm.c_str(), layers.size(), dense, moe, dit->moe_held(),
                smp.T, smp.H, smp.W,
                dit->uses_i8_experts()   ? "int8"
                : dit->uses_nax_experts() ? "matrix-core bf16"
                                          : "simdgroup bf16",
                wall);
    double ms = 0, fl = 0;
    for (const auto& sec : dit->last_profile()) {
      ms += sec.ms;
      fl += sec.flops;
      std::printf("[magi2]   %-22s %9.1f ms %10.2f TFLOP %7.1f T%s/s\n",
                  sec.name.c_str(), sec.ms, sec.flops / 1e12,
                  sec.ms > 0 ? sec.flops / 1e9 / sec.ms : 0.0,
                  tier >= 0 ? "OP" : "FLOP");
    }
    std::printf("[magi2]   %-22s %9.1f ms %10.2f TFLOP %7.1f\n", "all",
                ms, fl / 1e12, ms > 0 ? fl / 1e9 / ms : 0.0);
    // The whole model: each section per layer of its kind, scaled to the
    // release's counts (attention and hyper-connections every layer, the
    // dense MLP its layers', the MoE sections theirs; the embedding once).
    double step = 0;
    const int L = dense + moe, WL = wd + wm;
    for (const auto& sec : dit->last_profile()) {
      if (sec.name == "embed") { step += sec.ms; }
      else if (sec.name == "dense MLP") {
        step += dense > 0 ? sec.ms / dense * wd : 0.0;
      } else if (sec.name.rfind("MoE", 0) == 0 ||
                 sec.name.rfind("int8 experts", 0) == 0 ||
                 sec.name == "routed experts") {
        step += moe > 0 ? sec.ms / moe * wm : 0.0;
      } else {
        step += sec.ms / L * WL;
      }
    }
    std::printf("[magi2]   whole model (%d dense + %d MoE layers), every "
                "layer held: ~%.1f s a forward\n", wd, wm, step / 1000.0);
    // Each arm's velocity against the first arm's (the same sample).
    auto rel = [](const std::vector<float>& x, const std::vector<float>& r) {
      double num = 0, den = 0;
      for (std::size_t i = 0; i < x.size() && i < r.size(); ++i) {
        const double d = (double)x[i] - r[i];
        num += d * d;
        den += (double)r[i] * r[i];
      }
      return den > 0 ? std::sqrt(num / den) : 0.0;
    };
    if (v0.empty()) {
      v0 = v;
      a0 = a;
      arm0 = arm;
    } else {
      std::printf("[magi2]   from %s: video %.4f audio %.4f (rel-L2)\n",
                  arm0.c_str(), rel(v, v0), rel(a, a0));
    }
    if (dit->sol_on() || dit->spark_on()) {
      std::printf("[magi2]   sol %ld / spark %ld calls\n", dit->sol_calls(),
                  dit->spark_calls());
    }
  }
}

// MAGI-2'S EXPERTS IN INT8 (matrix cores; om_i8_experts): W8A8 over int8
// ConvRot weights, the small golden's bf16 experts converted on the GPU --
// held (at load), streamed whole, streamed a head at a time through a
// ring of 3 -- and its int8 ConvRot pack (the model-quantize writer's)
// read as stored:
//   * every hold the same velocities to the bit, and the pack the
//     converted checkpoint's (the GPU converter is the writer's
//     arithmetic);
//   * the held layers at the plan's int8 figure (om_layer), their
//     conversion staging and the ring's as planned;
//   * within 5x the reference's bf16 distance of fp32 (fp32's routes;
//     the fast tier's projections run beside them).
TEST(magi2, base_int8_experts_run_as_one_layout)
{
  const char* g = std::getenv("VPIPE_MAGI2_BASE_GOLDEN");
  if (g == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  if (!mc->supports_matrix_cores()) {
    std::printf("[magi2] no matrix cores: the int8 experts decline -- "
                "SKIPPED\n");
    return;
  }
  const fs::path pack = fs::temp_directory_path() /
                        fmt("vpipe-magi2-om-i8-{}", (int)::getpid())();
  std::error_code ec;
  fs::remove_all(pack, ec);
  genai::magi2::BaseQuantizeReport rep;
  std::string err;
  ASSERT_TRUE(genai::magi2::quantize_base_int8_convrot(g, pack.string(),
                                                       &rep, &err));
  auto wb = genai::WeightSet::open(g, nullptr);
  auto wp = genai::WeightSet::open(pack.string(), nullptr);
  ASSERT_TRUE(wb != nullptr && wp != nullptr);
  genai::MetalMagi2Dit::Config cb, cp;
  ASSERT_TRUE(genai::MetalMagi2Dit::config_from_weights(*wb, &cb, &err));
  ASSERT_TRUE(genai::MetalMagi2Dit::config_from_weights(*wp, &cp, &err));
  cb.i8_tier = cp.i8_tier = 1;
  ASSERT_TRUE(genai::MetalMagi2Dit::om_i8_experts(cb, true));
  genai::magi2::DitPlan pl;
  ASSERT_TRUE(genai::magi2::dit_plan(g, &pl));
  BaseCase c;
  ASSERT_TRUE(load_base_case(fs::path(g) / "t2v", &c));
  const genai::MetalMagi2Dit::Sample smp = base_sample_of(c);
  struct Arm {
    const char* name;
    bool packed;
    int resident, slots;
    const char* group;
  };
  std::vector<float> v0, a0;
  for (const Arm& arm :
       {Arm{"bf16 held", false, -1, 2, nullptr},
        Arm{"bf16 streamed", false, 0, 2, nullptr},
        Arm{"bf16 a head at a time, a ring of 3", false, 0, 3, "1"},
        Arm{"pack held", true, -1, 2, nullptr},
        Arm{"pack a head at a time", true, 0, 2, "1"}}) {
    if (arm.group != nullptr) {
      setenv("VPIPE_MAGI2_HEAD_GROUP", arm.group, 1);
    }
    genai::MetalMagi2Dit::Config cc = arm.packed ? cp : cb;
    cc.resident_moe = arm.resident;
    cc.stream_slots = arm.slots;
    auto m = genai::MetalMagi2Dit::load(arm.packed ? wp : wb, mc, cc, &err);
    unsetenv("VPIPE_MAGI2_HEAD_GROUP");
    if (!m) { std::printf("[magi2] %s: %s\n", arm.name, err.c_str()); }
    ASSERT_TRUE(m != nullptr);
    if (m == nullptr) { break; }
    std::vector<float> v, a;
    ASSERT_TRUE(m->forward(smp, &v, &a, &err));
    const bool used = m->uses_i8_experts();
    bool same = true;
    if (v0.empty()) {
      v0 = v;
      a0 = a;
    } else {
      same = v == v0 && a == a0;
    }
    // Held: every MoE layer at the int8 figure.
    std::uint64_t held = m->resident_bytes();
    std::printf("[magi2] int8 experts, %s: engaged %d, %s the first arm; "
                "%llu B held (%d MoE layers held, int8 layer %zu B)\n",
                arm.name, used ? 1 : 0,
                same ? "IDENTICAL to" : "DIFFERENT from",
                (unsigned long long)held, m->moe_held(), pl.om_layer);
    EXPECT_TRUE(used && same);
    if (arm.resident < 0 && !arm.packed) {
      const std::uint64_t want =
          genai::MetalMagi2Dit::trunk_bytes(*wb, cc) +
          (std::uint64_t)m->moe_held() * pl.om_layer;
      std::printf("[magi2] held %llu B against %llu planned\n",
                  (unsigned long long)held, (unsigned long long)want);
      EXPECT_TRUE(held <= want && want - held <= want / 50);
    }
    if (arm.resident < 0 && arm.packed) {
      // i8_tier 1: the fast tier's projections too (their own cost
      // 3.3-3.7x on the release's weights; base_acceleration_tiers' bar).
      EXPECT_TRUE(run_base_cases(*m, cc, g, {"t2v", "i2v", "t2v_12"},
                                 5.0));
    }
  }
  fs::remove_all(pack, ec);
}

// MAGI-2'S TIERS ON THE RELEASE'S WEIGHTS (matrix cores): the release
// golden's layer subset (experts streamed a head group at a time) at each
// int8 tier on the block projections and with SageAttention (its int8 QK,
// then with the int8 P*V): ENGAGED as asked, the trunk held at what the
// plan books for the tier, the velocities within the arm's bar of fp32 (a
// multiple of the reference's own bf16 distance; fp32's routes forced).
// The int8 context's row floor is lowered (VPIPE_I8_GEMM_MIN_M=16) so the
// golden's 68 rows reach the accurate tier. The bars are GROSS -- each
// tier's own cost on the release's weights (M5 Ultra, video / audio:
// accurate 2.3-2.8x / 1.0x, fast 3.3-3.7x / 1.7x, token 4.6-5.3x /
// 1.9-2.0x) with room, a broken route reading 10x and more -- and Sage's
// audio reads 2.1-2.3x where its video reads 1.3x: at 68 rows one of its
// 64-row blocks spans video, audio and text under one scale.
TEST(magi2, base_acceleration_tiers_hold_their_bars)
{
  const char* g = std::getenv("VPIPE_MAGI2_BASE_REAL_GOLDEN");
  const char* m = std::getenv("VPIPE_MAGI2_BASE_TEST_MODEL_PATH");
  if (g == nullptr || m == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  if (!mc->supports_matrix_cores()) {
    std::printf("[magi2] no matrix cores: the tiers decline -- SKIPPED\n");
    return;
  }
  setenv("VPIPE_I8_GEMM_MIN_M", "16", 1);
  const FlexData gc = read_json(fs::path(g) / "config.json");
  ASSERT_TRUE(gc.is_object());
  std::vector<int> layers;
  const FlexData lf = gc.as_object().at("layers");
  auto la = lf.as_array();
  for (std::size_t i = 0; i < la.size(); ++i) {
    layers.push_back((int)la.at(i).as_int(0));
  }
  auto ws = genai::WeightSet::open(m, nullptr);
  ASSERT_TRUE(ws != nullptr);
  genai::MetalMagi2Dit::Config base;
  std::string err;
  ASSERT_TRUE(
      genai::MetalMagi2Dit::config_from_weights(*ws, &base, &err, layers));
  base.resident_moe = 0;
  struct BArm {
    const char* name;
    int tier;
    bool sage, pv8;
    double bar;
  };
  const BArm arms[] = {
      {"bf16", -1, false, false, 1.25},
      {"accurate", 0, false, false, 4.0},
      {"fast", 1, false, false, 5.0},
      {"token", 2, false, false, 6.5},
      {"token_plain", 3, false, false, 12.0},
      {"sage", -1, true, false, 2.5},
      {"sage+pv8", -1, true, true, 2.5},
      {"token+sage+pv8", 2, true, true, 6.5},
  };
  for (const BArm& a : arms) {
    genai::MetalMagi2Dit::Config cfg = base;
    cfg.i8_tier = genai::magi2::effective_i8_tier(a.tier, true);
    cfg.sage.enabled = a.sage;
    cfg.sage.pv8 = a.pv8;
    auto dit = genai::MetalMagi2Dit::load(ws, mc, cfg, &err);
    if (!dit) { std::printf("[magi2] %s: %s\n", a.name, err.c_str()); }
    ASSERT_TRUE(dit != nullptr);
    if (dit == nullptr) { break; }
    const bool ok = run_base_cases(*dit, cfg, g, {"t2v", "i2v"}, a.bar);
    const bool engaged =
        dit->i8_tier() == cfg.i8_tier &&
        (a.tier < 0 || dit->i8_gemms() > 0) &&
        dit->sage_on() == a.sage && (!a.sage || dit->sage_calls() > 0) &&
        (dit->sage_pv8_calls() > 0) == (a.sage && a.pv8);
    const std::size_t held = dit->resident_bytes();
    std::printf("[magi2] base %-15s tier %-11s %ld int8 / %ld dense GEMMs, "
                "sage %ld (pv8 %ld); held %.1f MB %s\n", a.name,
                genai::magi2::tier_name(dit->i8_tier()), dit->i8_gemms(),
                dit->dense_gemms(), dit->sage_calls(),
                dit->sage_pv8_calls(), held / 1048576.0,
                ok && engaged ? "ok" : "FAIL");
    EXPECT_TRUE(ok && engaged);
  }
  unsetenv("VPIPE_I8_GEMM_MIN_M");
}

// THE INT8 TIERS' ROWS, SPLIT AND FUSED QUANTIZERS on the release golden's
// layer subset (matrix cores). On each holding tier (fast, token,
// token_plain) the default -- the prompt's and soundtrack's rows in 16
// bits, split_linear dense, the norms and the gate fused into the
// quantizer -- against the same model with:
//   VPIPE_MAGI2_FUSE_QUANT=0   the passes apart: BIT-IDENTICAL (the fused
//                              kernels write the codes the quantizer would)
//   i8_all_rows                every row int8: the default no further from
//                              fp32, its holding less by the 16-bit rows'
//                              widening exactly as trunk_bytes says
//   VPIPE_MAGI2_SPLIT_I8=1     split in int8 again: no closer to fp32
// and the accurate tier (16-bit rows, nothing fused). fp32's routes forced.
TEST(magi2, base_int8_rows_split_and_fused_quantizers)
{
  const char* g = std::getenv("VPIPE_MAGI2_BASE_REAL_GOLDEN");
  const char* m = std::getenv("VPIPE_MAGI2_BASE_TEST_MODEL_PATH");
  if (g == nullptr || m == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  if (!mc->supports_matrix_cores()) {
    std::printf("[magi2] no matrix cores: the tiers decline -- SKIPPED\n");
    return;
  }
  setenv("VPIPE_I8_GEMM_MIN_M", "16", 1);
  const FlexData gc = read_json(fs::path(g) / "config.json");
  ASSERT_TRUE(gc.is_object());
  std::vector<int> layers;
  const FlexData lf = gc.as_object().at("layers");
  auto la = lf.as_array();
  for (std::size_t i = 0; i < la.size(); ++i) {
    layers.push_back((int)la.at(i).as_int(0));
  }
  auto ws = genai::WeightSet::open(m, nullptr);
  ASSERT_TRUE(ws != nullptr);
  genai::MetalMagi2Dit::Config base;
  std::string err;
  ASSERT_TRUE(
      genai::MetalMagi2Dit::config_from_weights(*ws, &base, &err, layers));
  base.resident_moe = 0;
  struct Run {
    std::vector<float> v;
    std::vector<double> e;
    std::size_t held = 0, plan = 0;
    long fq = 0, i8 = 0, dense = 0;
    bool ok = false;
  };
  auto run = [&](int tier, bool all_rows, double bar) {
    Run r;
    genai::MetalMagi2Dit::Config cfg = base;
    cfg.i8_tier = genai::magi2::effective_i8_tier(tier, true);
    cfg.i8_all_rows = all_rows;
    auto dit = genai::MetalMagi2Dit::load(ws, mc, cfg, &err);
    if (!dit) {
      std::printf("[magi2] load: %s\n", err.c_str());
      return r;
    }
    r.ok = run_base_cases(*dit, cfg, g, {"t2v", "i2v"}, bar, &r.v, &r.e);
    r.held = dit->resident_bytes();
    r.plan = genai::MetalMagi2Dit::trunk_bytes(*ws, cfg);
    r.fq = dit->fused_quant_calls();
    r.i8 = dit->i8_gemms();
    r.dense = dit->dense_gemms();
    return r;
  };
  auto worst = [](const Run& r) {
    double w = 0.0;
    for (double x : r.e) { w = std::max(w, x); }
    return w;
  };
  struct T {
    const char* name;
    int tier;
    double bar;
  };
  for (const T& t : {T{"fast", 1, 5.0}, T{"token", 2, 6.5},
                     T{"token_plain", 3, 12.0}}) {
    const Run d = run(t.tier, false, t.bar);
    setenv("VPIPE_MAGI2_FUSE_QUANT", "0", 1);
    const Run u = run(t.tier, false, t.bar);
    unsetenv("VPIPE_MAGI2_FUSE_QUANT");
    const Run a = run(t.tier, true, t.bar);
    setenv("VPIPE_MAGI2_SPLIT_I8", "1", 1);
    const Run sp = run(t.tier, false, t.bar);
    unsetenv("VPIPE_MAGI2_SPLIT_I8");
    const bool same = !d.v.empty() && d.v == u.v;
    // The 16-bit rows' widening: what the model holds beyond every row's
    // run, as the plan books it.
    const long long dh = (long long)d.held - (long long)a.held;
    const long long dp = (long long)d.plan - (long long)a.plan;
    std::printf("[magi2] %-11s default %.2fx (fused %ld bands, %ld int8 / "
                "%ld dense) | unfused %s | every row %.2fx | split int8 "
                "%.2fx | held +%.1f MB, planned +%.1f MB\n", t.name,
                worst(d), d.fq, d.i8, d.dense,
                same ? "IDENTICAL" : "DIFFERENT", worst(a), worst(sp),
                dh / 1048576.0, dp / 1048576.0);
    EXPECT_TRUE(d.ok && u.ok && a.ok && sp.ok);
    EXPECT_TRUE(same && d.fq > 0 && u.fq == 0);
    EXPECT_TRUE(worst(d) <= worst(a) * 1.05 && worst(d) <= worst(sp) * 1.05);
    EXPECT_TRUE(dh == dp && dh > 0);
  }
  {
    const Run d = run(0, false, 4.0);
    const Run a = run(0, true, 4.0);
    std::printf("[magi2] accurate   default %.2fx (fused %ld) | every row "
                "%.2fx | held %+.1f MB\n", worst(d), d.fq, worst(a),
                ((long long)d.held - (long long)a.held) / 1048576.0);
    EXPECT_TRUE(d.ok && a.ok && d.fq == 0 && d.held == a.held);
  }
  unsetenv("VPIPE_I8_GEMM_MIN_M");
}

// WHICH MoE LAYERS ARE HELD (MetalMagi2Dit::held_moe_pick): `resident` of
// them spread through the stack, the first and then every M / R-th; the
// first R under VPIPE_MAGI2_SPREAD_HELD=0; all at -1 or past M; none at 0.
// And a load holds the picked ones (the small golden's two MoE layers).
TEST(magi2, held_layers_spread_through_the_stack)
{
  auto held = [](int M, int R) {
    std::vector<int> v;
    const std::vector<bool> p = genai::MetalMagi2Dit::held_moe_pick(M, R);
    for (int j = 0; j < (int)p.size(); ++j) {
      if (p[(std::size_t)j]) { v.push_back(j); }
    }
    return v;
  };
  EXPECT_TRUE(held(36, 4) == (std::vector<int>{0, 9, 18, 27}));
  EXPECT_TRUE(held(36, 12).size() == 12 && held(36, 12)[1] == 3);
  EXPECT_TRUE(held(36, 7).size() == 7);
  EXPECT_TRUE(held(36, 0).empty() && held(36, -1).size() == 36 &&
              held(4, 9).size() == 4);
  setenv("VPIPE_MAGI2_SPREAD_HELD", "0", 1);
  EXPECT_TRUE(held(36, 4) == (std::vector<int>{0, 1, 2, 3}));
  unsetenv("VPIPE_MAGI2_SPREAD_HELD");
  const char* g = std::getenv("VPIPE_MAGI2_BASE_GOLDEN");
  if (g == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  auto ws = genai::WeightSet::open(g, nullptr);
  ASSERT_TRUE(ws != nullptr);
  genai::MetalMagi2Dit::Config cfg;
  std::string err;
  ASSERT_TRUE(genai::MetalMagi2Dit::config_from_weights(*ws, &cfg, &err));
  std::vector<int> moe;
  for (std::size_t i = 0; i < cfg.layers.size(); ++i) {
    if (cfg.moe[i]) { moe.push_back(cfg.layers[i]); }
  }
  ASSERT_TRUE(moe.size() >= 2);
  // One held of two: the first; then the second alone (resident 1 of 2
  // under a pick of the last -- the pool's refusal aside, a picked layer
  // past an unpicked one is held).
  cfg.resident_moe = 1;
  auto d1 = genai::MetalMagi2Dit::load(ws, mc, cfg, &err);
  ASSERT_TRUE(d1 != nullptr);
  if (d1 == nullptr) { return; }
  std::printf("[magi2] held of %zu MoE layers at 1: %zu (layer %d)\n",
              moe.size(), d1->held_moe_layers().size(),
              d1->held_moe_layers().empty() ? -1
                                            : d1->held_moe_layers()[0]);
  EXPECT_TRUE(d1->held_moe_layers() == std::vector<int>{moe[0]});
}

// SOL-ATTN AND SPARK-ATTN ON THE BASE, on the release golden's layer
// subset. THE GOLDEN IS UNDER BOTH FLOORS: Sol keeps every key block of a
// sequence this short (so its routed arm reads as dense does) and Spark
// needs a video segment of two 64-row blocks, which the golden's video
// rows are not -- so the Spark arms check that it loads and leaves the
// attention to the dense path (no call), at the bf16 bar. The routed
// halves are measured at the release's geometry by magi2.base_bench
// (each arm's velocity against the dense one's) and by a clip.
TEST(magi2, base_sparse_attention_holds_its_bar)
{
  const char* g = std::getenv("VPIPE_MAGI2_BASE_REAL_GOLDEN");
  const char* m = std::getenv("VPIPE_MAGI2_BASE_TEST_MODEL_PATH");
  if (g == nullptr || m == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  const FlexData gc = read_json(fs::path(g) / "config.json");
  ASSERT_TRUE(gc.is_object());
  std::vector<int> layers;
  const FlexData lf = gc.as_object().at("layers");
  auto la = lf.as_array();
  for (std::size_t i = 0; i < la.size(); ++i) {
    layers.push_back((int)la.at(i).as_int(0));
  }
  auto ws = genai::WeightSet::open(m, nullptr);
  ASSERT_TRUE(ws != nullptr);
  genai::MetalMagi2Dit::Config base;
  std::string err;
  ASSERT_TRUE(
      genai::MetalMagi2Dit::config_from_weights(*ws, &base, &err, layers));
  base.resident_moe = 0;
  const bool mx = mc->supports_matrix_cores();
  struct SArm {
    const char* name;
    bool sol, spark, sage;
    float knob;   // Sol's tau, Spark's top-k share
    double bar;
  };
  const SArm arms[] = {
      {"sol keep-all", true, false, false, -1e30f, 1.25},
      {"sol tau 1", true, false, false, 1.0f, 1.25},
      {"spark top 0.1", false, true, false, 0.1f, 1.25},
      {"sol tau 1+sage+pv8", true, false, true, 1.0f, 2.5},
  };
  for (const SArm& a : arms) {
    if (a.sage && !mx) { continue; }
    genai::MetalMagi2Dit::Config cfg = base;
    cfg.sol.enabled = a.sol;
    if (a.sol) { cfg.sol.tau = a.knob; }
    cfg.spark.enabled = a.spark;
    if (a.spark) {
      cfg.spark.topk_ratio = a.knob;
      cfg.spark.min_tokens = 0;
    }
    cfg.sage.enabled = a.sage;
    cfg.sage.pv8 = a.sage;
    auto dit = genai::MetalMagi2Dit::load(ws, mc, cfg, &err);
    if (!dit) { std::printf("[magi2] %s: %s\n", a.name, err.c_str()); }
    ASSERT_TRUE(dit != nullptr);
    if (dit == nullptr) { break; }
    const bool ok = run_base_cases(*dit, cfg, g, {"t2v", "i2v"}, a.bar);
    const bool engaged =
        (!a.sol || dit->sol_calls() > 0) &&
        (!a.spark || (dit->spark_on() && dit->spark_calls() == 0)) &&
        (!a.sage || dit->sage_pv8_calls() > 0);
    std::printf("[magi2] base %-20s sol %ld spark %ld sage %ld (pv8 %ld) "
                "%s\n", a.name, dit->sol_calls(), dit->spark_calls(),
                dit->sage_calls(), dit->sage_pv8_calls(),
                ok && engaged ? "ok" : "FAIL");
    EXPECT_TRUE(ok && engaged);
  }
}

// THE RELEASE'S EXPERTS IN INT8 CONVROT: the shards holding the release
// golden's MoE layers' experts packed (the rest linked as stored) into
// VPIPE_MAGI2_BASE_INT8_OUT -- on the release's volume, so the links are
// free -- and that layer subset loaded off the pack, streamed a head group
// at a time: within 2x the reference's bf16 distance (fp32's routes).
// A rerun keeps the packed shard.
TEST(magi2, the_releases_experts_pack_to_int8_convrot)
{
  const char* g = std::getenv("VPIPE_MAGI2_BASE_REAL_GOLDEN");
  const char* m = std::getenv("VPIPE_MAGI2_BASE_TEST_MODEL_PATH");
  const char* o = std::getenv("VPIPE_MAGI2_BASE_INT8_OUT");
  if (g == nullptr || m == nullptr || o == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  const FlexData gc = read_json(fs::path(g) / "config.json");
  ASSERT_TRUE(gc.is_object());
  std::vector<int> layers;
  const FlexData lf = gc.as_object().at("layers");
  auto la = lf.as_array();
  for (std::size_t i = 0; i < la.size(); ++i) {
    layers.push_back((int)la.at(i).as_int(0));
  }
  // The shards holding those layers' experts.
  std::set<std::string> want;
  {
    const FlexData ix =
        read_json(fs::path(m) / "model.safetensors.index.json");
    ASSERT_TRUE(ix.is_object());
    const FlexData wm = ix.as_object().at("weight_map");
    for (const auto& [k, v] : wm.as_object()) {
      for (int li : layers) {
        if (k.rfind(fmt("block.layers.{}.mlp.moe_mlp.W_", li)(), 0) == 0) {
          want.insert(std::string(v.as_string("")));
        }
      }
    }
  }
  ASSERT_TRUE(!want.empty());
  genai::magi2::BaseQuantizeReport rep;
  std::string err;
  const auto t0 = std::chrono::steady_clock::now();
  ASSERT_TRUE(genai::magi2::quantize_base_int8_convrot(
      m, o, &rep, &err, {}, {},
      [&](const std::string& f) { return want.count(f) > 0; }));
  const double sec = std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - t0).count();
  std::printf("[magi2] release pack: %d shard(s) packed (%d kept), %d "
              "stacks, in %.1f s\n", rep.shards, rep.shards_kept,
              rep.tensors_quantized, sec);
  auto ws = genai::WeightSet::open(o, nullptr);
  ASSERT_TRUE(ws != nullptr);
  genai::MetalMagi2Dit::Config cfg;
  ASSERT_TRUE(
      genai::MetalMagi2Dit::config_from_weights(*ws, &cfg, &err, layers));
  EXPECT_TRUE(cfg.expert_convrot == 256);
  cfg.resident_moe = 0;
  auto dit = genai::MetalMagi2Dit::load(ws, mc, cfg, &err);
  if (!dit) { std::printf("[magi2] %s\n", err.c_str()); }
  ASSERT_TRUE(dit != nullptr);
  if (dit == nullptr) { return; }
  std::printf("[magi2] the pack streamed by head groups of %d, %llu B a "
              "layer\n", dit->streamed_head_group(),
              (unsigned long long)dit->expert_layer_bytes());
  EXPECT_TRUE(run_base_cases(*dit, cfg, g, {"t2v", "i2v"}, 2.0));
  dit.reset();
  // ...AND WITH THE TRUNK (quantize_base_int8_convrot's `trunk`): every
  // shard holding those layers packed into VPIPE_MAGI2_BASE_INT8_OUT
  // + "-trunk", the block projections at int8 beside the experts; the
  // subset within 4x the reference's bf16 distance (the community INT8
  // pack, its trunk quantized too, reads 1.9-3.4x).
  std::set<std::string> any;
  {
    const FlexData ix =
        read_json(fs::path(m) / "model.safetensors.index.json");
    const FlexData wm = ix.as_object().at("weight_map");
    for (const auto& [k, v] : wm.as_object()) {
      for (int li : layers) {
        if (k.rfind(fmt("block.layers.{}.", li)(), 0) == 0) {
          any.insert(std::string(v.as_string("")));
        }
      }
    }
  }
  const std::string ot = std::string(o) + "-trunk";
  genai::magi2::BaseQuantizeReport rt;
  ASSERT_TRUE(genai::magi2::quantize_base_int8_convrot(
      m, ot, &rt, &err, {}, {},
      [&](const std::string& f) { return any.count(f) > 0; }, true));
  std::printf("[magi2] release pack with its trunk: %d shard(s) packed (%d "
              "kept), %d tensors at int8\n", rt.shards, rt.shards_kept,
              rt.tensors_quantized);
  auto wt = genai::WeightSet::open(ot, nullptr);
  ASSERT_TRUE(wt != nullptr);
  genai::MetalMagi2Dit::Config ct;
  ASSERT_TRUE(
      genai::MetalMagi2Dit::config_from_weights(*wt, &ct, &err, layers));
  ct.resident_moe = 0;
  std::printf("[magi2] its trunk held: %zu B (the experts-only pack's "
              "%zu)\n", genai::MetalMagi2Dit::trunk_bytes(*wt, ct),
              genai::MetalMagi2Dit::trunk_bytes(*ws, cfg));
  EXPECT_TRUE(genai::MetalMagi2Dit::trunk_bytes(*wt, ct) <
              genai::MetalMagi2Dit::trunk_bytes(*ws, cfg));
  auto dt = genai::MetalMagi2Dit::load(wt, mc, ct, &err);
  if (!dt) { std::printf("[magi2] %s\n", err.c_str()); }
  ASSERT_TRUE(dt != nullptr);
  if (dt == nullptr) { return; }
  EXPECT_TRUE(run_base_cases(*dt, ct, g, {"t2v", "i2v"}, 4.0));
}

// MAGI-2's experts STREAMED A HEAD AT A TIME (as the release's 26 GB
// layers must be) against the same model holding them: the same velocity
// to the bit, with fp32's picks forced and free.
TEST(magi2, base_streamed_heads_are_the_held_experts)
{
  const char* g = std::getenv("VPIPE_MAGI2_BASE_GOLDEN");
  if (g == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  auto ws = genai::WeightSet::open(g, nullptr);
  ASSERT_TRUE(ws != nullptr);
  genai::MetalMagi2Dit::Config cfg;
  std::string err;
  ASSERT_TRUE(genai::MetalMagi2Dit::config_from_weights(*ws, &cfg, &err));
  BaseCase c;
  ASSERT_TRUE(load_base_case(fs::path(g) / "i2v", &c));
  const genai::MetalMagi2Dit::Sample s = base_sample_of(c);
  auto run = [&](int resident, const char* group, bool forced,
                 std::vector<float>* vv, std::vector<float>* va,
                 int* hg) {
    if (group != nullptr) {
      setenv("VPIPE_MAGI2_HEAD_GROUP", group, 1);
    } else {
      unsetenv("VPIPE_MAGI2_HEAD_GROUP");
    }
    genai::MetalMagi2Dit::Config cc = cfg;
    cc.resident_moe = resident;
    auto dit = genai::MetalMagi2Dit::load(ws, mc, cc, &err);
    unsetenv("VPIPE_MAGI2_HEAD_GROUP");
    if (!dit) {
      std::printf("[magi2] %s\n", err.c_str());
      return false;
    }
    *hg = dit->streamed_head_group();
    if (forced) { force_base_routes(*dit, fs::path(g) / "i2v"); }
    if (!dit->forward(s, vv, va, &err)) {
      std::printf("[magi2] %s\n", err.c_str());
      return false;
    }
    return true;
  };
  for (bool forced : {true, false}) {
    std::vector<float> hv, ha, sv, sa;
    int hg0 = 0, hg1 = 0;
    ASSERT_TRUE(run(-1, nullptr, forced, &hv, &ha, &hg0));
    for (const char* grp : {"1", "2"}) {
      ASSERT_TRUE(run(0, grp, forced, &sv, &sa, &hg1));
      const bool same = sv == hv && sa == ha;
      std::printf("[magi2] %s picks, every layer streamed %s head(s) a "
                  "slot (%d): %s\n", forced ? "forced" : "free", grp, hg1,
                  same ? "IDENTICAL to held" : "DIFFERENT");
      EXPECT_TRUE(same);
      EXPECT_TRUE(hg1 == std::atoi(grp));
    }
  }
}

// MAGI-2's plan: the DiT held at what dit_plan's figures say -- trunk,
// held layers and the two slots (a head group's, streamed by head) -- and
// a forward's growth within scratch_bytes.
TEST(magi2, the_plan_books_what_the_base_dit_holds)
{
  const char* g = std::getenv("VPIPE_MAGI2_BASE_GOLDEN");
  if (g == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  auto ws = genai::WeightSet::open(g, nullptr);
  ASSERT_TRUE(ws != nullptr);
  genai::MetalMagi2Dit::Config cfg;
  std::string err;
  ASSERT_TRUE(genai::MetalMagi2Dit::config_from_weights(*ws, &cfg, &err));
  const std::size_t trunk = genai::MetalMagi2Dit::trunk_bytes(*ws, cfg);
  BaseCase c;
  ASSERT_TRUE(load_base_case(fs::path(g) / "t2v", &c));
  const genai::MetalMagi2Dit::Sample smp = base_sample_of(c);
  for (const char* grp : {(const char*)nullptr, "1", "1+ring"}) {
    for (int resident : {-1, 0}) {
      const bool ring = grp != nullptr && grp[1] == '+';
      if (grp != nullptr) { setenv("VPIPE_MAGI2_HEAD_GROUP", "1", 1); }
      genai::MetalMagi2Dit::Config cc = cfg;
      cc.resident_moe = resident;
      cc.stream_slots = ring ? 5 : 2;
      auto m = genai::MetalMagi2Dit::load(ws, mc, cc, &err);
      ASSERT_TRUE(m != nullptr);
      if (m == nullptr) {
        unsetenv("VPIPE_MAGI2_HEAD_GROUP");
        return;
      }
      const std::size_t ex = m->expert_layer_bytes();
      const int H = cfg.moe_heads;
      const int hg = genai::MetalMagi2Dit::stream_heads(cfg, ex);
      unsetenv("VPIPE_MAGI2_HEAD_GROUP");
      const std::size_t slot = hg >= H ? ex : ex / H * hg;
      const std::size_t want =
          trunk + (std::size_t)m->moe_held() * ex +
          (m->moe_streamed() > 0 ? (std::size_t)cc.stream_slots * slot : 0);
      const std::size_t held = m->resident_bytes();
      const genai::MetalMagi2Dit::Layout L = genai::MetalMagi2Dit::
          layout_base(smp, cfg, genai::MetalMagi2Dit::base_bands(cfg));
      const int inputs = cfg.video_c * smp.T * smp.H * smp.W +
                         cfg.audio_c * smp.audio_len +
                         cfg.text_c * smp.text_len;
      const std::size_t booked =
          genai::MetalMagi2Dit::scratch_bytes(cfg, L.n, 1, inputs);
      m->release_scratch();
      std::vector<float> vv, va;
      bool ok = false;
      const std::size_t grew = device_peak_of_(
          mc, [&] { ok = m->forward(smp, &vv, &va, &err); });
      ASSERT_TRUE(ok);
      std::printf("[magi2] base, experts %s%s: held %zu B against %zu "
                  "planned; a forward (%d tokens) allocated %.2f MB, booked "
                  "%.2f MB\n", resident == 0 ? "streamed" : "held",
                  grp != nullptr && resident == 0
                      ? (ring ? " a head at a time, a ring of 5"
                              : " a head at a time")
                      : "",
                  held, want, L.n, grew / 1048576.0, booked / 1048576.0);
      EXPECT_TRUE(held <= want && want - held <= want / 50);
      EXPECT_TRUE(grew <= booked);
    }
  }
}

// THE READ-AHEAD RING (Config::stream_slots): every MoE layer streamed a
// head at a time through rings of 2, 3, 5 and 16 slots, and with each
// unit's tensors read in turn (VPIPE_MAGI2_SERIAL_READS) -- the same
// velocities to the bit. The ring changes WHEN a unit is read, never
// what the GPU reads: a slot is refilled only after the unit before in
// it has run.
TEST(magi2, a_ring_streams_as_the_slot_pair)
{
  const char* g = std::getenv("VPIPE_MAGI2_BASE_GOLDEN");
  if (g == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  auto ws = genai::WeightSet::open(g, nullptr);
  ASSERT_TRUE(ws != nullptr);
  genai::MetalMagi2Dit::Config cfg;
  std::string err;
  ASSERT_TRUE(genai::MetalMagi2Dit::config_from_weights(*ws, &cfg, &err));
  BaseCase c;
  ASSERT_TRUE(load_base_case(fs::path(g) / "t2v", &c));
  const genai::MetalMagi2Dit::Sample smp = base_sample_of(c);
  struct Arm {
    int slots;
    bool serial;
  };
  std::vector<float> v0, a0;
  bool first = true;
  setenv("VPIPE_MAGI2_HEAD_GROUP", "1", 1);
  for (const Arm& arm : {Arm{2, false}, Arm{3, false}, Arm{5, false},
                         Arm{16, false}, Arm{5, true}}) {
    if (arm.serial) { setenv("VPIPE_MAGI2_SERIAL_READS", "1", 1); }
    genai::MetalMagi2Dit::Config cc = cfg;
    cc.resident_moe = 0;
    cc.stream_slots = arm.slots;
    auto m = genai::MetalMagi2Dit::load(ws, mc, cc, &err);
    ASSERT_TRUE(m != nullptr);
    if (m == nullptr) { break; }
    std::vector<float> vv, va;
    // Two forwards: the second starts with the ring as the first left it.
    bool ok = m->forward(smp, &vv, &va, &err) &&
              m->forward(smp, &vv, &va, &err);
    unsetenv("VPIPE_MAGI2_SERIAL_READS");
    ASSERT_TRUE(ok);
    if (!ok) { break; }
    ASSERT_TRUE(m->moe_streamed() > 0 && m->moe_held() == 0);
    if (first) {
      v0 = vv;
      a0 = va;
      first = false;
      continue;
    }
    const bool same =
        vv.size() == v0.size() && va.size() == a0.size() &&
        std::memcmp(vv.data(), v0.data(), vv.size() * 4) == 0 &&
        std::memcmp(va.data(), a0.data(), va.size() * 4) == 0;
    std::printf("[magi2] ring of %d%s: %s the slot pair's\n", arm.slots,
                arm.serial ? ", tensors read in turn" : "",
                same ? "IDENTICAL to" : "DIFFERENT from");
    EXPECT_TRUE(same);
  }
  unsetenv("VPIPE_MAGI2_HEAD_GROUP");
}

// MAGI-2's SOUNDTRACK DECODER (earlab/EAR_VAE) against the dumper's
// restatement of inference/model/ear_vae.py (`ear`):
//   VPIPE_MAGI2_EAR_GOLDEN  the golden dir
//   VPIPE_MAGI2_EAR_PATH    the EAR_VAE root (pretrained_weight/...pyt)
//   VPIPE_MAGI2_BASE_TEST_MODEL_PATH  the MAGI-2 root (its latent stats)
// The transformer's output as the reference's to f32 (its attention in
// f16 both sides); the waveform within the f16 emulation's distance and
// its median window's; held as planned.
TEST(magi2, the_ear_soundtrack_decodes_as_the_release)
{
  const char* g = std::getenv("VPIPE_MAGI2_EAR_GOLDEN");
  const char* e = std::getenv("VPIPE_MAGI2_EAR_PATH");
  const char* r = std::getenv("VPIPE_MAGI2_BASE_TEST_MODEL_PATH");
  if (g == nullptr || e == nullptr || r == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  const std::string ckpt =
      (fs::path(e) / "pretrained_weight" / "ear_vae_44k.pyt").string();
  const std::string stats =
      (fs::path(r) / "audio_latent_stats.safetensors").string();
  auto ws = genai::WeightSet::open(ckpt, nullptr);
  ASSERT_TRUE(ws != nullptr);
  std::string err;
  auto d = genai::magi2::EarDecoder::load(ws, stats, mc, &err);
  if (!d) { std::printf("[magi2] %s\n", err.c_str()); }
  ASSERT_TRUE(d != nullptr);
  if (d == nullptr) { return; }
  const FlexData meta = read_json(fs::path(g) / "meta.json");
  auto o = meta.as_object();
  const int A = (int)o.at("frames").as_int(0);
  const std::vector<float> lat = read_f32(fs::path(g) / "latent.bin");
  const std::vector<float> ztr = read_f32(fs::path(g) / "z_tr.bin");
  const std::vector<float> want = read_f32(fs::path(g) / "pcm.bin");
  ASSERT_TRUE((int)lat.size() == A * 64);
  const std::vector<float> z = d->transform(lat.data(), A);
  const double dz = rel(z, ztr);
  std::vector<float> pcm;
  ASSERT_TRUE(d->decode(lat.data(), A, &pcm, {}, &err));
  const double dp = rel(pcm, want);
  const double bar = o.at("bar_f16").as_real(0.0);
  const double wbar = o.at("window_median_f16").as_real(0.0);
  // The median 128-sample window's worst error.
  double wm = 1e30;
  if (pcm.size() == want.size()) {
    const std::size_t n = pcm.size() / 2, w = 128;
    std::vector<double> win;
    for (std::size_t s0 = 0; s0 + w <= n; s0 += w) {
      double m = 0.0;
      for (std::size_t c = 0; c < 2; ++c) {
        for (std::size_t i = s0; i < s0 + w; ++i) {
          m = std::max(m, std::fabs((double)pcm[c * n + i] -
                                    (double)want[c * n + i]));
        }
      }
      win.push_back(m);
    }
    std::nth_element(win.begin(), win.begin() + win.size() / 2, win.end());
    wm = win[win.size() / 2];
  }
  const auto w = genai::MetalLlamaWeights::open_model(ckpt);
  const std::size_t planned =
      w.has_value() ? genai::magi2::EarDecoder::held_bytes(*w) : 0;
  std::printf("[magi2] EAR VAE, %d latents -> %zu samples: transformer "
              "%.2e from the reference, waveform %.5f (f16 emulation "
              "%.5f), median window %.2e (f16 %.2e); held %zu B, planned "
              "%zu B\n", A, pcm.size() / 2, dz, dp, bar, wm, wbar,
              d->resident_bytes(), planned);
  EXPECT_TRUE(dz <= 1e-5);
  EXPECT_TRUE(dp <= 1.5 * bar);
  EXPECT_TRUE(wm <= 2.0 * wbar);
  EXPECT_TRUE(pcm.size() == (std::size_t)2 * A * 1024);
  EXPECT_TRUE(planned == d->resident_bytes());
}

// THE RELEASE'S WEIGHTS, a subset of the layers (the golden's).
TEST(magi2, preview_dit_matches_reference_on_the_release)
{
  const char* g = std::getenv("VPIPE_MAGI2_REAL_GOLDEN");
  const char* m = std::getenv("VPIPE_MAGI2_TEST_MODEL_PATH");
  if (g == nullptr || m == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  const FlexData meta = read_json(fs::path(g) / "t2v" / "meta.json");
  ASSERT_TRUE(meta.is_object());
  std::vector<int> layers;
  const FlexData layers_fd = meta.as_object().at("layers");
  auto la = layers_fd.as_array();
  for (std::size_t i = 0; i < la.size(); ++i) {
    layers.push_back((int)la.at(i).as_int(0));
  }
  auto ws = genai::WeightSet::open(m, nullptr);
  ASSERT_TRUE(ws != nullptr);
  genai::MetalMagi2Dit::Config cfg;
  std::string err;
  ASSERT_TRUE(
      genai::MetalMagi2Dit::config_from_weights(*ws, &cfg, &err, layers));
  auto dit = genai::MetalMagi2Dit::load(ws, mc, cfg, &err);
  if (!dit) { std::printf("[magi2] %s\n", err.c_str()); }
  ASSERT_TRUE(dit != nullptr);
  EXPECT_TRUE(check_cases(*dit, g, {"t2v", "i2v"}, 1.5));
}

// STREAMED EXPERTS are the held ones: every MoE layer's experts read per
// forward into the two slots (resident_moe 0) against all held -- the
// same velocity, byte for byte, on every case.
TEST(magi2, streamed_experts_are_the_held_ones)
{
  const char* g = std::getenv("VPIPE_MAGI2_GOLDEN");
  if (g == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  auto ws = genai::WeightSet::open(g, nullptr);
  ASSERT_TRUE(ws != nullptr);
  genai::MetalMagi2Dit::Config cfg;
  std::string err;
  ASSERT_TRUE(genai::MetalMagi2Dit::config_from_weights(*ws, &cfg, &err));
  auto held = genai::MetalMagi2Dit::load(ws, mc, cfg, &err);
  cfg.resident_moe = 0;
  auto streamed = genai::MetalMagi2Dit::load(ws, mc, cfg, &err);
  ASSERT_TRUE(held != nullptr && streamed != nullptr);
  EXPECT_TRUE(streamed->moe_streamed() == 2 && streamed->moe_held() == 0);
  for (const char* nm : {"t2v", "i2v", "text1"}) {
    Case c;
    ASSERT_TRUE(load_case(fs::path(g) / nm, &c));
    const auto s = sample_of(c, cfg);
    std::vector<float> v1, a1, v2, a2;
    ASSERT_TRUE(held->forward(s, &v1, &a1, &err));
    ASSERT_TRUE(streamed->forward(s, &v2, &a2, &err));
    const bool same = v1 == v2 && a1 == a2;
    std::printf("[magi2] %s: streamed %s held\n", nm,
                same ? "==" : "!=");
    EXPECT_TRUE(same);
  }
}

// THE RETAINED EXPERTS ARE ADMITTED THROUGH THE WIRED POOL. With the
// session's pool sized for one MoE layer's experts beyond what is wired
// already, the load holds that one layer and streams the rest -- however
// many the count asks for -- and the velocity is the all-held one to the
// bit; dropping the model gives the pool its bytes back.
TEST(magi2, held_experts_stop_at_the_wired_pool)
{
  const char* g = std::getenv("VPIPE_MAGI2_GOLDEN");
  if (g == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  auto* mgr = sess.services()->generative_model_manager();
  ASSERT_TRUE(mgr != nullptr);
  auto ws = genai::WeightSet::open(g, nullptr);
  ASSERT_TRUE(ws != nullptr);
  genai::MetalMagi2Dit::Config cfg;
  std::string err;
  ASSERT_TRUE(genai::MetalMagi2Dit::config_from_weights(*ws, &cfg, &err));
  const std::size_t before = mgr->wired_pool_used();
  auto all = genai::MetalMagi2Dit::load(ws, mc, cfg, &err);
  ASSERT_TRUE(all != nullptr);
  const std::size_t ex = all->expert_layer_bytes();
  const std::size_t all_wired = mgr->wired_pool_used() - before;
  const int moe = all->moe_held();
  Case c;
  ASSERT_TRUE(load_case(fs::path(g) / "t2v", &c));
  const auto smp = sample_of(c, cfg);
  std::vector<float> v1, a1;
  ASSERT_TRUE(all->forward(smp, &v1, &a1, &err));
  all.reset();
  const std::size_t after_all = mgr->wired_pool_used();
  // Room for one layer and a half: the second does not fit.
  const std::size_t was = mgr->wired_pool_bytes();
  mgr->set_wired_pool_bytes(mgr->wired_pool_used() + ex + ex / 2);
  auto one = genai::MetalMagi2Dit::load(ws, mc, cfg, &err);
  ASSERT_TRUE(one != nullptr);
  std::vector<float> v2, a2;
  ASSERT_TRUE(one->forward(smp, &v2, &a2, &err));
  const int held1 = one->moe_held(), streamed1 = one->moe_streamed();
  one.reset();
  const std::size_t after_one = mgr->wired_pool_used();
  mgr->set_wired_pool_bytes(was);
  const bool same = v1 == v2 && a1 == a2;
  std::printf("[magi2] the wired pool: %d MoE layers held (%zu B wired, a "
              "layer %zu B); with room for one, %d held and %d streamed, "
              "the velocity %s; the pool back to %zu / %zu B of %zu\n", moe,
              all_wired, ex, held1, streamed1, same ? "the same" : "MOVED",
              after_all, after_one, before);
  EXPECT_TRUE(moe >= 2 && all_wired >= (std::size_t)moe * ex);
  EXPECT_TRUE(held1 == 1 && streamed1 == moe - 1 && same);
  EXPECT_TRUE(after_all == before && after_one == before);
}

// THE RETAINED EXPERTS' ROOM: the run's widest phase beside them, less
// this DiT's own floor (the plan counts it in every phase), never under
// the request's own forward -- and NOT the DiT's declared whole, which is
// what the first version subtracted (it held no expert on any box).
TEST(magi2, the_retained_experts_room_leaves_the_dit_out)
{
  genai::magi2::DitPlan p;
  for (std::size_t& t : p.trunk_at) { t = (std::size_t)10 << 30; }
  p.expert_layer = (std::size_t)6 << 30;
  p.moe_layers = 36;
  const std::size_t G = (std::size_t)1 << 30;
  const std::size_t floor = genai::magi2::dit_floor_bytes(p);
  const std::size_t ram = 128 * G;
  const std::vector<std::pair<std::string, std::size_t>> peaks = {
      {"condition", floor + 4 * G},
      {"denoise", floor + 30 * G},
      {"decode", floor + 8 * G}};
  const std::size_t r1 = genai::magi2::retention_room(p, -1, ram, peaks,
                                                      25 * G);
  const std::size_t r2 = genai::magi2::retention_room(p, -1, ram, {}, 25 * G);
  const std::size_t r3 = genai::magi2::retention_room(p, -1, ram, peaks,
                                                      40 * G);
  // The denoise phase, its scratch, refiner and the rest: 30 GB beside.
  const std::size_t want1 = ram - model_memory::kStreamHeadroom - 30 * G -
                            p.trunk();
  std::printf("[magi2] retained room: %.1f GB beside a 30 GB phase (%d "
              "layers), %.1f GB with no plan (%d), %.1f GB under a 40 GB "
              "request (%d)\n", r1 / (double)G,
              genai::magi2::resident_moe_for(p, r1), r2 / (double)G,
              genai::magi2::resident_moe_for(p, r2), r3 / (double)G,
              genai::magi2::resident_moe_for(p, r3));
  EXPECT_TRUE(r1 == want1);
  EXPECT_TRUE(r2 == ram - model_memory::kStreamHeadroom - 25 * G -
                        p.trunk());
  EXPECT_TRUE(r3 == ram - model_memory::kStreamHeadroom - 40 * G -
                        p.trunk());
  EXPECT_TRUE(genai::magi2::resident_moe_for(p, r1) ==
              (int)((r1 - 2 * p.expert_layer) / p.expert_layer));
  // A box that cannot hold a layer beside the slots holds none.
  EXPECT_TRUE(genai::magi2::retention_room(p, -1, 40 * G, peaks, 0) == 0);
}

// A BATCH IS ITS SAMPLES. A CFG step runs its two passes as one batch,
// layer by layer, so a streamed layer's experts are read once for both;
// each sample keeps its own residual stream and rope table. The batch's
// velocities must be each sample's alone, to the bit -- held and
// streamed, three samples of different lengths, one with an image.
TEST(magi2, a_batch_is_its_samples)
{
  const char* g = std::getenv("VPIPE_MAGI2_GOLDEN");
  if (g == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  auto ws = genai::WeightSet::open(g, nullptr);
  ASSERT_TRUE(ws != nullptr);
  genai::MetalMagi2Dit::Config cfg;
  std::string err;
  ASSERT_TRUE(genai::MetalMagi2Dit::config_from_weights(*ws, &cfg, &err));
  const char* names[3] = {"t2v", "i2v", "text1"};
  Case cs[3];
  std::vector<genai::MetalMagi2Dit::Sample> smp;
  for (int i = 0; i < 3; ++i) {
    ASSERT_TRUE(load_case(fs::path(g) / names[i], &cs[i]));
    smp.push_back(sample_of(cs[i], cfg));
  }
  for (int resident : {-1, 0}) {
    cfg.resident_moe = resident;
    auto m = genai::MetalMagi2Dit::load(ws, mc, cfg, &err);
    ASSERT_TRUE(m != nullptr);
    std::vector<std::vector<float>> bv, ba;
    ASSERT_TRUE(m->forward(
        std::vector<const genai::MetalMagi2Dit::Sample*>{&smp[0], &smp[1],
                                                         &smp[2]},
        &bv, &ba, &err));
    int same = 0;
    for (int i = 0; i < 3; ++i) {
      std::vector<float> v, a;
      ASSERT_TRUE(m->forward(smp[(std::size_t)i], &v, &a, &err));
      same += (v == bv[(std::size_t)i] && a == ba[(std::size_t)i]) ? 1 : 0;
    }
    std::printf("[magi2] batch of 3, experts %s: %d of 3 samples "
                "identical alone\n", resident == 0 ? "streamed" : "held",
                same);
    EXPECT_TRUE(same == 3);
  }
}

// FREE ROUTING. With no picks given, the share of (token, head) rows whose
// six experts are fp32's -- held to the release's own bf16 run's share
// less 3 points or four rows, whichever is more (its routes split at the
// same near ties; on the small golden's few rows -- 130 a layer for i2v
// -- an f32 GEMM summed in another order, the matrix cores' three-part
// one, resolves a tie the other way and the rows after it follow: four;
// the golden's share is a float32's). False on a failure; `model` ""
// reads the weights from the golden dir.
bool
free_routes_agree(const char* g, const char* model,
                  const std::vector<std::string>& names)
{
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return true; }
  const FlexData meta0 = read_json(fs::path(g) / names[0] / "meta.json");
  std::vector<int> layers;
  if (model[0] != 0) {
    const FlexData lf = meta0.as_object().at("layers");
    auto la = lf.as_array();
    for (std::size_t i = 0; i < la.size(); ++i) {
      layers.push_back((int)la.at(i).as_int(0));
    }
  }
  auto ws = genai::WeightSet::open(model[0] != 0 ? model : g, nullptr);
  if (ws == nullptr) { return false; }
  genai::MetalMagi2Dit::Config cfg;
  std::string err;
  if (!genai::MetalMagi2Dit::config_from_weights(*ws, &cfg, &err, layers)) {
    return false;
  }
  auto dit = genai::MetalMagi2Dit::load(ws, mc, cfg, &err);
  if (dit == nullptr) { return false; }
  dit->keep_routes(true);
  bool ok = true;
  for (const std::string& nm : names) {
    Case c;
    if (!load_case(fs::path(g) / nm, &c)) { return false; }
    const auto s = sample_of(c, cfg);
    std::vector<float> vv, va;
    if (!dit->forward(s, &vv, &va, &err)) { return false; }
    const std::vector<int> ours = release_rows(s);
    const int n = (int)ours.size();
    const FlexData ml = c.meta.as_object().at("moe_layers");
    auto la = ml.as_array();
    double worst = 1.0, row = 0.0;
    for (std::size_t i = 0; i < la.size(); ++i) {
      const int li = (int)la.at(i).as_int(0);
      const std::vector<int> mine = dit->routes(li);
      std::ifstream in(fs::path(g) / nm / fmt("routes_{}.bin", li)(),
                       std::ios::binary);
      std::vector<int> ref((std::size_t)cfg.moe_heads * n * cfg.top_k);
      in.read(reinterpret_cast<char*>(ref.data()),
              (std::streamsize)(ref.size() * 4));
      if (mine.size() != ref.size()) { return false; }
      int same = 0;
      for (int h = 0; h < cfg.moe_heads; ++h) {
        for (int r = 0; r < n; ++r) {
          std::vector<int> a, b;
          for (int j = 0; j < cfg.top_k; ++j) {
            a.push_back(ref[((std::size_t)h * n + r) * cfg.top_k + j]);
            b.push_back(mine[((std::size_t)ours[r] * cfg.moe_heads + h) *
                             cfg.top_k + j]);
          }
          std::sort(a.begin(), a.end());
          std::sort(b.begin(), b.end());
          same += a == b;
        }
      }
      worst = std::min(worst, (double)same / (cfg.moe_heads * n));
      row = 1.0 / (cfg.moe_heads * n);
    }
    const double base =
        c.meta.as_object().at("bf16_route_agree").as_real(1.0);
    std::printf("[magi2] %s: free picks as fp32's %.4f (ref bf16 %.4f; "
                "%.0f rows a layer)\n", nm.c_str(), worst, base,
                row > 0.0 ? 1.0 / row : 0.0);
    ok = ok && worst >= base - std::max(0.03, 4.0 * row) - 1e-6;
  }
  return ok;
}

TEST(magi2, free_routes_agree_with_the_reference)
{
  const char* g = std::getenv("VPIPE_MAGI2_GOLDEN");
  if (g == nullptr) { return; }
  EXPECT_TRUE(free_routes_agree(g, "", {"t2v", "i2v", "text1"}));
}

TEST(magi2, free_routes_agree_with_the_reference_on_the_release)
{
  const char* g = std::getenv("VPIPE_MAGI2_REAL_GOLDEN");
  const char* m = std::getenv("VPIPE_MAGI2_TEST_MODEL_PATH");
  if (g == nullptr || m == nullptr) { return; }
  EXPECT_TRUE(free_routes_agree(g, m, {"t2v", "i2v"}));
}

// THE TEXT: the release's prompt handling and tokenizer, against
// tools/dump_magi2_golden.py `text` (VPIPE_MAGI2_TEXT_GOLDEN, with
// VPIPE_MAGI2_TEXT_ENCODER the release's text_encoder/): the JSON caption
// as compact markdown, the figure reference, every prompt's ids (CJK
// characters isolated) and the "<Figure 1>" span.
TEST(magi2, prompts_tokenize_as_the_release)
{
  const char* g = std::getenv("VPIPE_MAGI2_TEXT_GOLDEN");
  const char* te = std::getenv("VPIPE_MAGI2_TEXT_ENCODER");
  if (g == nullptr || te == nullptr) { return; }
  Session sess;
  auto tok = genai::Tokenizer::from_huggingface_json(
      (fs::path(te) / "tokenizer.json").string(), &sess);
  ASSERT_TRUE(tok != nullptr);
  const FlexData meta = read_json(fs::path(g) / "meta.json");
  ASSERT_TRUE(meta.is_object());
  auto mo = meta.as_object();
  int bad = 0;
  for (const char* nm : {"fox", "cjk", "neg", "figure", "json", "json_fig"}) {
    if (!mo.contains(nm)) { continue; }
    const FlexData e = mo.at(nm);
    auto eo = e.as_object();
    const std::string prompt(eo.at("prompt").as_string(""));
    const std::string want_text(eo.at("text").as_string(""));
    const std::string text = genai::magi2::normalize_prompt(prompt);
    const bool text_ok = text == want_text;
    const FlexData idf = eo.at("ids");
    auto ia = idf.as_array();
    std::vector<std::int32_t> want;
    for (std::size_t i = 0; i < ia.size(); ++i) {
      want.push_back((std::int32_t)ia.at(i).as_int(0));
    }
    const std::vector<std::int32_t> ids = genai::magi2::encode(*tok, text);
    const FlexData spf = eo.at("span");
    auto sa = spf.as_array();
    std::vector<int> want_span;
    for (std::size_t i = 0; i < sa.size(); ++i) {
      want_span.push_back((int)sa.at(i).as_int(0));
    }
    const std::vector<int> span = genai::magi2::target_span(
        *tok, ids, text, genai::magi2::kFigureToken);
    int first = -1;
    for (std::size_t i = 0; i < std::min(ids.size(), want.size()); ++i) {
      if (ids[i] != want[i]) { first = (int)i; break; }
    }
    std::printf("[magi2] %s: text %s, %zu ids (ref %zu), first off %d, "
                "span %s\n", nm, text_ok ? "==" : "!=", ids.size(),
                want.size(), first, span == want_span ? "==" : "!=");
    if (first >= 0 && std::getenv("VPIPE_MAGI2_TOKDBG") != nullptr) {
      for (int i = std::max(0, first - 2);
           i < std::min<int>(first + 4, (int)ids.size()); ++i) {
        const std::int32_t a = ids[(std::size_t)i];
        const std::int32_t b = i < (int)want.size() ? want[(std::size_t)i] : -1;
        std::printf("    %d: ours %d '%s'  ref %d '%s'\n", i, a,
                    tok->decode(std::vector<std::int32_t>{a}).c_str(), b,
                    tok->decode(std::vector<std::int32_t>{b}).c_str());
      }
    }
    bad += !text_ok || ids != want || span != want_span;
  }
  // The figure reference itself: a plain prompt and a JSON caption.
  {
    const FlexData e = mo.at("figure");
    auto eo = e.as_object();
    const std::string p =
        genai::magi2::with_figure_reference("a cat on a sofa, the camera pans");
    bad += p != std::string(eo.at("prompt").as_string(""));
  }
  if (mo.contains("json") && mo.contains("json_fig")) {
    const FlexData j = mo.at("json");
    const FlexData jf = mo.at("json_fig");
    const std::string p = genai::magi2::with_figure_reference(
        std::string(j.as_object().at("prompt").as_string("")));
    const bool same =
        p == std::string(jf.as_object().at("prompt").as_string(""));
    std::printf("[magi2] json figure reference re-serialized %s\n",
                same ? "==" : "!=");
    bad += !same;
  }
  EXPECT_TRUE(bad == 0);
}

// THE CONDITION: Qwen3.5-27B through vpipe's streamed hybrid, tapped at the
// golden's layer (its first N layers' hidden_states[-3]); every prompt's
// rows within 1.5x the reference's own bf16 distance from its fp32.
TEST(magi2, text_condition_matches_reference)
{
  const char* g = std::getenv("VPIPE_MAGI2_TEXT_GOLDEN");
  if (g == nullptr) { return; }
  // The release's encoder (streamed through the layer slots) and, where
  // VPIPE_MAGI2_TEXT_ENCODER_PACK names one, a model-quantize pack of it
  // (a Qwen3.5 hybrid's pack: the slots serve none, so it loads
  // resident, as the conditioner loads it).
  struct Enc {
    const char* dir;
    bool pack;
  };
  std::vector<Enc> encs;
  if (const char* te = std::getenv("VPIPE_MAGI2_TEXT_ENCODER")) {
    encs.push_back({te, false});
  }
  if (const char* tp = std::getenv("VPIPE_MAGI2_TEXT_ENCODER_PACK")) {
    encs.push_back({tp, true});
  }
  if (encs.empty()) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  const FlexData meta = read_json(fs::path(g) / "meta.json");
  auto mo = meta.as_object();
  const int tap = (int)mo.at("tap_layer").as_int(0);
  int bad = 0;
  for (const Enc& en : encs) {
    const char* te = en.dir;
    genai::ModelLoader loader(&sess);
    const auto mcfg = loader.load_config(te);
    ASSERT_TRUE(mcfg.has_value());
    genai::MetalQwenModel::Config c =
        genai::MetalQwenModel::config_from(*mcfg);
    c.use_bf16 = true;
    c.backbone_only = true;
    c.weight_prefix = "model.language_model.";
    c.model_seg = "";
    c.zero_centered_norm = true;
    c.max_seq = genai::magi2::kMaxTextTokens + 256;
    c.page_tokens = 256;
    c.stream_layers = !en.pack;
    c.stream_decode = !en.pack;
    int qbits = 0;
    {
      const FlexData cj = read_json(fs::path(te) / "config.json");
      if (cj.is_object() && cj.as_object().contains("quantization")) {
        const FlexData q = cj.as_object().at("quantization");
        qbits = (int)q.as_object().at("bits").as_int(0);
      }
    }
    if (en.pack) {
      ASSERT_TRUE(qbits == 4 || qbits == 8);
      c.quant_bits = qbits;
    }
    auto ws = genai::WeightSet::open(te, nullptr);
    ASSERT_TRUE(ws != nullptr);
    if (en.pack) {
      EXPECT_TRUE(!genai::MetalQwenModel::streams_raw(ws->src(), [&] {
        genai::MetalQwenModel::Config sc = c;
        sc.stream_layers = sc.stream_decode = true;
        return sc;
      }()));
    }
    auto m = genai::MetalQwenModel::load(ws, mc, c);
    ASSERT_TRUE(m != nullptr);
    std::printf("[magi2] encoder%s: %d layers, hidden %d, streams %d, "
                "%zu MB held\n",
                en.pack ? fmt(" (w{} pack)", qbits)().c_str() : "",
                m->config().n_layers, m->config().hidden,
                m->streams_decode() ? 1 : 0,
                (std::size_t)(m->resident_bytes() >> 20));
    const int H = m->config().hidden;
    const auto table =
        ws->tensor("model.language_model.embed_tokens.weight", mc,
                   genai::WeightSet::Residency::Mapped);
    ASSERT_TRUE(!table.empty());
    // THE CONDITIONER BOOKS WHAT A PACK'S LOAD HOLDS: over the pack's root
    // it claims the encoder at the model's layers and the embedding table
    // it reads beside them -- not at the directory, whose head and vision
    // tower a backbone load never reads.
    const fs::path root = fs::path(te).parent_path();
    if (en.pack && genai::magi2::is_root(root.string())) {
      FlexData sc = FlexData::make_object();
      sc.as_object().insert("hf_dir", FlexData::make_string(root.string()));
      DiffusionConditionerStage cond(&sess, "cond", std::vector<InEdge>{},
                                     sc);
      std::size_t claimed = 0, floor = 0;
      for (const ResourceClaim& r : cond.declare_resources()) {
        std::error_code e2;
        if (r.kind == model_memory::kWeightsKind &&
            fs::equivalent(r.key, te, e2)) {
          claimed = (std::size_t)bag::integer(
              r.extra, model_memory::kClaimHeldBytes, 0);
          floor = r.floor_bytes;
        }
      }
      const std::size_t holds =
          (std::size_t)m->resident_bytes() + table.byte_size();
      std::printf("[magi2] encoder pack: claimed %zu B (floor %zu), the "
                  "load holds %zu B; the directory %zu B\n", claimed, floor,
                  holds, model_memory::dir_weights_bytes(te));
      EXPECT_TRUE(claimed >= holds && claimed - holds <= holds / 100 &&
                  floor == claimed);
    }
    for (const char* nm : {"fox", "cjk", "figure"}) {
      const FlexData e = mo.at(nm);
      auto eo = e.as_object();
      const FlexData idf = eo.at("ids");
      auto ia = idf.as_array();
      const int n = (int)ia.size();
      SharedBuffer x = mc->make_shared_buffer((std::size_t)n * H * 2);
      for (int i = 0; i < n; ++i) {
        std::memcpy((char*)x.contents() + (std::size_t)i * H * 2,
                    (const char*)table.contents() +
                        (std::size_t)ia.at((std::size_t)i).as_int(0) * H * 2,
                    (std::size_t)H * 2);
      }
      genai::ContextManager* cm = m->context_manager();
      const genai::ContextId cid = cm->acquire_root();
      SharedBuffer t = m->forward_embeddings_taps(cid, x, n, {tap});
      cm->release(cid);
      ASSERT_TRUE(t.byte_size() == (std::size_t)n * H * 2);
      std::vector<float> got((std::size_t)n * H);
      const auto* p = (const std::uint16_t*)t.contents();
      for (std::size_t i = 0; i < got.size(); ++i) {
        const std::uint32_t u = (std::uint32_t)p[i] << 16;
        std::memcpy(&got[i], &u, 4);
      }
      const auto f32 =
          read_f32(fs::path(g) / (std::string(nm) + "_fp32.bin"));
      const auto b16 =
          read_f32(fs::path(g) / (std::string(nm) + "_bf16.bin"));
      const double d = rel(got, f32), bar = rel(b16, f32);
      std::printf("[magi2] %s%s: %d rows at layer %d: %.5f (ref bf16 "
                  "%.5f)\n", nm, en.pack ? " (pack)" : "", n, tap, d, bar);
      // A w8 pack within 2x the reference's own bf16 distance; a w4 one
      // reported, held to a gross bar.
      const double lim = !en.pack ? 1.5 : qbits == 8 ? 2.0 : 10.0;
      bad += !(d <= lim * bar);
    }
  }
  EXPECT_TRUE(bad == 0);
}

// THE TURBO DECODER'S CONFIG ON AN exFAT VOLUME. macOS writes an
// AppleDouble "._<name>" beside every file on a volume without extended
// attributes -- binary, first byte 0x00, the same extension -- and the
// loader took the FIRST .json the directory listed: "._config.json"
// could come first, its parse threw out of plan(), and the graph failed
// at launch with a parser message ending in a NUL. Model-free: a
// checkpoint that does not open stands for the weights, so "checkpoint"
// in the error means the config was read and accepted. With
// VPIPE_MAGI2_TURBO_DIR (the release's turbo_vae/) the decoys sit beside
// its real files too, and it loads.
TEST(magi2, the_turbo_config_passes_over_appledouble_files)
{
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  const fs::path base =
      fs::temp_directory_path() / "vpipe-magi2-turbo-appledouble";
  std::error_code ec;
  fs::remove_all(base, ec);
  const std::string cfg =
      "{\"decoder_block_out_channels\": [64, 128, 256, 512],"
      " \"decoder_causal\": false, \"latent_channels\": 48,"
      " \"decoder_layers_per_block\": [2, 2, 2, 3, 3],"
      " \"patch_size\": 2,"
      " \"decoder_spatio_temporal_scaling\": [false, true, true, true],"
      " \"decoder_spatio_only\": [false, true, false, false],"
      " \"decoder_is_dw_conv\": [false, false, false, false, false],"
      " \"first_chunk_size\": 7, \"step_size\": 7,"
      " \"use_unpatchify\": true}";
  auto decoy = [](const fs::path& p) {
    std::string b(4096, '\0');
    const unsigned char hd[] = {0x00, 0x05, 0x16, 0x07, 0x00, 0x02, 0x00,
                                0x00};
    b.replace(0, sizeof(hd), (const char*)hd, sizeof(hd));
    b.replace(8, 16, "Mac OS X        ");
    std::ofstream(p, std::ios::binary) << b;
  };
  auto load = [&](const fs::path& d) {
    std::string err;
    auto m = genai::MetalMagi2Turbo::load(d.string(), mc, &err);
    // plan() reads the same config at launch: it must answer, not throw.
    bool threw = false;
    try {
      (void)genai::MetalMagi2Turbo::plan(d.string(), 3, 4, 4, nullptr,
                                         nullptr);
    } catch (...) {
      threw = true;
    }
    EXPECT_FALSE(threw);
    std::printf("[magi2] %s: %s\n", d.filename().string().c_str(),
                m ? "loaded" : err.c_str());
    return m ? std::string() : err;
  };
  const char* kRel = "TurboV3-Wan22-TinyShallow_7_7.json";

  // The release's name, with both its companion and a stray one beside.
  const fs::path rel = base / "release";
  fs::create_directories(rel);
  std::ofstream(rel / kRel) << cfg;
  decoy(rel / (std::string("._") + kRel));
  decoy(rel / "._config.json");
  std::ofstream(rel / "checkpoint.ckpt") << "x";
  std::string e = load(rel);
  EXPECT_TRUE(e.find("checkpoint") != std::string::npos);

  // Another name: the first JSON in name order -- "._config.json" sorts
  // ahead of "config.json", and is passed over.
  const fs::path other = base / "other";
  fs::create_directories(other);
  std::ofstream(other / "config.json") << cfg;
  decoy(other / "._config.json");
  std::ofstream(other / "checkpoint.ckpt") << "x";
  const auto js = files_with_extension(other, ".json");
  EXPECT_TRUE(js.size() == 1 && js[0].filename() == "config.json");
  e = load(other);
  EXPECT_TRUE(e.find("checkpoint") != std::string::npos);

  // A config that is not JSON is refused naming the file.
  const fs::path bad = base / "bad";
  fs::create_directories(bad);
  decoy(bad / "config.json");
  e = load(bad);
  EXPECT_TRUE(e.find((bad / "config.json").string()) != std::string::npos);
  EXPECT_TRUE(e.find("not JSON") != std::string::npos);
  EXPECT_TRUE(e.find("0x00") != std::string::npos);

  // Companions alone are no config.
  const fs::path none = base / "none";
  fs::create_directories(none);
  decoy(none / "._config.json");
  e = load(none);
  EXPECT_TRUE(e.find("no config JSON") != std::string::npos);

  const char* d = std::getenv("VPIPE_MAGI2_TURBO_DIR");
  if (d != nullptr && *d != '\0') {
    const fs::path real = base / "real";
    fs::create_directories(real);
    // The preview's layout, or MAGI-2's (model.safetensors +
    // config.json), each beside its companions.
    const bool plain = fs::is_regular_file(fs::path(d) / "model.safetensors");
    const std::string wf = plain ? "model.safetensors" : "checkpoint.ckpt";
    const std::string cf = plain ? "config.json" : kRel;
    fs::create_symlink(fs::path(d) / wf, real / wf, ec);
    fs::create_symlink(fs::path(d) / cf, real / cf, ec);
    decoy(real / ("._" + cf));
    decoy(real / ("._" + wf));
    EXPECT_TRUE(load(real).empty());
    std::size_t w = 0;
    EXPECT_TRUE(genai::MetalMagi2Turbo::plan(real.string(), 3, 4, 4, &w,
                                             nullptr));
    EXPECT_TRUE(w > 0);
  }
  fs::remove_all(base, ec);
}

// THE TURBO DECODER against tools/dump_magi2_golden.py `turbo`
// (VPIPE_MAGI2_TURBO_GOLDEN, with VPIPE_MAGI2_TURBO_DIR the release's
// turbo_vae/): a latent long enough for two windows and the padding,
// within 1.5x the reference's own bf16 distance from its fp32.
TEST(magi2, turbo_decoder_matches_reference)
{
  const char* g = std::getenv("VPIPE_MAGI2_TURBO_GOLDEN");
  const char* d = std::getenv("VPIPE_MAGI2_TURBO_DIR");
  if (g == nullptr || d == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  std::string err;
  auto dec = genai::MetalMagi2Turbo::load(d, mc, &err);
  if (!dec) { std::printf("[magi2] %s\n", err.c_str()); }
  ASSERT_TRUE(dec != nullptr);
  const FlexData meta = read_json(fs::path(g) / "meta.json");
  auto mo = meta.as_object();
  const int T = (int)mo.at("T").as_int(0), H = (int)mo.at("H").as_int(0),
            W = (int)mo.at("W").as_int(0);
  const auto z = read_f32(fs::path(g) / "latent.bin");
  std::vector<float> out;
  bool ok = false;
  // Counted a window at a time, to its total, never backwards.
  int last = 0, of = 0;
  bool forward = true;
  dec->set_progress([&](int done, int total) {
    forward = forward && done >= last && total > 0;
    last = done;
    of = total;
    return true;
  });
  const std::size_t grew = device_peak_of_(mc, [&] {
    ok = dec->decode(z.data(), T, H, W, &out, &err);
  });
  ASSERT_TRUE(ok);
  EXPECT_TRUE(forward && of > 1 && last == of);
  // A stop at the first window: false, nothing said.
  dec->set_progress([](int, int) { return false; });
  std::vector<float> stopped_out;
  std::string stop_err;
  EXPECT_TRUE(!dec->decode(z.data(), T, H, W, &stopped_out, &stop_err) &&
              dec->stopped() && stop_err.empty());
  dec->set_progress({});
  // What the decode allocated against what it says it will -- and the
  // plan, off the checkpoint's shapes alone, the same figures.
  const std::size_t booked = dec->scratch_bytes(T, H, W);
  std::size_t pw = 0, ps = 0;
  ASSERT_TRUE(genai::MetalMagi2Turbo::plan(d, T, H, W, &pw, &ps));
  EXPECT_TRUE(pw == dec->weight_bytes() && ps == booked);
  std::printf("[magi2] turbo decode allocated %.1f MB, booked %.1f MB\n",
              grew / 1048576.0, booked / 1048576.0);
  EXPECT_TRUE(grew <= booked);
  const auto f32 = read_f32(fs::path(g) / "video_fp32.bin");
  const auto b16 = read_f32(fs::path(g) / "video_bf16.bin");
  const double dv = rel(out, f32), bar = rel(b16, f32);
  std::printf("[magi2] turbo %dx%dx%d -> %d frames: %.5f (ref bf16 %.5f), "
              "weights %llu MB\n", T, H, W,
              genai::MetalMagi2Turbo::frames_of(T), dv, bar,
              (unsigned long long)(dec->weight_bytes() >> 20));
  EXPECT_TRUE(dv <= 1.5 * bar);
}

// THE SOUNDTRACK against tools/dump_magi2_golden.py `audio`
// (VPIPE_MAGI2_AUDIO_GOLDEN, with VPIPE_MAGI2_AUDIO_DIR the release's
// stable-audio-open-1.0/): Stable Audio Open's decoder read by the Oobleck
// class (its model_config.json, the "pretransform.model." names), decoded
// whole as the release does, then stretched 441/512 by the FFT resample
// (held alone, on the reference's own decode, to f32 rounding).
// The reference decodes in fp32 and the port in f16. A random latent's
// decode is ILL-CONDITIONED near its zero-padded start: the golden's
// lands 0.0017 .. 0.0102 from fp32 under equally precise f16 roundings
// (MEASURED: the same content 8 frames later decodes at 0.0013). So the
// whole clip is held to that spread, and the median 128-sample window --
// where a fault (a wrong weight, a shifted tap) shows -- to 2x the plain
// f16 emulation's.
TEST(magi2, the_soundtrack_decodes_as_the_release)
{
  const char* g = std::getenv("VPIPE_MAGI2_AUDIO_GOLDEN");
  const char* d = std::getenv("VPIPE_MAGI2_AUDIO_DIR");
  if (g == nullptr || d == nullptr) { return; }
  const FlexData meta = read_json(fs::path(g) / "meta.json");
  auto mo = meta.as_object();
  const int L = (int)mo.at("frames").as_int(0);
  const long raw_n = (long)mo.at("raw_samples").as_int(0);
  const long num = (long)mo.at("samples").as_int(0);
  const auto z = read_f32(fs::path(g) / "latent.bin");
  const auto raw = read_f32(fs::path(g) / "pcm_raw.bin");
  const auto ref = read_f32(fs::path(g) / "pcm.bin");
  ASSERT_TRUE(genai::magi2::stretched_length(raw_n) == num);

  // The resample alone, on the reference's own decode.
  const auto res = genai::magi2::fft_resample(raw.data(), 2, raw_n, num);
  const double dr = rel(res, ref);
  std::printf("[magi2] resample %ld -> %ld: %.3g from the reference's\n",
              raw_n, num, dr);
  EXPECT_TRUE(dr < 1e-6);

  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  std::string err;
  genai::MetalOobleckDecoder::Config cfg;
  ASSERT_TRUE(genai::MetalOobleckDecoder::config_from_dir(d, &cfg, &err));
  auto aws = genai::WeightSet::open(d, nullptr);
  ASSERT_TRUE(aws != nullptr);
  auto dec = genai::MetalOobleckDecoder::load(aws, mc, cfg, &err);
  if (!dec) { std::printf("[magi2] %s\n", err.c_str()); }
  ASSERT_TRUE(dec != nullptr);
  // What the plan books for it (off the headers) is what its set caches:
  // the file is the whole of Stable Audio Open.
  {
    const std::size_t held =
        genai::MetalOobleckDecoder::held_bytes(aws->src(), cfg);
    const std::size_t set = aws->stats().bytes;
    std::printf("[magi2] the audio decoder holds %zu B, booked %zu B (its "
                "file %.2f GB)\n", set, held,
                fs::file_size(fs::path(d) / "model.safetensors") / 1e9);
    EXPECT_TRUE(held > 0 && held == set);
  }
  EXPECT_TRUE(dec->config().hop() == 2048 &&
              dec->config().sample_rate == 44100 &&
              dec->natural_length(L) == raw_n);
  dec->set_core_frames(L);
  std::vector<float> pcm;
  ASSERT_TRUE(dec->decode(z.data(), L, &pcm, /*clamp=*/false, {}, &err));
  const double dd = rel(pcm, raw);
  if (const char* dp = std::getenv("VPIPE_MAGI2_AUDIO_DUMP")) {
    std::FILE* f = std::fopen(dp, "wb");
    if (f != nullptr) {
      std::fwrite(pcm.data(), 4, pcm.size(), f);
      std::fclose(f);
    }
  }
  const auto st = genai::magi2::fft_resample(pcm.data(), 2, raw_n, num);
  const double ds = rel(st, ref);
  // The median over 128-sample windows of each window's largest error.
  std::vector<float> win;
  for (long i0 = 0; i0 + 128 <= raw_n; i0 += 128) {
    float m = 0.0f;
    for (int c = 0; c < 2; ++c) {
      for (long i = i0; i < i0 + 128; ++i) {
        const std::size_t k = (std::size_t)c * raw_n + i;
        m = std::max(m, std::fabs(pcm[k] - raw[k]));
      }
    }
    win.push_back(m);
  }
  std::nth_element(win.begin(), win.begin() + win.size() / 2, win.end());
  const double wmed = win[win.size() / 2];
  const double spread = mo.at("bar_spread").as_real(0);
  const double wbar = mo.at("window_median_f16").as_real(0);
  std::printf("[magi2] SAO decode %d latents: %.5f from fp32 (f16 %.5f, "
              "spread %.5f), stretched %.5f; window median %.6f (f16 "
              "%.6f)\n", L, dd, mo.at("bar_f16").as_real(0), spread, ds,
              wmed, wbar);
  EXPECT_TRUE(dd <= spread && ds <= spread && wmed <= 2.0 * wbar);
}

// THE SAMPLER against tools/dump_magi2_golden.py `sched`
// (VPIPE_MAGI2_SCHED_GOLDEN): the grid (np.linspace(float32(0.999), 0,
// n + 1)[:-1], shifted) to the bit, the DiT's integer timesteps exactly,
// and FlowSampler's UniPC (bh2, order 2) on a toy velocity field of the
// timestep against the release's FlowUniPCMultistepScheduler restated --
// 100, 12 and 5 steps. The reference keeps its sigmas in float32 and
// FlowSampler in double, hence a tolerance on the trajectory alone.
TEST(magi2, the_sampler_steps_as_the_release)
{
  EXPECT_TRUE(genai::magi2::video_latents(10.0) == 32 &&
              genai::magi2::audio_latents(10.0) == 250);
  const char* g = std::getenv("VPIPE_MAGI2_SCHED_GOLDEN");
  if (g == nullptr) { return; }
  const FlexData meta = read_json(fs::path(g) / "meta.json");
  const FlexData cases = meta.as_object().at("cases");
  for (const FlexData& cs : cases.as_array()) {
    auto co = cs.as_object();
    const std::string tag(co.at("tag").as_string());
    const int steps = (int)co.at("steps").as_int(0);
    const double shift = co.at("shift").as_real(0);
    std::vector<double> ref_grid((std::size_t)steps);
    std::vector<std::int64_t> ref_t((std::size_t)steps);
    {
      std::ifstream f(fs::path(g) / (tag + "_grid.bin"), std::ios::binary);
      f.read((char*)ref_grid.data(), (std::streamsize)steps * 8);
      std::ifstream ft(fs::path(g) / (tag + "_t.bin"), std::ios::binary);
      ft.read((char*)ref_t.data(), (std::streamsize)steps * 8);
    }
    const auto grid = genai::magi2::sigma_grid(steps, shift);
    int grid_off = 0, t_off = 0;
    for (int i = 0; i < steps; ++i) {
      grid_off += grid[(std::size_t)i] != ref_grid[(std::size_t)i] ? 1 : 0;
      t_off += genai::magi2::model_timestep(grid[(std::size_t)i]) !=
                       ref_t[(std::size_t)i]
                   ? 1 : 0;
    }
    std::vector<float> x = read_f32(fs::path(g) / (tag + "_x0.bin"));
    const auto ref = read_f32(fs::path(g) / (tag + "_x.bin"));
    genai::FlowSampler fs_(genai::magi2::sampler_spec(),
                           genai::magi2::scheduler_spec(steps, shift));
    fs_.reset();
    int sig_off = 0;
    for (int i = 0; i < steps; ++i) {
      fs_.step(i, x, [&](const std::vector<float>& xi, double sigma) {
        sig_off += sigma != grid[(std::size_t)i] ? 1 : 0;
        const float t = genai::magi2::model_t(sigma);
        std::vector<float> v(xi.size());
        for (std::size_t j = 0; j < xi.size(); ++j) {
          v[j] = xi[j] * (0.6f + 0.4f * t) - 0.25f * std::tanh(xi[j]) +
                 0.05f * std::cos(3.0f * xi[j] + t);
        }
        return v;
      });
    }
    const double d = rel(x, ref);
    std::printf("[magi2] sampler %s: grid %d off, timesteps %d off, "
                "sigmas handed %d off, trajectory %.2e\n", tag.c_str(),
                grid_off, t_off, sig_off, d);
    EXPECT_TRUE(grid_off == 0 && t_off == 0 && sig_off == 0 && d < 1e-5);
  }
}

// THE PREVIEW LOOP against tools/dump_magi2_golden.py `loop`
// (VPIPE_MAGI2_LOOP_GOLDEN), over a TOY velocity field in place of the
// DiT -- a random DiT's trajectory is chaotic, so the loop's plumbing is
// held exactly apart from the DiT's arithmetic: the noise drawn video
// then audio from torch's CPU generator at the seed, the conditional and
// the negative prompt's passes in one batch (the picture on both), uncond
// + g (cond - uncond) at video 5 / audio 7, a UniPC each over the shift-7
// grid, the field told float32(int64(sigma * 1000)) / 1000. The toy reads
// the latent, the timestep, the text rows' mean and the picture's.
TEST(magi2, the_preview_loop_runs_as_the_release)
{
  const char* g = std::getenv("VPIPE_MAGI2_LOOP_GOLDEN");
  if (g == nullptr) { return; }
  using Sample = genai::MetalMagi2Dit::Sample;
  for (const char* nm : {"t2v", "i2v"}) {
    const fs::path d = fs::path(g) / nm;
    const FlexData meta = read_json(d / "meta.json");
    auto mo = meta.as_object();
    const int text_c = (int)mo.at("text_c").as_int(0);
    const auto cond = read_f32(d / "cond.bin");
    const auto neg = read_f32(d / "neg.bin");
    std::vector<float> img, spec;
    genai::magi2::PreviewRequest r;
    r.T = (int)mo.at("T").as_int(0);
    r.h = (int)mo.at("H").as_int(0);
    r.w = (int)mo.at("W").as_int(0);
    r.audio_len = (int)mo.at("audio").as_int(0);
    r.steps = (int)mo.at("steps").as_int(0);
    r.shift = mo.at("shift").as_real(0);
    r.video_guidance = mo.at("gv").as_real(0);
    r.audio_guidance = mo.at("ga").as_real(0);
    r.seed = (std::uint64_t)mo.at("seed").as_int(0);
    r.cond = cond.data();
    r.cond_rows = (int)(cond.size() / (std::size_t)text_c);
    r.neg = neg.data();
    r.neg_rows = (int)(neg.size() / (std::size_t)text_c);
    if (mo.at("image").as_bool(false)) {
      img = read_f32(d / "image0.bin");
      spec = read_f32(d / "special0.bin");
      genai::MetalMagi2Dit::Image im;
      im.latent = img.data();
      im.h = 4;
      im.w = 6;
      im.special = spec.data();
      r.images.push_back(im);
    }
    int batches = 0, pairs = 0;
    auto toy = [&](const std::vector<const Sample*>& b,
                   std::vector<std::vector<float>>* vv,
                   std::vector<std::vector<float>>* va, std::string*) {
      ++batches;
      pairs += b.size() == 2 ? 1 : 0;
      vv->assign(b.size(), {});
      va->assign(b.size(), {});
      for (std::size_t k = 0; k < b.size(); ++k) {
        const Sample& sm = *b[k];
        double tm = 0.0;
        const std::size_t nt = (std::size_t)sm.text_len * text_c;
        for (std::size_t i = 0; i < nt; ++i) { tm += sm.text[i]; }
        const float m = (float)(tm / (double)nt);
        float im = 0.0f;
        if (!sm.images.empty()) {
          double s2 = 0.0;
          const std::size_t ni = (std::size_t)48 * sm.images[0].h *
                                 sm.images[0].w;
          for (std::size_t i = 0; i < ni; ++i) {
            s2 += sm.images[0].latent[i];
          }
          im = (float)(s2 / (double)ni);
        }
        auto field = [&](const float* x, std::size_t n, bool video) {
          std::vector<float> v(n);
          for (std::size_t i = 0; i < n; ++i) {
            float y = x[i] * (0.6f + 0.4f * sm.t) - 0.25f * std::tanh(x[i]) +
                      0.05f * std::cos(3.0f * x[i] + sm.t);
            y = y + 0.1f * m;
            if (video && !sm.images.empty()) { y = y + 0.02f * im; }
            v[i] = y;
          }
          return v;
        };
        (*vv)[k] = field(sm.video, (std::size_t)48 * sm.T * sm.H * sm.W,
                         true);
        (*va)[k] = field(sm.audio, (std::size_t)sm.audio_len * 64, false);
      }
      return true;
    };
    std::vector<float> v, a;
    std::string err;
    ASSERT_TRUE(genai::magi2::run_preview(toy, 48, 64, r, &v, &a, &err));
    const double dv = rel(v, read_f32(d / "video.bin"));
    const double da = rel(a, read_f32(d / "audio.bin"));
    std::printf("[magi2] loop %s: %d steps, %d batches (%d with the "
                "negative), video %.2e audio %.2e\n", nm, r.steps, batches,
                pairs, dv, da);
    EXPECT_TRUE(batches == r.steps && pairs == r.steps && dv < 1e-5 &&
                da < 1e-5);
  }
}

// A LIVE PREVIEW IS THE STEP'S CLEAN ESTIMATE, BUILT ONLY WHEN ASKED.
// A toy velocity that points every sample at one target c from wherever
// it is -- v = (x - c) / sigma at the step's sigma -- has c as its clean
// estimate at every step: what preview() is handed is x - sigma v. Asked
// on steps 2 and 4 of 4 it is built twice, and the clip it rides along
// is the one made without it, to the bit.
TEST(magi2, a_preview_is_the_steps_clean_estimate_when_asked)
{
  using Sample = genai::MetalMagi2Dit::Sample;
  genai::magi2::PreviewRequest r;
  r.T = 2;
  r.h = 3;
  r.w = 4;
  r.steps = 4;
  r.video_guidance = 1.0;
  r.audio_guidance = 1.0;
  r.seed = 5;
  const std::vector<float> text(8 * 2, 0.5f);
  r.cond = text.data();
  r.cond_rows = 2;
  const std::size_t n = (std::size_t)48 * r.T * r.h * r.w;
  std::vector<float> c(n);
  for (std::size_t i = 0; i < n; ++i) {
    c[i] = 0.3f * std::sin(0.7f * (float)i);
  }
  const auto sig = genai::magi2::sigma_grid(r.steps, r.shift);
  auto toy = [&](const std::vector<const Sample*>& b,
                 std::vector<std::vector<float>>* vv,
                 std::vector<std::vector<float>>* va, std::string*) {
    vv->assign(b.size(), {});
    va->assign(b.size(), {});
    for (std::size_t k = 0; k < b.size(); ++k) {
      const float s = (float)sig[(std::size_t)b[k]->step];
      std::vector<float>& v = (*vv)[k];
      v.resize(n);
      for (std::size_t i = 0; i < n; ++i) {
        v[i] = (b[k]->video[i] - c[i]) / s;
      }
    }
    return true;
  };
  std::vector<float> plain, a;
  std::string err;
  ASSERT_TRUE(genai::magi2::run_preview(toy, 48, 64, r, &plain, &a, &err));
  std::vector<int> asked, built;
  double worst = 0.0;
  r.preview_wanted = [&](int s, int total) {
    EXPECT_TRUE(total == 4);
    asked.push_back(s);
    return s % 2 == 0;
  };
  r.preview = [&](int s, int, const std::vector<float>& x0) {
    built.push_back(s);
    EXPECT_TRUE(x0.size() == n);
    for (std::size_t i = 0; i < n && i < x0.size(); ++i) {
      worst = std::max(worst, (double)std::fabs(x0[i] - c[i]));
    }
  };
  std::vector<float> seen;
  ASSERT_TRUE(genai::magi2::run_preview(toy, 48, 64, r, &seen, &a, &err));
  std::printf("[magi2] preview asked on steps %zu, built on %zu; worst "
              "|x0 - c| %.2e\n", asked.size(), built.size(), worst);
  EXPECT_TRUE((asked == std::vector<int>{1, 2, 3, 4}));
  EXPECT_TRUE((built == std::vector<int>{2, 4}));
  EXPECT_TRUE(worst < 1e-5);
  EXPECT_TRUE(seen == plain);

  // GUIDED: the preview is built from the GUIDED velocity, not the
  // conditional one. The condition's rows aim the field at c, the
  // negative's at c2; at guidance 5 only the guided velocity's estimate
  // is c2 + 5 (c - c2) (a conditional one would read c).
  std::vector<float> c2(n);
  for (std::size_t i = 0; i < n; ++i) {
    c2[i] = 0.2f * std::cos(0.3f * (float)i);
  }
  const std::vector<float> negt(8 * 2, -0.5f);
  r.neg = negt.data();
  r.neg_rows = 2;
  r.video_guidance = 5.0;
  auto toy2 = [&](const std::vector<const Sample*>& b,
                  std::vector<std::vector<float>>* vv,
                  std::vector<std::vector<float>>* va, std::string*) {
    vv->assign(b.size(), {});
    va->assign(b.size(), {});
    for (std::size_t k = 0; k < b.size(); ++k) {
      const float s = (float)sig[(std::size_t)b[k]->step];
      const std::vector<float>& to = b[k]->text == r.neg ? c2 : c;
      std::vector<float>& v = (*vv)[k];
      v.resize(n);
      for (std::size_t i = 0; i < n; ++i) {
        v[i] = (b[k]->video[i] - to[i]) / s;
      }
    }
    return true;
  };
  double gworst = 0.0, cworst = 0.0;
  int gbuilt = 0;
  r.preview_wanted = [&](int, int) { return true; };
  r.preview = [&](int, int, const std::vector<float>& x0) {
    ++gbuilt;
    for (std::size_t i = 0; i < n && i < x0.size(); ++i) {
      const float want = c2[i] + 5.0f * (c[i] - c2[i]);
      gworst = std::max(gworst, (double)std::fabs(x0[i] - want));
      cworst = std::max(cworst, (double)std::fabs(x0[i] - c[i]));
    }
  };
  ASSERT_TRUE(genai::magi2::run_preview(toy2, 48, 64, r, &seen, &a, &err));
  std::printf("[magi2] guided preview: worst |x0 - (c2 + 5(c - c2))| "
              "%.2e, |x0 - c| %.2e\n", gworst, cworst);
  EXPECT_TRUE(gbuilt == 4);
  EXPECT_TRUE(gworst < 1e-4);
  EXPECT_TRUE(cworst > 0.1);
}

// THE BASE PASS'S LAST STEP IS ASKED AS THE WHOLE COUNT'S: a refine's
// steps after it would otherwise keep "the last step always renders"
// from ever firing for the base (100 steps, a preview every 3, a refine
// after: step 99 the last shown through the whole refine).
TEST(magi2, the_base_pass_last_preview_is_asked_as_the_last)
{
  using genai::magi2::preview_step_asked;
  EXPECT_TRUE(preview_step_asked(1, 100, 117) == 1);
  EXPECT_TRUE(preview_step_asked(99, 100, 117) == 99);
  EXPECT_TRUE(preview_step_asked(100, 100, 117) == 117);
  // no refine: the same as asked
  EXPECT_TRUE(preview_step_asked(20, 20, 20) == 20);
  EXPECT_TRUE(preview_step_asked(7, 20, 20) == 7);
}

// THE PLAN BOOKS WHAT THE DiT HOLDS. resident_bytes() -- every weight
// buffer -- equals trunk_bytes() (asked before a load, off the headers)
// plus the held experts plus the two slots; and a batch's forward
// allocates no more than scratch_bytes() books for it. The small golden,
// experts held and streamed.
TEST(magi2, the_plan_books_what_the_dit_holds)
{
  const char* g = std::getenv("VPIPE_MAGI2_GOLDEN");
  if (g == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  auto ws = genai::WeightSet::open(g, nullptr);
  ASSERT_TRUE(ws != nullptr);
  genai::MetalMagi2Dit::Config cfg;
  std::string err;
  ASSERT_TRUE(genai::MetalMagi2Dit::config_from_weights(*ws, &cfg, &err));
  const std::size_t trunk = genai::MetalMagi2Dit::trunk_bytes(*ws, cfg);
  Case cs[2];
  ASSERT_TRUE(load_case(fs::path(g) / "t2v", &cs[0]));
  ASSERT_TRUE(load_case(fs::path(g) / "i2v", &cs[1]));
  std::vector<genai::MetalMagi2Dit::Sample> smp{sample_of(cs[0], cfg),
                                                sample_of(cs[1], cfg)};
  for (int resident : {-1, 0}) {
    cfg.resident_moe = resident;
    auto m = genai::MetalMagi2Dit::load(ws, mc, cfg, &err);
    ASSERT_TRUE(m != nullptr);
    const std::size_t ex = m->expert_layer_bytes();
    const std::size_t want =
        trunk + (std::size_t)m->moe_held() * ex +
        (m->moe_streamed() > 0 ? 2 * ex : 0);
    const std::size_t held = m->resident_bytes();
    // The scratch for the batch: its longest sample's tokens and its
    // largest input.
    int n = 0, inputs = 0;
    for (const auto& sm : smp) {
      const auto L = genai::MetalMagi2Dit::layout(sm, std::vector<float>(
          (std::size_t)cfg.head_dim / 8, 1.0f));
      n = std::max(n, L.n);
      int in = cfg.video_c * sm.T * sm.H * sm.W +
               cfg.audio_c * sm.audio_len +
               cfg.text_c * (sm.text_len + (int)sm.images.size());
      for (const auto& im : sm.images) { in += cfg.video_c * im.h * im.w; }
      inputs = std::max(inputs, in);
    }
    const std::size_t booked =
        genai::MetalMagi2Dit::scratch_bytes(cfg, n, 2, inputs);
    m->release_scratch();
    std::vector<std::vector<float>> vv, va;
    bool ok = false;
    const std::size_t grew = device_peak_of_(mc, [&] {
      ok = m->forward(
          std::vector<const genai::MetalMagi2Dit::Sample*>{&smp[0], &smp[1]},
          &vv, &va, &err);
    });
    ASSERT_TRUE(ok);
    std::printf("[magi2] experts %s: held %zu B against %zu planned; a "
                "batch of 2 (%d tokens) allocated %.2f MB, booked %.2f MB\n",
                resident == 0 ? "streamed" : "held", held, want, n,
                grew / 1048576.0, booked / 1048576.0);
    EXPECT_TRUE(held <= want && want - held <= want / 50);
    EXPECT_TRUE(grew <= booked);
  }
}

// THE RELEASE'S ROOT IS MAGI-2's, to every registry that is asked: the
// video family (generate-video), the VAE family (vae-decode and
// audio-vae-decode, each at its own path), and nothing else claims it.
// The plan's figures off the headers: the DiT's floor is its trunk and
// two slots; the turbo decoder's claim books what it holds.
TEST(magi2, the_release_root_is_claimed_as_magi2)
{
  const char* m = std::getenv("VPIPE_MAGI2_TEST_MODEL_PATH");
  if (m == nullptr) { return; }
  const std::string root = fs::path(m).parent_path().string();
  genai::magi2::Layout l;
  ASSERT_TRUE(genai::magi2::resolve_layout(root, &l));
  EXPECT_TRUE(!l.refiner.empty() && !l.wan_vae.empty());
  auto* vf = genai::VideoModelRegistry::get().claim_for(nullptr, root, "");
  ASSERT_TRUE(vf != nullptr);
  EXPECT_TRUE(vf->tag() == "magi2");
  EXPECT_TRUE(vf->align_frames(root, 121) == 121 &&
              vf->align_frames(root, 122) == 125);
  auto* af = genai::VaeModelRegistry::get().claim_for(nullptr, root, root,
                                                      "");
  ASSERT_TRUE(af != nullptr);
  EXPECT_TRUE(af->tag() == "magi2");
  // The turbo decoder by the FILE it opens -- its claim, its weight set
  // and its release one name.
  const std::string turbo_file =
      (fs::path(l.turbo) / "checkpoint.ckpt").string();
  EXPECT_TRUE(af->vae_path(root, genai::VaeModelFamily::kRoleVideo) ==
                  turbo_file &&
              af->vae_path(root, genai::VaeModelFamily::kRoleAudio) ==
                  l.audio);
  // Its parts are not roots.
  EXPECT_TRUE(!genai::magi2::is_root(l.preview) &&
              !genai::magi2::is_root(l.text_encoder));
  genai::magi2::DitPlan p;
  ASSERT_TRUE(genai::magi2::dit_plan(l.preview, &p));
  const auto h = vf->declare_holdings(root);
  ASSERT_TRUE(h.size() == 1);
  std::printf("[magi2] DiT: trunk %.2f GB, %d MoE layers of %.2f GB; "
              "floor %.2f GB, whole %.2f GB; 540p scratch %.2f GB\n",
              p.trunk() / 1e9, p.moe_layers, p.expert_layer / 1e9,
              h[0].floor / 1e9, h[0].preload / 1e9,
              genai::magi2::denoise_scratch_bytes(p, 896, 512, 125) / 1e9);
  EXPECT_TRUE(p.moe_layers == 36 &&
              h[0].floor == p.trunk() + 2 * p.expert_layer);
  std::size_t tw = 0, ts = 0;
  ASSERT_TRUE(genai::MetalMagi2Turbo::plan(l.turbo, 32, 32, 56, &tw, &ts));
  std::printf("[magi2] turbo decoder: %.1f MB held, a 540p clip's decode "
              "%.2f GB\n", tw / 1048576.0, ts / 1e9);
  // Each codec held at what it keeps, under the name it opens -- and the
  // claims say so: the decoder's file, the audio decoder's directory (a
  // 4.85 GB file of the whole Stable Audio Open), the Wan2.2 encoder half.
  auto one = [&](std::string_view role) {
    const auto hs = af->declare_holdings(root, role);
    return hs.size() == 1 ? hs[0] : StageHolding{};
  };
  const StageHolding hv = one(genai::VaeModelFamily::kRoleVideo);
  const StageHolding ha = one(genai::VaeModelFamily::kRoleAudio);
  const StageHolding he = one(genai::VaeModelFamily::kRoleVideoEncode);
  std::printf("[magi2] holdings: turbo %.1f MB, audio %.1f MB (of %.2f GB "
              "on disk), picture encoder %.1f MB (of %.2f GB)\n",
              hv.preload / 1048576.0, ha.preload / 1048576.0,
              model_memory::dir_weights_bytes(l.audio) / 1e9,
              he.preload / 1048576.0,
              model_memory::dir_weights_bytes(l.wan_vae) / 1e9);
  EXPECT_TRUE(hv.source == turbo_file && hv.preload == tw);
  EXPECT_TRUE(ha.source == l.audio && ha.preload > 0 &&
              ha.preload * 4 < model_memory::dir_weights_bytes(l.audio));
  EXPECT_TRUE(he.source == l.wan_vae && he.preload > 0 &&
              he.preload < model_memory::dir_weights_bytes(l.wan_vae));
  const auto vc = af->declare_resources(root, root);
  ASSERT_TRUE(vc.size() == 1);
  EXPECT_TRUE(vc[0].key == turbo_file &&
              bag::integer(vc[0].extra, model_memory::kClaimHeldBytes, 0) ==
                  (std::int64_t)tw);
  // ...and an audio claim carries its holding through the shared rule.
  std::vector<ResourceClaim> ac = model_memory::weight_claims({l.audio});
  model_memory::claims_at_holdings(&ac, {ha});
  EXPECT_TRUE(ac.size() == 1 &&
              bag::integer(ac[0].extra, model_memory::kClaimHeldBytes, 0) ==
                  (std::int64_t)ha.preload);
}

// IMAGE-TO-VIDEO'S PICTURE against tools/dump_magi2_golden.py `wan22`
// (VPIPE_MAGI2_WAN22_GOLDEN, with VPIPE_MAGI2_TEST_MODEL_PATH): the Wan2.2
// VAE's encoder on one frame, here as a 2D network on the host, against
// the release's 3D path restated (causal 3x3x3 convs over a padded frame,
// AvgDown3D's zero frame, the first chunk's rules) -- a picture on the
// 32-pixel grid, and one off it floored by PIL's LANCZOS. Both in f32, so
// the bar is f32 summation order.
TEST(magi2, the_picture_encodes_as_the_release)
{
  const char* g = std::getenv("VPIPE_MAGI2_WAN22_GOLDEN");
  const char* m = std::getenv("VPIPE_MAGI2_TEST_MODEL_PATH");
  if (g == nullptr || m == nullptr) { return; }
  const std::string root = fs::path(m).parent_path().string();
  genai::magi2::Layout l;
  ASSERT_TRUE(genai::magi2::resolve_layout(root, &l));
  auto* af = genai::VaeModelRegistry::get().claim_for(nullptr, root, root,
                                                      "");
  ASSERT_TRUE(af != nullptr);
  EXPECT_TRUE(af->vae_path(root,
                           genai::VaeModelFamily::kRoleVideoEncode) ==
              l.wan_vae);
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  std::string err;
  auto pws = genai::WeightSet::open(l.wan_vae, nullptr);
  ASSERT_TRUE(pws != nullptr);
  auto enc = genai::Magi2ImageEncoder::load(pws, mc, &err);
  if (!enc) { std::printf("[magi2] %s\n", err.c_str()); }
  ASSERT_TRUE(enc != nullptr);
  // The plan's figure for it, off the headers, is what it holds.
  const std::size_t held = genai::Magi2ImageEncoder::held_bytes(pws->src());
  std::printf("[magi2] the picture encoder holds %zu B, booked %zu B\n",
              enc->weight_bytes(), held);
  EXPECT_TRUE(held == enc->weight_bytes());
  const FlexData meta = read_json(fs::path(g) / "meta.json");
  const FlexData cases = meta.as_object().at("cases");
  for (const FlexData& cs : cases.as_array()) {
    auto co = cs.as_object();
    const std::string nm(co.at("name").as_string());
    const int H = (int)co.at("H").as_int(0), W = (int)co.at("W").as_int(0);
    const auto in = read_f32(fs::path(g) / nm / "input.bin");
    const auto ref = read_f32(fs::path(g) / nm / "latent.bin");
    std::vector<float> z;
    int h = 0, w = 0;
    const auto t0 = std::chrono::steady_clock::now();
    bool ok = false;
    const std::size_t grew = host_peak_of_([&] {
      ok = enc->encode(in.data(), H, W, &z, &h, &w, &err);
    });
    ASSERT_TRUE(ok);
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0).count();
    const double d = rel(z, ref);
    const std::size_t booked = genai::Magi2ImageEncoder::working_bytes(H, W);
    std::printf("[magi2] picture %s %dx%d -> [48, %d, %d]: %.2e from the "
                "release's (%.0f ms; weights %.1f MB; the host's heap grew "
                "%.1f MB, booked %.1f MB)\n", nm.c_str(), H, W, h, w, d, ms,
                enc->weight_bytes() / 1048576.0, grew / 1048576.0,
                booked / 1048576.0);
    EXPECT_TRUE(h == (int)co.at("h").as_int(0) &&
                w == (int)co.at("w").as_int(0) && d < 1e-4);
    EXPECT_TRUE(grew <= booked);
  }
}

// ---- the refiner ------------------------------------------------------------

namespace {

// Each case of a refiner golden: the velocity against the reference's
// fp32 within `slack` of its own bf16's distance. And THE WINDOW MATTERS
// there: the same model with a radius covering the whole grid (dense
// attention) misses the reference by more than the bar.
bool
check_refiner_cases(genai::MetalMagi2Refiner::Config cfg,
                    const std::shared_ptr<genai::WeightSet>& ws,
                    metal_compute::MetalCompute* mc, const fs::path& g,
                    const std::vector<std::string>& names, double slack)
{
  bool ok = true;
  for (const std::string& nm : names) {
    const fs::path d = g / nm;
    const FlexData meta = read_json(d / "meta.json");
    if (!meta.is_object()) {
      std::printf("[magi2] refiner %s: no meta.json\n", nm.c_str());
      return false;
    }
    auto o = meta.as_object();
    const FlexData blk = o.at("block");
    const FlexData rad = o.at("radius");
    for (int a = 0; a < 3; ++a) {
      cfg.block[a] = (int)blk.as_array()[(std::size_t)a].as_int(0);
      cfg.radius[a] = (int)rad.as_array()[(std::size_t)a].as_int(0);
    }
    const std::vector<float> video = read_f32(d / "video.bin");
    const std::vector<float> text = read_f32(d / "text.bin");
    const std::vector<float> v32 = read_f32(d / "vel_fp32.bin");
    genai::MetalMagi2Refiner::Sample s;
    s.T = (int)o.at("T").as_int(0);
    s.H = (int)o.at("H").as_int(0);
    s.W = (int)o.at("W").as_int(0);
    s.video = video.data();
    s.text_len = (int)o.at("text").as_int(0);
    s.text = text.data();
    const double bar = o.at("bar").as_real(0.0);
    double r[2] = {0.0, 0.0};
    for (int dense = 0; dense < 2; ++dense) {
      genai::MetalMagi2Refiner::Config c2 = cfg;
      if (dense != 0) {
        c2.radius[0] = c2.radius[1] = c2.radius[2] = 1 << 20;
      }
      std::string err;
      auto m = genai::MetalMagi2Refiner::load(ws, mc, c2, &err);
      if (!m) {
        std::printf("[magi2] refiner: %s\n", err.c_str());
        return false;
      }
      if (dense == 0) {
        // THE M5 ROUTES ENGAGE where the GPU has matrix cores, unless an
        // A/B knob turned them off -- else the golden holds the steel ones.
        auto knob = [](const char* nm) {
          const char* e = std::getenv(nm);
          return e != nullptr && e[0] != '\0' && e[0] != '0';
        };
        const bool mc5 = mc->supports_matrix_cores();
        std::printf("[magi2] refiner %s on %s GEMMs, %s window attention\n",
                    nm.c_str(), m->uses_mma() ? "matmul2d" : "steel",
                    m->uses_nax_attention() ? "matrix-core" : "steel");
        if (m->uses_mma() !=
                (mc5 && !knob("VPIPE_MAGI2_NO_MMA2")) ||
            m->uses_nax_attention() !=
                (mc5 && !knob("VPIPE_MAGI2_NO_NAX_ATTN"))) {
          std::printf("[magi2] refiner: the routes are not the GPU's\n");
          return false;
        }
      }
      std::vector<float> v;
      if (!m->forward(s, &v, &err)) {
        std::printf("[magi2] refiner %s: %s\n", nm.c_str(), err.c_str());
        return false;
      }
      r[dense] = rel(v, v32);
    }
    const bool pass = r[0] <= slack * bar && r[1] > slack * bar;
    std::printf("[magi2] refiner %s: %.5f from fp32 (ref bf16 %.5f), "
                "dense %.5f %s\n",
                nm.c_str(), r[0], bar, r[1], pass ? "ok" : "FAIL");
    ok = ok && pass;
  }
  return ok;
}

}  // namespace

TEST(magi2, refiner_matches_reference)
{
  const char* g = std::getenv("VPIPE_MAGI2_REFINER_GOLDEN");
  if (g == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  auto ws = genai::WeightSet::open(g, nullptr);
  ASSERT_TRUE(ws != nullptr);
  genai::MetalMagi2Refiner::Config cfg;
  std::string err;
  const bool cfg_ok =
      genai::MetalMagi2Refiner::config_from_weights(*ws, &cfg, &err);
  if (!cfg_ok) { std::printf("[magi2] %s\n", err.c_str()); }
  ASSERT_TRUE(cfg_ok);
  EXPECT_TRUE(check_refiner_cases(cfg, ws, mc, g,
                                  {"smallblocks", "release_blocks"}, 1.5));
}

// THE RELEASE'S REFINER, a subset of its layers (the golden's).
TEST(magi2, refiner_matches_reference_on_the_release)
{
  const char* g = std::getenv("VPIPE_MAGI2_REFINER_REAL_GOLDEN");
  const char* dir = std::getenv("VPIPE_MAGI2_REFINER_PATH");
  if (g == nullptr || dir == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  const FlexData meta = read_json(fs::path(g) / "real" / "meta.json");
  ASSERT_TRUE(meta.is_object());
  std::vector<int> layers;
  const FlexData lf = meta.as_object().at("layers");
  for (const FlexData& v : lf.as_array()) {
    layers.push_back((int)v.as_int(0));
  }
  auto ws = genai::WeightSet::open(dir, nullptr);
  ASSERT_TRUE(ws != nullptr);
  genai::MetalMagi2Refiner::Config cfg;
  std::string err;
  const bool cfg_ok =
      genai::MetalMagi2Refiner::config_from_weights(*ws, &cfg, &err, layers);
  if (!cfg_ok) { std::printf("[magi2] %s\n", err.c_str()); }
  ASSERT_TRUE(cfg_ok);
  EXPECT_TRUE(cfg.n_q == 32 && cfg.n_kv == 8 && cfg.mlp_inter == 10920);
  EXPECT_TRUE(check_refiner_cases(cfg, ws, mc, g, {"real"}, 1.5));
}

// THE REFINER'S SAMPLING, over a toy field: the ZeroSNR signal scale to
// the bit, torch's trilinear upsample, the re-noise from the seed's draw,
// and UniPC over 5 steps at shift 5 with guidance 2 (cond then the
// negative, a forward each).
TEST(magi2, the_refine_loop_runs_as_the_release)
{
  const char* g = std::getenv("VPIPE_MAGI2_REFINE_GOLDEN");
  if (g == nullptr) { return; }
  const fs::path d(g);
  const FlexData meta = read_json(d / "meta.json");
  ASSERT_TRUE(meta.is_object());
  auto mo = meta.as_object();
  const float s = genai::magi2::refine_signal_scale();
  std::uint32_t bits = 0;
  std::memcpy(&bits, &s, 4);
  std::printf("[magi2] refine signal scale %.9f (bits %u, release's %lld)\n",
              s, bits, (long long)mo.at("signal_scale_bits").as_int(0));
  EXPECT_TRUE((long long)bits == mo.at("signal_scale_bits").as_int(-1));

  const int T = (int)mo.at("T").as_int(0), h = (int)mo.at("h").as_int(0);
  const int w = (int)mo.at("w").as_int(0), H = (int)mo.at("H").as_int(0);
  const int W = (int)mo.at("W").as_int(0);
  const std::vector<float> lat = read_f32(d / "latent.bin");
  const std::vector<float> up = genai::magi2::upsample_trilinear(
      lat.data(), 48, T, h, w, 2 * T - 1, H, W);
  const double du = rel(up, read_f32(d / "up.bin"));
  std::printf("[magi2] refine upsample %.2e from torch's\n", du);
  EXPECT_TRUE(du < 1e-6);

  const std::vector<float> cond = read_f32(d / "cond.bin");
  const std::vector<float> neg = read_f32(d / "neg.bin");
  const int text_c = (int)mo.at("text_c").as_int(0);
  genai::magi2::RefineRequest r;
  r.T = T; r.h = h; r.w = w; r.latent = lat.data(); r.H = H; r.W = W;
  r.steps = (int)mo.at("steps").as_int(0);
  r.shift = mo.at("shift").as_real(0.0);
  r.guidance = mo.at("guidance").as_real(0.0);
  r.seed = (std::uint64_t)mo.at("seed").as_int(0);
  r.cond = cond.data();
  r.cond_rows = (int)mo.at("cond").as_int(0);
  r.neg = neg.data();
  r.neg_rows = (int)mo.at("neg").as_int(0);
  int calls = 0;
  auto toy = [&](const genai::MetalMagi2Refiner::Sample& sm,
                 std::vector<float>* v, std::string*) {
    ++calls;
    double tm = 0.0;
    const std::size_t nt = (std::size_t)sm.text_len * text_c;
    for (std::size_t i = 0; i < nt; ++i) { tm += sm.text[i]; }
    const float m = (float)(tm / (double)nt);
    const std::size_t n = (std::size_t)48 * sm.T * sm.H * sm.W;
    v->assign(n, 0.0f);
    for (std::size_t i = 0; i < n; ++i) {
      const float x = sm.video[i];
      float y = x * 0.6f - 0.25f * std::tanh(x) + 0.05f * std::cos(3.0f * x);
      (*v)[i] = y + 0.1f * m;
    }
    return true;
  };
  std::vector<float> v;
  std::string err;
  ASSERT_TRUE(genai::magi2::run_refine(toy, 48, r, &v, &err));
  const double dv = rel(v, read_f32(d / "video.bin"));
  std::printf("[magi2] refine loop: %d forwards, video %.2e\n", calls, dv);
  EXPECT_TRUE(calls == 2 * r.steps && dv < 1e-5);
}

// THE PLAN BOOKS WHAT THE REFINER HOLDS: resident_bytes() equals
// weight_bytes() (off the headers, before a load), and a forward
// allocates no more than scratch_bytes() books -- at the golden's
// geometry, on whichever attention this box runs (the plan's figure, at
// the matrix-core tile, is the larger).
TEST(magi2, the_plan_books_what_the_refiner_holds)
{
  const char* g = std::getenv("VPIPE_MAGI2_REFINER_GOLDEN");
  if (g == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  auto ws = genai::WeightSet::open(g, nullptr);
  ASSERT_TRUE(ws != nullptr);
  genai::MetalMagi2Refiner::Config cfg;
  ASSERT_TRUE(genai::MetalMagi2Refiner::config_from_weights(*ws, &cfg,
                                                            nullptr));
  const std::size_t planned = genai::MetalMagi2Refiner::weight_bytes(*ws,
                                                                     cfg);
  std::string err;
  auto m = genai::MetalMagi2Refiner::load(ws, mc, cfg, &err);
  ASSERT_TRUE(m != nullptr);
  std::printf("[magi2] refiner holds %zu bytes, planned %zu\n",
              (std::size_t)m->resident_bytes(), planned);
  EXPECT_TRUE(m->resident_bytes() == planned);

  const fs::path d = fs::path(g) / "release_blocks";
  const FlexData meta = read_json(d / "meta.json");
  ASSERT_TRUE(meta.is_object());
  auto o = meta.as_object();
  const std::vector<float> video = read_f32(d / "video.bin");
  const std::vector<float> text = read_f32(d / "text.bin");
  genai::MetalMagi2Refiner::Sample s;
  s.T = (int)o.at("T").as_int(0);
  s.H = (int)o.at("H").as_int(0);
  s.W = (int)o.at("W").as_int(0);
  s.video = video.data();
  s.text_len = (int)o.at("text").as_int(0);
  s.text = text.data();
  std::vector<float> v;
  bool ok = false;
  const std::size_t grew = device_peak_of_(mc, [&] {
    ok = m->forward(s, &v, &err);
  });
  ASSERT_TRUE(ok);
  const std::size_t booked = genai::MetalMagi2Refiner::scratch_bytes(
      cfg, s.T, s.H, s.W, s.text_len, m->uses_nax_attention());
  const std::size_t plan = genai::MetalMagi2Refiner::scratch_bytes(
      cfg, s.T, s.H, s.W, s.text_len, true);
  std::printf("[magi2] refiner forward allocated %.2f MB, booked %.2f MB "
              "(the plan's %.2f)\n", grew / 1048576.0, booked / 1048576.0,
              plan / 1048576.0);
  EXPECT_TRUE(grew <= booked && booked <= plan);
  m->release_scratch();
}

// The turbo decoder's working set at the release's two clip geometries --
// the 540p preview and the 1080p refine -- off its config alone.
TEST(magi2, the_turbo_decoder_plans_both_presets)
{
  const char* dir = std::getenv("VPIPE_MAGI2_TURBO_DIR");
  if (dir == nullptr) { return; }
  struct G { int T, h, w; const char* name; };
  for (const G& g : {G{32, 32, 56, "540p preview"},
                     G{63, 68, 120, "1080p refine"}}) {
    std::size_t wb = 0, sb = 0;
    ASSERT_TRUE(genai::MetalMagi2Turbo::plan(dir, g.T, g.h, g.w, &wb, &sb));
    std::printf("[magi2] turbo decode of the %s (%d x %d x %d latents): "
                "weights %.1f MB, working set %.1f MB\n", g.name, g.T, g.h,
                g.w, wb / 1048576.0, sb / 1048576.0);
    EXPECT_TRUE(sb > 0);
  }
}

// THE 64-BIT ADD (magi2_add64): the turbo decoder's residual add past
// 2^32 elements, a 64-bit count over rows of `row` -- here several rows
// and a ragged last one, against the 32-bit add's sums, element by
// element. (Past 2^32 itself: the whole 2560 x 1440 decode, which runs
// it, against its tiled twin -- a bench, not here.)
TEST(magi2, the_64_bit_add_is_the_32_bit_one)
{
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  metal_compute::ComputeLibrary lib = mc->load_library("magi2_bf16");
  metal_compute::ComputeFunction a32 = lib.function("magi2_add");
  metal_compute::ComputeFunction a64 = lib.function("magi2_add64");
  ASSERT_TRUE(a32.valid() && a64.valid());
  const unsigned row = 1u << 12;
  const std::uint64_t n = 5ull * row + 37;
  SharedBuffer a = mc->make_shared_buffer(n * 2);
  SharedBuffer b = mc->make_shared_buffer(n * 2);
  SharedBuffer y32 = mc->make_shared_buffer(n * 2);
  SharedBuffer y64 = mc->make_shared_buffer((n + row) * 2);
  auto* pa = (std::uint16_t*)a.contents();
  auto* pb = (std::uint16_t*)b.contents();
  std::uint32_t st = 99;
  for (std::uint64_t i = 0; i < n; ++i) {
    st = st * 1664525u + 1013904223u;
    pa[i] = (std::uint16_t)(0x3c00 + (st >> 24));
    pb[i] = (std::uint16_t)(0xbc00 + ((st >> 16) & 0xff));
  }
  // Past n: left as it was (a guard, not written).
  auto* p64 = (std::uint16_t*)y64.contents();
  for (std::uint64_t i = 0; i < n + row; ++i) { p64[i] = 0x7777; }
  metal_compute::CommandStream cs = mc->make_command_stream();
  {
    metal_compute::ComputeEncoder enc = cs.begin_compute();
    enc.set_function(a32);
    enc.set_buffer(0, a); enc.set_buffer(1, b); enc.set_buffer(2, y32);
    enc.set_constant(3, (unsigned)n);
    enc.dispatch({(unsigned)n, 1, 1}, {256, 1, 1});
    enc.set_function(a64);
    enc.set_buffer(0, a); enc.set_buffer(1, b); enc.set_buffer(2, y64);
    enc.set_constant(3, n);
    enc.set_constant(4, row);
    enc.dispatch({row, (unsigned)((n + row - 1) / row), 1}, {256, 1, 1});
  }
  cs.commit().wait();
  const auto* p32 = (const std::uint16_t*)y32.contents();
  std::uint64_t diff = 0, past = 0;
  for (std::uint64_t i = 0; i < n; ++i) { diff += p32[i] != p64[i]; }
  for (std::uint64_t i = n; i < n + row; ++i) { past += p64[i] != 0x7777; }
  EXPECT_TRUE(diff == 0 && past == 0);
}

// ...and PAST 2^32 itself (VPIPE_MAGI2_BIG_ADD=1, ~26 GB: three bf16
// buffers of 2^32 + 37 elements): the last 512 elements, past 2^32 --
// which an index computed in 32 bits leaves unwritten, wrapping onto the
// start -- against the CPU's sums; the start its own sums.
TEST(magi2, the_64_bit_add_adds_past_2_32)
{
  if (std::getenv("VPIPE_MAGI2_BIG_ADD") == nullptr) {
    std::printf("[ SKIP     ] set VPIPE_MAGI2_BIG_ADD=1 (allocates ~26 GB)\n");
    return;
  }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  metal_compute::ComputeLibrary lib = mc->load_library("magi2_bf16");
  metal_compute::ComputeFunction a64 = lib.function("magi2_add64");
  ASSERT_TRUE(a64.valid());
  const unsigned row = 1u << 20;
  const std::uint64_t n = (1ull << 32) + 37;
  SharedBuffer a = mc->make_shared_buffer(n * 2);
  SharedBuffer b = mc->make_shared_buffer(n * 2);
  SharedBuffer y = mc->make_shared_buffer(n * 2);
  ASSERT_TRUE(!a.empty() && !b.empty() && !y.empty());
  auto* pa = (std::uint16_t*)a.contents();
  auto* pb = (std::uint16_t*)b.contents();
  auto* py = (std::uint16_t*)y.contents();
  // 1.0 everywhere in a, 2.0 in b; a distinct pair at the tail. y starts
  // at a sentinel: a wrapped write lands on its first elements.
  std::fill(pa, pa + n, (std::uint16_t)0x3f80);
  std::fill(pb, pb + n, (std::uint16_t)0x4000);
  std::fill(py, py + n, (std::uint16_t)0x7777);
  const std::uint64_t tail = 512;
  for (std::uint64_t i = n - tail; i < n; ++i) {
    pa[i] = (std::uint16_t)(0x4080 + (i & 7));   // 4.0 and up
  }
  metal_compute::CommandStream cs = mc->make_command_stream();
  {
    metal_compute::ComputeEncoder enc = cs.begin_compute();
    enc.set_function(a64);
    // The whole, from 0: the tail past 2^32 at its own index (an index
    // wrapped in 32 bits writes the start instead, leaving the tail at
    // its sentinel).
    enc.set_buffer(0, a);
    enc.set_buffer(1, b);
    enc.set_buffer(2, y);
    enc.set_constant(3, n);
    enc.set_constant(4, row);
    enc.dispatch({row, (unsigned)((n + row - 1) / row), 1}, {256, 1, 1});
  }
  cs.commit().wait();
  auto bf = [](std::uint16_t h) {
    const std::uint32_t u = (std::uint32_t)h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
  };
  std::uint64_t bad = 0;
  for (std::uint64_t i = n - tail; i < n; ++i) {
    bad += bf(py[i]) != bf(pa[i]) + bf(pb[i]);
  }
  // The start: 1 + 2 = 3 (0x4040).
  for (std::uint64_t i = 0; i < tail; ++i) { bad += py[i] != 0x4040; }
  std::printf("[magi2] add64 past 2^32: n %llu, %llu wrong\n",
              (unsigned long long)n, (unsigned long long)bad);
  EXPECT_TRUE(bad == 0);
}

// THE TILED DECODE IS THE WHOLE ONE. Every op of the turbo decoder is
// local, so tiles with a halo of its receptive field (halo_cells(), off
// its structure) decode the whole plane's pixels bit for bit -- and two
// cells short of it they do not, so the figure is the field's. One window
// in time (7 latent frames), 2 x 2 tiles of a 32 x 34 plane -- each tile
// cut on its inner sides (core 16 x 17 + the halo inside the plane).
TEST(magi2, the_tiled_decode_is_the_whole_one)
{
  const char* dir = std::getenv("VPIPE_MAGI2_TURBO_DIR");
  if (dir == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  std::string err;
  auto dec = genai::MetalMagi2Turbo::load(dir, mc, &err);
  if (!dec) { std::printf("[magi2] %s\n", err.c_str()); }
  ASSERT_TRUE(dec != nullptr);
  const int T = 7, h = 32, w = 34;
  std::vector<float> z((std::size_t)48 * T * h * w);
  std::uint32_t st = 12345;
  for (float& v : z) {
    st = st * 1664525u + 1013904223u;
    v = ((float)(st >> 8) / 16777216.0f - 0.5f) * 3.0f;
  }
  const int halo = dec->halo_cells();
  std::printf("[magi2] turbo receptive field %.4f latent cells: halo %d\n",
              dec->receptive_cells(), halo);
  ASSERT_TRUE(halo >= 2 && 16 + halo < h && 17 + halo < w);
  std::vector<float> whole;
  dec->set_tiles(0, 0, -1);
  ASSERT_TRUE(dec->tiling(T, h, w).ny == 1);
  const auto t0 = std::chrono::steady_clock::now();
  ASSERT_TRUE(dec->decode(z.data(), T, h, w, &whole, &err));
  const double secs = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - t0).count();
  std::printf("[magi2] turbo whole decode %d x %d x %d latents: %.2f s\n", T,
              h, w, secs);
  for (int hl : {halo - 2, halo}) {
    std::vector<float> tiled;
    dec->set_tiles(16, 17, hl);
    const auto t = dec->tiling(T, h, w);
    ASSERT_TRUE(t.ny == 2 && t.nx == 2);
    ASSERT_TRUE(dec->decode(z.data(), T, h, w, &tiled, &err));
    std::size_t diff = 0;
    for (std::size_t i = 0; i < whole.size(); ++i) {
      diff += whole[i] != tiled[i] ? 1 : 0;
    }
    std::printf("[magi2] turbo tiles 2x2, halo %d: %zu of %zu values "
                "differ (rel %.2e)\n", hl, diff, whole.size(),
                rel(tiled, whole));
    EXPECT_TRUE(hl == halo ? diff == 0 : diff > 0);
  }
  // A SHORT LAST BAND (VPIPE_MAGI2_TURBO_BAND 7596): the whole decode's
  // 7616-voxel latent stage would end in a band of 20 rows -- the steel
  // tiles' under Gemms' 64-row floor -- where no tile (6944 voxels at
  // most) has one. Started 64 rows from the end instead, the whole is the
  // tiled bit for bit still, and the whole at its own bands.
  {
    ::setenv("VPIPE_MAGI2_TURBO_BAND", "7596", 1);
    std::vector<float> wb, tb;
    dec->set_tiles(0, 0, -1);
    ASSERT_TRUE(dec->decode(z.data(), T, h, w, &wb, &err));
    dec->set_tiles(16, 17, halo);
    ASSERT_TRUE(dec->decode(z.data(), T, h, w, &tb, &err));
    ::unsetenv("VPIPE_MAGI2_TURBO_BAND");
    std::size_t vs_tiled = 0, vs_whole = 0;
    for (std::size_t i = 0; i < whole.size(); ++i) {
      vs_tiled += wb[i] != tb[i] ? 1 : 0;
      vs_whole += wb[i] != whole[i] ? 1 : 0;
    }
    std::printf("[magi2] turbo a short last band: %zu of %zu values off "
                "the tiled, %zu off the whole\n", vs_tiled, whole.size(),
                vs_whole);
    EXPECT_TRUE(vs_tiled == 0 && vs_whole == 0);
  }
  // The tiles' count: a window a tile here (7 latent frames), 4 in all,
  // forward to the total; a stop on the third call -- inside the third
  // tile -- false, stopped, nothing said. Then an empty latent after it:
  // a failure, not a stop.
  {
    dec->set_tiles(16, 17, halo);
    int calls = 0, last = 0, of = 0;
    dec->set_progress([&](int done, int total) {
      ++calls;
      last = done;
      of = total;
      return true;
    });
    std::vector<float> tiled;
    ASSERT_TRUE(dec->decode(z.data(), T, h, w, &tiled, &err));
    EXPECT_TRUE(calls == 4 && last == 4 && of == 4);
    int n = 0;
    dec->set_progress([&](int, int) { return ++n < 3; });
    std::string stop_err;
    EXPECT_TRUE(!dec->decode(z.data(), T, h, w, &tiled, &stop_err) &&
                dec->stopped() && stop_err.empty() && n == 3);
    std::string empty_err;
    EXPECT_TRUE(!dec->decode(z.data(), 0, h, w, &tiled, &empty_err) &&
                !dec->stopped() && !empty_err.empty());
    dec->set_progress({});
  }
  dec->set_tiles(0, 0, -1);
}

// THE REFINE IS IN THE PLAN, off the configs alone: generate-video asked
// for the release's 1080p preset (a 896 x 512 x 125 preview refined to
// 1920 x 1088) claims the refiner's weights, books the latent and the
// decode at the refined clip -- 2T - 1 latents, 249 frames on the larger
// grid, the turbo decoder's tiled working set -- and the denoise at the
// larger of the two stages; asked for none, it claims none of it.
TEST(magi2, the_refine_is_in_the_plan)
{
  const char* m = std::getenv("VPIPE_MAGI2_TEST_MODEL_PATH");
  if (m == nullptr) { return; }
  const std::string root = fs::path(m).parent_path().string();
  genai::magi2::Layout l;
  ASSERT_TRUE(genai::magi2::resolve_layout(root, &l));
  constexpr unsigned kModelCfgPort = 9;   // generate-video's iport 9
  auto bytes_of = [](const std::vector<ResourceClaim>& cs,
                     const std::string& label) {
    std::size_t b = 0;
    for (const ResourceClaim& c : cs) {
      if (c.kind != model_memory::kScratchKind ||
          c.key.compare(0, label.size() + 1, label + "|") != 0) {
        continue;
      }
      b += (std::size_t)std::stoull(c.key.substr(label.size() + 1));
    }
    return b;
  };
  struct Got {
    bool refiner = false;
    std::size_t latent = 0, decode = 0, denoise = 0;
  };
  auto plan = [&](bool refine) {
    Got g;
    Session sess;
    FlexData c = FlexData::make_object();
    c.as_object().insert("hf_dir", FlexData::make_string(root));
    c.as_object().insert("width", FlexData::make_int(896));
    c.as_object().insert("height", FlexData::make_int(512));
    c.as_object().insert("frames", FlexData::make_int(125));
    c.as_object().insert("fps", FlexData::make_real(12.5));
    GenerateVideoStage gen(&sess, "gen", std::vector<InEdge>{}, c);
    FlexData mc = FlexData::make_object();
    mc.as_object().insert("model_family", FlexData::make_string("magi2"));
    if (refine) {
      mc.as_object().insert("refine_width", FlexData::make_int(1920));
      mc.as_object().insert("refine_height", FlexData::make_int(1088));
    }
    gen.apply_constant(kModelCfgPort, mc);
    const auto cs = gen.declare_resources();
    for (const ResourceClaim& r : cs) {
      if (r.kind == model_memory::kWeightsKind && r.key == l.refiner) {
        g.refiner = true;
      }
    }
    g.latent = bytes_of(cs, "gen-latent");
    g.decode = bytes_of(cs, "vae-decode");
    g.denoise = bytes_of(cs, "gen-denoise");
    return g;
  };
  const Got pv = plan(false), rf = plan(true);
  // The refined clip: 63 latents on 68 x 120 cells, 249 frames.
  const std::size_t latent = (std::size_t)48 * 63 * 68 * 120 * 4;
  std::size_t turbo = 0;
  ASSERT_TRUE(genai::MetalMagi2Turbo::plan(l.turbo, 63, 68, 120, nullptr,
                                           &turbo));
  const std::size_t decode =
      model_memory::video_decode_scratch_bytes(1920, 1088, 249) + turbo;
  genai::magi2::RefinerPlan rp;
  ASSERT_TRUE(genai::magi2::refiner_plan(l.refiner, &rp));
  genai::magi2::RefineAsk ra;
  ra.width = 1920;
  ra.height = 1088;
  ra.steps = 5;
  const std::size_t refine = genai::magi2::refine_scratch_bytes(rp, ra, 125);
  std::printf("[magi2] plan, preview: latent %.1f MB, decode %.1f MB, "
              "denoise %.1f MB, refiner %s\n", pv.latent / 1048576.0,
              pv.decode / 1048576.0, pv.denoise / 1048576.0,
              pv.refiner ? "claimed" : "not claimed");
  std::printf("[magi2] plan, refine to 1920 x 1088: latent %.1f MB, decode "
              "%.1f MB (turbo %.1f), denoise %.1f MB (refine %.1f), refiner "
              "%s (%.1f MB held)\n", rf.latent / 1048576.0,
              rf.decode / 1048576.0, turbo / 1048576.0,
              rf.denoise / 1048576.0, refine / 1048576.0,
              rf.refiner ? "claimed" : "not claimed",
              rp.weights() / 1048576.0);
  EXPECT_TRUE(!pv.refiner && rf.refiner);
  EXPECT_TRUE(rf.latent == latent && pv.latent < latent);
  EXPECT_TRUE(rf.decode == decode && pv.decode < decode);
  EXPECT_TRUE(rf.denoise >= refine && rf.denoise > pv.denoise);
}

// BENCH (VPIPE_MAGI2_REFINER_BENCH = a refiner's dir -- the release's, or
// `dump_magi2_golden.py refiner --hidden 4096` for its widths on random
// weights; VPIPE_MAGI2_REFINER_BENCH_GRID = "T,H,W" latent cells, the
// 1080p refine's 63,68,120 by default): a warm forward's time, its
// projections' and window attention's FLOPs off the sequence, and the
// figure for the release's 30 layers.
namespace {

// A bench's acceleration arms, VPIPE_MAGI2_BENCH_ARMS: a comma list of
// "<tier>[+sage|+pv8][+sol<tau>]", the tier off / accurate / fast /
// token / token_plain ("off" alone by default), +sol1.5 Sol-Attn at that
// tau (VPIPE_MAGI2_BENCH_SOL_EXACT=1: its exact threshold) -- run in
// order, then in reverse, each arm's best forward of the two rounds kept.
struct BenchArm {
  std::string name;
  int tier = -1;
  bool sage = false, pv8 = false;
  bool sol = false;
  float sol_tau = 1.0f;
  double best = 1e30;
};

std::vector<BenchArm>
bench_arms_()
{
  std::string list = "off";
  if (const char* e = std::getenv("VPIPE_MAGI2_BENCH_ARMS")) { list = e; }
  std::vector<BenchArm> out;
  std::size_t p = 0;
  while (p <= list.size()) {
    const std::size_t q = std::min(list.find(',', p), list.size());
    const std::string a = list.substr(p, q - p);
    p = q + 1;
    if (a.empty()) { continue; }
    BenchArm b;
    b.name = a;
    const std::size_t plus = a.find('+');
    const std::string t = a.substr(0, plus);
    b.tier = t == "accurate" ? 0 : t == "fast" ? 1 : t == "token" ? 2
             : t == "token_plain" ? 3 : -1;
    std::string rest = plus == std::string::npos ? "" : a.substr(plus + 1);
    while (!rest.empty()) {
      const std::size_t pl = rest.find('+');
      const std::string sg = rest.substr(0, pl);
      rest = pl == std::string::npos ? "" : rest.substr(pl + 1);
      if (sg == "sage" || sg == "pv8") {
        b.sage = true;
        b.pv8 = b.pv8 || sg == "pv8";
      } else if (sg.rfind("sol", 0) == 0) {
        b.sol = true;
        if (sg.size() > 3) { b.sol_tau = std::stof(sg.substr(3)); }
      }
    }
    out.push_back(b);
  }
  return out;
}

// Each arm in order then in reverse, `run` timing one forward of a model
// loaded for the arm (`load` returns false when it cannot).
template <class Load, class Run>
void
bench_rounds_(std::vector<BenchArm>& arms, Load&& load, Run&& run)
{
  for (int round = 0; round < 2; ++round) {
    for (std::size_t i = 0; i < arms.size(); ++i) {
      BenchArm& a = arms[round == 0 ? i : arms.size() - 1 - i];
      if (!load(a)) { continue; }
      for (int r = 0; r < 2; ++r) { a.best = std::min(a.best, run()); }
    }
  }
}

}  // namespace

TEST(magi2, refiner_bench)
{
  const char* dir = std::getenv("VPIPE_MAGI2_REFINER_BENCH");
  if (dir == nullptr) { return; }
  int T = 63, H = 68, W = 120;
  if (const char* g = std::getenv("VPIPE_MAGI2_REFINER_BENCH_GRID")) {
    std::sscanf(g, "%d,%d,%d", &T, &H, &W);
  }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  auto ws = genai::WeightSet::open(dir, nullptr);
  ASSERT_TRUE(ws != nullptr);
  genai::MetalMagi2Refiner::Config cfg;
  ASSERT_TRUE(genai::MetalMagi2Refiner::config_from_weights(*ws, &cfg,
                                                            nullptr));
  std::string err;
  const int text = 300;
  std::vector<float> video((std::size_t)cfg.video_c * T * H * W);
  std::vector<float> rows((std::size_t)text * cfg.text_c);
  std::uint32_t st = 7;
  for (std::vector<float>* v : {&video, &rows}) {
    for (float& x : *v) {
      st = st * 1664525u + 1013904223u;
      x = ((float)(st >> 8) / 16777216.0f - 0.5f) * 2.0f;
    }
  }
  genai::MetalMagi2Refiner::Sample s;
  s.T = T; s.H = H; s.W = W;
  s.video = video.data();
  s.text_len = text;
  s.text = rows.data();
  std::unique_ptr<genai::MetalMagi2Refiner> m;
  std::vector<BenchArm> arms = bench_arms_();
  bench_rounds_(
      arms,
      [&](const BenchArm& a) {
        m.reset();
        genai::MetalMagi2Refiner::Config c = cfg;
        c.i8_tier = genai::magi2::effective_i8_tier(
            a.tier, mc->supports_matrix_cores());
        c.sage.enabled = a.sage;
        c.sage.pv8 = a.pv8;
        m = genai::MetalMagi2Refiner::load(ws, mc, c, &err);
        return m != nullptr;
      },
      [&]() {
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<float> v;
        if (!m->forward(s, &v, &err)) { return 1e30; }
        return std::chrono::duration<double>(
                   std::chrono::steady_clock::now() - t0).count();
      });
  ASSERT_TRUE(m != nullptr);
  const auto q = genai::MetalMagi2Refiner::sequence(
      cfg, T, H, W, text, m->uses_nax_attention() ? 64 : 32,
      m->uses_nax_attention() ? 32 : 16);
  double pairs = 0.0;
  for (std::size_t t = 0; t + 1 < q.qb_off.size(); ++t) {
    const int rows_here = std::min(q.bq, q.n - (int)t * q.bq);
    pairs += (double)(q.qb_off[t + 1] - q.qb_off[t]) * q.bk * rows_here;
  }
  const double per_tok =
      2.0 * ((double)(cfg.n_q + 2 * cfg.n_kv) * cfg.head_dim * cfg.hidden +
             (double)cfg.n_q * cfg.hidden +
             (double)cfg.n_q * cfg.head_dim * cfg.hidden +
             3.0 * cfg.mlp_inter * cfg.hidden);
  const double layers = (double)cfg.layers.size();
  const double gemm = per_tok * q.n * layers;
  const double attn = 4.0 * cfg.n_q * cfg.head_dim * pairs * layers;
  for (const BenchArm& a : arms) {
    std::printf("[magi2] refiner bench %d x %d x %d latents + %d text (%d "
                "tokens laid out; %.0f keys a query), %d layers, %s GEMMs, "
                "%s attention, arm %s: %.2f s a forward, %.2f TFLOP (%.3f "
                "window attention) at %.1f TFLOP/s; 30 layers ~%.1f s a "
                "forward (%.2fx the first arm)\n",
                T, H, W, text, q.n, pairs / q.n, (int)layers,
                m->uses_mma() ? "matmul2d" : "steel",
                m->uses_nax_attention() ? "matrix-core" : "steel",
                a.name.c_str(), a.best, (gemm + attn) * 1e-12, attn * 1e-12,
                (gemm + attn) / a.best * 1e-12, a.best / layers * 30.0,
                arms[0].best / a.best);
  }
  m->release_scratch();
}

// BENCH (VPIPE_MAGI2_PREVIEW_BENCH = a preview DiT's dir --
// `dump_magi2_golden.py wide --release-widths` writes one mm layer and one
// MoE layer at the release's widths on random weights; _GRID = "T,H,W"
// latent cells, the 540p preview's 32,32,56 by default): a guided step's
// batch of two (300 prompt rows, 200 negative), every arm of
// VPIPE_MAGI2_BENCH_ARMS, the experts held.
TEST(magi2, preview_bench)
{
  const char* dir = std::getenv("VPIPE_MAGI2_PREVIEW_BENCH");
  if (dir == nullptr) { return; }
  int T = 32, H = 32, W = 56;
  if (const char* g = std::getenv("VPIPE_MAGI2_PREVIEW_BENCH_GRID")) {
    std::sscanf(g, "%d,%d,%d", &T, &H, &W);
  }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  auto ws = genai::WeightSet::open(dir, nullptr);
  ASSERT_TRUE(ws != nullptr);
  // VPIPE_MAGI2_PREVIEW_BENCH_LAYERS = "0" or "1": one layer alone (the
  // mm layer or the MoE layer), to split a forward's time by kind.
  std::vector<int> subset;
  if (const char* e = std::getenv("VPIPE_MAGI2_PREVIEW_BENCH_LAYERS")) {
    subset.push_back(std::atoi(e));
  }
  genai::MetalMagi2Dit::Config cfg;
  std::string err;
  ASSERT_TRUE(genai::MetalMagi2Dit::config_from_weights(*ws, &cfg, &err,
                                                        subset));
  const int L = genai::magi2::audio_latents_of(4 * (T - 1) + 1);
  std::vector<float> video((std::size_t)cfg.video_c * T * H * W);
  std::vector<float> audio((std::size_t)L * cfg.audio_c);
  std::vector<float> rows((std::size_t)300 * cfg.text_c);
  std::uint32_t st = 11;
  for (std::vector<float>* v : {&video, &audio, &rows}) {
    for (float& x : *v) {
      st = st * 1664525u + 1013904223u;
      x = ((float)(st >> 8) / 16777216.0f - 0.5f) * 2.0f;
    }
  }
  genai::MetalMagi2Dit::Sample cs, us;
  for (auto* p : {&cs, &us}) {
    p->T = T; p->H = H; p->W = W;
    p->video = video.data();
    p->audio_len = L;
    p->audio = audio.data();
    p->text = rows.data();
    p->t = 0.5f;
  }
  cs.text_len = 300;
  us.text_len = 200;
  // VPIPE_MAGI2_PREVIEW_BENCH_DIGEST: each forward's velocities digested
  // (FNV-1a of their bytes), the tuners off -- two builds compared to the
  // bit.
  const bool digest =
      std::getenv("VPIPE_MAGI2_PREVIEW_BENCH_DIGEST") != nullptr;
  auto fnv_ = [](const std::vector<std::vector<float>>& vs) {
    std::uint64_t h = 1469598103934665603ull;
    for (const std::vector<float>& v : vs) {
      const auto* b = reinterpret_cast<const unsigned char*>(v.data());
      for (std::size_t i = 0; i < v.size() * sizeof(float); ++i) {
        h = (h ^ b[i]) * 1099511628211ull;
      }
    }
    return h;
  };
  std::unique_ptr<genai::MetalMagi2Dit> m;
  std::vector<BenchArm> arms = bench_arms_();
  std::vector<std::vector<float>> first_v, first_a;
  bench_rounds_(
      arms,
      [&](const BenchArm& a) {
        m.reset();
        genai::MetalMagi2Dit::Config c = cfg;
        c.i8_tier = genai::magi2::effective_i8_tier(
            a.tier, mc->supports_matrix_cores());
        c.sage.enabled = a.sage;
        c.sage.pv8 = a.pv8;
        c.sol.enabled = a.sol;
        c.sol.tau = a.sol_tau;
        // Every benched layer routed (a bench runs a layer or a few; its
        // default leaves the first dense).
        c.sol.dense_layers = 0;
        if (const char* r = std::getenv("VPIPE_MAGI2_BENCH_SOL_RADIUS")) {
          c.sol.local_radius = std::atoi(r);
        }
        if (std::getenv("VPIPE_MAGI2_BENCH_SOL_EXACT") != nullptr) {
          c.sol.thresh = genai::sol::Threshold::kExact;
        }
        if (digest) { c.autotune = false; }
        m = genai::MetalMagi2Dit::load(ws, mc, c, &err);
        return m != nullptr;
      },
      [&]() {
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<std::vector<float>> vv, va;
        if (!m->forward(std::vector<const genai::MetalMagi2Dit::Sample*>{
                            &cs, &us},
                        &vv, &va, &err)) {
          return 1e30;
        }
        // Each forward's velocities against the first one's (the first
        // arm's: run first), the cond / uncond video and audio worst.
        double far = 0.0;
        if (first_v.empty()) {
          first_v = vv;
          first_a = va;
        } else {
          for (std::size_t i = 0; i < vv.size() && i < first_v.size(); ++i) {
            far = std::max({far, rel(vv[i], first_v[i]),
                            rel(va[i], first_a[i])});
          }
        }
        std::printf("[magi2] preview bench forward: rel-L2 %.4f from the "
                    "first%s", far, m->sol_on() ? "" : "\n");
        if (m->sol_on()) {
          std::printf("; Sol %ld calls, %.1f%% of the key blocks exact\n",
                      m->sol_calls(), 100.0 * m->sol_kept());
        }
        if (digest) {
          std::printf("[magi2] preview bench digest: video %016llx audio "
                      "%016llx\n", (unsigned long long)fnv_(vv),
                      (unsigned long long)fnv_(va));
        }
        return std::chrono::duration<double>(
                   std::chrono::steady_clock::now() - t0).count();
      });
  ASSERT_TRUE(m != nullptr);
  const int n = T * H * W + L + 300;
  const double attn = 2.0 * 4.0 * (double)n * n * cfg.n_q * cfg.head_dim *
                      (double)cfg.layers.size();
  for (const BenchArm& a : arms) {
    std::printf("[magi2] preview bench %d x %d x %d latents + %d audio + "
                "300 / 200 text (a batch of 2), %zu layers, %s GEMMs, %s "
                "attention, arm %s: %.2f s a forward (%.1f TFLOP of "
                "attention); %.2fx the first arm\n",
                T, H, W, L, cfg.layers.size(),
                m->uses_mma() ? "matmul2d" : "steel",
                m->uses_nax_attention() ? "matrix-core" : "steel",
                a.name.c_str(), a.best, attn * 1e-12, arms[0].best / a.best);
  }
  m->release_scratch();
}

// The routed experts' sort setup in one threadgroup (magi2_moe_sort_setup)
// against the shared kernels it replaces -- moe_sort_setup_i32, then
// moe_tile_items_i32 -- on the preview's 3072 bins (empty, small and
// large), every output the same: offsets, cursors, the tile -> expert map,
// the tile count and the work items; and with a rank's dropped bin (items
// for the bins below it alone).
TEST(magi2, the_sort_setup_is_the_shared_kernels)
{
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  metal_compute::ComputeLibrary lib = mc->load_library("magi2_bf16");
  metal_compute::ComputeLibrary elt = mc->load_library("llm_elementwise_bf16");
  metal_compute::ComputeFunction fm = lib.function("magi2_moe_sort_setup");
  metal_compute::ComputeFunction fs = elt.function("moe_sort_setup_i32");
  metal_compute::ComputeFunction ft = elt.function("moe_tile_items_i32");
  ASSERT_TRUE(fm.valid() && fs.valid() && ft.valid());
  ASSERT_TRUE(fm.max_total_threads_per_threadgroup() >= 1024);
  constexpr int M = 32, kPer = 2;
  auto buf = [&](int n, int v) {
    SharedBuffer b = mc->make_shared_buffer((std::size_t)n * 4);
    for (int i = 0; i < n; ++i) { ((int*)b.contents())[i] = v; }
    return b;
  };
  // The preview's bins (3072: three a thread), a rank's at an even split
  // (12 x 128 + its dropped bin), and counts that leave the last threads
  // a short run or none (1000, 257); each with every bin's items and with
  // the last bin's left out, and once with the items' bound reached.
  struct Case { int E, ibins; bool capped; };
  const Case cases[] = {
    {3072, 3072, false}, {3072, 3071, false}, {1537, 1536, false},
    {1537, 1537, false}, {1000, 1000, false}, {1000, 999, false},
    {257, 256, false}, {3072, 3071, true},
  };
  for (const Case& c : cases) {
    const int E = c.E;
    std::uint32_t st = 17u + (std::uint32_t)E;
    std::vector<int> h(E);
    long tiles = 0, nitems = 0;
    for (int e = 0; e < E; ++e) {
      st = st * 1664525u + 1013904223u;
      const int r = (int)(st >> 24);
      h[e] = r < 40 ? 0 : r < 200 ? (int)(st >> 8) % 70
                                  : (int)(st >> 8) % 900;
      const int k = (h[e] + M - 1) / M;
      tiles += k;
      if (e < c.ibins) { nitems += (k + kPer - 1) / kPer; }
    }
    const int maxtiles = (int)tiles + 8;
    const int maxitems = c.capped ? (int)(nitems / 2) : maxtiles;
    SharedBuffer hist = buf(E, 0);
    std::memcpy(hist.contents(), h.data(), (std::size_t)E * 4);
    SharedBuffer b0 = buf(E, 7), c0 = buf(E, 7), t0 = buf(maxtiles, -1),
                 n0 = buf(1, 7), i0 = buf(maxtiles, 7);
    SharedBuffer b1 = buf(E, 7), c1 = buf(E, 7), t1 = buf(maxtiles, -1),
                 n1 = buf(1, 7), i1 = buf(maxtiles, 7);
    metal_compute::CommandStream cs = mc->make_command_stream();
    {
      metal_compute::ComputeEncoder enc = cs.begin_compute();
      enc.set_function(fs);
      enc.set_buffer(0, hist); enc.set_buffer(1, b0); enc.set_buffer(2, t0);
      enc.set_buffer(3, c0); enc.set_buffer(4, n0);
      enc.set_constant(5, E); enc.set_constant(6, M);
      enc.set_constant(7, maxtiles);
      enc.dispatch({1, 1, 1}, {1, 1, 1});
      enc.set_function(ft);
      enc.set_buffer(0, hist); enc.set_buffer(1, b0); enc.set_buffer(2, i0);
      enc.set_constant(3, c.ibins); enc.set_constant(4, M);
      enc.set_constant(5, maxitems); enc.set_constant(6, kPer);
      enc.dispatch({1, 1, 1}, {1, 1, 1});
      enc.set_function(fm);
      enc.set_buffer(0, hist); enc.set_buffer(1, b1); enc.set_buffer(2, t1);
      enc.set_buffer(3, c1); enc.set_buffer(4, n1); enc.set_buffer(5, i1);
      enc.set_constant(6, E); enc.set_constant(7, M);
      enc.set_constant(8, maxtiles); enc.set_constant(9, maxitems);
      enc.set_constant(10, kPer); enc.set_constant(11, c.ibins);
      enc.dispatch({1024, 1, 1}, {1024, 1, 1});
    }
    cs.commit().wait();
    auto same = [](const SharedBuffer& a, const SharedBuffer& b, int n) {
      return std::memcmp(a.contents(), b.contents(), (std::size_t)n * 4) == 0;
    };
    const bool ok = same(b0, b1, E) && same(c0, c1, E) &&
                    same(t0, t1, maxtiles) && same(n0, n1, 1) &&
                    same(i0, i1, maxtiles);
    std::printf("[magi2] sort setup, %d bins (%d with items), %ld tiles, "
                "%ld items of %d: %s the shared kernels'\n", E, c.ibins,
                tiles, nitems, maxitems, ok ? "the same as" : "NOT");
    EXPECT_TRUE(ok);
  }
}

// The f32 GEMMs on the matrix cores (magi2_gemm32_nax3: each f32 weight
// split into three bf16 parts) against the f32 kernel they replace: each
// against the f64 products at the hyper-connections' shape (24 of 12288,
// rows of the streams' scale, a few large; rows past the last tile) and
// the router's (a batch of heads, 256 of 256, strided rows), the error a
// share of the sum of |a b|.
TEST(magi2, the_three_part_gemm_is_an_f32_gemm)
{
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr || !mc->supports_matrix_cores()) { return; }
  metal_compute::ComputeLibrary lib = mc->load_library("magi2_bf16");
  metal_compute::ComputeLibrary nax = mc->load_library("magi2_g32_nax_bf16");
  metal_compute::ComputeFunction f32 = lib.function("magi2_gemm32_a16");
  metal_compute::ComputeFunction f3 = nax.function("magi2_gemm32_nax3");
  ASSERT_TRUE(f32.valid() && f3.valid());
  auto bf = [](float v) {
    std::uint32_t u;
    std::memcpy(&u, &v, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (std::uint16_t)(u >> 16);
  };
  auto fb = [](std::uint16_t h) {
    const std::uint32_t u = (std::uint32_t)h << 16;
    float v;
    std::memcpy(&v, &u, 4);
    return v;
  };
  struct Case { int M, N, K, Z, lda; };
  for (const Case& c : {Case{200, 24, 12288, 1, 12288},
                        Case{130, 256, 256, 3, 768}}) {
    std::uint32_t st = 7u + (std::uint32_t)c.N;
    auto rnd = [&] {
      st = st * 1664525u + 1013904223u;
      return ((float)(st >> 8) / 16777216.0f - 0.5f) * 2.0f;
    };
    std::vector<std::uint16_t> a((std::size_t)c.M * c.lda);
    for (std::size_t i = 0; i < a.size(); ++i) {
      const float big = (i % 977) == 3 ? 40.0f : 1.0f;
      a[i] = bf(rnd() * big);
    }
    std::vector<float> b((std::size_t)c.Z * c.N * c.K);
    for (float& v : b) { v = rnd() * 0.02f; }
    auto up = [&](const void* p, std::size_t n) {
      SharedBuffer x = mc->make_shared_buffer(n);
      std::memcpy(x.contents(), p, n);
      return x;
    };
    SharedBuffer A = up(a.data(), a.size() * 2);
    SharedBuffer B = up(b.data(), b.size() * 4);
    const int ldc = c.Z * c.N;
    const std::size_t cn = (std::size_t)c.M * ldc;
    SharedBuffer C0 = mc->make_shared_buffer(cn * 4);
    SharedBuffer C1 = mc->make_shared_buffer(cn * 4);
    const long az = c.Z == 1 ? 0 : 256, bz = (long)c.N * c.K, cz = c.N;
    struct G { int M, N, K, lda, ldb, ldc; long az, bz, cz; int hb, hr; };
    const G g{c.M, c.N, c.K, c.lda, c.K, ldc, az, bz, cz, 0, 0};
    metal_compute::CommandStream cs = mc->make_command_stream();
    {
      metal_compute::ComputeEncoder enc = cs.begin_compute();
      enc.set_function(f32);
      enc.set_buffer(0, A); enc.set_buffer(1, B); enc.set_buffer(2, B);
      enc.set_buffer(3, B); enc.set_buffer(4, C0);
      enc.set_constant_bytes(5, &g, sizeof g);
      enc.dispatch({(unsigned)((c.N + 31) / 32 * 128),
                    (unsigned)((c.M + 31) / 32), (unsigned)c.Z},
                   {128, 1, 1});
      enc.set_function(f3);
      enc.set_buffer(0, A); enc.set_buffer(1, B); enc.set_buffer(2, C1);
      enc.set_constant(3, c.M); enc.set_constant(4, c.N);
      enc.set_constant(5, c.K); enc.set_constant(6, c.lda);
      enc.set_constant(7, c.K); enc.set_constant(8, ldc);
      enc.set_constant(9, az); enc.set_constant(10, bz);
      enc.set_constant(11, cz);
      enc.dispatch({(unsigned)((c.N + 31) / 32 * 128),
                    (unsigned)((c.M + 127) / 128), (unsigned)c.Z},
                   {128, 1, 1});
    }
    cs.commit().wait();
    const float* c0 = (const float*)C0.contents();
    const float* c1 = (const float*)C1.contents();
    double e0 = 0.0, e1 = 0.0, m0 = 0.0, m1 = 0.0;
    for (int z = 0; z < c.Z; ++z) {
      for (int m = 0; m < c.M; ++m) {
        for (int n = 0; n < c.N; ++n) {
          double ref = 0.0, mag = 0.0;
          for (int k = 0; k < c.K; ++k) {
            const double x = fb(a[(std::size_t)m * c.lda + z * az + k]);
            const double w = b[((std::size_t)z * c.N + n) * c.K + k];
            ref += x * w;
            mag += std::fabs(x * w);
          }
          const std::size_t o = (std::size_t)m * ldc + z * cz + n;
          const double d0 = std::fabs(c0[o] - ref) / mag;
          const double d1 = std::fabs(c1[o] - ref) / mag;
          e0 += d0; e1 += d1;
          m0 = std::max(m0, d0); m1 = std::max(m1, d1);
        }
      }
    }
    const double cnt = (double)c.Z * c.M * c.N;
    std::printf("[magi2] f32 GEMM %d x %d x %d (x %d): error of sum|ab| "
                "f32 kernel %.2e mean %.2e max, three parts %.2e mean "
                "%.2e max\n", c.M, c.N, c.K, c.Z, e0 / cnt, m0, e1 / cnt,
                m1);
    EXPECT_TRUE(e1 / cnt <= 2.0 * e0 / cnt + 1e-9);
    EXPECT_TRUE(m1 < 1e-5);
  }
}

// The int8 experts' kernels alone (magi2_nax_i8.metal), unturned and
// turned (the rotated tiers' Walsh-Hadamard transform): an expert's bf16
// weights converted -- each output column's codes against the CPU's --
// then one work item of 64 rows (two sorted tiles of one expert, padded
// slots inside them, rows from 0.05x to 4x the others) through x's
// prepass and magi2_moe_expert_nax_i8 over three down passes (I = 384),
// against the CPU's f32 products of the unturned weights: the whole and
// every row within W8A8's rounding, the padded slots left unwritten. And
// an 8-bit pack's codes converted as its dequantized bf16 twin's, turned
// and not.
TEST(magi2, the_int8_expert_kernel_is_the_f32_products)
{
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr || !mc->supports_matrix_cores()) { return; }
  metal_compute::ComputeLibrary lib = mc->load_library("magi2_nax_i8_bf16");
  metal_compute::ComputeFunction fw = lib.function("magi2_expert_w_i8");
  metal_compute::ComputeFunction fr = lib.function("magi2_expert_w_i8_rot");
  metal_compute::ComputeFunction fx = lib.function("magi2_expert_x_i8");
  metal_compute::ComputeFunction fe = lib.function("magi2_moe_expert_nax_i8");
  ASSERT_TRUE(fw.valid() && fr.valid() && fx.valid() && fe.valid());
  const int E = 2, I = 384, D = 256, R = 64, e = 1;   // three down passes
  std::uint32_t st = 5;
  auto rnd = [&](float a) {
    st = st * 1664525u + 1013904223u;
    return ((float)(st >> 8) / 16777216.0f - 0.5f) * 2.0f * a;
  };
  auto bf = [](float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    return (std::uint16_t)((u + 0x7fff + ((u >> 16) & 1)) >> 16);
  };
  auto fl = [](std::uint16_t h) {
    const std::uint32_t u = (std::uint32_t)h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
  };
  // A 16 x 16 tile's element (row, col) in fragment order (BaseNAXFrag's
  // lane layout), and the orthonormal 256-point transform in natural
  // order, as the kernels lay and turn them.
  auto frag_pos = [](int row, int col) {
    const int fm = row % 8, i = row / 8, f4 = col / 4, c = col % 4;
    const int lane = (f4 & 1) | ((fm & 1) << 1) | (((fm >> 1) & 1) << 2) |
                     ((f4 >> 1) << 3) | ((fm >> 2) << 4);
    return lane * 8 + i * 4 + c;
  };
  auto fwht = [](float* v) {
    for (int h = 1; h < 256; h *= 2) {
      for (int i = 0; i < 256; ++i) {
        if ((i & h) == 0) {
          const float a = v[i], b = v[i + h];
          v[i] = a + b;
          v[i + h] = a - b;
        }
      }
    }
    for (int i = 0; i < 256; ++i) { v[i] *= 0.0625f; }
  };
  // Wg / Wu [E, 256, I], Wd [E, I, 256]; X [R, 256].
  const int Rs[3] = {D, D, I}, Cs[3] = {I, I, D};
  SharedBuffer w[3], w8[3], ws[3];
  std::vector<float> wf[3];
  for (int j = 0; j < 3; ++j) {
    const std::size_t n = (std::size_t)E * Rs[j] * Cs[j];
    w[j] = mc->make_shared_buffer(n * 2);
    w8[j] = mc->make_shared_buffer(n);
    ws[j] = mc->make_shared_buffer((std::size_t)E * Cs[j] * 4);
    wf[j].resize(n);
    auto* p = (std::uint16_t*)w[j].contents();
    for (std::size_t i = 0; i < n; ++i) {
      p[i] = bf(rnd(0.08f));
      wf[j][i] = fl(p[i]);
    }
  }
  SharedBuffer x = mc->make_shared_buffer((std::size_t)R * D * 2);
  std::vector<float> xf((std::size_t)R * D);
  for (int r = 0; r < R; ++r) {
    // rows of very different sizes: a row's scale swapped shows
    const float g = 0.05f * std::pow(80.0f, (float)r / (float)(R - 1));
    auto* p = (std::uint16_t*)x.contents() + (std::size_t)r * D;
    for (int k = 0; k < D; ++k) {
      p[k] = bf(rnd(2.0f) * g);
      xf[(std::size_t)r * D + k] = fl(p[k]);
    }
  }
  SharedBuffer x8 = mc->make_shared_buffer((std::size_t)R * D);
  SharedBuffer xs = mc->make_shared_buffer((std::size_t)R * 4);
  SharedBuffer srow = mc->make_shared_buffer(R * 4);
  SharedBuffer sdst = mc->make_shared_buffer(R * 4);
  SharedBuffer prob = mc->make_shared_buffer(R * 4);
  SharedBuffer t2e = mc->make_shared_buffer(2 * 4);
  // The item 512 times over (each writes the same values): the threadgroups
  // contend, so a missing barrier's race shows in some of them.
  const int kCopies = 512;
  SharedBuffer items = mc->make_shared_buffer(kCopies * 4);
  SharedBuffer y = mc->make_shared_buffer((std::size_t)R * D * 4);
  // Padded slots inside both tiles, as the sort leaves an expert's last.
  auto padded = [](int sl) { return (sl >= 40 && sl < 48) || sl >= 60; };
  for (int sl = 0; sl < R; ++sl) {
    ((int*)srow.contents())[sl] = padded(sl) ? -1 : (sl * 37) % R;
    ((int*)sdst.contents())[sl] = padded(sl) ? -1 : sl;
    ((float*)prob.contents())[sl] = 0.5f + 0.01f * sl;
  }
  ((int*)t2e.contents())[0] = ((int*)t2e.contents())[1] = e;
  for (int i = 0; i < kCopies; ++i) {
    ((int*)items.contents())[i] = 4 * 0 + 1;    // tiles 0 and 1, 64 rows
  }
  auto sw7 = [](float g, float u) {
    g = std::min(g, 7.0f);
    u = std::clamp(u, -7.0f, 7.0f);
    return g / (1.0f + std::exp(-1.702f * g)) * (u + 1.0f);
  };
  // The f32 products of the unturned weights, a slot's row.
  std::vector<double> want((std::size_t)R * D, 0.0);
  for (int sl = 0; sl < R; ++sl) {
    if (padded(sl)) { continue; }
    const int xr = ((int*)srow.contents())[sl];
    std::vector<float> h(I);
    for (int i = 0; i < I; ++i) {
      double g = 0, u = 0;
      for (int k = 0; k < D; ++k) {
        const float xv = xf[(std::size_t)xr * D + k];
        g += xv * wf[0][((std::size_t)e * D + k) * I + i];
        u += xv * wf[1][((std::size_t)e * D + k) * I + i];
      }
      h[i] = sw7((float)g, (float)u);
    }
    for (int o = 0; o < D; ++o) {
      double a = 0;
      for (int i = 0; i < I; ++i) {
        a += h[i] * wf[2][((std::size_t)e * I + i) * D + o];
      }
      want[(std::size_t)sl * D + o] = a * ((float*)prob.contents())[sl];
    }
  }
  for (const int rot : {0, 1}) {
    const float kSent = 12345.0f;
    for (int i = 0; i < R * D; ++i) { ((float*)y.contents())[i] = kSent; }
    metal_compute::CommandStream cs = mc->make_command_stream();
    {
      metal_compute::ComputeEncoder enc = cs.begin_compute();
      for (int j = 0; j < 3; ++j) {
        const bool turn = rot != 0 && j < 2;
        enc.set_function(turn ? fr : fw);
        enc.set_buffer(0, w[j]); enc.set_buffer(1, w8[j]);
        enc.set_buffer(2, ws[j]);
        enc.set_constant(3, E); enc.set_constant(4, Rs[j]);
        enc.set_constant(5, Cs[j]);
        enc.set_buffer(6, w[j]); enc.set_buffer(7, w[j]);
        if (turn) {
          enc.dispatch({(unsigned)(Cs[j] / 16 * 256), (unsigned)E, 1},
                       {256, 1, 1});
        } else {
          enc.dispatch({(unsigned)Cs[j], (unsigned)E, 1},
                       {(unsigned)std::min(Cs[j], 256), 1, 1});
        }
      }
      enc.set_function(fx);
      enc.set_buffer(0, x); enc.set_buffer(1, x8); enc.set_buffer(2, xs);
      enc.set_constant(3, R);
      enc.set_constant(4, rot);
      enc.dispatch({32, (unsigned)R, 1}, {32, 1, 1});
      enc.set_function(fe);
      enc.set_buffer(0, x8); enc.set_buffer(1, srow); enc.set_buffer(2, sdst);
      enc.set_buffer(3, prob); enc.set_buffer(4, t2e);
      enc.set_buffer(5, w8[0]); enc.set_buffer(6, w8[1]);
      enc.set_buffer(7, w8[2]); enc.set_buffer(8, y);
      enc.set_constant(9, I); enc.set_buffer(10, items);
      enc.set_buffer(11, xs); enc.set_buffer(12, ws[0]);
      enc.set_buffer(13, ws[1]); enc.set_buffer(14, ws[2]);
      enc.dispatch({256 * kCopies, 1, 1}, {256, 1, 1});
    }
    cs.commit().wait();
    // The converted codes: transposed, a scale an output column, in
    // 16 x 16 tiles of fragment order; gate and up turned when rot. The
    // CPU's turn sums in the kernel's order: the same codes, a turned
    // weight's rounding aside (a step, rarely).
    long bad = 0, step = 0, total = 0;
    for (int j = 0; j < 3; ++j) {
      const bool turn = rot != 0 && j < 2;
      const auto* q = (const std::int8_t*)w8[j].contents();
      const auto* sc = (const float*)ws[j].contents();
      std::vector<float> col(Rs[j]);
      for (int ee = 0; ee < E; ++ee) {
        for (int c = 0; c < Cs[j]; ++c) {
          for (int r = 0; r < Rs[j]; ++r) {
            col[r] = wf[j][((std::size_t)ee * Rs[j] + r) * Cs[j] + c];
          }
          if (turn) { fwht(col.data()); }
          float m = 0.0f;
          for (float v : col) { m = std::max(m, std::fabs(v)); }
          const float s0 = m / 127.0f;
          bad += std::fabs(sc[ee * Cs[j] + c] - s0) > 1e-5f * s0;
          for (int r = 0; r < Rs[j]; ++r) {
            const int want_c = (int)std::nearbyint(col[r] / s0);
            const int code =
                q[(std::size_t)ee * Cs[j] * Rs[j] +
                  ((std::size_t)(c / 16) * (Rs[j] / 16) + r / 16) * 256 +
                  frag_pos(c % 16, r % 16)];
            const int d = std::abs(code - want_c);
            bad += d > 1 || (!turn && d != 0);
            step += d == 1;
            ++total;
          }
        }
      }
    }
    // The products: the whole, every row, and the padding untouched.
    const auto* yo = (const float*)y.contents();
    double num = 0, den = 0, worst = 0;
    long touched = 0;
    for (int sl = 0; sl < R; ++sl) {
      if (padded(sl)) {
        for (int o = 0; o < D; ++o) {
          touched += yo[(std::size_t)sl * D + o] != kSent;
        }
        continue;
      }
      double rn = 0, rd = 0;
      for (int o = 0; o < D; ++o) {
        const double a = want[(std::size_t)sl * D + o];
        const double dlt = yo[(std::size_t)sl * D + o] - a;
        rn += dlt * dlt;
        rd += a * a;
      }
      num += rn;
      den += rd;
      worst = std::max(worst, std::sqrt(rn / std::max(rd, 1e-30)));
    }
    const double r = std::sqrt(num / std::max(den, 1e-30));
    std::printf("[magi2] int8 expert kernel%s: %ld codes off (%ld of %ld "
                "a step); %.2e from the f32 products, its worst row %.2e; "
                "%ld padded values written\n", rot ? " (turned)" : "", bad,
                step, total, r, worst, touched);
    EXPECT_TRUE(bad == 0 && step <= total / 1000 && r < 2e-2 &&
                worst < 4e-2 && touched == 0);
  }
  // An 8-bit pack's codes (groups of 64 along the columns) converted as
  // its dequantized bf16 twin is: the same codes, a step at most.
  metal_compute::ComputeFunction fq = lib.function("magi2_expert_w_i8_q8");
  metal_compute::ComputeFunction frq =
      lib.function("magi2_expert_w_i8_rot_q8");
  ASSERT_TRUE(fq.valid() && frq.valid());
  const int PR = E * D, PC = I;
  SharedBuffer pq = mc->make_shared_buffer((std::size_t)PR * PC);
  SharedBuffer psc = mc->make_shared_buffer((std::size_t)PR * PC / 64 * 2);
  SharedBuffer pbi = mc->make_shared_buffer((std::size_t)PR * PC / 64 * 2);
  SharedBuffer tw = mc->make_shared_buffer((std::size_t)PR * PC * 2);
  SharedBuffer q8a = mc->make_shared_buffer((std::size_t)PR * PC);
  SharedBuffer q8b = mc->make_shared_buffer((std::size_t)PR * PC);
  SharedBuffer qsa = mc->make_shared_buffer((std::size_t)E * PC * 4);
  SharedBuffer qsb = mc->make_shared_buffer((std::size_t)E * PC * 4);
  for (int r0 = 0; r0 < PR; ++r0) {
    for (int g = 0; g < PC / 64; ++g) {
      const std::uint16_t sc = bf(0.0005f + 0.0001f * (float)(g % 3));
      const std::uint16_t zb = bf(-0.06f + 0.001f * (float)(r0 % 5));
      ((std::uint16_t*)psc.contents())[r0 * (PC / 64) + g] = sc;
      ((std::uint16_t*)pbi.contents())[r0 * (PC / 64) + g] = zb;
      for (int c = 0; c < 64; ++c) {
        st = st * 1664525u + 1013904223u;
        const std::uint8_t code = (std::uint8_t)(st >> 24);
        const int col = g * 64 + c;
        ((std::uint8_t*)pq.contents())[(std::size_t)r0 * PC + col] = code;
        ((std::uint16_t*)tw.contents())[(std::size_t)r0 * PC + col] =
            bf(fl(sc) * (float)code + fl(zb));
      }
    }
  }
  {
    metal_compute::CommandStream cq = mc->make_command_stream();
    metal_compute::ComputeEncoder enc = cq.begin_compute();
    enc.set_function(fq);
    enc.set_buffer(0, pq); enc.set_buffer(1, q8a); enc.set_buffer(2, qsa);
    enc.set_constant(3, E); enc.set_constant(4, D); enc.set_constant(5, PC);
    enc.set_buffer(6, psc); enc.set_buffer(7, pbi);
    enc.dispatch({(unsigned)PC, (unsigned)E, 1}, {(unsigned)PC, 1, 1});
    enc.set_function(fw);
    enc.set_buffer(0, tw); enc.set_buffer(1, q8b); enc.set_buffer(2, qsb);
    enc.set_constant(3, E); enc.set_constant(4, D); enc.set_constant(5, PC);
    enc.set_buffer(6, tw); enc.set_buffer(7, tw);
    enc.dispatch({(unsigned)PC, (unsigned)E, 1}, {(unsigned)PC, 1, 1});
    enc.end();
    cq.commit().wait();
  }
  long qoff = 0;
  double sdev = 0;
  auto compare = [&] {
    for (std::size_t i = 0; i < (std::size_t)PR * PC; ++i) {
      qoff += ((std::int8_t*)q8a.contents())[i] !=
              ((std::int8_t*)q8b.contents())[i];
    }
    for (int i = 0; i < E * PC; ++i) {
      const float a = ((float*)qsa.contents())[i];
      const float b = ((float*)qsb.contents())[i];
      sdev = std::max(sdev, (double)std::fabs(a - b) / b);
    }
  };
  compare();
  // ...and turned (the rotated tiers' gate / up): the same codes too.
  {
    metal_compute::CommandStream cq = mc->make_command_stream();
    metal_compute::ComputeEncoder enc = cq.begin_compute();
    enc.set_function(frq);
    enc.set_buffer(0, pq); enc.set_buffer(1, q8a); enc.set_buffer(2, qsa);
    enc.set_constant(3, E); enc.set_constant(4, D); enc.set_constant(5, PC);
    enc.set_buffer(6, psc); enc.set_buffer(7, pbi);
    enc.dispatch({(unsigned)(PC / 16 * 256), (unsigned)E, 1}, {256, 1, 1});
    enc.set_function(fr);
    enc.set_buffer(0, tw); enc.set_buffer(1, q8b); enc.set_buffer(2, qsb);
    enc.set_constant(3, E); enc.set_constant(4, D); enc.set_constant(5, PC);
    enc.set_buffer(6, tw); enc.set_buffer(7, tw);
    enc.dispatch({(unsigned)(PC / 16 * 256), (unsigned)E, 1}, {256, 1, 1});
    enc.end();
    cq.commit().wait();
  }
  compare();
  std::printf("[magi2] int8 expert kernel: a pack's 8-bit codes %ld off "
              "its twin's, turned and not, scales %.1e apart\n", qoff,
              sdev);
  EXPECT_TRUE(qoff == 0 && sdev == 0);
}

// THE ROUTED EXPERTS IN INT8 (VPIPE_MAGI2_I8_EXPERTS): the release-width
// bench DiT's MoE layer (VPIPE_MAGI2_PREVIEW_BENCH, random weights) run
// with its held experts in bf16 and in int8, the two outputs within a
// W8A8 product's rounding of each other (h scaled a row every 128 of the
// hidden: ~2e-2 here).
TEST(magi2, the_int8_experts_are_the_bf16_ones)
{
  const char* dir = std::getenv("VPIPE_MAGI2_PREVIEW_BENCH");
  if (dir == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr || !mc->supports_matrix_cores()) { return; }
  auto ws = genai::WeightSet::open(dir, nullptr);
  ASSERT_TRUE(ws != nullptr);
  genai::MetalMagi2Dit::Config cfg;
  std::string err;
  ASSERT_TRUE(genai::MetalMagi2Dit::config_from_weights(*ws, &cfg, &err,
                                                        {1}));
  const int T = 5, H = 16, W = 24;
  const int L = genai::magi2::audio_latents_of(4 * (T - 1) + 1);
  std::vector<float> video((std::size_t)cfg.video_c * T * H * W);
  std::vector<float> audio((std::size_t)L * cfg.audio_c);
  std::vector<float> rows((std::size_t)64 * cfg.text_c);
  std::uint32_t st = 7;
  for (std::vector<float>* v : {&video, &audio, &rows}) {
    for (float& x : *v) {
      st = st * 1664525u + 1013904223u;
      x = ((float)(st >> 8) / 16777216.0f - 0.5f) * 2.0f;
    }
  }
  genai::MetalMagi2Dit::Sample s;
  s.T = T; s.H = H; s.W = W;
  s.video = video.data();
  s.audio_len = L;
  s.audio = audio.data();
  s.text = rows.data();
  s.text_len = 64;
  s.t = 0.5f;
  int moe = 0;
  for (bool b : cfg.moe) { moe += b ? 1 : 0; }
  ASSERT_TRUE(moe > 0);
  // Each run engaged as asked: every MoE layer held, in int8 or not, and
  // (int8) its own kernel dispatched -- else the two are one route.
  auto run = [&](const char* i8, const char* rot, std::vector<float>* vv,
                 std::vector<float>* va) {
    setenv("VPIPE_MAGI2_I8_EXPERTS", i8, 1);
    setenv("VPIPE_MAGI2_I8_ROT", rot, 1);
    auto m = genai::MetalMagi2Dit::load(ws, mc, cfg, &err);
    unsetenv("VPIPE_MAGI2_I8_EXPERTS");
    unsetenv("VPIPE_MAGI2_I8_ROT");
    if (!m) { return false; }
    std::vector<std::vector<float>> v, a;
    if (!m->forward(std::vector<const genai::MetalMagi2Dit::Sample*>{&s}, &v,
                    &a, &err)) {
      return false;
    }
    const bool on = *i8 == '1';
    const bool engaged =
        m->uses_i8_experts() == on && m->moe_held() == moe &&
        (m->i8_expert_dispatches() > 0) == on &&
        m->i8_experts_rotated() == (on && *rot == '1');
    if (!engaged) {
      std::printf("[magi2] int8 experts %s: not engaged as asked\n", i8);
      return false;
    }
    *vv = std::move(v[0]);
    *va = std::move(a[0]);
    return true;
  };
  std::vector<float> bv, ba, qv, qa, rv, ra;
  ASSERT_TRUE(run("0", "0", &bv, &ba));
  ASSERT_TRUE(run("1", "0", &qv, &qa));
  ASSERT_TRUE(run("1", "1", &rv, &ra));
  const double dv = rel(qv, bv), da = rel(qa, ba);
  const double tv = rel(rv, bv), ta = rel(ra, ba);
  std::printf("[magi2] int8 experts: %.2e / %.2e from bf16's (video / "
              "audio), turned %.2e / %.2e\n", dv, da, tv, ta);
  EXPECT_TRUE(dv > 0 && dv < 3e-2 && da < 3e-2 && tv > 0 && tv < 3e-2 &&
              ta < 3e-2);
}

// magi2-model-config hands the refine keys on when set, none when not,
// and refuses a refine given half (width without height) or too small;
// with `model: base` it speaks for MAGI-2 itself (family magi2-base).
TEST(magi2, the_model_config_carries_the_refine)
{
  Session sess;
  auto make = [](std::vector<std::pair<std::string, FlexData>> kv) {
    FlexData c = FlexData::make_object();
    for (auto& [k, v] : kv) { c.as_object().insert(k, std::move(v)); }
    return c;
  };
  {
    Magi2ModelConfigStage s(&sess, "a", std::vector<InEdge>{},
                            make({{"refine_width", FlexData::make_int(1920)},
                                  {"refine_height", FlexData::make_int(1088)},
                                  {"refine_steps", FlexData::make_int(5)}}));
    EXPECT_TRUE(s.config_error().empty());
    FlexData out = s.resolved_config();
    const genai::magi2::RefineAsk ra = genai::magi2::refine_ask(&out);
    EXPECT_TRUE(ra.on() && ra.grid_w() == 120 && ra.grid_h() == 68 &&
                ra.steps == 5 && ra.shift == 5.0 && ra.guidance == 2.0);
  }
  {
    Magi2ModelConfigStage s(&sess, "b", std::vector<InEdge>{},
                            make({{"steps", FlexData::make_int(50)}}));
    FlexData out = s.resolved_config();
    EXPECT_TRUE(s.config_error().empty() &&
                !genai::magi2::refine_ask(&out).on());
  }
  {
    Magi2ModelConfigStage s(&sess, "c", std::vector<InEdge>{},
                            make({{"refine_width", FlexData::make_int(1920)}}));
    EXPECT_TRUE(!s.config_error().empty());
  }
  {
    Magi2ModelConfigStage s(&sess, "d", std::vector<InEdge>{},
                            make({{"refine_width", FlexData::make_int(8)},
                                  {"refine_height", FlexData::make_int(8)}}));
    EXPECT_TRUE(!s.config_error().empty());
  }
  // `model: base`: family magi2-base, its own keys alone (guidance keys a
  // form may write are not passed on), its refine (the preview's refiner,
  // an option) carried; steps 0 leaves the release's count.
  {
    Magi2ModelConfigStage s(
        &sess, "e", std::vector<InEdge>{},
        make({{"model", FlexData::make_string("base")},
              {"steps", FlexData::make_int(12)},
              {"shift", FlexData::make_real(5.0)},
              {"audio_shift", FlexData::make_real(2.5)},
              {"video_guidance", FlexData::make_real(5.0)},
              {"preview_vae", FlexData::make_string("/t/taew2_2")}}));
    EXPECT_TRUE(s.config_error().empty());
    FlexData out = s.resolved_config();
    auto o = out.as_object();
    EXPECT_TRUE(model_config::family_of(out) == "magi2-base");
    EXPECT_TRUE(o.contains("steps") && o.at("steps").as_int(0) == 12 &&
                o.at("shift").as_real(0) == 5.0 &&
                o.at("audio_shift").as_real(0) == 2.5 &&
                !o.contains("video_guidance") &&
                o.contains("preview_vae"));
  }
  {
    Magi2ModelConfigStage s(&sess, "f", std::vector<InEdge>{},
                            make({{"model", FlexData::make_string("base")},
                                  {"steps", FlexData::make_int(0)}}));
    FlexData out = s.resolved_config();
    EXPECT_TRUE(s.config_error().empty() &&
                !out.as_object().contains("steps"));
  }
  {
    Magi2ModelConfigStage s(
        &sess, "g", std::vector<InEdge>{},
        make({{"model", FlexData::make_string("base")},
              {"refine_width", FlexData::make_int(1920)},
              {"refine_height", FlexData::make_int(1088)},
              {"refine_steps", FlexData::make_int(4)},
              {"refine_guidance", FlexData::make_real(2.0)},
              {"video_guidance", FlexData::make_real(5.0)}}));
    EXPECT_TRUE(s.config_error().empty());
    FlexData out = s.resolved_config();
    auto o = out.as_object();
    const genai::magi2::RefineAsk ra = genai::magi2::refine_ask(&out);
    EXPECT_TRUE(model_config::family_of(out) == "magi2-base" && ra.on() &&
                ra.grid_w() == 120 && ra.grid_h() == 68 && ra.steps == 4 &&
                !o.contains("video_guidance"));
  }
  {
    // dit_dir (magi2-dit-dir/1): the base's, carried as given; "" left
    // out; refused for the preview.
    Magi2ModelConfigStage s(
        &sess, "h", std::vector<InEdge>{},
        make({{"model", FlexData::make_string("base")},
              {"dit_dir", FlexData::make_string("/m/magi2.safetensors")}}));
    const FlexData out = s.resolved_config();
    EXPECT_TRUE(s.config_error().empty() &&
                genai::magi2::dit_dir_of(&out) == "/m/magi2.safetensors");
    Magi2ModelConfigStage e(
        &sess, "h2", std::vector<InEdge>{},
        make({{"model", FlexData::make_string("base")},
              {"dit_dir", FlexData::make_string("")}}));
    const FlexData eo = e.resolved_config();
    EXPECT_TRUE(e.config_error().empty() &&
                !eo.as_object().contains("dit_dir"));
    Magi2ModelConfigStage pv(
        &sess, "h3", std::vector<InEdge>{},
        make({{"dit_dir", FlexData::make_string("/m/magi2.safetensors")}}));
    EXPECT_TRUE(!pv.config_error().empty());
  }
  {
    // Half a refine, or 0 written by a form for both (unset), on either.
    Magi2ModelConfigStage s(
        &sess, "g2", std::vector<InEdge>{},
        make({{"model", FlexData::make_string("base")},
              {"refine_width", FlexData::make_int(1920)}}));
    EXPECT_TRUE(!s.config_error().empty());
    Magi2ModelConfigStage z(
        &sess, "g3", std::vector<InEdge>{},
        make({{"model", FlexData::make_string("base")},
              {"refine_width", FlexData::make_int(0)},
              {"refine_height", FlexData::make_int(0)}}));
    const FlexData zo = z.resolved_config();
    EXPECT_TRUE(z.config_error().empty() &&
                !genai::magi2::refine_ask(&zo).on());
  }
  {
    Magi2ModelConfigStage s(&sess, "h", std::vector<InEdge>{},
                            make({{"model", FlexData::make_string("large")}}));
    EXPECT_TRUE(!s.config_error().empty());
  }
  {
    // Unsaid: the preview, as before; audio_shift is not its key.
    Magi2ModelConfigStage s(&sess, "i", std::vector<InEdge>{},
                            make({{"audio_shift", FlexData::make_real(2.0)}}));
    FlexData out = s.resolved_config();
    EXPECT_TRUE(model_config::family_of(out) == "magi2" &&
                !out.as_object().contains("audio_shift"));
  }
  // The release floors pixels to whole cells: 1080 is 67 cells, 1072 px.
  FlexData f = FlexData::make_object();
  f.as_object().insert("refine_width", FlexData::make_int(1920));
  f.as_object().insert("refine_height", FlexData::make_int(1080));
  EXPECT_TRUE(genai::magi2::refine_ask(&f).grid_h() == 67);
}

// ---- ACCELERATION: the int8 GEMM tiers and SageAttention ----------------
//
// Against the WIDE goldens -- `dump_magi2_golden.py wide` (the preview DiT
// at 1024 wide, a 1152-row video span) and `refiner --hidden 1024 --cases`
// (5616 video tokens) -- which clear the int8 tiers' floors: every block
// projection 1024 deep or more (the accurate tier's K) and over 1024 rows
// (its row floor); the text and audio spans stay under it, so the dense
// fall-back runs beside the int8 route. Below those floors a golden
// exercises nothing.
namespace {

// The preview's wide cases under `dit` (fp32's MoE picks forced, so a near
// tie does not decide it): the worst of each case's video and audio
// distance from fp32 as a multiple of the reference's own bf16 distance.
double
preview_worst_ratio(genai::MetalMagi2Dit& dit, const fs::path& g)
{
  double worst = 0.0;
  for (const char* nm : {"t2v", "i2v"}) {
    Case c;
    if (!load_case(g / nm, &c)) { return 1e30; }
    const genai::MetalMagi2Dit::Sample s = sample_of(c, dit.config());
    force_golden_routes(dit, g / nm, s);
    std::vector<float> vv, va;
    std::string err;
    if (!dit.forward(s, &vv, &va, &err)) {
      std::printf("[magi2] %s: %s\n", nm, err.c_str());
      return 1e30;
    }
    worst = std::max({worst, rel(vv, c.vv32) / rel(c.vvbf, c.vv32),
                      rel(va, c.va32) / rel(c.vabf, c.va32)});
  }
  return worst;
}

struct RefinerCase {
  genai::MetalMagi2Refiner::Sample s;
  std::vector<float> video, text, v32;
  double bar = 0.0;
};

bool
load_refiner_case(const fs::path& d, genai::MetalMagi2Refiner::Config* cfg,
                  RefinerCase* rc)
{
  const FlexData meta = read_json(d / "meta.json");
  if (!meta.is_object()) { return false; }
  auto o = meta.as_object();
  const FlexData blk = o.at("block");
  const FlexData rad = o.at("radius");
  for (int a = 0; a < 3; ++a) {
    cfg->block[a] = (int)blk.as_array()[(std::size_t)a].as_int(0);
    cfg->radius[a] = (int)rad.as_array()[(std::size_t)a].as_int(0);
  }
  rc->video = read_f32(d / "video.bin");
  rc->text = read_f32(d / "text.bin");
  rc->v32 = read_f32(d / "vel_fp32.bin");
  rc->s.T = (int)o.at("T").as_int(0);
  rc->s.H = (int)o.at("H").as_int(0);
  rc->s.W = (int)o.at("W").as_int(0);
  rc->s.video = rc->video.data();
  rc->s.text_len = (int)o.at("text").as_int(0);
  rc->s.text = rc->text.data();
  rc->bar = o.at("bar").as_real(0.0);
  return !rc->v32.empty() && rc->bar > 0.0;
}

// The batch of two the preview runs a guided step as: the wide golden's
// cases, their tokens and inputs (what scratch_bytes is asked for).
struct PreviewBatch {
  Case cs[2];
  std::vector<genai::MetalMagi2Dit::Sample> smp;
  int n = 0, inputs = 0;
};

bool
load_preview_batch(const fs::path& g, const genai::MetalMagi2Dit::Config& c,
                   PreviewBatch* b)
{
  if (!load_case(g / "t2v", &b->cs[0]) || !load_case(g / "i2v", &b->cs[1])) {
    return false;
  }
  b->smp = {sample_of(b->cs[0], c), sample_of(b->cs[1], c)};
  for (const auto& sm : b->smp) {
    const auto L = genai::MetalMagi2Dit::layout(
        sm, std::vector<float>((std::size_t)c.head_dim / 8, 1.0f));
    b->n = std::max(b->n, L.n);
    int in = c.video_c * sm.T * sm.H * sm.W + c.audio_c * sm.audio_len +
             c.text_c * (sm.text_len + (int)sm.images.size());
    for (const auto& im : sm.images) { in += c.video_c * im.h * im.w; }
    b->inputs = std::max(b->inputs, in);
  }
  return true;
}

// One acceleration arm of both DiTs: the int8 tier (-1 none) and Sage.
struct Arm {
  const char* name;
  int tier;
  bool sage, pv8;
  double bar;     // the worst distance from fp32 allowed, x ref bf16's
};

// The arm's preview: engaged as asked, held == planned, within its bar,
// and two guided steps' device growth within the plan's scratch.
bool
check_preview_arm(metal_compute::MetalCompute* mc,
                  const std::shared_ptr<genai::WeightSet>& ws,
                  const genai::MetalMagi2Dit::Config& base,
                  const fs::path& g, const Arm& a)
{
  genai::MetalMagi2Dit::Config cfg = base;
  cfg.i8_tier = genai::magi2::effective_i8_tier(a.tier, true);
  cfg.sage.enabled = a.sage;
  cfg.sage.pv8 = a.pv8;
  std::string err;
  auto dit = genai::MetalMagi2Dit::load(ws, mc, cfg, &err);
  if (!dit) {
    std::printf("[magi2] preview %s: %s\n", a.name, err.c_str());
    return false;
  }
  // The experts as held (int8 on a lossy tier), as the plan books them.
  genai::magi2::DitPlan dp;
  const bool planned = genai::magi2::dit_plan(g.string(), &dp) &&
                       dp.held_expert(cfg.i8_tier) ==
                           dit->held_expert_layer_bytes();
  const std::size_t want =
      genai::MetalMagi2Dit::trunk_bytes(*ws, cfg) +
      (std::size_t)dit->moe_held() * dit->held_expert_layer_bytes();
  const std::size_t held = dit->resident_bytes();
  const double r = preview_worst_ratio(*dit, g);
  PreviewBatch pb;
  if (!load_preview_batch(g, cfg, &pb)) { return false; }
  const std::size_t booked =
      genai::MetalMagi2Dit::scratch_bytes(cfg, pb.n, 2, pb.inputs, true);
  dit->release_scratch();
  bool ok = true;
  // Two guided steps: the int8 tier's tuner runs the shapes the first
  // met at the top of the second.
  const std::size_t grew = device_peak_of_(mc, [&] {
    for (int step = 0; step < 2 && ok; ++step) {
      for (auto& sm : pb.smp) { sm.step = step; }
      std::vector<std::vector<float>> vv, va;
      ok = dit->forward(std::vector<const genai::MetalMagi2Dit::Sample*>{
                            &pb.smp[0], &pb.smp[1]},
                        &vv, &va, &err);
    }
  });
  const bool engaged =
      dit->i8_tier() == cfg.i8_tier && (a.tier < 0 || dit->i8_gemms() > 0) &&
      dit->sage_on() == a.sage && (!a.sage || dit->sage_calls() > 0) &&
      (dit->sage_pv8_calls() > 0) == (a.sage && a.pv8);
  // Where the routed experts run in int8 too the gross bar is 6: they add
  // a W8A8 product's rounding to the tier's own (token_plain read 4.95x
  // against 4.57x with bf16 experts on an M5 Ultra); a broken route still
  // reads 10x and more.
  const double bar = dit->uses_i8_experts() ? std::max(a.bar, 6.0) : a.bar;
  const bool pass = ok && engaged && planned && held <= want &&
                    want - held <= want / 50 && r <= bar &&
                    grew <= booked;
  std::printf("[magi2] preview %-16s tier %-11s %3ld int8 / %3ld dense "
              "GEMMs, sage %ld (pv8 %ld): %.2fx ref bf16 (bar %.1f); held "
              "%.1f MB (planned %.1f); %.2f MB grew, %.2f booked %s\n",
              a.name, genai::magi2::tier_name(dit->i8_tier()),
              dit->i8_gemms(), dit->dense_gemms(), dit->sage_calls(),
              dit->sage_pv8_calls(), r, bar, held / 1048576.0,
              want / 1048576.0, grew / 1048576.0, booked / 1048576.0,
              pass ? "ok" : "FAIL");
  return pass;
}

// The arm's refiner, likewise.
bool
check_refiner_arm(metal_compute::MetalCompute* mc,
                  const std::shared_ptr<genai::WeightSet>& ws,
                  const genai::MetalMagi2Refiner::Config& base,
                  const fs::path& g, const Arm& a)
{
  genai::MetalMagi2Refiner::Config cfg = base;
  RefinerCase rc;
  if (!load_refiner_case(g / "release_blocks", &cfg, &rc)) { return false; }
  cfg.i8_tier = genai::magi2::effective_i8_tier(a.tier, true);
  cfg.sage.enabled = a.sage;
  cfg.sage.pv8 = a.pv8;
  std::string err;
  auto m = genai::MetalMagi2Refiner::load(ws, mc, cfg, &err);
  if (!m) {
    std::printf("[magi2] refiner %s: %s\n", a.name, err.c_str());
    return false;
  }
  const std::size_t want = genai::MetalMagi2Refiner::weight_bytes(*ws, cfg);
  const std::size_t held = m->resident_bytes();
  std::vector<float> v;
  bool ok = m->forward(rc.s, &v, &err);
  const double r = ok ? rel(v, rc.v32) / rc.bar : 1e30;
  const std::size_t booked = genai::MetalMagi2Refiner::scratch_bytes(
      cfg, rc.s.T, rc.s.H, rc.s.W, rc.s.text_len, m->uses_nax_attention());
  m->release_scratch();
  const std::size_t grew = device_peak_of_(mc, [&] {
    for (int step = 0; step < 2 && ok; ++step) {
      rc.s.step = step;
      ok = m->forward(rc.s, &v, &err);
    }
  });
  const bool engaged =
      m->i8_tier() == cfg.i8_tier && (a.tier < 0 || m->i8_gemms() > 0) &&
      m->sage_on() == a.sage && (!a.sage || m->sage_calls() > 0) &&
      (m->sage_pv8_calls() > 0) == (a.sage && a.pv8);
  const bool pass =
      ok && engaged && held == want && r <= a.bar && grew <= booked;
  std::printf("[magi2] refiner %-16s tier %-11s %3ld int8 / %3ld dense "
              "GEMMs, sage %ld (pv8 %ld): %.2fx ref bf16 (bar %.1f); held "
              "%.1f MB (planned %.1f); %.2f MB grew, %.2f booked %s\n",
              a.name, genai::magi2::tier_name(m->i8_tier()), m->i8_gemms(),
              m->dense_gemms(), m->sage_calls(), m->sage_pv8_calls(), r,
              a.bar, held / 1048576.0, want / 1048576.0, grew / 1048576.0,
              booked / 1048576.0, pass ? "ok" : "FAIL");
  return pass;
}

}  // namespace

// THE INT8 TIERS AND SAGEATTENTION on both DiTs (matrix cores): each arm
// ENGAGED as asked (int8 GEMMs counted; Sage's calls, and its P*V's only
// where asked), its weights held at what the plan books (a holding tier's
// layout in place of the bf16), the velocity within its bar of the fp32
// reference -- a multiple of the reference's own bf16 distance -- and two
// steps' device growth within the plan's scratch (the int8 context, its
// tuner and Sage's prologue in it). Without matrix cores every tier
// declines: the engine says -1, and the models load at -1.
TEST(magi2, the_acceleration_tiers_hold_their_bars)
{
  const char* gp = std::getenv("VPIPE_MAGI2_WIDE_GOLDEN");
  const char* gr = std::getenv("VPIPE_MAGI2_REFINER_WIDE_GOLDEN");
  if (gp == nullptr && gr == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  if (!mc->supports_matrix_cores()) {
    EXPECT_TRUE(genai::magi2::effective_i8_tier(2, false) == -1);
    genai::sage::Config sc;
    sc.enabled = true;
    EXPECT_TRUE(!genai::magi2::sage_runs(sc, false));
    std::printf("[magi2] no matrix cores: the tiers decline -- SKIPPED\n");
    return;
  }
  // The bars: the bf16 kernels at 1.5x the reference's own bf16 distance
  // (as the plain goldens); SageAttention 1.5x too, its int8 QK and P*V
  // being far under the projections' rounding; the int8 tiers a GROSS bar
  // of 5x -- on these random weights each int8 GEMM's ~1e-2 against bf16's
  // ~4e-3 sets their distance at 2.7-3.9x, and a broken route (a layout
  // read at the wrong group, a slab off by a modality) is 10x and more.
  const Arm arms[] = {
      {"bf16", -1, false, false, 1.5},
      {"accurate", 0, false, false, 5.0},
      {"fast", 1, false, false, 5.0},
      {"token", 2, false, false, 5.0},
      {"token_plain", 3, false, false, 5.0},
      {"sage", -1, true, false, 1.5},
      {"sage+pv8", -1, true, true, 1.5},
      {"token+sage+pv8", 2, true, true, 5.0},
  };
  if (gp != nullptr) {
    auto ws = genai::WeightSet::open(gp, nullptr);
    ASSERT_TRUE(ws != nullptr);
    genai::MetalMagi2Dit::Config cfg;
    std::string err;
    ASSERT_TRUE(genai::MetalMagi2Dit::config_from_weights(*ws, &cfg, &err));
    for (const Arm& a : arms) {
      EXPECT_TRUE(check_preview_arm(mc, ws, cfg, gp, a));
    }
  }
  if (gr != nullptr) {
    auto ws = genai::WeightSet::open(gr, nullptr);
    ASSERT_TRUE(ws != nullptr);
    genai::MetalMagi2Refiner::Config cfg;
    std::string err;
    ASSERT_TRUE(
        genai::MetalMagi2Refiner::config_from_weights(*ws, &cfg, &err));
    for (const Arm& a : arms) {
      EXPECT_TRUE(check_refiner_arm(mc, ws, cfg, gr, a));
    }
  }
}

// THE PLAN AT EACH TIER, off the release's headers alone: the family's
// plan extension, told the acceleration bag and whether the box has
// matrix cores, books both DiTs at what a load at that tier holds (a
// holding tier's claims carry the smaller figure) and adds the int8 and
// Sage scratch to the denoise; told no matrix cores, it books bf16.
TEST(magi2, the_acceleration_is_in_the_plan)
{
  const char* m = std::getenv("VPIPE_MAGI2_TEST_MODEL_PATH");
  if (m == nullptr) { return; }
  const std::string root = fs::path(m).parent_path().string();
  genai::magi2::Layout l;
  ASSERT_TRUE(genai::magi2::resolve_layout(root, &l));
  auto* vf = genai::VideoModelRegistry::get().claim_for(nullptr, root, "");
  ASSERT_TRUE(vf != nullptr);
  auto* plan = static_cast<genai::VideoConfigPlan*>(
      vf->query_extension(genai::kVideoConfigPlanExt));
  ASSERT_TRUE(plan != nullptr);
  FlexData mcfg = FlexData::make_object();
  mcfg.as_object().insert("refine_width", FlexData::make_int(1920));
  mcfg.as_object().insert("refine_height", FlexData::make_int(1088));
  auto bag = [](bool i8, const char* tier, bool sage, bool pv8) {
    FlexData b = FlexData::make_object();
    genai::accel::set_flag(&b, genai::accel::kI8Gemm, i8);
    genai::accel::set_text(&b, genai::accel::kI8GemmTier, tier);
    genai::accel::set_flag(&b, genai::accel::kSageAttn, sage);
    genai::accel::set_flag(&b, genai::accel::kSagePv8, pv8);
    return b;
  };
  struct Got {
    std::size_t dit_held = 0, refiner_held = 0, denoise = 0;
  };
  auto ask = [&](const FlexData& b, bool mx) {
    genai::VideoPlanContext ctx;
    ctx.model_config = &mcfg;
    ctx.accel = &b;
    ctx.matrix_cores = mx;
    Got got;
    for (const auto& h : plan->config_holdings(root, ctx)) {
      (h.source == l.refiner ? got.refiner_held : got.dit_held) = h.preload;
    }
    got.denoise =
        plan->config_denoise_scratch_bytes(root, 896, 512, 125, ctx);
    return got;
  };
  genai::magi2::DitPlan p;
  genai::magi2::RefinerPlan rp;
  ASSERT_TRUE(genai::magi2::dit_plan(l.preview, &p) &&
              genai::magi2::refiner_plan(l.refiner, &rp));
  const Got off = ask(bag(false, "accurate", false, false), true);
  const Got acc = ask(bag(true, "accurate", false, false), true);
  const Got tok = ask(bag(true, "token", true, true), true);
  const Got m4 = ask(bag(true, "token", true, true), false);
  std::printf("[magi2] plan, bf16: DiT %.2f GB, refiner %.2f GB, denoise "
              "%.2f GB\n", off.dit_held / 1e9, off.refiner_held / 1e9,
              off.denoise / 1e9);
  std::printf("[magi2] plan, accurate: DiT %.2f GB, refiner %.2f GB, "
              "denoise %.2f GB\n", acc.dit_held / 1e9, acc.refiner_held / 1e9,
              acc.denoise / 1e9);
  std::printf("[magi2] plan, token + sage_pv8: DiT %.2f GB (trunk %.2f of "
              "%.2f), refiner %.2f GB, denoise %.2f GB; told no matrix "
              "cores: %.2f / %.2f / %.2f\n", tok.dit_held / 1e9,
              p.trunk(2) / 1e9, p.trunk() / 1e9, tok.refiner_held / 1e9,
              tok.denoise / 1e9, m4.dit_held / 1e9, m4.refiner_held / 1e9,
              m4.denoise / 1e9);
  EXPECT_TRUE(off.dit_held == genai::magi2::dit_preload_bytes(p, -1) &&
              off.refiner_held == rp.weights(-1));
  EXPECT_TRUE(acc.dit_held == off.dit_held &&
              acc.refiner_held == off.refiner_held &&
              acc.denoise > off.denoise);
  EXPECT_TRUE(tok.dit_held == genai::magi2::dit_preload_bytes(p, 2) &&
              tok.dit_held < off.dit_held &&
              tok.refiner_held == rp.weights(2) &&
              tok.refiner_held < off.refiner_held &&
              tok.denoise > off.denoise);
  EXPECT_TRUE(m4.dit_held == off.dit_held &&
              m4.refiner_held == off.refiner_held &&
              m4.denoise == off.denoise);
  // The claims carry the held figure where a tier holds less.
  genai::VideoPlanContext ctx;
  ctx.model_config = &mcfg;
  const FlexData tb = bag(true, "token", false, false);
  ctx.accel = &tb;
  ctx.matrix_cores = true;
  std::size_t claimed_dit = 0, claimed_ref = 0;
  for (const ResourceClaim& c : plan->config_resources(root, ctx)) {
    if (c.kind != model_memory::kWeightsKind) { continue; }
    const auto hb = c.extra.is_object() && c.extra.as_object().contains(
                                               "held_bytes")
                        ? (std::size_t)c.extra.as_object()
                              .at("held_bytes").as_int(0)
                        : 0;
    (c.key == l.refiner ? claimed_ref : claimed_dit) = hb;
  }
  EXPECT_TRUE(claimed_dit == genai::magi2::dit_preload_bytes(p, 2) &&
              claimed_ref == rp.weights(2));
}

// THE ROUTED EXPERTS ON THE MATRIX CORES (magi2_nax.metal; M5): the
// preview's wide cases with fp32's picks forced, the matrix-core expert
// kernel against the simdgroup one (VPIPE_MAGI2_NO_NAX_MOE=1) and both
// against the fp32 reference. The two compute the same products in other
// orders, each rounding h to bf16 at the same point: they agree far inside
// the reference's own bf16 distance, and each holds the bar.
TEST(magi2, the_experts_on_the_matrix_cores_are_the_simdgroup_kernels)
{
  const char* g = std::getenv("VPIPE_MAGI2_WIDE_GOLDEN");
  if (g == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  if (!mc->supports_matrix_cores()) {
    std::printf("[magi2] no matrix cores -- SKIPPED\n");
    return;
  }
  auto ws = genai::WeightSet::open(g, nullptr);
  ASSERT_TRUE(ws != nullptr);
  genai::MetalMagi2Dit::Config cfg;
  std::string err;
  ASSERT_TRUE(genai::MetalMagi2Dit::config_from_weights(*ws, &cfg, &err));
  struct Run {
    std::vector<std::vector<float>> vv, va;
    bool nax = false;
    long dispatches = 0;
  };
  auto run = [&](bool nax) {
    Run r;
    if (!nax) { setenv("VPIPE_MAGI2_NO_NAX_MOE", "1", 1); }
    auto dit = genai::MetalMagi2Dit::load(ws, mc, cfg, &err);
    unsetenv("VPIPE_MAGI2_NO_NAX_MOE");
    if (!dit) { return r; }
    r.nax = dit->uses_nax_experts();
    for (const char* nm : {"t2v", "i2v"}) {
      Case c;
      if (!load_case(fs::path(g) / nm, &c)) { return r; }
      const auto s = sample_of(c, dit->config());
      force_golden_routes(*dit, fs::path(g) / nm, s);
      std::vector<float> vv, va;
      if (!dit->forward(s, &vv, &va, &err)) { return r; }
      r.vv.push_back(std::move(vv));
      r.va.push_back(std::move(va));
    }
    r.dispatches = dit->nax_expert_dispatches();
    return r;
  };
  const Run nax = run(true), sg = run(false);
  ASSERT_TRUE(nax.vv.size() == 2 && sg.vv.size() == 2);
  EXPECT_TRUE(nax.nax && nax.dispatches > 0 && !sg.nax &&
              sg.dispatches == 0);
  int i = 0;
  for (const char* nm : {"t2v", "i2v"}) {
    Case c;
    ASSERT_TRUE(load_case(fs::path(g) / nm, &c));
    const double bv = rel(c.vvbf, c.vv32), ba = rel(c.vabf, c.va32);
    const double nv = rel(nax.vv[(std::size_t)i], c.vv32) / bv;
    const double na = rel(nax.va[(std::size_t)i], c.va32) / ba;
    const double sv = rel(sg.vv[(std::size_t)i], c.vv32) / bv;
    const double sa = rel(sg.va[(std::size_t)i], c.va32) / ba;
    const double dv = rel(nax.vv[(std::size_t)i], sg.vv[(std::size_t)i]);
    const double da = rel(nax.va[(std::size_t)i], sg.va[(std::size_t)i]);
    std::printf("[magi2] %s experts: matrix-core %.2f / %.2f x ref bf16, "
                "simdgroup %.2f / %.2f (video / audio); the two %.2e / "
                "%.2e apart (ref bf16 %.2e / %.2e)\n", nm, nv, na, sv, sa,
                dv, da, bv, ba);
    EXPECT_TRUE(nv <= 1.5 && na <= 1.5 && sv <= 1.5 && sa <= 1.5);
    EXPECT_TRUE(dv < 0.5 * bv && da < 0.5 * ba);
    ++i;
  }
}

// THE STAGED EXPERT KERNEL (magi2_moe_expert_tg: the route a GPU without
// matrix cores takes) against the first simdgroup kernel
// (VPIPE_MAGI2_MOE_SG=1) and both against the fp32 reference, on the
// preview's wide cases with fp32's picks forced. On an M5 the matrix-core
// route is turned off for both. The same products in another order, h
// rounded to bf16 at the same point: each holds the bar, and they agree
// far inside the reference's own bf16 distance.
TEST(magi2, the_staged_experts_are_the_simdgroup_kernels)
{
  const char* g = std::getenv("VPIPE_MAGI2_WIDE_GOLDEN");
  if (g == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  auto ws = genai::WeightSet::open(g, nullptr);
  ASSERT_TRUE(ws != nullptr);
  genai::MetalMagi2Dit::Config cfg;
  std::string err;
  ASSERT_TRUE(genai::MetalMagi2Dit::config_from_weights(*ws, &cfg, &err));
  struct Run {
    std::vector<std::vector<float>> vv, va;
    bool staged = false;
  };
  auto run = [&](bool staged) {
    Run r;
    setenv("VPIPE_MAGI2_NO_NAX_MOE", "1", 1);
    if (!staged) { setenv("VPIPE_MAGI2_MOE_SG", "1", 1); }
    auto dit = genai::MetalMagi2Dit::load(ws, mc, cfg, &err);
    unsetenv("VPIPE_MAGI2_NO_NAX_MOE");
    unsetenv("VPIPE_MAGI2_MOE_SG");
    if (!dit) { return r; }
    r.staged = dit->uses_staged_experts() && !dit->uses_nax_experts();
    for (const char* nm : {"t2v", "i2v"}) {
      Case c;
      if (!load_case(fs::path(g) / nm, &c)) { return r; }
      const auto s = sample_of(c, dit->config());
      force_golden_routes(*dit, fs::path(g) / nm, s);
      std::vector<float> vv, va;
      if (!dit->forward(s, &vv, &va, &err)) { return r; }
      r.vv.push_back(std::move(vv));
      r.va.push_back(std::move(va));
    }
    return r;
  };
  const Run tg = run(true), sg = run(false);
  ASSERT_TRUE(tg.vv.size() == 2 && sg.vv.size() == 2);
  EXPECT_TRUE(tg.staged && !sg.staged);
  int i = 0;
  for (const char* nm : {"t2v", "i2v"}) {
    Case c;
    ASSERT_TRUE(load_case(fs::path(g) / nm, &c));
    const double bv = rel(c.vvbf, c.vv32), ba = rel(c.vabf, c.va32);
    const double tv = rel(tg.vv[(std::size_t)i], c.vv32) / bv;
    const double ta = rel(tg.va[(std::size_t)i], c.va32) / ba;
    const double sv = rel(sg.vv[(std::size_t)i], c.vv32) / bv;
    const double sa = rel(sg.va[(std::size_t)i], c.va32) / ba;
    const double dv = rel(tg.vv[(std::size_t)i], sg.vv[(std::size_t)i]);
    const double da = rel(tg.va[(std::size_t)i], sg.va[(std::size_t)i]);
    std::printf("[magi2] %s experts: staged %.2f / %.2f x ref bf16, first "
                "simdgroup %.2f / %.2f (video / audio); the two %.2e / "
                "%.2e apart (ref bf16 %.2e / %.2e)\n", nm, tv, ta, sv, sa,
                dv, da, bv, ba);
    EXPECT_TRUE(tv <= 1.5 && ta <= 1.5 && sv <= 1.5 && sa <= 1.5);
    EXPECT_TRUE(dv < 0.5 * bv && da < 0.5 * ba);
    ++i;
  }
}

namespace {

// TWO RANKS IN ONE PROCESS (tensor-parallel.h): each exchange leaves this
// rank's partial under its `seq` and takes the peer's of the same `seq`.
// A peer that never comes fails the exchange after a minute.
struct Magi2PairLink {
  std::mutex              mu;
  std::condition_variable cv;
  struct Entry {
    std::vector<std::uint8_t> part[2];
    bool has[2] = {false, false};
    int  taken = 0;
  };
  std::map<std::uint64_t, Entry> at;
  std::atomic<int>               mismatched{0};
};

struct Magi2PairChannel final : genai::TpChannel {
  std::shared_ptr<Magi2PairLink> link;
  int                            me = 0;
  std::atomic<std::uint64_t>     next{0};
  std::atomic<int>               out_of_step{0};
  std::atomic<std::uint64_t>     exchanges{0};
  // A rank FALLING BEHIND: its exchange `stall_at` handed over that much
  // later -- as a rank's CPU waiting on its streamed experts' read, or
  // paging, holds its partial back from the other.
  std::uint64_t                  stall_at = ~std::uint64_t(0);
  int                            stall_ms = 0;
  Magi2PairChannel(std::shared_ptr<Magi2PairLink> l, int r)
      : link(std::move(l)), me(r)
  {
  }
  bool exchange(const void* partial, void* others, std::size_t bytes,
                genai::TpDType, std::uint64_t seq, std::string* err) override
  {
    if (seq != next.fetch_add(1)) { out_of_step.fetch_add(1); }
    if (seq == stall_at && stall_ms > 0) {
      std::this_thread::sleep_for(std::chrono::milliseconds(stall_ms));
    }
    const auto* p = static_cast<const std::uint8_t*>(partial);
    std::unique_lock<std::mutex> lk(link->mu);
    Magi2PairLink::Entry& e = link->at[seq];
    e.part[me].assign(p, p + bytes);
    e.has[me] = true;
    link->cv.notify_all();
    if (!link->cv.wait_for(lk, std::chrono::seconds(60),
                           [&]() { return e.has[1 - me]; })) {
      if (err != nullptr) { *err = "the peer never came"; }
      return false;
    }
    if (e.part[1 - me].size() != bytes) {
      link->mismatched.fetch_add(1);
      if (err != nullptr) { *err = "the ranks are out of step"; }
      return false;
    }
    std::memcpy(others, e.part[1 - me].data(), bytes);
    exchanges.fetch_add(1);
    if (++e.taken == 2) { link->at.erase(seq); }
    return true;
  }
};

// Rank r of two: heads [0, h) / [h, n_q), experts [0, f) / [f, E).
genai::MetalMagi2Dit::Config
magi2_rank_(const genai::MetalMagi2Dit::Config& base, int r, int h, int f)
{
  genai::MetalMagi2Dit::Config c = base;
  c.tp = genai::TpShare{};
  c.tp.rank = r;
  c.tp.ranks = 2;
  c.tp.n_heads = base.n_q;
  // The feed-forward counts MoE heads: `f` of them on rank 0.
  c.tp.n_ffn = base.moe_heads_total();
  c.tp.head0 = r == 0 ? 0 : h;
  c.tp.head1 = r == 0 ? h : base.n_q;
  c.tp.ffn0 = r == 0 ? 0 : f;
  c.tp.ffn1 = r == 0 ? f : base.moe_heads_total();
  // Every rank checks the others run its checkpoint (the identity the
  // generation's first exchange).
  c.tp.extra = FlexData::make_object();
  c.tp.extra.as_object().insert_or_assign(genai::tp_extra::kCheckpointId,
                                          FlexData::make_bool(true));
  return c;
}

// Each sample's velocities, video and audio.
struct Magi2Out {
  std::vector<std::vector<float>> v, a;
};

// One forward of `batch` through `m`: with `forced` (a case dir), every
// MoE layer's picks are that case's fp32 ones -- a batch of copies of
// one case -- else free.
bool
magi2_batch_(genai::MetalMagi2Dit& m,
             const std::vector<const genai::MetalMagi2Dit::Sample*>& batch,
             const fs::path& forced, Magi2Out* out, std::string* err)
{
  for (int idx : m.config().layers) { m.force_routes(idx, {}); }
  if (!forced.empty()) { force_golden_routes(m, forced, *batch[0]); }
  return m.forward(batch, &out->v, &out->a, err);
}

}  // namespace

// A RANK PAIR (tensor parallel) IS THE WHOLE MODEL: two ranks of the small
// golden in one process, over an in-process channel, their forwards run at
// once on two threads -- an even share (half the heads, half of each MoE
// head's experts and of every dense width) and an uneven one (a quarter),
// each with its experts held and streamed, each with a batch's exchanges
// overlapped across its samples and in line (VPIPE_MAGI2_TP_LAG=0). Every
// pair: its ranks' velocities BIT-IDENTICAL; with the golden's fp32 picks
// forced (a near tie between bf16 sums would otherwise decide it), each
// case alone and a guided pair of one case, within the unsplit test's bar
// of the fp32 reference (1.5x the release's own bf16 distance) -- the
// partials rounded to bf16 before they are added; a free batch of two
// cases the same bits overlapped and in line; the exchanges two a layer a
// sample, in step; each rank holding what the plan books for its share.
namespace {

// The split checks of a preview DiT over golden `g` (its weights in `ws`):
// `release` -- the release's weights, its layer subset -- one even share
// with its experts streamed, the holding unchecked (trunk_bytes books the
// whole checkpoint, which a subset does not hold); else both shares, held
// and streamed, and the acceleration arm on matrix cores. `model`: where
// the weights are, if not the golden's own (a pack made of it: the plan
// read there); `pack`: the bar is the unsplit model's own distance (a
// pack's sits past the bf16 bar) plus a quarter, at least the bf16 bar.
bool
check_preview_split_(metal_compute::MetalCompute* mc,
                     const std::shared_ptr<genai::WeightSet>& ws,
                     const char* g, const genai::MetalMagi2Dit::Config& cfg,
                     bool release, const char* model = nullptr,
                     bool pack = false)
{
  const char* plan_dir = model != nullptr ? model : g;
  std::string err;
  bool pass = true;
  auto check = [&](bool c, const char* what) {
    if (!c) {
      std::printf("[magi2] split: FAILED %s\n", what);
      pass = false;
    }
    return c;
  };
  const std::vector<std::string> names = {"t2v", "i2v"};
  Case cs[2];
  std::vector<genai::MetalMagi2Dit::Sample> smp;
  for (int i = 0; i < 2; ++i) {
    if (!check(load_case(fs::path(g) / names[(std::size_t)i], &cs[i]),
               "the cases")) {
      return false;
    }
    smp.push_back(sample_of(cs[i], cfg));
  }
  // The batches: each case alone (its picks forced), a guided pair of the
  // first case (forced), and the two cases together (free).
  struct Run {
    std::vector<const genai::MetalMagi2Dit::Sample*> batch;
    int forced = -1;           // the case whose picks are forced
  };
  const std::vector<Run> runs = {{{&smp[0]}, 0},
                                 {{&smp[1]}, 1},
                                 {{&smp[0], &smp[0]}, 0},
                                 {{&smp[0], &smp[1]}, -1}};
  // How far a velocity is from its case's fp32, in units of the release's
  // own bf16 distance (video and audio, the worse).
  auto ratio = [&](const Magi2Out& o, std::size_t i, int c) {
    const double bv = rel(cs[c].vvbf, cs[c].vv32);
    const double ba = rel(cs[c].vabf, cs[c].va32);
    return std::max(rel(o.v[i], cs[c].vv32) / bv,
                    rel(o.a[i], cs[c].va32) / ba);
  };
  auto run_all = [&](genai::MetalMagi2Dit& m, std::vector<Magi2Out>* outs,
                     std::string* e) {
    outs->assign(runs.size(), {});
    for (std::size_t r = 0; r < runs.size(); ++r) {
      const fs::path f = runs[r].forced >= 0
                             ? fs::path(g) / names[(std::size_t)runs[r].forced]
                             : fs::path();
      if (!magi2_batch_(m, runs[r].batch, f, &(*outs)[r], e)) {
        return false;
      }
    }
    return true;
  };
  // The unsplit model's worst forced ratio: what the bar is beside.
  double whole_worst = 0.0;
  {
    auto m = genai::MetalMagi2Dit::load(ws, mc, cfg, &err);
    if (!check(m != nullptr, "the unsplit load")) { return false; }
    std::vector<Magi2Out> w;
    if (!check(run_all(*m, &w, &err), "the unsplit forwards")) {
      return false;
    }
    for (std::size_t r = 0; r + 1 < runs.size(); ++r) {
      for (std::size_t i = 0; i < runs[r].batch.size(); ++i) {
        whole_worst = std::max(whole_worst, ratio(w[r], i, runs[r].forced));
      }
    }
  }
  // ...and on matrix cores the acceleration on a rank's cut widths: the
  // int8 token tier and SageAttention with its int8 P*V (the tiers' own
  // bar: random weights put int8 at its floor).
  struct ShareArm {
    const char* name;
    int h, f;
    bool accel = false;
  };
  std::vector<ShareArm> shares = {{"even", cfg.n_q / 2, cfg.moe_heads / 2},
                                  {"uneven", cfg.n_q / 4,
                                   std::max(1, cfg.moe_heads / 4)}};
  if (release) {
    shares.resize(1);
  } else if (mc->supports_matrix_cores()) {
    shares.push_back({"accel", cfg.n_q / 2, cfg.moe_heads / 2, true});
  }
  const double plain_bar =
      pack ? std::max(1.5, 1.25 * whole_worst) : 1.5;
  for (const ShareArm& sa : shares) {
    for (int resident : {-1, 0}) {
      if (release && resident != 0) { continue; }
      std::vector<Magi2Out> lagged;
      for (int lag : {1, 0}) {
        if (lag == 0) {
          ::setenv("VPIPE_MAGI2_TP_LAG", "0", 1);
        } else {
          ::unsetenv("VPIPE_MAGI2_TP_LAG");
        }
        std::unique_ptr<genai::MetalMagi2Dit> m[2];
        bool loaded = true;
        for (int r = 0; r < 2 && loaded; ++r) {
          genai::MetalMagi2Dit::Config c = magi2_rank_(cfg, r, sa.h, sa.f);
          c.resident_moe = resident;
          if (sa.accel) {
            c.i8_tier = genai::magi2::effective_i8_tier(2, true);
            c.sage.enabled = true;
            c.sage.pv8 = true;
          }
          m[r] = genai::MetalMagi2Dit::load(ws, mc, c, &err);
          if (m[r] == nullptr) {
            std::printf("[magi2] rank %d: %s\n", r, err.c_str());
            loaded = false;
          }
        }
        if (!check(loaded, "the ranks' loads")) { return false; }
        if (!loaded) { return false; }
        // What each rank holds against what the plan books for its share.
        bool booked = true;
        for (int r = 0; r < 2 && !release; ++r) {
          // A held layer at what the rank holds it in: int8 where its
          // int8 experts run (a rank holds whole MoE heads, so it can).
          const std::size_t xb = m[r]->expert_layer_bytes();
          const std::size_t hx =
              m[r]->uses_i8_experts()
                  ? (std::size_t)genai::MetalMagi2Dit::i8_expert_layer_bytes(
                        m[r]->config())
                  : xb;
          const std::size_t want =
              genai::MetalMagi2Dit::trunk_bytes(*ws, m[r]->config()) +
              (std::size_t)m[r]->moe_held() * hx +
              (m[r]->moe_streamed() > 0 ? 2 * xb : 0);
          const std::size_t held = m[r]->resident_bytes();
          // ...and the family's plan of the share says the same, at the
          // tier the rank holds.
          genai::magi2::DitPlan dp;
          const bool planned =
              genai::magi2::dit_plan(plan_dir, m[r]->config().tp, &dp) &&
              dp.trunk(m[r]->config().i8_tier) ==
                  genai::MetalMagi2Dit::trunk_bytes(*ws, m[r]->config()) &&
              dp.expert_layer == m[r]->expert_layer_bytes() &&
              dp.held_expert(m[r]->config().i8_tier) == hx;
          const bool ok = held <= want && want - held <= want / 50 &&
                          planned;
          if (!ok) {
            std::printf("[magi2]   rank %d held %zu, booked %zu, the share "
                        "plan %s\n", r, held, want,
                        planned ? "agrees" : "DIFFERS");
          }
          booked = booked && ok;
        }
        auto link = std::make_shared<Magi2PairLink>();
        std::shared_ptr<Magi2PairChannel> ch[2];
        for (int r = 0; r < 2; ++r) {
          ch[r] = std::make_shared<Magi2PairChannel>(link, r);
          std::string be;
          if (!check(m[r]->begin_tp_generation(ch[r], {}, &be), "begin")) {
            return false;
          }
        }
        std::vector<Magi2Out> o[2];
        std::string e1;
        bool ok1 = false;
        std::thread t([&]() { ok1 = run_all(*m[1], &o[1], &e1); });
        std::string e0;
        const bool ok0 = run_all(*m[0], &o[0], &e0);
        t.join();
        for (int r = 0; r < 2; ++r) { m[r]->end_tp_generation(); }
        if (!ok0 || !ok1) {
          std::printf("[magi2] split forward: %s | %s\n", e0.c_str(),
                      e1.c_str());
        }
        if (!check(ok0 && ok1, "the split forwards")) { return false; }
        if (!ok0 || !ok1) { return false; }
        bool same = true;
        double worst = 0.0;
        for (std::size_t r = 0; r < runs.size(); ++r) {
          for (std::size_t i = 0; i < runs[r].batch.size(); ++i) {
            same = same && o[0][r].v[i] == o[1][r].v[i] &&
                   o[0][r].a[i] == o[1][r].a[i];
            if (runs[r].forced >= 0) {
              worst = std::max(worst, ratio(o[0][r], i, runs[r].forced));
            }
          }
        }
        // Overlapped and in line, the same arithmetic.
        bool lag_same = true;
        if (lag == 1) {
          lagged = o[0];
        } else {
          for (std::size_t r = 0; r < runs.size(); ++r) {
            lag_same = lag_same && lagged[r].v == o[0][r].v &&
                       lagged[r].a == o[0][r].a;
          }
        }
        std::uint64_t samples = 0;
        for (const Run& rr : runs) { samples += rr.batch.size(); }
        // ...and the generation's first: the checkpoints' identity.
        const std::uint64_t want_x =
            (std::uint64_t)(2 * cfg.layers.size()) * samples + 1;
        const std::uint64_t got_x = ch[0]->exchanges.load();
        const int oos = ch[0]->out_of_step.load() + ch[1]->out_of_step.load();
        std::printf("[magi2] split %-6s experts %-8s %-8s: heads %d/%d, "
                    "MoE heads %d/%d; ranks %s; worst %.2fx ref bf16 "
                    "from fp32 (bar %.1f; unsplit %.2fx)%s; %llu of %llu "
                    "exchanges, out of step %d, mismatched %d; overlapped "
                    "%d; held %s\n",
                    sa.name, resident == 0 ? "streamed" : "held",
                    lag ? "lagged" : "in line", sa.h, cfg.n_q - sa.h, sa.f,
                    cfg.moe_heads - sa.f, same ? "IDENTICAL" : "DIFFER",
                    worst, sa.accel ? 5.0 : plain_bar, whole_worst,
                    lag == 0 ? (lag_same ? "; = overlapped" : "; != OVERLAPPED")
                             : "",
                    (unsigned long long)got_x, (unsigned long long)want_x,
                    oos, link->mismatched.load(),
                    (int)m[0]->tp_overlapped(),
                    release ? "(a subset: unchecked)"
                    : booked ? "as booked"
                             : "NOT as booked");
        const bool engaged =
            !sa.accel || (m[0]->i8_gemms() > 0 && m[0]->sage_calls() > 0 &&
                          m[0]->sage_pv8_calls() > 0);
        if (sa.accel) {
          std::printf("[magi2]   accel: %ld int8 GEMMs, %ld Sage calls "
                      "(%ld with the int8 P*V) on rank 0\n",
                      m[0]->i8_gemms(), m[0]->sage_calls(),
                      m[0]->sage_pv8_calls());
        }
        check(same, "ranks identical");
        check(engaged, "the tiers engaged");
        check(worst <= (sa.accel ? 5.0 : plain_bar), "within the bar");
        check(lag_same, "overlapped == in line");
        check(got_x == want_x, "the exchanges");
        check(oos == 0 && link->mismatched.load() == 0, "in step");
        check(m[0]->tp_overlapped() == (lag == 1), "overlap as asked");
        check(booked, "held as booked");
      }
    }
  }
  ::unsetenv("VPIPE_MAGI2_TP_LAG");
  return pass;
}

}  // namespace

TEST(magi2, a_split_forward_is_the_unsplit_one)
{
  const char* g = std::getenv("VPIPE_MAGI2_GOLDEN");
  if (g == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  auto ws = genai::WeightSet::open(g, nullptr);
  ASSERT_TRUE(ws != nullptr);
  genai::MetalMagi2Dit::Config cfg;
  std::string err;
  ASSERT_TRUE(genai::MetalMagi2Dit::config_from_weights(*ws, &cfg, &err));
  EXPECT_TRUE(check_preview_split_(mc, ws, g, cfg, false));
}

// A RANK THAT FALLS BEHIND IS WAITED OUT, ON THE CPU. Rank 1 streams its
// experts, rank 0 holds them, and rank 1 hands one exchange over seconds
// late -- past the GPU's watchdog (VPIPE_MAGI2_TP_STALL_MS, 12 s) -- in a
// guided pair (the sums overlapped across the batch) and a single sample
// (in line): both forwards end, the velocities those of the same ranks
// unstalled, bit for bit. A sum awaited by a committed command buffer was
// killed there ("GPU Timeout", then every later buffer "Ignored"): two
// Macs whose ranks stream unlike amounts of MAGI-2's experts.
TEST(magi2, a_rank_that_falls_behind_is_waited_out)
{
  const char* g = std::getenv("VPIPE_MAGI2_GOLDEN");
  if (g == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  auto ws = genai::WeightSet::open(g, nullptr);
  ASSERT_TRUE(ws != nullptr);
  genai::MetalMagi2Dit::Config cfg;
  std::string err;
  ASSERT_TRUE(genai::MetalMagi2Dit::config_from_weights(*ws, &cfg, &err));
  const char* se = std::getenv("VPIPE_MAGI2_TP_STALL_MS");
  const int stall_ms = se != nullptr ? std::atoi(se) : 12000;
  Case cs;
  ASSERT_TRUE(load_case(fs::path(g) / "t2v", &cs));
  const genai::MetalMagi2Dit::Sample smp = sample_of(cs, cfg);
  const std::vector<std::vector<const genai::MetalMagi2Dit::Sample*>>
      batches = {{&smp, &smp}, {&smp}};
  std::unique_ptr<genai::MetalMagi2Dit> m[2];
  for (int r = 0; r < 2; ++r) {
    genai::MetalMagi2Dit::Config c =
        magi2_rank_(cfg, r, cfg.n_q / 2, cfg.moe_heads / 2);
    c.resident_moe = r == 0 ? -1 : 0;   // rank 0 holds, rank 1 streams
    m[r] = genai::MetalMagi2Dit::load(ws, mc, c, &err);
    ASSERT_TRUE(m[r] != nullptr);
    ASSERT_TRUE(r == 0 ? m[r]->moe_streamed() == 0
                       : m[r]->moe_streamed() > 0);
  }
  // Each batch on both ranks, rank 1 late at `stall` ms (0: in step).
  auto pair = [&](const std::vector<const genai::MetalMagi2Dit::Sample*>& b,
                  int stall, Magi2Out* o, std::string* e) {
    auto link = std::make_shared<Magi2PairLink>();
    std::shared_ptr<Magi2PairChannel> ch[2];
    for (int r = 0; r < 2; ++r) {
      ch[r] = std::make_shared<Magi2PairChannel>(link, r);
      std::string be;
      if (!m[r]->begin_tp_generation(ch[r], {}, &be)) {
        *e = be;
        return false;
      }
    }
    // A MoE layer's: past the identity and the first layer's exchanges.
    ch[1]->stall_at = 2 * b.size() + 2;
    ch[1]->stall_ms = stall;
    Magi2Out o1;
    std::string e1;
    bool ok1 = false;
    std::thread t([&]() { ok1 = magi2_batch_(*m[1], b, fs::path(g) / "t2v",
                                             &o1, &e1); });
    const bool ok0 = magi2_batch_(*m[0], b, fs::path(g) / "t2v", o, e);
    t.join();
    for (int r = 0; r < 2; ++r) { m[r]->end_tp_generation(); }
    if (!ok1) { *e += " | rank 1: " + e1; }
    return ok0 && ok1 && o1.v == o->v && o1.a == o->a;
  };
  for (const auto& b : batches) {
    Magi2Out ref, late;
    std::string e;
    ASSERT_TRUE(pair(b, 0, &ref, &e));
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = pair(b, stall_ms, &late, &e);
    const double s = std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - t0).count();
    std::printf("[magi2] a rank %d ms behind, %zu sample(s), %s: %.1f s, "
                "%s%s\n", stall_ms, b.size(),
                m[0]->tp_overlapped() ? "overlapped" : "in line", s,
                ok ? "ended" : "FAILED ", ok ? "" : e.c_str());
    EXPECT_TRUE(ok);
    EXPECT_TRUE(late.v == ref.v && late.a == ref.a);
    EXPECT_TRUE(s >= stall_ms / 1000.0);
  }
}

// ...ON THE RELEASE'S WEIGHTS: its layer subset (the golden's: dense and
// MoE layers), one even share, its experts streamed -- the same checks.
TEST(magi2, a_split_release_is_the_unsplit_one)
{
  const char* g = std::getenv("VPIPE_MAGI2_REAL_GOLDEN");
  const char* m = std::getenv("VPIPE_MAGI2_TEST_MODEL_PATH");
  if (g == nullptr || m == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  const FlexData meta = read_json(fs::path(g) / "t2v" / "meta.json");
  ASSERT_TRUE(meta.is_object());
  std::vector<int> layers;
  const FlexData layers_fd = meta.as_object().at("layers");
  auto la = layers_fd.as_array();
  for (std::size_t i = 0; i < la.size(); ++i) {
    layers.push_back((int)la.at(i).as_int(0));
  }
  auto ws = genai::WeightSet::open(m, nullptr);
  ASSERT_TRUE(ws != nullptr);
  genai::MetalMagi2Dit::Config cfg;
  std::string err;
  ASSERT_TRUE(
      genai::MetalMagi2Dit::config_from_weights(*ws, &cfg, &err, layers));
  EXPECT_TRUE(check_preview_split_(mc, ws, g, cfg, true));
}

// MAGI-2 SPLIT (tensor parallel): two ranks of the base golden (heads by
// kv group, an even and an uneven run of each MoE head's experts) over an
// in-process channel, their forwards at once on two threads -- experts
// held, streamed a layer a slot, and streamed ONE HEAD a slot (the base
// model's head groups; VPIPE_MAGI2_HEAD_GROUP). Every arm: the ranks'
// velocities BIT-IDENTICAL; with fp32's picks forced, within 1.5x the
// reference's own bf16 distance; each rank holding what the share's plan
// books (trunk, held layers, two slots of its run of a group's experts).
// A split base DiT: two ranks of a share, each a whole model's forward
// over its heads (even and uneven, experts held / streamed a layer / a
// head a slot; on matrix cores int8 experts + Sage's int8 P*V) -- ranks
// BIT-IDENTICAL, within the bar of fp32 with its MoE picks forced, held
// as the share's plan says. Text-, image- AND reference-to-video: a
// rank's sequence holds every reference's rows, attended over its heads.
//   VPIPE_MAGI2_BASE_GOLDEN       golden-small (t2v, i2v)
//   VPIPE_MAGI2_BASE_REFS_GOLDEN  golden-small-refs (r2v)
TEST(magi2, a_split_base_dit_is_the_unsplit_one)
{
  auto split_base_cases_ = [&](const char* g,
                               std::vector<const char*> cases) {
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  auto ws = genai::WeightSet::open(g, nullptr);
  ASSERT_TRUE(ws != nullptr);
  genai::MetalMagi2Dit::Config cfg;
  std::string err;
  ASSERT_TRUE(genai::MetalMagi2Dit::config_from_weights(*ws, &cfg, &err));
  ASSERT_TRUE(cfg.base);
  const int grp = cfg.n_q / std::max(1, cfg.n_kv);
  struct Arm {
    const char* name;
    int h, f;
    bool accel = false;
  };
  // (An uneven MoE share needs 3+ MoE heads: the small golden's 2 split
  // evenly, its uneven arm then uneven in the dense MLPs alone.) On
  // matrix cores the token tier with Sage's int8 P*V: a rank holds whole
  // MoE heads, so it runs its experts in int8 as the whole model does
  // (the tiers' own bar: random weights put int8 at its floor).
  std::vector<Arm> arms = {{"even", cfg.n_q / 2, cfg.moe_heads / 2},
                           {"uneven", grp, std::max(1, cfg.moe_heads / 4)}};
  if (mc->supports_matrix_cores()) {
    arms.push_back({"accel", cfg.n_q / 2, cfg.moe_heads / 2, true});
  }
  for (const char* cs : cases) {
    BaseCase c;
    ASSERT_TRUE(load_base_case(fs::path(g) / cs, &c));
    const genai::MetalMagi2Dit::Sample s = base_sample_of(c);
    const double bv = rel(c.vvbf, c.vv32), ba = rel(c.vabf, c.va32);
    for (const Arm& a : arms) {
      for (int mode = 0; mode < 3; ++mode) {
        // 0 held, 1 streamed a layer a slot, 2 streamed a head a slot.
        if (mode == 2) {
          setenv("VPIPE_MAGI2_HEAD_GROUP", "1", 1);
        } else {
          unsetenv("VPIPE_MAGI2_HEAD_GROUP");
        }
        std::unique_ptr<genai::MetalMagi2Dit> m[2];
        for (int r = 0; r < 2; ++r) {
          genai::MetalMagi2Dit::Config rc = magi2_rank_(cfg, r, a.h, a.f);
          rc.resident_moe = mode == 0 ? -1 : 0;
          if (a.accel) {
            rc.i8_tier = genai::magi2::effective_i8_tier(2, true);
            rc.sage.enabled = true;
            rc.sage.pv8 = true;
          }
          m[r] = genai::MetalMagi2Dit::load(ws, mc, rc, &err);
          if (m[r] == nullptr) { std::printf("[magi2] %s\n", err.c_str()); }
          ASSERT_TRUE(m[r] != nullptr);
          if (m[r] == nullptr) {
            unsetenv("VPIPE_MAGI2_HEAD_GROUP");
            return;
          }
        }
        // Held against the share's plan.
        bool booked = true;
        for (int r = 0; r < 2; ++r) {
          genai::magi2::DitPlan dp;
          const bool planned =
              genai::magi2::dit_plan(g, m[r]->config().tp, &dp);
          // (At the rank's tier: its trunk's layout, a held layer in
          // int8 where the int8 experts run, and their staging set.)
          const int tr = m[r]->config().i8_tier;
          const std::size_t want =
              dp.trunk(tr) +
              (std::size_t)m[r]->moe_held() * dp.held_expert(tr) +
              (m[r]->moe_streamed() > 0 ? 2 * dp.slot() + dp.stage(tr)
                                        : 0);
          const std::size_t held = m[r]->resident_bytes();
          const bool ok = planned && held <= want &&
                          want - held <= want / 50 &&
                          dp.expert_layer == m[r]->expert_layer_bytes();
          if (!ok) {
            std::printf("[magi2]   rank %d held %zu, the share's plan %zu\n",
                        r, held, want);
          }
          booked = booked && ok;
        }
        const int hg = m[0]->streamed_head_group();
        unsetenv("VPIPE_MAGI2_HEAD_GROUP");
        auto link = std::make_shared<Magi2PairLink>();
        std::shared_ptr<Magi2PairChannel> ch[2];
        for (int r = 0; r < 2; ++r) {
          ch[r] = std::make_shared<Magi2PairChannel>(link, r);
          std::string be;
          ASSERT_TRUE(m[r]->begin_tp_generation(ch[r], {}, &be));
          force_base_routes(*m[r], fs::path(g) / cs, base_release_rows(s));
        }
        std::vector<float> v[2], au[2];
        std::string e1;
        bool ok1 = false;
        std::thread t([&]() { ok1 = m[1]->forward(s, &v[1], &au[1], &e1); });
        std::string e0;
        const bool ok0 = m[0]->forward(s, &v[0], &au[0], &e0);
        t.join();
        for (int r = 0; r < 2; ++r) { m[r]->end_tp_generation(); }
        if (!ok0 || !ok1) {
          std::printf("[magi2] split: %s | %s\n", e0.c_str(), e1.c_str());
        }
        ASSERT_TRUE(ok0 && ok1);
        if (!ok0 || !ok1) { return; }
        const bool same = v[0] == v[1] && au[0] == au[1];
        const double dv = rel(v[0], c.vv32), da = rel(au[0], c.va32);
        std::printf("[magi2] base %s, %s share (%d heads, %d MoE heads), "
                    "experts %s: ranks %s, video %.5f (%.2fx ref bf16), "
                    "audio %.5f (%.2fx), held %s\n", cs, a.name, a.h, a.f,
                    mode == 0 ? "held"
                    : mode == 1 ? "streamed a layer a slot"
                                : "streamed a head a slot",
                    same ? "IDENTICAL" : "DIFFERENT", dv, dv / bv, da,
                    da / ba, booked ? "as booked" : "NOT AS BOOKED");
        EXPECT_TRUE(same);
        const double bar = a.accel ? 5.0 : 1.5;
        EXPECT_TRUE(dv <= bar * bv && da <= bar * ba);
        EXPECT_TRUE(booked);
        if (mode == 2) { EXPECT_TRUE(hg == 1); }
        if (a.accel) {
          EXPECT_TRUE(m[0]->uses_i8_experts() && m[1]->uses_i8_experts());
        }
      }
    }
  }
  };
  if (const char* g = std::getenv("VPIPE_MAGI2_BASE_GOLDEN")) {
    split_base_cases_(g, {"t2v", "i2v"});
  }
  if (const char* g = std::getenv("VPIPE_MAGI2_BASE_REFS_GOLDEN")) {
    split_base_cases_(g, {"r2v"});
  }
}

// SOL AND SPARK IN THE BASE DiT, AT A SIZE THEY ENGAGE: the golden's 68
// rows are under both floors (Sol's 16 key blocks, Spark's two 64-row
// video blocks), so the small golden's weights take a 3 x 24 x 24 clip of
// random latents (1728 video rows). Per arm (dense, Sol tau 1, Spark top
// 0.25): the unsplit forward's device growth within scratch_bytes (the
// plan's figure for that arm), and two ranks of an even share (a kv group
// each) -- ranks BIT-IDENTICAL, each engaging the arm, within 2x the dense
// split's own distance from unsplit, the unsplit model's MoE picks forced
// on the ranks: a head's routing reads only its own q / k / v, whichever
// rank holds it.
TEST(magi2, base_sparse_attention_runs_split_and_as_booked)
{
  const char* g = std::getenv("VPIPE_MAGI2_BASE_GOLDEN");
  if (g == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  auto ws = genai::WeightSet::open(g, nullptr);
  ASSERT_TRUE(ws != nullptr);
  genai::MetalMagi2Dit::Config cfg;
  std::string err;
  ASSERT_TRUE(genai::MetalMagi2Dit::config_from_weights(*ws, &cfg, &err));
  ASSERT_TRUE(cfg.base);
  cfg.resident_moe = -1;
  BaseCase c;
  ASSERT_TRUE(load_base_case(fs::path(g) / "t2v", &c));
  genai::MetalMagi2Dit::Sample s = base_sample_of(c);
  s.H = 24;
  s.W = 24;
  std::vector<float> video((std::size_t)cfg.video_c * s.T * s.H * s.W);
  {
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (float& x : video) { x = nd(rng); }
  }
  s.video = video.data();
  const genai::MetalMagi2Dit::Layout L = genai::MetalMagi2Dit::layout_base(
      s, cfg, genai::MetalMagi2Dit::base_bands(cfg));
  const int inputs = cfg.video_c * s.T * s.H * s.W +
                     cfg.audio_c * s.audio_len + cfg.text_c * s.text_len;
  struct Arm {
    const char* name;
    bool sol, spark;
  };
  double d_dense = 0.0;
  for (const Arm& a : {Arm{"dense", false, false},
                       Arm{"sol tau 1", true, false},
                       Arm{"spark top 0.25", false, true}}) {
    genai::MetalMagi2Dit::Config ac = cfg;
    ac.sol.enabled = a.sol;
    ac.sol.tau = 1.0f;
    ac.sol.dense_layers = 0;
    ac.spark.enabled = a.spark;
    ac.spark.topk_ratio = 0.25f;
    ac.spark.dense_layers = 0;
    ac.spark.min_tokens = 0;
    std::vector<float> uv, ua;
    // A throwaway model's forward first: Sol's / Spark's first encode at a
    // geometry builds its pipelines (~1 MB a session, no buffer holds
    // them), which the measured forward would count wherever no earlier
    // test built them.
    {
      auto w = genai::MetalMagi2Dit::load(ws, mc, ac, &err);
      ASSERT_TRUE(w != nullptr && w->forward(s, &uv, &ua, &err));
    }
    // Unsplit: the forward within the plan's scratch.
    auto m = genai::MetalMagi2Dit::load(ws, mc, ac, &err);
    if (m == nullptr) { std::printf("[magi2] %s\n", err.c_str()); }
    ASSERT_TRUE(m != nullptr);
    if (m == nullptr) { return; }
    const std::size_t booked =
        genai::MetalMagi2Dit::scratch_bytes(ac, L.n, 1, inputs);
    bool ok = false;
    m->release_scratch();
    m->keep_routes(true);
    const std::size_t grew =
        device_peak_of_(mc, [&] { ok = m->forward(s, &uv, &ua, &err); });
    ASSERT_TRUE(ok);
    if (!ok) { return; }
    const bool engaged_u = (!a.sol || m->sol_calls() > 0) &&
                           (!a.spark || m->spark_calls() > 0);
    // The unsplit picks, forced on the ranks: random latents sit the
    // routers on near ties, which the split's other sums would flip.
    std::vector<std::pair<int, std::vector<int>>> picks;
    for (std::size_t i = 0; i < cfg.layers.size(); ++i) {
      if (cfg.moe[i]) {
        picks.emplace_back(cfg.layers[i], m->routes(cfg.layers[i]));
      }
    }
    m.reset();
    // Split, an even share.
    std::unique_ptr<genai::MetalMagi2Dit> r[2];
    for (int k = 0; k < 2; ++k) {
      genai::MetalMagi2Dit::Config rc =
          magi2_rank_(ac, k, cfg.n_q / 2, cfg.moe_heads / 2);
      r[k] = genai::MetalMagi2Dit::load(ws, mc, rc, &err);
      ASSERT_TRUE(r[k] != nullptr);
      if (r[k] == nullptr) { return; }
    }
    // A rank's forward within ITS plan's scratch (rank 0, alone first,
    // would wait on its peer: measured over the pair).
    const std::size_t booked_r =
        genai::MetalMagi2Dit::scratch_bytes(r[0]->config(), L.n, 1, inputs);
    auto link = std::make_shared<Magi2PairLink>();
    std::shared_ptr<Magi2PairChannel> ch[2];
    for (int k = 0; k < 2; ++k) {
      ch[k] = std::make_shared<Magi2PairChannel>(link, k);
      std::string be;
      ASSERT_TRUE(r[k]->begin_tp_generation(ch[k], {}, &be));
      for (const auto& [idx, pk] : picks) { r[k]->force_routes(idx, pk); }
      r[k]->release_scratch();
    }
    std::vector<float> v[2], au[2];
    std::string e0, e1;
    bool ok0 = false, ok1 = false;
    const std::size_t grew_r = device_peak_of_(mc, [&] {
      std::thread t([&]() { ok1 = r[1]->forward(s, &v[1], &au[1], &e1); });
      ok0 = r[0]->forward(s, &v[0], &au[0], &e0);
      t.join();
    });
    for (int k = 0; k < 2; ++k) { r[k]->end_tp_generation(); }
    if (!ok0 || !ok1) {
      std::printf("[magi2] split: %s | %s\n", e0.c_str(), e1.c_str());
    }
    ASSERT_TRUE(ok0 && ok1);
    if (!ok0 || !ok1) { return; }
    const bool same = v[0] == v[1] && au[0] == au[1];
    const bool engaged_r =
        (!a.sol || (r[0]->sol_calls() > 0 && r[1]->sol_calls() > 0)) &&
        (!a.spark || (r[0]->spark_calls() > 0 && r[1]->spark_calls() > 0));
    const double d = std::max(rel(v[0], uv), rel(au[0], ua));
    if (!a.sol && !a.spark) { d_dense = d; }
    const bool close = d <= 2.0 * d_dense + 1e-4;
    std::printf("[magi2] base %s at %d tokens: unsplit grew %.2f MB of "
                "%.2f booked; split ranks %s, %s, %.5f from unsplit (dense "
                "split %.5f), the pair grew %.2f MB of 2 x %.2f booked\n",
                a.name, L.n, grew / 1048576.0, booked / 1048576.0,
                same ? "IDENTICAL" : "DIFFERENT",
                engaged_u && engaged_r ? "engaged" : "NOT ENGAGED", d,
                d_dense, grew_r / 1048576.0, booked_r / 1048576.0);
    EXPECT_TRUE(grew <= booked);
    EXPECT_TRUE(grew_r <= 2 * booked_r);
    EXPECT_TRUE(same);
    EXPECT_TRUE(engaged_u && engaged_r);
    EXPECT_TRUE(close);
  }
}

// THE REFINER SPLIT (tensor parallel), as the preview's: two ranks of the
// wide refiner golden (two kv groups: heads 4 / 4) over an in-process
// channel, its MLP rows even and uneven (a quarter), run at once on two
// threads in bands of 1024 rows so a layer has several -- overlapped
// (each band's exchanges under the next band's work) and in line
// (VPIPE_MAGI2_TP_LAG=0). Every pair: its ranks BIT-IDENTICAL, overlapped
// and in line the same bits, within the unsplit test's bar of the fp32
// reference (1.5x the release's own bf16 distance), every exchange in
// step, each rank holding what weight_bytes books for its share.
TEST(magi2, a_split_refiner_is_the_unsplit_one)
{
  const char* g = std::getenv("VPIPE_MAGI2_REFINER_WIDE_GOLDEN");
  if (g == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  auto ws = genai::WeightSet::open(g, nullptr);
  ASSERT_TRUE(ws != nullptr);
  genai::MetalMagi2Refiner::Config cfg;
  std::string err;
  ASSERT_TRUE(genai::MetalMagi2Refiner::config_from_weights(*ws, &cfg, &err));
  RefinerCase rc;
  ASSERT_TRUE(load_refiner_case(fs::path(g) / "release_blocks", &cfg, &rc));
  cfg.mlp_rows = 1024;
  double whole = 0.0;
  {
    auto m = genai::MetalMagi2Refiner::load(ws, mc, cfg, &err);
    ASSERT_TRUE(m != nullptr);
    std::vector<float> v;
    ASSERT_TRUE(m->forward(rc.s, &v, &err));
    whole = rel(v, rc.v32) / rc.bar;
  }
  ASSERT_TRUE(cfg.n_kv >= 2);
  const int h = cfg.n_q / 2;
  // ...and on matrix cores the int8 token tier and SageAttention with its
  // int8 P*V on the rank's widths (the tiers' own bar).
  struct RowArm {
    const char* name;
    int f;
    bool accel = false;
  };
  std::vector<RowArm> arms = {{"even", cfg.mlp_inter / 2},
                              {"uneven", cfg.mlp_inter / 4}};
  if (mc->supports_matrix_cores()) {
    arms.push_back({"accel", cfg.mlp_inter / 2, true});
  }
  for (const RowArm& ra : arms) {
    std::vector<float> lagged;
    for (int lag : {1, 0}) {
      if (lag == 0) {
        ::setenv("VPIPE_MAGI2_TP_LAG", "0", 1);
      } else {
        ::unsetenv("VPIPE_MAGI2_TP_LAG");
      }
      std::unique_ptr<genai::MetalMagi2Refiner> m[2];
      bool booked = true;
      for (int r = 0; r < 2; ++r) {
        genai::MetalMagi2Refiner::Config c = cfg;
        c.tp = genai::TpShare{};
        c.tp.rank = r;
        c.tp.ranks = 2;
        c.tp.n_heads = cfg.n_q;
        c.tp.n_ffn = cfg.mlp_inter;
        c.tp.head0 = r == 0 ? 0 : h;
        c.tp.head1 = r == 0 ? h : cfg.n_q;
        c.tp.ffn0 = r == 0 ? 0 : ra.f;
        c.tp.ffn1 = r == 0 ? ra.f : cfg.mlp_inter;
        if (ra.accel) {
          c.i8_tier = genai::magi2::effective_i8_tier(2, true);
          c.sage.enabled = true;
          c.sage.pv8 = true;
        }
        m[r] = genai::MetalMagi2Refiner::load(ws, mc, c, &err);
        if (m[r] == nullptr) {
          std::printf("[magi2] refiner rank %d: %s\n", r, err.c_str());
        }
        ASSERT_TRUE(m[r] != nullptr);
        if (m[r] == nullptr) { return; }
        booked = booked && m[r]->resident_bytes() ==
                               genai::MetalMagi2Refiner::weight_bytes(*ws, c);
      }
      auto link = std::make_shared<Magi2PairLink>();
      std::shared_ptr<Magi2PairChannel> ch[2];
      for (int r = 0; r < 2; ++r) {
        ch[r] = std::make_shared<Magi2PairChannel>(link, r);
        std::string be;
        ASSERT_TRUE(m[r]->begin_tp_generation(ch[r], {}, 0, &be));
      }
      std::vector<float> v[2];
      std::string e1;
      bool ok1 = false;
      std::thread t([&]() { ok1 = m[1]->forward(rc.s, &v[1], &e1); });
      std::string e0;
      const bool ok0 = m[0]->forward(rc.s, &v[0], &e0);
      t.join();
      for (int r = 0; r < 2; ++r) { m[r]->end_tp_generation(); }
      if (!ok0 || !ok1) {
        std::printf("[magi2] split refiner: %s | %s\n", e0.c_str(),
                    e1.c_str());
      }
      ASSERT_TRUE(ok0 && ok1);
      if (!ok0 || !ok1) { return; }
      const double r = rel(v[0], rc.v32) / rc.bar;
      bool lag_same = true;
      if (lag == 1) {
        lagged = v[0];
      } else {
        lag_same = lagged == v[0];
      }
      const int oos = ch[0]->out_of_step.load() + ch[1]->out_of_step.load();
      std::printf("[magi2] split refiner %-6s %-8s: heads %d/%d, MLP rows "
                  "%d/%d; ranks %s; %.2fx ref bf16 from fp32 (bar %.1f; "
                  "unsplit %.2fx)%s; %llu exchanges, out of step %d, "
                  "mismatched %d; overlapped %d; held %s\n",
                  ra.name, lag ? "lagged" : "in line", h, cfg.n_q - h, ra.f,
                  cfg.mlp_inter - ra.f, v[0] == v[1] ? "IDENTICAL" : "DIFFER",
                  r, ra.accel ? 5.0 : 1.5, whole,
                  lag == 0 ? (lag_same ? "; = overlapped" : "; != OVERLAPPED")
                           : "",
                  (unsigned long long)ch[0]->exchanges.load(), oos,
                  link->mismatched.load(), (int)m[0]->tp_overlapped(),
                  booked ? "as booked" : "NOT as booked");
      if (ra.accel) {
        std::printf("[magi2]   accel: %ld int8 GEMMs, %ld Sage calls (%ld "
                    "with the int8 P*V) on rank 0\n", m[0]->i8_gemms(),
                    m[0]->sage_calls(), m[0]->sage_pv8_calls());
        EXPECT_TRUE(m[0]->i8_gemms() > 0 && m[0]->sage_pv8_calls() > 0);
      }
      EXPECT_TRUE(v[0] == v[1]);
      EXPECT_TRUE(r <= (ra.accel ? 5.0 : 1.5));
      EXPECT_TRUE(lag_same);
      EXPECT_TRUE(ch[0]->exchanges.load() > 2 * cfg.layers.size());
      EXPECT_TRUE(oos == 0 && link->mismatched.load() == 0);
      EXPECT_TRUE(m[0]->tp_overlapped() == (lag == 1));
      EXPECT_TRUE(booked);
      // A RANK FALLING BEHIND, waited out on the CPU (as the preview's,
      // a_rank_that_falls_behind_is_waited_out): rank 1 hands a band's
      // exchange over past the GPU's watchdog -- the same velocities.
      if (lag == 1 && !ra.accel && ra.f == cfg.mlp_inter / 2) {
        const char* se = std::getenv("VPIPE_MAGI2_TP_STALL_MS");
        const int stall_ms = se != nullptr ? std::atoi(se) : 12000;
        auto slink = std::make_shared<Magi2PairLink>();
        for (int q = 0; q < 2; ++q) {
          ch[q] = std::make_shared<Magi2PairChannel>(slink, q);
          std::string be;
          ASSERT_TRUE(m[q]->begin_tp_generation(ch[q], {}, 0, &be));
        }
        ch[1]->stall_at = 3;
        ch[1]->stall_ms = stall_ms;
        std::vector<float> w[2];
        std::string f1;
        bool s1 = false;
        std::thread st([&]() { s1 = m[1]->forward(rc.s, &w[1], &f1); });
        std::string f0;
        const bool s0 = m[0]->forward(rc.s, &w[0], &f0);
        st.join();
        for (int q = 0; q < 2; ++q) { m[q]->end_tp_generation(); }
        std::printf("[magi2] split refiner, a rank %d ms behind: %s%s%s\n",
                    stall_ms, s0 && s1 ? "ended" : "FAILED ",
                    s0 ? "" : f0.c_str(), s1 ? "" : f1.c_str());
        EXPECT_TRUE(s0 && s1);
        EXPECT_TRUE(w[0] == v[0] && w[1] == v[1]);
      }
    }
  }
  ::unsetenv("VPIPE_MAGI2_TP_LAG");
}

// THE REFINER'S SHARE AT THE PREVIEW'S FRACTIONS (a stage splits by the
// preview DiT's widths): the release's shapes -- 24 query heads and 256
// experts a MoE head, against the refiner's 32 heads in 8 kv groups and
// 10920 MLP rows -- each boundary scaled on its own, the heads' to whole
// kv groups, so two ranks' shares tile the refiner as theirs tile the
// preview; an inactive share stays inactive.
TEST(magi2, a_refiners_share_follows_the_previews)
{
  genai::MetalMagi2Refiner::Config rc;
  rc.n_q = 32;
  rc.n_kv = 8;
  rc.mlp_inter = 10920;
  auto preview = [](int r, int h, int f) {
    genai::TpShare t;
    t.rank = r;
    t.ranks = 2;
    t.n_heads = 24;
    t.n_ffn = 256;
    t.head0 = r == 0 ? 0 : h;
    t.head1 = r == 0 ? h : 24;
    t.ffn0 = r == 0 ? 0 : f;
    t.ffn1 = r == 0 ? f : 256;
    return t;
  };
  struct Cut {
    int h, f;
    int rh, rf;               // the refiner's boundary
  };
  const Cut cuts[] = {{12, 128, 16, 5460}, {6, 64, 8, 2730},
                      {7, 100, 8, 4265}};
  bool ok = true;
  for (const Cut& ct : cuts) {
    const genai::TpShare a =
        genai::MetalMagi2Refiner::share_at(rc, preview(0, ct.h, ct.f));
    const genai::TpShare b =
        genai::MetalMagi2Refiner::share_at(rc, preview(1, ct.h, ct.f));
    genai::MetalMagi2Refiner::Config ca = rc, cb = rc;
    ca.tp = a;
    cb.tp = b;
    genai::MetalMagi2Refiner::Share sa, sb;
    const bool fit = genai::MetalMagi2Refiner::share_of(ca, &sa, nullptr) &&
                     genai::MetalMagi2Refiner::share_of(cb, &sb, nullptr);
    const bool tile = a.head0 == 0 && a.head1 == ct.rh && b.head0 == ct.rh &&
                      b.head1 == 32 && a.ffn0 == 0 && a.ffn1 == ct.rf &&
                      b.ffn0 == ct.rf && b.ffn1 == 10920;
    std::printf("[magi2] preview heads %d / experts %d -> refiner heads %d "
                "/ rows %d (%s, %s)\n", ct.h, ct.f, a.head1, a.ffn1,
                fit ? "fits" : "DOES NOT FIT", tile ? "tiles" : "WRONG");
    ok = ok && fit && tile;
  }
  EXPECT_TRUE(ok);
  EXPECT_TRUE(!genai::MetalMagi2Refiner::share_at(rc, genai::TpShare{})
                   .active());
}

// ---- the achieved-FLOP/s meter ----------------------------------------------
//
// Every GPU part of MAGI-2 credits common/perf-flops.h: counted as it is
// encoded, credited as its command buffers retire. Two things are held:
// EVERYTHING COUNTED IS FLUSHED AND CREDITED -- a run leaves nothing
// pending (a commit without a flush ahead of it would) and the meter's GPU
// total grows by exactly what the model flushed -- and for the two DiTs
// THE COUNT IS THE MODEL'S: it equals the arithmetic derived here from the
// config, 2MNK a projection, 4 x pairs x d an attention head, and a routed
// expert pick's three [256 x expert_inter] products.

namespace {

namespace pf = vpipe::perf_flops;

// What a run flushed and the meter was credited since construction; waits
// for the last buffer's handler, which may run after the wait that saw it.
struct MeterSince {
  std::uint64_t g0 = 0, f0 = 0;
  explicit MeterSince(const genai::GpuFlopsTally& t)
    : g0(pf::totals(pf::kGpu).flops), f0(t.flushed())
  {
  }
  std::pair<std::uint64_t, std::uint64_t>
  take(const genai::GpuFlopsTally& t) const
  {
    const std::uint64_t f = t.flushed() - f0;
    for (int i = 0; i < 400 && pf::totals(pf::kGpu).flops - g0 < f; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return {f, pf::totals(pf::kGpu).flops - g0};
  }
};

// One preview forward of `s`, off the config alone.
std::uint64_t
preview_flops_(const genai::MetalMagi2Dit::Config& c,
               const genai::MetalMagi2Dit::Sample& s)
{
  using genai::gemm_flops;
  const long long H = c.hidden, W4 = H * c.streams;
  const long long nh = 2LL * c.streams + (long long)c.streams * c.streams;
  const long long D = c.head_dim, qs = (long long)c.n_q * D;
  const long long ldqkv = qs + 2LL * c.n_kv * D;
  const long long nvg = (long long)s.T * s.H * s.W;
  const long long nsp = (long long)s.images.size();
  // The embedders: video, each image, audio, text, the special tokens.
  std::uint64_t f = gemm_flops(nvg, W4, c.video_c) +
                    gemm_flops(s.audio_len, W4, c.audio_c) +
                    gemm_flops(s.text_len, W4, c.text_c) +
                    gemm_flops(nsp, W4, c.text_c);
  long long nimg = 0;
  for (const auto& im : s.images) {
    nimg += (long long)im.h * im.w;
    f += gemm_flops((long long)im.h * im.w, W4, c.video_c);
  }
  const long long n = nvg + nimg + s.audio_len + s.text_len + nsp;
  for (std::size_t i = 0; i < c.layers.size(); ++i) {
    // Two hyper-connections' dots; the attention: q|k|v, the gate, the
    // heads' n x n pairs, the output projection.
    f += 2 * gemm_flops(n, nh, W4) + gemm_flops(n, ldqkv, H) +
         gemm_flops(n, c.n_q, H) + genai::attention_flops(c.n_q, n * n, D) +
         gemm_flops(n, H, qs);
    if (c.moe[i] != 0) {
      // Split and merge, each head's router, every pick, the shared and
      // modality experts.
      f += 2 * gemm_flops(n, H, H) +
           (std::uint64_t)c.moe_heads * gemm_flops(n, c.moe_experts, 256) +
           (std::uint64_t)(n * c.moe_heads * c.top_k) * 3 *
               gemm_flops(1, c.expert_inter, 256) +
           gemm_flops(n, 2LL * c.shared_inter, H) +
           gemm_flops(n, H, c.shared_inter) +
           gemm_flops(n, 2LL * c.ms_inter, H) +
           gemm_flops(n, H, c.ms_inter);
    } else {
      f += gemm_flops(n, 2LL * c.mlp_inter, H) +
           gemm_flops(n, H, c.mlp_inter);
    }
  }
  // The heads.
  return f + gemm_flops(nvg, c.video_c, W4) +
         gemm_flops(s.audio_len, c.audio_c, W4);
}

}  // namespace

// THE PREVIEW DiT on the small golden: a batch of two (held experts) and
// single forwards with every MoE layer streamed (a commit a layer) --
// counted == derived == credited, nothing pending.
TEST(magi2, the_preview_dit_counts_its_flops)
{
  const char* g = std::getenv("VPIPE_MAGI2_GOLDEN");
  if (g == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  auto ws = genai::WeightSet::open(g, nullptr);
  ASSERT_TRUE(ws != nullptr);
  genai::MetalMagi2Dit::Config cfg;
  std::string err;
  ASSERT_TRUE(genai::MetalMagi2Dit::config_from_weights(*ws, &cfg, &err));
  Case cs[2];
  std::vector<genai::MetalMagi2Dit::Sample> smp;
  const char* names[2] = {"t2v", "i2v"};
  for (int i = 0; i < 2; ++i) {
    ASSERT_TRUE(load_case(fs::path(g) / names[i], &cs[i]));
    smp.push_back(sample_of(cs[i], cfg));
  }
  ASSERT_TRUE(!smp[1].images.empty());
  const std::uint64_t want[2] = {preview_flops_(cfg, smp[0]),
                                 preview_flops_(cfg, smp[1])};
  for (int resident : {-1, 0}) {
    cfg.resident_moe = resident;
    auto m = genai::MetalMagi2Dit::load(ws, mc, cfg, &err);
    if (!m) { std::printf("[magi2] %s\n", err.c_str()); }
    ASSERT_TRUE(m != nullptr);
    if (m == nullptr) { return; }
    std::uint64_t f = 0, gc = 0, w = 0;
    if (resident < 0) {
      const MeterSince ms(m->gpu_flops());
      std::vector<std::vector<float>> bv, ba;
      ASSERT_TRUE(m->forward(
          std::vector<const genai::MetalMagi2Dit::Sample*>{&smp[0],
                                                           &smp[1]},
          &bv, &ba, &err));
      std::tie(f, gc) = ms.take(m->gpu_flops());
      w = want[0] + want[1];
    } else {
      for (int i = 0; i < 2; ++i) {
        const MeterSince ms(m->gpu_flops());
        std::vector<float> v, a;
        ASSERT_TRUE(m->forward(smp[(std::size_t)i], &v, &a, &err));
        const auto [fi, gi] = ms.take(m->gpu_flops());
        f += fi;
        gc += gi;
        w += want[i];
      }
    }
    std::printf("[magi2] preview DiT, experts %s: counted %.6f GFLOP, "
                "derived %.6f, credited %.6f\n",
                resident < 0 ? "held (a batch of 2)" : "streamed", f / 1e9,
                w / 1e9, gc / 1e9);
    EXPECT_TRUE(f == w);
    EXPECT_TRUE(gc == f);
    EXPECT_TRUE(m->gpu_flops().pending() == 0);
  }
}

// THE EARLY SUBMIT (read_ok, 2026-12-30): with every MoE layer streamed and
// each read held back as a drive slower than the GPU would, the forward
// hands the GPU its encoded work before waiting -- and the result is the
// undelayed forward's bit for bit, its FLOPs credited as counted.
TEST(magi2, a_streamed_forward_submits_before_a_slow_read)
{
  const char* g = std::getenv("VPIPE_MAGI2_GOLDEN");
  if (g == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  auto ws = genai::WeightSet::open(g, nullptr);
  ASSERT_TRUE(ws != nullptr);
  genai::MetalMagi2Dit::Config cfg;
  std::string err;
  ASSERT_TRUE(genai::MetalMagi2Dit::config_from_weights(*ws, &cfg, &err));
  Case cs;
  ASSERT_TRUE(load_case(fs::path(g) / "t2v", &cs));
  const genai::MetalMagi2Dit::Sample smp = sample_of(cs, cfg);
  cfg.resident_moe = 0;
  auto m = genai::MetalMagi2Dit::load(ws, mc, cfg, &err);
  if (!m) { std::printf("[magi2] %s\n", err.c_str()); }
  ASSERT_TRUE(m != nullptr);
  if (m == nullptr) { return; }
  ASSERT_TRUE(m->moe_streamed() > 0);
  std::vector<float> v0, a0, v1, a1;
  ASSERT_TRUE(m->forward(smp, &v0, &a0, &err));
  const long before = m->early_submits();
  m->set_read_delay_for_test(30);
  const MeterSince ms(m->gpu_flops());
  ASSERT_TRUE(m->forward(smp, &v1, &a1, &err));
  const auto [f, gc] = ms.take(m->gpu_flops());
  m->set_read_delay_for_test(0);
  std::printf("[magi2] early submits %ld, credited %.6f of %.6f GFLOP\n",
              m->early_submits() - before, gc / 1e9, f / 1e9);
  EXPECT_TRUE(m->early_submits() > before);
  EXPECT_TRUE(v1 == v0);
  EXPECT_TRUE(a1 == a0);
  EXPECT_TRUE(gc == f);
}

// THE REFINER on the small golden: counted == derived from the config and
// the window's tiles (each query tile's rows times its key blocks' keys,
// as the kernel visits them) == credited. Seq::pairs is that sum, and with
// a radius past the grid -- every tile every block -- the whole n x n.
TEST(magi2, the_refiner_counts_its_flops)
{
  const char* g = std::getenv("VPIPE_MAGI2_REFINER_GOLDEN");
  if (g == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  auto ws = genai::WeightSet::open(g, nullptr);
  ASSERT_TRUE(ws != nullptr);
  genai::MetalMagi2Refiner::Config cfg;
  std::string err;
  ASSERT_TRUE(genai::MetalMagi2Refiner::config_from_weights(*ws, &cfg, &err));
  const fs::path d = fs::path(g) / "smallblocks";
  const FlexData meta = read_json(d / "meta.json");
  ASSERT_TRUE(meta.is_object());
  if (!meta.is_object()) { return; }
  auto o = meta.as_object();
  const FlexData blk = o.at("block");
  const FlexData rad = o.at("radius");
  for (int a = 0; a < 3; ++a) {
    cfg.block[a] = (int)blk.as_array()[(std::size_t)a].as_int(0);
    cfg.radius[a] = (int)rad.as_array()[(std::size_t)a].as_int(0);
  }
  const std::vector<float> video = read_f32(d / "video.bin");
  const std::vector<float> text = read_f32(d / "text.bin");
  genai::MetalMagi2Refiner::Sample s;
  s.T = (int)o.at("T").as_int(0);
  s.H = (int)o.at("H").as_int(0);
  s.W = (int)o.at("W").as_int(0);
  s.video = video.data();
  s.text_len = (int)o.at("text").as_int(0);
  s.text = text.data();
  auto m = genai::MetalMagi2Refiner::load(ws, mc, cfg, &err);
  if (!m) { std::printf("[magi2] %s\n", err.c_str()); }
  ASSERT_TRUE(m != nullptr);
  if (m == nullptr) { return; }
  const bool nax = m->uses_nax_attention();
  const int bq = nax ? 64 : 32, bk = nax ? 32 : 16;
  const auto q = genai::MetalMagi2Refiner::sequence(cfg, s.T, s.H, s.W,
                                                    s.text_len, bq, bk);
  long long pairs = 0;
  for (std::size_t t = 0; t + 1 < q.qb_off.size(); ++t) {
    const long long rows = std::min<long long>(bq, q.n - (long long)t * bq);
    for (int j = q.qb_off[t]; j < q.qb_off[t + 1]; ++j) {
      pairs += rows * std::min<long long>(
                          bk, q.n - (long long)q.qb_blocks[(std::size_t)j] *
                                        bk);
    }
  }
  EXPECT_TRUE(pairs == q.pairs && pairs < (long long)q.n * q.n);
  {
    genai::MetalMagi2Refiner::Config dc = cfg;
    dc.radius[0] = dc.radius[1] = dc.radius[2] = 1 << 20;
    const auto dq = genai::MetalMagi2Refiner::sequence(dc, s.T, s.H, s.W,
                                                       s.text_len, bq, bk);
    EXPECT_TRUE(dq.pairs == (long long)dq.n * dq.n);
  }
  using genai::gemm_flops;
  const long long n = q.n, H = cfg.hidden, D = cfg.head_dim;
  const long long qs = (long long)cfg.n_q * D;
  const long long ldqkv = qs + 2LL * cfg.n_kv * D;
  const long long I = cfg.mlp_inter;
  const std::uint64_t layer =
      gemm_flops(n, ldqkv, H) + gemm_flops(n, cfg.n_q, H) +
      genai::attention_flops(cfg.n_q, pairs, D) + gemm_flops(n, H, qs) +
      gemm_flops(n, 2 * I, H) + gemm_flops(n, H, I);
  const std::uint64_t want =
      gemm_flops(q.nv_pad, H, cfg.video_c) +
      gemm_flops(n - q.nv_pad, H, cfg.text_c) +
      (std::uint64_t)cfg.layers.size() * layer +
      gemm_flops(q.nv_pad, cfg.video_c, H);
  const MeterSince ms(m->gpu_flops());
  std::vector<float> v;
  ASSERT_TRUE(m->forward(s, &v, &err));
  const auto [f, gc] = ms.take(m->gpu_flops());
  std::printf("[magi2] refiner %d x %d x %d + %d text, %lld slots (%s "
              "tiles): window %.1f%% of n x n; counted %.6f GFLOP, derived "
              "%.6f, credited %.6f\n", s.T, s.H, s.W, s.text_len, n,
              nax ? "64/32" : "32/16", 100.0 * (double)pairs / (n * n),
              f / 1e9, want / 1e9, gc / 1e9);
  EXPECT_TRUE(f == want);
  EXPECT_TRUE(gc == f);
  EXPECT_TRUE(m->gpu_flops().pending() == 0);
}

// THE TURBO DECODER credits what it counts, over two windows in time; and
// it counts what it RUNS: 2 x 2 tiles of an 8 x 8 plane, each clipped to
// the whole plane by its halo, decode it four times and count four times.
TEST(magi2, the_turbo_decoder_credits_what_it_counts)
{
  const char* dir = std::getenv("VPIPE_MAGI2_TURBO_DIR");
  if (dir == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  std::string err;
  auto dec = genai::MetalMagi2Turbo::load(dir, mc, &err);
  if (!dec) { std::printf("[magi2] %s\n", err.c_str()); }
  ASSERT_TRUE(dec != nullptr);
  if (dec == nullptr) { return; }
  const int T = 9, h = 8, w = 8;
  const std::vector<float> z((std::size_t)48 * T * h * w, 0.0f);
  std::uint64_t whole = 0;
  for (int tiles : {1, 2}) {
    dec->set_tiles(tiles == 1 ? 0 : 4, tiles == 1 ? 0 : 4, -1);
    const auto t = dec->tiling(T, h, w);
    ASSERT_TRUE(t.ny == tiles && t.nx == tiles);
    const MeterSince ms(dec->gpu_flops());
    std::vector<float> out;
    ASSERT_TRUE(dec->decode(z.data(), T, h, w, &out, &err));
    const auto [f, gc] = ms.take(dec->gpu_flops());
    if (tiles == 1) { whole = f; }
    std::printf("[magi2] turbo decode %d x %d x %d, %d x %d tiles: counted "
                "%.4f GFLOP, credited %.4f\n", T, h, w, tiles, tiles,
                f / 1e9, gc / 1e9);
    EXPECT_TRUE(f > 0 && gc == f);
    EXPECT_TRUE(dec->gpu_flops().pending() == 0);
    if (tiles == 2) { EXPECT_TRUE(f == 4 * whole); }
  }
  dec->set_tiles(0, 0, -1);
}

// THE SOUNDTRACK'S DECODER (Stable Audio Open on the Oobleck class, as
// MAGI-2 loads it) credits what it counts.
TEST(magi2, the_soundtrack_decoder_credits_what_it_counts)
{
  const char* d = std::getenv("VPIPE_MAGI2_AUDIO_DIR");
  if (d == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  std::string err;
  genai::MetalOobleckDecoder::Config cfg;
  ASSERT_TRUE(genai::MetalOobleckDecoder::config_from_dir(d, &cfg, &err));
  auto dec = genai::MetalOobleckDecoder::load(
      genai::WeightSet::open(d, nullptr), mc, cfg, &err);
  if (!dec) { std::printf("[magi2] %s\n", err.c_str()); }
  ASSERT_TRUE(dec != nullptr);
  if (dec == nullptr) { return; }
  // Longer than a tile, so more than one commit carries the count.
  const int L = dec->core_frames() + 8;
  const std::vector<float> z((std::size_t)cfg.latent_dim * L, 0.0f);
  const MeterSince ms(dec->gpu_flops());
  std::vector<float> pcm;
  ASSERT_TRUE(dec->decode(z.data(), L, &pcm, /*clamp=*/false, {}, &err));
  const auto [f, gc] = ms.take(dec->gpu_flops());
  std::printf("[magi2] SAO decode %d latents: counted %.4f GFLOP, credited "
              "%.4f\n", L, f / 1e9, gc / 1e9);
  EXPECT_TRUE(f > 0 && gc == f);
  EXPECT_TRUE(dec->gpu_flops().pending() == 0);
}

// ---- model-quantize packs ---------------------------------------------------

namespace {

std::uint16_t
bf16_rne_(float f)
{
  std::uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return (std::uint16_t)(u >> 16);
}

float
bf16_f_(std::uint16_t h)
{
  const std::uint32_t u = (std::uint32_t)h << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

// `src` (a DiT's weights) packed as the stage packs MAGI-2's `which`
// ("preview" / "refiner") at `bits`, group 64, into `out`.
bool
pack_dir_(metal_compute::MetalCompute* mc, const fs::path& src,
          const fs::path& out, const std::string& which, int bits)
{
  std::error_code ec;
  fs::remove_all(out, ec);
  genai::ModelQuantizer mq(mc);
  std::string err;
  const genai::QuantizeOptions opt =
      ModelQuantizeStage::magi2_quantize_options(which, bits, 64);
  if (!mq.run(src.string(), out.string(), opt, &err, [] { return false; })) {
    std::printf("[magi2] quantize: %s\n", err.c_str());
    return false;
  }
  return true;
}

// A pack's DEQUANTIZED TWIN: every packed tensor written as the bf16
// values its codes stand for -- scale * code + bias in f32 (the product of
// a bf16 scale and a code of at most 8 bits is exact: one rounding, as an
// fma is), rounded once -- under its own name at its logical shape; every
// other tensor as stored. A pack runs as its twin to the bit.
bool
dequant_twin_(const fs::path& pack, const fs::path& out)
{
  std::error_code ec;
  fs::remove_all(out, ec);
  fs::create_directories(out, ec);
  auto w = genai::MetalLlamaWeights::open_model(pack.string());
  if (!w.has_value()) { return false; }
  genai::SafetensorsWriter wr(out.string());
  auto read = [&](const std::string& n, std::vector<std::uint8_t>* v) {
    const auto* ti = w->info(n);
    if (ti == nullptr) { return false; }
    v->resize((std::size_t)ti->nbytes);
    return w->read_into(n, v->data(), v->size());
  };
  int packed = 0;
  for (const std::string& n : w->tensor_names()) {
    const auto* ti = w->info(n);
    auto ends = [&](const char* suf) {
      const std::size_t k = std::strlen(suf);
      return n.size() > k && n.compare(n.size() - k, k, suf) == 0;
    };
    // A pack's scales and biases go with its codes.
    if ((ends(".scales") || ends(".biases")) &&
        (w->info(n.substr(0, n.size() - 7)) != nullptr ||
         w->info(n.substr(0, n.size() - 7) + ".weight") != nullptr)) {
      continue;
    }
    std::vector<std::uint8_t> b;
    if (!read(n, &b)) { return false; }
    if (ti->dtype != "U32") {
      if (!wr.add(n, ti->dtype, ti->shape, b.data(), b.size())) {
        return false;
      }
      continue;
    }
    std::vector<std::uint8_t> sb, bb;
    if (!read(genai::magi2::pack_part(n, "scales"), &sb) ||
        !read(genai::magi2::pack_part(n, "biases"), &bb)) {
      return false;
    }
    const auto* si = w->info(genai::magi2::pack_part(n, "scales"));
    const std::int64_t cols = si->shape.back() * 64;
    const int bits = (int)(ti->shape.back() * 32 / cols);
    std::int64_t rows = 1;
    for (std::size_t i = 0; i + 1 < ti->shape.size(); ++i) {
      rows *= ti->shape[i];
    }
    const auto* q = (const std::uint32_t*)b.data();
    const auto* s = (const std::uint16_t*)sb.data();
    const auto* z = (const std::uint16_t*)bb.data();
    const std::int64_t wpr = ti->shape.back(), gpr = si->shape.back();
    std::vector<std::uint16_t> v((std::size_t)(rows * cols));
    for (std::int64_t r = 0; r < rows; ++r) {
      for (std::int64_t c = 0; c < cols; ++c) {
        const std::uint32_t wd = bits == 8 ? q[r * wpr + c / 4]
                                           : q[r * wpr + c / 8];
        const std::uint32_t code =
            bits == 8 ? (wd >> (8 * (c % 4))) & 0xFFu
                      : (wd >> (4 * (c % 8))) & 0xFu;
        const float sv = bf16_f_(s[r * gpr + c / 64]);
        const float zv = bf16_f_(z[r * gpr + c / 64]);
        v[(std::size_t)(r * cols + c)] =
            bf16_rne_(std::fma(sv, (float)code, zv));
      }
    }
    std::vector<std::int64_t> shape = ti->shape;
    shape.back() = cols;
    if (!wr.add(n, "BF16", shape, v.data(), v.size() * 2)) { return false; }
    ++packed;
  }
  return wr.close() && packed > 0;
}

// A temp dir of the test's own.
fs::path
scratch_dir_(const std::string& leaf)
{
  return fs::temp_directory_path() /
         fmt("vpipe-magi2-{}-{}", leaf, (int)::getpid())();
}

// An int8 ConvRot pack's DEQUANTIZED TWIN: every packed stack written as
// the bf16 values its codes stand for -- the codes un-rotated in integers
// (fp8::convrot_unrotate), times the row's scale, times 1 / sqrt(group),
// rounded once (the GPU's i8_convrot_dequant to the bit) -- every other
// tensor as stored; the records and scales left out.
bool
convrot_twin_(const fs::path& pack, const fs::path& out)
{
  std::error_code ec;
  fs::remove_all(out, ec);
  fs::create_directories(out, ec);
  auto w = genai::MetalLlamaWeights::open_model(pack.string());
  if (!w.has_value()) { return false; }
  genai::SafetensorsWriter wr(out.string());
  int packed = 0;
  for (const std::string& n : w->tensor_names()) {
    const auto* ti = w->info(n);
    auto ends = [&](const char* suf) {
      const std::size_t k = std::strlen(suf);
      return n.size() > k && n.compare(n.size() - k, k, suf) == 0;
    };
    if (ends(".weight_scale") || ends(".comfy_quant")) { continue; }
    std::vector<std::uint8_t> b((std::size_t)ti->nbytes);
    if (!w->read_into(n, b.data(), b.size())) { return false; }
    if (ti->dtype != "I8") {
      if (!wr.add(n, ti->dtype, ti->shape, b.data(), b.size())) {
        return false;
      }
      continue;
    }
    // A stack's scale beside its name; a projection's `<P>.weight`'s at
    // `<P>.weight_scale`.
    const std::string sn =
        (ends(".weight") ? n.substr(0, n.size() - 7) : n) + ".weight_scale";
    const auto* si = w->info(sn);
    if (si == nullptr) { return false; }
    std::vector<float> sc((std::size_t)si->nbytes / 4);
    if (!w->read_into(sn, sc.data(), si->nbytes)) {
      return false;
    }
    const std::size_t k = (std::size_t)ti->shape.back();
    const std::size_t rows = b.size() / k;
    const int g = genai::magi2::kConvrotGroup;
    const float inv = genai::fp8::convrot_norm(g);
    std::vector<std::uint16_t> v(b.size());
    std::vector<std::int32_t> row(k);
    for (std::size_t r = 0; r < rows; ++r) {
      for (std::size_t c = 0; c < k; ++c) {
        row[c] = (std::int32_t)(std::int8_t)b[r * k + c];
      }
      genai::fp8::convrot_unrotate(row.data(), k, g);
      for (std::size_t c = 0; c < k; ++c) {
        v[r * k + c] = bf16_rne_((float)row[c] * sc[r] * inv);
      }
    }
    if (!wr.add(n, "BF16", ti->shape, v.data(), v.size() * 2)) {
      return false;
    }
    ++packed;
  }
  return wr.close() && packed > 0;
}

}  // namespace

// MAGI-2's INT8 CONVROT PACK (magi2::quantize_base_int8_convrot, the
// model-quantize route for the base model), written from the small
// golden:
//   * the writer: every expert stack packed (codes, an f32 scale a row, a
//     comfy_quant record), a row's decode within int8's floor of its
//     bf16, and a second run keeping the finished shard;
//   * the load: the experts read as stored and widened a head group at a
//     time on the GPU -- held, streamed whole, streamed a head at a time
//     through a ring of 3 -- the SAME VELOCITIES TO THE BIT as a bf16
//     checkpoint of the pack's dequantized weights in the same hold; the
//     DiT holding what dit_plan's figures say (trunk, held layers at the
//     pack's bytes, the slots and the staging set);
//   * against the reference (fp32's routes forced): the int8 floor, held
//     to 2x the reference's own bf16 distance.
TEST(magi2, an_int8_convrot_pack_runs_as_its_dequantized_weights)
{
  const char* g = std::getenv("VPIPE_MAGI2_BASE_GOLDEN");
  if (g == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  for (bool trunk_q : {false, true}) {
    const fs::path pack = scratch_dir_(trunk_q ? "i8cr-t" : "i8cr");
    const fs::path twin = scratch_dir_(trunk_q ? "i8cr-t-twin" : "i8cr-twin");
    std::error_code ec;
    fs::remove_all(pack, ec);
    genai::magi2::BaseQuantizeReport rep;
    std::string err;
    ASSERT_TRUE(genai::magi2::quantize_base_int8_convrot(
        g, pack.string(), &rep, &err, {}, {}, {}, trunk_q));
    if (!err.empty()) { std::printf("[magi2] %s\n", err.c_str()); }
    std::printf("[magi2] int8 convrot pack%s: %d shard(s), %d tensors, %llu "
                "-> %llu bytes\n", trunk_q ? " (trunk too)" : "", rep.shards,
                rep.tensors_quantized,
                (unsigned long long)rep.bytes_in,
                (unsigned long long)rep.bytes_out);
    // The trunk arm: the block projections whose inputs are a multiple of
    // 256 at int8 in ComfyUI's `.weight` spelling; the rest as stored.
    {
      auto pw = genai::MetalLlamaWeights::open_model(pack.string());
      ASSERT_TRUE(pw.has_value());
      int proj8 = 0, stacks8 = 0;
      for (const std::string& n : pw->tensor_names()) {
        const auto* ti = pw->info(n);
        if (ti->dtype != "I8") { continue; }
        const bool w = n.size() > 7 &&
                       n.compare(n.size() - 7, 7, ".weight") == 0;
        (w ? proj8 : stacks8) += 1;
        if (w) {
          EXPECT_TRUE(genai::magi2::base_quantizes(n, true));
          EXPECT_TRUE(pw->info(n.substr(0, n.size() - 7) +
                               ".weight_scale") != nullptr);
        }
      }
      std::printf("[magi2]   %d projections and %d expert stacks at int8\n",
                  proj8, stacks8);
      EXPECT_TRUE(stacks8 > 0 && (trunk_q ? proj8 > 0 : proj8 == 0));
    }
    genai::magi2::BaseQuantizeReport again;
    ASSERT_TRUE(genai::magi2::quantize_base_int8_convrot(
        g, pack.string(), &again, &err, {}, {}, {}, trunk_q));
    EXPECT_TRUE(again.shards == 0 && again.shards_kept == 1);
    // A row's decode against its bf16.
    {
      auto src = genai::MetalLlamaWeights::open_model(g);
      ASSERT_TRUE(src.has_value());
      const std::string nm = "block.layers.2.mlp.moe_mlp.W_down";
      const auto* ti = src->info(nm);
      ASSERT_TRUE(ti != nullptr);
      const std::size_t k = (std::size_t)ti->shape.back();
      std::vector<std::uint16_t> w(k);
      ASSERT_TRUE(src->pread_range_into(nm, 0, k * 2, w.data()));
      std::vector<std::int8_t> q(k);
      const float s = genai::magi2::convrot_quantize_row(w.data(), k, q.data());
      std::vector<std::int32_t> v(q.begin(), q.end());
      genai::fp8::convrot_unrotate(v.data(), k, genai::magi2::kConvrotGroup);
      std::vector<float> a(k), b(k);
      for (std::size_t i = 0; i < k; ++i) {
        a[i] = (float)v[i] * s * genai::fp8::convrot_norm(256);
        b[i] = bf16_f_(w[i]);
      }
      const double e = rel(a, b);
      std::printf("[magi2] a row's int8 ConvRot decode: %.5f from its bf16\n",
                  e);
      EXPECT_TRUE(e < 0.012);
    }
    ASSERT_TRUE(convrot_twin_(pack, twin));
    fs::copy_file(fs::path(g) / "config.json", twin / "config.json",
                  fs::copy_options::overwrite_existing, ec);
    auto wp = genai::WeightSet::open(pack.string(), nullptr);
    auto wt = genai::WeightSet::open(twin.string(), nullptr);
    ASSERT_TRUE(wp != nullptr && wt != nullptr);
    genai::MetalMagi2Dit::Config cp, ct;
    ASSERT_TRUE(genai::MetalMagi2Dit::config_from_weights(*wp, &cp, &err));
    ASSERT_TRUE(genai::MetalMagi2Dit::config_from_weights(*wt, &ct, &err));
    EXPECT_TRUE(cp.expert_convrot == 256 && ct.expert_convrot == 0);
    int moe0 = -1;
    for (std::size_t i = 0; i < cp.layers.size(); ++i) {
      if (cp.moe[i]) { moe0 = cp.layers[i]; break; }
    }
    ASSERT_TRUE(moe0 >= 0);
    BaseCase c;
    ASSERT_TRUE(load_base_case(fs::path(g) / "t2v", &c));
    const genai::MetalMagi2Dit::Sample smp = base_sample_of(c);
    const std::size_t trunk = genai::MetalMagi2Dit::trunk_bytes(*wp, cp);
    struct Arm {
      const char* name;
      int resident, slots;
      const char* group;
    };
    for (const Arm& arm :
         {Arm{"held", -1, 2, nullptr}, Arm{"streamed", 0, 2, nullptr},
          Arm{"a head at a time, a ring of 3", 0, 3, "1"}}) {
      if (arm.group != nullptr) {
        setenv("VPIPE_MAGI2_HEAD_GROUP", arm.group, 1);
      }
      std::vector<float> v[2], a[2];
      std::uint64_t held = 0, want = 0;
      bool ok = true;
      for (int side = 0; side < 2; ++side) {
        genai::MetalMagi2Dit::Config cc = side == 0 ? cp : ct;
        cc.resident_moe = arm.resident;
        cc.stream_slots = arm.slots;
        auto m = genai::MetalMagi2Dit::load(side == 0 ? wp : wt, mc, cc, &err);
        ok = ok && m != nullptr;
        if (m == nullptr) {
          std::printf("[magi2] %s\n", err.c_str());
          break;
        }
        ok = ok && m->forward(smp, &v[side], &a[side], &err) &&
             m->forward(smp, &v[side], &a[side], &err);
        if (side == 0) {
          const std::uint64_t ex = m->expert_layer_bytes();
          const int hg = genai::MetalMagi2Dit::stream_heads(cc, ex);
          const std::uint64_t slot =
              hg >= cc.moe_heads ? ex : ex / cc.moe_heads * hg;
          held = m->resident_bytes();
          want = trunk + (std::uint64_t)m->moe_held() * ex +
                 (m->moe_streamed() > 0 ? (std::uint64_t)arm.slots * slot
                                        : 0) +
                 genai::MetalMagi2Dit::staging_bytes(*wp, moe0, cc);
        }
      }
      unsetenv("VPIPE_MAGI2_HEAD_GROUP");
      ASSERT_TRUE(ok);
      if (!ok) { break; }
      const bool same =
          v[0].size() == v[1].size() && a[0].size() == a[1].size() &&
          std::memcmp(v[0].data(), v[1].data(), v[0].size() * 4) == 0 &&
          std::memcmp(a[0].data(), a[1].data(), a[0].size() * 4) == 0;
      std::printf("[magi2] int8 convrot%s, %s: %s its dequantized twin; "
                  "held %llu B against %llu planned\n",
                  trunk_q ? " (trunk too)" : "", arm.name,
                  same ? "IDENTICAL to" : "DIFFERENT from",
                  (unsigned long long)held, (unsigned long long)want);
      EXPECT_TRUE(same);
      EXPECT_TRUE(held <= want && want - held <= want / 50);
    }
    {
      auto m = genai::MetalMagi2Dit::load(wp, mc, cp, &err);
      ASSERT_TRUE(m != nullptr);
      if (m != nullptr) {
        // (With the trunk at int8 too: its rounding on the experts', 2.5x.)
        EXPECT_TRUE(run_base_cases(*m, cp, g, {"t2v", "i2v", "t2v_12"},
                                   trunk_q ? 2.5 : 2.0));
      }
    }
    fs::remove_all(pack, ec);
    fs::remove_all(twin, ec);
  }
}

namespace {

// THE COMMUNITY PACKS' FORMS (ComfyUI's records), written from a bf16
// checkpoint: every projection and expert stack quantized in form `f`,
// spelled as the packs spell it (`<base>.weight` + its parts + a
// `.comfy_quant` record), every other tensor as stored -- and its
// DEQUANTIZED TWIN, the same tensors as the bf16 values the host decoders
// (shared/fp8-layout.h, the GPU widenings to the bit) read them as, in the
// bf16 checkpoint's names. The quantizers only have to make valid codes:
// the twin is the comparison.
// kI8Plain: int8_tensorwise with no rotation (plain W8A8); kNvfp4Mo /
// kNvfp4Mo1: NVFP4 in ModelOpt's spelling (no record, the low nibble
// first, block scales row by row), scale_2 an expert / one for a stack.
enum class CqForm { kI8, kW4A4, kW4A8, kNvfp4, kI8Plain, kNvfp4Mo,
                    kNvfp4Mo1 };

const char*
cq_name_(CqForm f)
{
  switch (f) {
    case CqForm::kI8: return "int8 ConvRot";
    case CqForm::kW4A4: return "convrot_w4a4";
    case CqForm::kW4A8: return "asym_w4a8_int8";
    case CqForm::kI8Plain: return "int8 plain (W8A8)";
    case CqForm::kNvfp4Mo: return "nvfp4, ModelOpt's spelling";
    case CqForm::kNvfp4Mo1: return "nvfp4, ModelOpt's, one scale_2";
    default: return "nvfp4";
  }
}

// The regular Hadamard over groups of `g` of a row, normalized, in f32:
// what a ConvRot pack's codes quantize.
void
cq_rotate_(float* v, std::size_t n, int g)
{
  for (std::size_t o = 0; o < n; o += (std::size_t)g) {
    for (int st = 1; st < g; st *= 4) {
      for (int t = 0; t < g / 4; ++t) {
        const int base = (t / st) * st * 4 + t % st;
        float* a = v + o + base;
        const float a0 = a[0], a1 = a[st], a2 = a[2 * st], a3 = a[3 * st];
        const float sum = a0 + a1 + a2 + a3;
        a[0] = sum - 2 * a3;
        a[st] = sum - 2 * a2;
        a[2 * st] = sum - 2 * a1;
        a[3 * st] = sum - 2 * a0;
      }
    }
    const float inv = genai::fp8::convrot_norm(g);
    for (int i = 0; i < g; ++i) { v[o + (std::size_t)i] *= inv; }
  }
}

// The E4M3 code nearest a positive value.
std::uint8_t
e4m3_of_(float x)
{
  std::uint8_t best = 0;
  float bd = 1e30f;
  for (int c = 0; c < 127; ++c) {
    const float d = std::fabs(
        genai::fp8::to_f32((std::uint8_t)c, genai::fp8::Format::kE4M3) - x);
    if (d < bd) {
      bd = d;
      best = (std::uint8_t)c;
    }
  }
  return best;
}

int
cq_group_(std::size_t k)
{
  for (int g : {256, 64, 16, 4}) {
    if (k % (std::size_t)g == 0) { return g; }
  }
  return 0;
}

// One tensor [rows, k] (`lead` its leading dims, `per` rows an expert)
// quantized into the pack and decoded into the twin.
// `i8twin`: a W4A4 / W4A8 expert stack's twin is an int8 ConvRot stack
// of its codes' int8 values and the same row scales (what the int8
// experts read), not bf16.
bool
cq_tensor_(CqForm f, const std::string& name, bool stack,
           const std::vector<std::int64_t>& shape,
           const std::vector<std::uint16_t>& w, genai::SafetensorsWriter& pk,
           genai::SafetensorsWriter& tw, bool i8twin = false)
{
  namespace f8 = genai::fp8;
  const std::size_t k = (std::size_t)shape.back();
  const std::size_t rows = w.size() / k;
  const std::size_t per = stack ? (std::size_t)shape[1] : rows;
  const std::vector<std::int64_t> lead(shape.begin(), shape.end() - 1);
  auto plus = [&](std::int64_t last) {
    std::vector<std::int64_t> s = lead;
    s.push_back(last);
    return s;
  };
  std::vector<std::int64_t> half = shape;
  half.back() /= 2;
  const std::string b = name;
  const int g = cq_group_(k);
  std::vector<std::uint16_t> out(w.size());
  std::string rec;
  std::vector<float> row(k);
  if (f == CqForm::kNvfp4 || f == CqForm::kNvfp4Mo ||
      f == CqForm::kNvfp4Mo1) {
    const bool mo = f != CqForm::kNvfp4;
    const bool one = f == CqForm::kNvfp4Mo1;
    const std::size_t nb = k / 16;
    std::vector<std::uint8_t> codes(rows * k / 2), blocks(rows * nb);
    const std::size_t ne = rows / per;
    std::vector<float> s2(ne);
    static const float kE2[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    for (std::size_t e = 0; e < ne; ++e) {
      float amax = 1e-12f;
      for (std::size_t i = e * per * k; i < (e + 1) * per * k; ++i) {
        amax = std::max(amax, std::fabs(bf16_f_(w[i])));
      }
      s2[e] = amax / (6.0f * 448.0f);
    }
    if (one) {
      const float m = *std::max_element(s2.begin(), s2.end());
      std::fill(s2.begin(), s2.end(), m);
    }
    for (std::size_t r = 0; r < rows; ++r) {
      const float sc2 = s2[r / per];
      for (std::size_t bb = 0; bb < nb; ++bb) {
        float am = 0;
        for (std::size_t i = 0; i < 16; ++i) {
          am = std::max(am, std::fabs(bf16_f_(w[r * k + bb * 16 + i])));
        }
        const std::uint8_t sc = e4m3_of_(std::max(am / 6.0f / sc2, 1e-3f));
        const std::size_t ri = r % per, base = (r / per) * per * nb;
        blocks[base + f8::nvfp4_scale_index(ri, bb, nb, !mo)] = sc;
        const float s = f8::to_f32(sc, f8::Format::kE4M3) * sc2;
        for (std::size_t i = 0; i < 16; ++i) {
          const std::size_t c = bb * 16 + i;
          const float x = bf16_f_(w[r * k + c]) / s;
          int bi = 0;
          for (int j = 1; j < 8; ++j) {
            if (std::fabs(std::fabs(x) - kE2[j]) <
                std::fabs(std::fabs(x) - kE2[bi])) {
              bi = j;
            }
          }
          const std::uint8_t q = (std::uint8_t)(bi | (x < 0 ? 8 : 0));
          std::uint8_t& by = codes[(r * k + c) / 2];
          if (mo) {   // ModelOpt: the even column low
            by = (c & 1) ? (std::uint8_t)(by | (q << 4)) : q;
          } else {
            by = (c & 1) ? (std::uint8_t)(by | q) : (std::uint8_t)(q << 4);
          }
        }
      }
    }
    for (std::size_t e = 0; e < ne; ++e) {
      f8::decode_nvfp4_bf16(codes.data() + e * per * k / 2,
                            blocks.data() + e * per * nb, s2[e], nullptr,
                            per, k, !mo, !mo, out.data() + e * per * k);
    }
    rec = mo ? std::string() : "{\"format\": \"nvfp4\"}";
    if (!pk.add(b + ".weight", "U8", half, codes.data(), codes.size()) ||
        !pk.add(b + ".weight_scale", "F8_E4M3", plus((std::int64_t)nb),
                blocks.data(), blocks.size()) ||
        !(stack && !one
              ? pk.add(b + ".weight_scale_2", "F32", {(std::int64_t)ne},
                       s2.data(), ne * 4)
              : pk.add(b + ".weight_scale_2", "F32", {}, s2.data(), 4))) {
      return false;
    }
  } else {
    if (g == 0) { return false; }
    std::vector<float> sc(rows);
    const bool i8 = f == CqForm::kI8 || f == CqForm::kI8Plain;
    std::vector<std::uint8_t> codes(i8 ? rows * k : rows * k / 2);
    std::vector<std::uint8_t> srel(f == CqForm::kW4A8 ? rows * k / 16 : 0);
    std::vector<float> cb(16);
    for (int i = 0; i < 16; ++i) { cb[i] = ((float)i - 7.5f) / 7.5f; }
    for (std::size_t r = 0; r < rows; ++r) {
      for (std::size_t c = 0; c < k; ++c) { row[c] = bf16_f_(w[r * k + c]); }
      if (f != CqForm::kI8Plain) { cq_rotate_(row.data(), k, g); }
      float amax = 1e-12f;
      for (float v : row) { amax = std::max(amax, std::fabs(v)); }
      for (std::size_t c = 0; c < k; ++c) {
        if (i8) {
          sc[r] = amax / 127.0f;
          codes[r * k + c] = (std::uint8_t)(std::int8_t)std::lround(
              std::max(-127.0f, std::min(127.0f, row[c] / sc[r])));
          continue;
        }
        std::uint8_t q;
        if (f == CqForm::kW4A4) {
          sc[r] = amax / 7.0f;
          const long v = std::lround(row[c] / sc[r]);
          q = (std::uint8_t)(std::max(-8L, std::min(7L, v)) & 15);
        } else {
          sc[r] = amax / 127.0f;
          if (c % 16 == 0) {
            float gm = 1e-12f;
            for (std::size_t i = 0; i < 16; ++i) {
              gm = std::max(gm, std::fabs(row[c + i]));
            }
            srel[(r * k + c) / 16] = e4m3_of_(std::max(127.0f * gm / amax,
                                                       1.0f));
          }
          const float sr = f8::to_f32(srel[(r * k + c) / 16],
                                      f8::Format::kE4M3);
          const float x = row[c] / (sc[r] * sr);
          int bi = 0;
          for (int j = 1; j < 16; ++j) {
            if (std::fabs(cb[j] - x) < std::fabs(cb[bi] - x)) { bi = j; }
          }
          q = (std::uint8_t)bi;
        }
        std::uint8_t& by = codes[(r * k + c) / 2];
        by = (c & 1) ? (std::uint8_t)(by | (q << 4)) : q;
      }
    }
    if (i8twin && stack && !i8) {
      // The int8 codes these 4-bit codes are, the same row scales.
      std::vector<float> tab(16);
      for (int i = 0; i < 16; ++i) { tab[i] = (float)(i < 8 ? i : i - 16); }
      std::vector<std::int8_t> q8(rows * k);
      for (std::size_t e = 0; e < rows * k; ++e) {
        const std::uint8_t by = codes[e / 2];
        const std::uint8_t nb = (e & 1) ? (std::uint8_t)(by >> 4)
                                        : (std::uint8_t)(by & 15);
        q8[e] = (std::int8_t)(f == CqForm::kW4A4
                                  ? f8::w4a8_code(nb, 1.0f, tab.data())
                                  : f8::w4a8_code(
                                        nb,
                                        f8::to_f32(srel[e / 16],
                                                   f8::Format::kE4M3),
                                        cb.data()));
      }
      const std::string r8 =
          fmt("{{\"format\": \"int8_tensorwise\", \"convrot\": true, "
              "\"convrot_groupsize\": {}}}", g)();
      if (!tw.add(name, "I8", shape, q8.data(), q8.size()) ||
          !tw.add(name + ".weight_scale", "F32", plus(1), sc.data(),
                  rows * 4) ||
          !tw.add(name + ".comfy_quant", "U8", {(std::int64_t)r8.size()},
                  r8.data(), r8.size())) {
        return false;
      }
    }
    if (i8) {
      const bool plain = f == CqForm::kI8Plain;
      f8::decode_bf16(codes.data(), out.data(), rows, k, f8::Format::kI8, sc,
                      plain ? 0 : g);
      rec = plain ? std::string("{\"format\": \"int8_tensorwise\"}")
                  : fmt("{{\"format\": \"int8_tensorwise\", \"convrot\": "
                        "true, \"convrot_groupsize\": {}}}", g)();
      if (!pk.add(b + ".weight", "I8", shape, codes.data(), codes.size()) ||
          !pk.add(b + ".weight_scale", "F32", plus(1), sc.data(),
                  rows * 4)) {
        return false;
      }
    } else if (f == CqForm::kW4A4) {
      std::vector<float> tab(16);
      for (int i = 0; i < 16; ++i) { tab[i] = (float)(i < 8 ? i : i - 16); }
      std::vector<std::uint8_t> one(rows * k / 16, 0x38);
      f8::decode_w4a8_bf16(codes.data(), one.data(), tab.data(), sc, rows, k,
                           16, g, out.data());
      rec = fmt("{{\"format\": \"convrot_w4a4\", \"convrot\": true, "
                "\"convrot_groupsize\": {}, \"quant_group_size\": 64}}",
                g)();
      if (!pk.add(b + ".weight", "I8", half, codes.data(), codes.size()) ||
          !pk.add(b + ".weight_scale", "F32", lead, sc.data(), rows * 4)) {
        return false;
      }
    } else {
      f8::decode_w4a8_bf16(codes.data(), srel.data(), cb.data(), sc, rows, k,
                           16, g, out.data());
      rec = fmt("{{\"format\": \"asym_w4a8_int8\", \"convrot\": true, "
                "\"convrot_groupsize\": {}, \"group_size\": 16}}", g)();
      if (!pk.add(b + ".weight", "I8", half, codes.data(), codes.size()) ||
          !pk.add(b + ".weight_s_channel", "F32", lead, sc.data(),
                  rows * 4) ||
          !pk.add(b + ".weight_s_rel", "F8_E4M3", plus((std::int64_t)k / 16),
                  srel.data(), srel.size()) ||
          !pk.add(b + ".weight_codebook", "F32", {16}, cb.data(), 64)) {
        return false;
      }
    }
  }
  if (!rec.empty() &&
      !pk.add(b + ".comfy_quant", "U8", {(std::int64_t)rec.size()},
              rec.data(), rec.size())) {
    return false;
  }
  if (i8twin && stack && (f == CqForm::kW4A4 || f == CqForm::kW4A8)) {
    return true;   // the int8 twin is written
  }
  const std::string tn = stack ? name : name + ".weight";
  return tw.add(tn, "BF16", shape, out.data(), out.size() * 2);
}

bool
cq_pack_(CqForm f, const fs::path& src, const fs::path& pack,
         const fs::path& twin, bool i8twin = false)
{
  std::error_code ec;
  for (const fs::path& d : {pack, twin}) {
    fs::remove_all(d, ec);
    fs::create_directories(d, ec);
  }
  auto w = genai::MetalLlamaWeights::open_model(src.string());
  if (!w.has_value()) { return false; }
  genai::SafetensorsWriter pk(pack.string()), tw(twin.string());
  static const char* kProj[] = {
      "attention.linear_qkv.weight", "attention.linear_proj.weight",
      "mlp.split_linear.weight", "mlp.merge_linear.weight",
      "mlp.shared_gate_up_proj.weight", "mlp.shared_down_proj.weight",
      "mlp.modality_gate_up_proj.weight", "mlp.modality_down_proj.weight",
      "mlp.gate_up_proj.weight", "mlp.down_proj.weight"};
  int n = 0;
  for (const std::string& nm : w->tensor_names()) {
    const auto* ti = w->info(nm);
    auto ends = [&](const char* suf) {
      const std::size_t k = std::strlen(suf);
      return nm.size() > k && nm.compare(nm.size() - k, k, suf) == 0;
    };
    const bool stack = ends("moe_mlp.W_gate_up") || ends("moe_mlp.W_down");
    bool proj = false;
    for (const char* p : kProj) { proj = proj || ends(p); }
    std::vector<std::uint8_t> b((std::size_t)ti->nbytes);
    if (!w->read_into(nm, b.data(), b.size())) { return false; }
    if (!(stack || proj) || ti->dtype != "BF16") {
      if (!pk.add(nm, ti->dtype, ti->shape, b.data(), b.size()) ||
          !tw.add(nm, ti->dtype, ti->shape, b.data(), b.size())) {
        return false;
      }
      continue;
    }
    std::vector<std::uint16_t> v(b.size() / 2);
    std::memcpy(v.data(), b.data(), b.size());
    const std::string base =
        stack ? nm : nm.substr(0, nm.size() - std::strlen(".weight"));
    if (!cq_tensor_(f, base, stack, ti->shape, v, pk, tw, i8twin)) {
      return false;
    }
    ++n;
  }
  fs::copy_file(src / "config.json", pack / "config.json",
                fs::copy_options::overwrite_existing, ec);
  fs::copy_file(src / "config.json", twin / "config.json",
                fs::copy_options::overwrite_existing, ec);
  return pk.close() && tw.close() && n > 0;
}

// `pack` rewritten as ONE .safetensors at `file`, every name under
// `prefix` -- a ComfyUI save (model.diffusion_model.).
bool
cq_prefixed_file_(const fs::path& pack, const fs::path& file,
                  const std::string& prefix)
{
  auto w = genai::MetalLlamaWeights::open_model(pack.string());
  if (!w.has_value()) { return false; }
  const fs::path tmp = file.parent_path() / (file.stem().string() + ".dir");
  std::error_code ec;
  fs::remove_all(tmp, ec);
  fs::create_directories(tmp, ec);
  {
    genai::SafetensorsWriter wr(tmp.string(), ~0ull >> 1);
    for (const std::string& nm : w->tensor_names()) {
      const auto* ti = w->info(nm);
      std::vector<std::uint8_t> b((std::size_t)ti->nbytes);
      if (!w->read_into(nm, b.data(), b.size()) ||
          !wr.add(prefix + nm, ti->dtype, ti->shape, b.data(), b.size())) {
        return false;
      }
    }
    if (!wr.close()) { return false; }
  }
  for (const auto& e : fs::directory_iterator(tmp)) {
    if (e.path().extension() == ".safetensors") {
      fs::rename(e.path(), file, ec);
      break;
    }
  }
  fs::remove_all(tmp, ec);
  return fs::is_regular_file(file, ec);
}

}  // namespace

// THE COMMUNITY PACKS' FORMS (mesmertech/MAGI-2-{INT8-ConvRot, INT4-
// ConvRot, W4A8-ConvRot, NVFP4}: ComfyUI's int8_tensorwise, convrot_w4a4,
// asym_w4a8_int8 and nvfp4, trunk projections and expert stacks alike,
// `.weight`-spelled), each written from the small golden: the format read
// off its records, and the forward -- held, streamed whole, streamed a
// head at a time through a ring of 3 -- the SAME VELOCITIES TO THE BIT as
// its dequantized twin's in the same hold; the DiT holding what the plan
// says.
TEST(magi2, the_community_pack_forms_run_as_their_dequantized_weights)
{
  const char* g = std::getenv("VPIPE_MAGI2_BASE_GOLDEN");
  if (g == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  BaseCase c;
  ASSERT_TRUE(load_base_case(fs::path(g) / "t2v", &c));
  const genai::MetalMagi2Dit::Sample smp = base_sample_of(c);
  // (Plain W8A8, ModelOpt's NVFP4 both ways, and a W4A8 pack saved by
  // ComfyUI -- one file, every name under model.diffusion_model. -- read
  // as the same model: feature magi2-comfy-forms/1.)
  struct Form {
    CqForm f;
    bool prefixed;
  };
  for (const Form& fm :
       {Form{CqForm::kI8, false}, Form{CqForm::kW4A4, false},
        Form{CqForm::kW4A8, false}, Form{CqForm::kNvfp4, false},
        Form{CqForm::kI8Plain, false}, Form{CqForm::kNvfp4Mo, false},
        Form{CqForm::kNvfp4Mo1, false}, Form{CqForm::kW4A8, true}}) {
    const CqForm f = fm.f;
    const fs::path pack =
        scratch_dir_(fmt("cq{}{}", (int)f, fm.prefixed ? "p" : "")());
    const fs::path twin = scratch_dir_(fmt("cq{}-twin", (int)f)());
    ASSERT_TRUE(cq_pack_(f, g, pack, twin));
    fs::path read = pack;
    if (fm.prefixed) {
      read = pack / "comfy_magi2.safetensors";
      ASSERT_TRUE(cq_prefixed_file_(pack, read, "model.diffusion_model."));
      auto raw = genai::MetalLlamaWeights::open(read.string());
      ASSERT_TRUE(raw.has_value() &&
                  raw->has("model.diffusion_model.pre_adapter."
                           "video_embedder.weight"));
      std::string why;
      EXPECT_TRUE(genai::magi2::is_base_dit(read.string(), &why));
    }
    auto wp = genai::WeightSet::open(read.string(), nullptr);
    auto wt = genai::WeightSet::open(twin.string(), nullptr);
    ASSERT_TRUE(wp != nullptr && wt != nullptr);
    genai::MetalMagi2Dit::Config cp, ct;
    std::string err;
    const bool okp =
        genai::MetalMagi2Dit::config_from_weights(*wp, &cp, &err);
    if (!okp) { std::printf("[magi2] %s\n", err.c_str()); }
    ASSERT_TRUE(okp);
    ASSERT_TRUE(genai::MetalMagi2Dit::config_from_weights(*wt, &ct, &err));
    const int want_q = f == CqForm::kI8 || f == CqForm::kI8Plain ? 1
                       : f == CqForm::kW4A4                     ? 2
                       : f == CqForm::kW4A8                     ? 3
                                                                : 4;
    EXPECT_TRUE(cp.expert_q == want_q && ct.expert_q == 0);
    EXPECT_TRUE((f == CqForm::kI8Plain) == (cp.expert_convrot == 1));
    EXPECT_TRUE((f == CqForm::kNvfp4Mo || f == CqForm::kNvfp4Mo1) ==
                cp.expert_nv_modelopt);
    EXPECT_TRUE((f == CqForm::kNvfp4Mo1) == cp.expert_nv_scale1);
    EXPECT_TRUE(cp.hidden == ct.hidden && cp.head_dim == ct.head_dim &&
                cp.expert_inter == ct.expert_inter &&
                cp.moe_heads == ct.moe_heads);
    int moe0 = -1;
    for (std::size_t i = 0; i < cp.layers.size(); ++i) {
      if (cp.moe[i]) { moe0 = cp.layers[i]; break; }
    }
    const std::size_t trunk = genai::MetalMagi2Dit::trunk_bytes(*wp, cp);
    struct Arm {
      const char* name;
      int resident, slots;
      const char* group;
    };
    for (const Arm& arm :
         {Arm{"held", -1, 2, nullptr}, Arm{"streamed", 0, 2, nullptr},
          Arm{"a head at a time, a ring of 3", 0, 3, "1"}}) {
      if (arm.group != nullptr) {
        setenv("VPIPE_MAGI2_HEAD_GROUP", arm.group, 1);
      }
      std::vector<float> v[2], a[2];
      std::uint64_t held = 0, want = 0;
      bool ok = true;
      for (int side = 0; side < 2; ++side) {
        genai::MetalMagi2Dit::Config cc = side == 0 ? cp : ct;
        cc.resident_moe = arm.resident;
        cc.stream_slots = arm.slots;
        auto m =
            genai::MetalMagi2Dit::load(side == 0 ? wp : wt, mc, cc, &err);
        ok = ok && m != nullptr;
        if (m == nullptr) {
          std::printf("[magi2] %s\n", err.c_str());
          break;
        }
        ok = ok && m->forward(smp, &v[side], &a[side], &err) &&
             m->forward(smp, &v[side], &a[side], &err);
        if (!ok) { std::printf("[magi2] %s\n", err.c_str()); }
        if (side == 0) {
          const std::uint64_t ex = m->expert_layer_bytes();
          const int hg = genai::MetalMagi2Dit::stream_heads(cc, ex);
          const std::uint64_t slot =
              genai::MetalMagi2Dit::slot_bytes(*wp, moe0, cc, hg);
          held = m->resident_bytes();
          want = trunk + (std::uint64_t)m->moe_held() * ex +
                 (m->moe_streamed() > 0 ? (std::uint64_t)arm.slots * slot
                                        : 0) +
                 genai::MetalMagi2Dit::staging_bytes(*wp, moe0, cc);
        }
      }
      unsetenv("VPIPE_MAGI2_HEAD_GROUP");
      ASSERT_TRUE(ok);
      if (!ok) { break; }
      const bool same =
          v[0].size() == v[1].size() && a[0].size() == a[1].size() &&
          std::memcmp(v[0].data(), v[1].data(), v[0].size() * 4) == 0 &&
          std::memcmp(a[0].data(), a[1].data(), a[0].size() * 4) == 0;
      std::printf("[magi2] %s%s, %s: %s its dequantized twin; held %llu B "
                  "against %llu planned\n", cq_name_(f),
                  fm.prefixed ? " (ComfyUI's prefix, one file)" : "",
                  arm.name,
                  same ? "IDENTICAL to" : "DIFFERENT from",
                  (unsigned long long)held, (unsigned long long)want);
      EXPECT_TRUE(same);
      EXPECT_TRUE(held <= want && want - held <= want / 50);
    }
    std::error_code ec;
    if (std::getenv("VPIPE_MAGI2_KEEP_PACKS") != nullptr) {
      std::printf("[magi2] kept %s and %s\n", pack.c_str(), twin.c_str());
      continue;
    }
    fs::remove_all(pack, ec);
    fs::remove_all(twin, ec);
  }
}

// ...AND IN INT8 on an M5's lossy tiers (om_i8_experts): each 4-bit
// head group converted into the int8 experts' layout as it is used --
// W4A4 / W4A8 each code to the int8 code its arithmetic is (exact), the
// row scales beside them; NVFP4 widened to bf16 and converted as a bf16
// group is. The SAME VELOCITIES TO THE BIT as a twin holding exactly what
// the int8 experts then read -- an int8 ConvRot stack of those codes and
// scales (W4A4, W4A8), the bf16 decode (NVFP4) -- with the trunk the
// dequantized weights on the same tier, held / streamed / a head at a
// time; the int8 experts engaged; held within the plan.
TEST(magi2, the_community_pack_forms_run_in_int8_on_the_m5)
{
  const char* g = std::getenv("VPIPE_MAGI2_BASE_GOLDEN");
  if (g == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr || !mc->supports_matrix_cores()) { return; }
  BaseCase c;
  ASSERT_TRUE(load_base_case(fs::path(g) / "t2v", &c));
  const genai::MetalMagi2Dit::Sample smp = base_sample_of(c);
  // (ModelOpt's NVFP4, both ways, widened then converted as ComfyUI's
  // is; plain int8 has no int8-expert form -- its codes are not rotated --
  // so it runs widened, its twin the bf16 decode.)
  for (CqForm f : {CqForm::kW4A4, CqForm::kW4A8, CqForm::kNvfp4,
                   CqForm::kNvfp4Mo, CqForm::kNvfp4Mo1, CqForm::kI8Plain}) {
    const fs::path pack = scratch_dir_(fmt("cqi{}", (int)f)());
    const fs::path twin = scratch_dir_(fmt("cqi{}-twin", (int)f)());
    ASSERT_TRUE(cq_pack_(f, g, pack, twin, /*i8twin=*/true));
    auto wp = genai::WeightSet::open(pack.string(), nullptr);
    auto wt = genai::WeightSet::open(twin.string(), nullptr);
    ASSERT_TRUE(wp != nullptr && wt != nullptr);
    genai::MetalMagi2Dit::Config cp, ct;
    std::string err;
    ASSERT_TRUE(genai::MetalMagi2Dit::config_from_weights(*wp, &cp, &err));
    ASSERT_TRUE(genai::MetalMagi2Dit::config_from_weights(*wt, &ct, &err));
    cp.i8_tier = ct.i8_tier = 2;
    const bool plain = f == CqForm::kI8Plain;
    // Plain int8: the int8 experts read ConvRot codes alone, so it is
    // not offered them -- run (both sides) on the widened route, the
    // trunk still on the tier.
    EXPECT_TRUE(genai::MetalMagi2Dit::om_i8_experts(cp, true) == !plain);
    if (plain) { setenv("VPIPE_MAGI2_I8_EXPERTS", "0", 1); }
    int moe0 = -1;
    for (std::size_t i = 0; i < cp.layers.size(); ++i) {
      if (cp.moe[i]) { moe0 = cp.layers[i]; break; }
    }
    const std::size_t trunk = genai::MetalMagi2Dit::trunk_bytes(*wp, cp);
    struct Arm {
      const char* name;
      int resident, slots;
      const char* group;
    };
    for (const Arm& arm :
         {Arm{"held", -1, 2, nullptr}, Arm{"streamed", 0, 2, nullptr},
          Arm{"a head at a time, a ring of 3", 0, 3, "1"}}) {
      if (arm.group != nullptr) {
        setenv("VPIPE_MAGI2_HEAD_GROUP", arm.group, 1);
      }
      std::vector<float> v[2], a[2];
      std::uint64_t held = 0, want = 0;
      long engaged = 0;
      bool ok = true;
      for (int side = 0; side < 2; ++side) {
        genai::MetalMagi2Dit::Config cc = side == 0 ? cp : ct;
        cc.resident_moe = arm.resident;
        cc.stream_slots = arm.slots;
        auto m =
            genai::MetalMagi2Dit::load(side == 0 ? wp : wt, mc, cc, &err);
        ok = ok && m != nullptr;
        if (m == nullptr) {
          std::printf("[magi2] %s\n", err.c_str());
          break;
        }
        ok = ok && m->forward(smp, &v[side], &a[side], &err) &&
             m->forward(smp, &v[side], &a[side], &err);
        if (!ok) { std::printf("[magi2] %s\n", err.c_str()); }
        if (side == 0) {
          engaged = m->i8_expert_dispatches();
          const std::uint64_t ex = m->expert_layer_bytes();
          const int hg = genai::MetalMagi2Dit::stream_heads(cc, ex);
          const std::uint64_t slot =
              genai::MetalMagi2Dit::slot_bytes(*wp, moe0, cc, hg);
          held = m->resident_bytes();
          want = trunk + (std::uint64_t)m->moe_held() * ex +
                 (m->moe_streamed() > 0 ? (std::uint64_t)arm.slots * slot
                                        : 0) +
                 genai::MetalMagi2Dit::staging_bytes(*wp, moe0, cc);
        }
      }
      unsetenv("VPIPE_MAGI2_HEAD_GROUP");
      ASSERT_TRUE(ok);
      if (!ok) { break; }
      const bool same =
          v[0].size() == v[1].size() && a[0].size() == a[1].size() &&
          std::memcmp(v[0].data(), v[1].data(), v[0].size() * 4) == 0 &&
          std::memcmp(a[0].data(), a[1].data(), a[0].size() * 4) == 0;
      std::printf("[magi2] %s in int8, %s: %s its twin (%ld int8 expert "
                  "dispatches); held %llu B against %llu planned\n",
                  cq_name_(f), arm.name,
                  same ? "IDENTICAL to" : "DIFFERENT from", engaged,
                  (unsigned long long)held, (unsigned long long)want);
      EXPECT_TRUE(same && (plain ? engaged == 0 : engaged > 0));
      EXPECT_TRUE(held <= want && want - held <= want / 50);
    }
    unsetenv("VPIPE_MAGI2_I8_EXPERTS");
    std::error_code ec;
    fs::remove_all(pack, ec);
    fs::remove_all(twin, ec);
  }
}

// ...and THE COMMUNITY PACK FORMS SPLIT (each written from the small
// golden as the twin test writes it: int8 ConvRot, W4A4, W4A8, NVFP4,
// trunk and experts): an even share, its experts held / streamed a layer
// a slot / a head a slot -- the trunk's projections widened and cut to
// the share, the experts the share's run of every part (W4A8's codebook
// whole) -- and on matrix cores the token tier with Sage's int8 P*V, the
// 4-bit experts in int8 on a rank. The ranks BIT-IDENTICAL; within 1.25x
// the unsplit pack's own distance from fp32 (fp32's routes forced, at
// least the bf16 split's 1.5x the reference's bf16; the tiers' 5x); each
// rank holding what its share's plan books.
TEST(magi2, the_community_pack_forms_run_split)
{
  const char* g = std::getenv("VPIPE_MAGI2_BASE_GOLDEN");
  if (g == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  BaseCase c;
  ASSERT_TRUE(load_base_case(fs::path(g) / "t2v", &c));
  const genai::MetalMagi2Dit::Sample s = base_sample_of(c);
  const double bv = rel(c.vvbf, c.vv32), ba = rel(c.vabf, c.va32);
  for (CqForm f : {CqForm::kI8, CqForm::kW4A4, CqForm::kW4A8,
                   CqForm::kNvfp4, CqForm::kI8Plain, CqForm::kNvfp4Mo,
                   CqForm::kNvfp4Mo1}) {
    const fs::path pack = scratch_dir_(fmt("cqs{}", (int)f)());
    const fs::path twin = scratch_dir_(fmt("cqs{}-twin", (int)f)());
    ASSERT_TRUE(cq_pack_(f, g, pack, twin));
    auto ws = genai::WeightSet::open(pack.string(), nullptr);
    ASSERT_TRUE(ws != nullptr);
    genai::MetalMagi2Dit::Config cfg;
    std::string err;
    ASSERT_TRUE(genai::MetalMagi2Dit::config_from_weights(*ws, &cfg, &err));
    for (bool accel : {false, true}) {
      if (accel && !mc->supports_matrix_cores()) { continue; }
      genai::MetalMagi2Dit::Config uc = cfg;
      if (accel) {
        uc.i8_tier = genai::magi2::effective_i8_tier(2, true);
        uc.sage.enabled = true;
        uc.sage.pv8 = true;
      }
      // The unsplit pack's own distance, the routes fp32's.
      double uv = 0, ua = 0;
      {
        auto m = genai::MetalMagi2Dit::load(ws, mc, uc, &err);
        ASSERT_TRUE(m != nullptr);
        if (m == nullptr) { return; }
        force_base_routes(*m, fs::path(g) / "t2v");
        std::vector<float> v, a;
        ASSERT_TRUE(m->forward(s, &v, &a, &err));
        uv = rel(v, c.vv32);
        ua = rel(a, c.va32);
      }
      for (int mode = 0; mode < 3; ++mode) {
        if (mode == 2) {
          setenv("VPIPE_MAGI2_HEAD_GROUP", "1", 1);
        } else {
          unsetenv("VPIPE_MAGI2_HEAD_GROUP");
        }
        std::unique_ptr<genai::MetalMagi2Dit> m[2];
        bool booked = true;
        for (int r = 0; r < 2; ++r) {
          genai::MetalMagi2Dit::Config rc =
              magi2_rank_(uc, r, uc.n_q / 2, uc.moe_heads / 2);
          rc.resident_moe = mode == 0 ? -1 : 0;
          m[r] = genai::MetalMagi2Dit::load(ws, mc, rc, &err);
          if (m[r] == nullptr) { std::printf("[magi2] %s\n", err.c_str()); }
          ASSERT_TRUE(m[r] != nullptr);
          if (m[r] == nullptr) {
            unsetenv("VPIPE_MAGI2_HEAD_GROUP");
            return;
          }
          genai::magi2::DitPlan dp;
          const bool planned =
              genai::magi2::dit_plan(pack.string(), m[r]->config().tp, &dp);
          const int tr = m[r]->config().i8_tier;
          const std::size_t want =
              dp.trunk(tr) +
              (std::size_t)m[r]->moe_held() * dp.held_expert(tr) +
              (m[r]->moe_streamed() > 0 ? 2 * dp.slot() : 0) + dp.stage(tr);
          const std::size_t held = m[r]->resident_bytes();
          const bool ok = planned && held <= want &&
                          want - held <= want / 50 &&
                          dp.expert_layer == m[r]->expert_layer_bytes();
          if (!ok) {
            std::printf("[magi2]   rank %d held %zu, the share's plan %zu\n",
                        r, held, want);
          }
          booked = booked && ok;
        }
        unsetenv("VPIPE_MAGI2_HEAD_GROUP");
        auto link = std::make_shared<Magi2PairLink>();
        std::shared_ptr<Magi2PairChannel> ch[2];
        for (int r = 0; r < 2; ++r) {
          ch[r] = std::make_shared<Magi2PairChannel>(link, r);
          std::string be;
          ASSERT_TRUE(m[r]->begin_tp_generation(ch[r], {}, &be));
          force_base_routes(*m[r], fs::path(g) / "t2v");
        }
        std::vector<float> v[2], au[2];
        std::string e0, e1;
        bool ok1 = false;
        std::thread t([&]() { ok1 = m[1]->forward(s, &v[1], &au[1], &e1); });
        const bool ok0 = m[0]->forward(s, &v[0], &au[0], &e0);
        t.join();
        for (int r = 0; r < 2; ++r) { m[r]->end_tp_generation(); }
        if (!ok0 || !ok1) {
          std::printf("[magi2] split: %s | %s\n", e0.c_str(), e1.c_str());
        }
        ASSERT_TRUE(ok0 && ok1);
        if (!ok0 || !ok1) { return; }
        const bool same = v[0] == v[1] && au[0] == au[1];
        const double dv = rel(v[0], c.vv32), da = rel(au[0], c.va32);
        const double fl = accel ? 5.0 : 1.5;
        const double barv = std::max(1.25 * uv, fl * bv);
        const double bara = std::max(1.25 * ua, fl * ba);
        std::printf("[magi2] %s split%s, experts %s: ranks %s, video %.5f "
                    "(unsplit %.5f), audio %.5f (unsplit %.5f), held %s%s\n",
                    cq_name_(f), accel ? " (token + Sage P*V)" : "",
                    mode == 0   ? "held"
                    : mode == 1 ? "streamed a layer a slot"
                                : "streamed a head a slot",
                    same ? "IDENTICAL" : "DIFFERENT", dv, uv, da, ua,
                    booked ? "as booked" : "NOT AS BOOKED",
                    accel && m[0]->uses_i8_experts() ? ", int8 experts"
                                                     : "");
        EXPECT_TRUE(same);
        EXPECT_TRUE(dv <= barv && da <= bara);
        EXPECT_TRUE(booked);
        // (Plain int8 has no int8-expert form: its experts widen.)
        if (accel) {
          const bool want = f != CqForm::kI8Plain;
          EXPECT_TRUE(m[0]->uses_i8_experts() == want &&
                      m[1]->uses_i8_experts() == want);
        }
      }
    }
    std::error_code ec;
    fs::remove_all(pack, ec);
    fs::remove_all(twin, ec);
  }
}

// THE COMMUNITY PACKS OF THE RELEASE (mesmertech/MAGI-2-{INT8-ConvRot,
// INT4-ConvRot, W4A8-ConvRot, NVFP4}), each a subset of the golden's
// layers range-fetched as stored (VPIPE_MAGI2_BASE_PACK_SUBSETS: their
// dirs joined by ':'): the form read off the records, the trunk and the
// experts widened as stored, the experts streamed a head group at a time
// -- against the fp32 reference (fp32's routes forced), within the
// form's bar of the reference's own bf16 distance. MEASURED on the M5
// Ultra (t2v / i2v, video and audio): INT8 1.9-3.4x, W4A8 11-25x, NVFP4
// 15-32x, INT4 31-56x -- each 2-2.7x its weights' own rel-L2 against the
// release (0.073 W4A8, 0.095 NVFP4, 0.13-0.16 INT4): the packs'
// quantization (and the trunk's, which the INT8 pack quantizes too). The
// bars, 4 / 30 / 40 / 70x, stand under a misread decode's (~1.0, 150x
// and up) On matrix cores also at the token tier with Sage's int8
// P*V (the experts in int8: 1.5x the bar); and every pack split evenly
// across two ranks: the ranks bit-identical, within a quarter of the
// unsplit pack's distance.
TEST(magi2, the_community_packs_run_the_releases_layers)
{
  const char* g = std::getenv("VPIPE_MAGI2_BASE_REAL_GOLDEN");
  const char* d = std::getenv("VPIPE_MAGI2_BASE_PACK_SUBSETS");
  if (g == nullptr || d == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  const FlexData gc = read_json(fs::path(g) / "config.json");
  ASSERT_TRUE(gc.is_object());
  std::vector<int> layers;
  const FlexData lf = gc.as_object().at("layers");
  auto la = lf.as_array();
  for (std::size_t i = 0; i < la.size(); ++i) {
    layers.push_back((int)la.at(i).as_int(0));
  }
  std::string all = d;
  for (std::size_t a = 0; a <= all.size();) {
    std::size_t b = all.find(':', a);
    if (b == std::string::npos) { b = all.size(); }
    const std::string dir = all.substr(a, b - a);
    a = b + 1;
    if (dir.empty()) { continue; }
    auto ws = genai::WeightSet::open(dir, nullptr);
    ASSERT_TRUE(ws != nullptr);
    if (ws == nullptr) { continue; }
    genai::MetalMagi2Dit::Config cfg;
    std::string err;
    const bool cok =
        genai::MetalMagi2Dit::config_from_weights(*ws, &cfg, &err, layers);
    if (!cok) { std::printf("[magi2] %s\n", err.c_str()); }
    ASSERT_TRUE(cok);
    if (!cok) { continue; }
    cfg.resident_moe = 0;
    const auto t0 = std::chrono::steady_clock::now();
    auto dit = genai::MetalMagi2Dit::load(ws, mc, cfg, &err);
    if (!dit) { std::printf("[magi2] %s\n", err.c_str()); }
    ASSERT_TRUE(dit != nullptr);
    if (dit == nullptr) { continue; }
    const double sec = std::chrono::duration<double>(
                           std::chrono::steady_clock::now() - t0).count();
    std::printf("[magi2] %s: experts form %d (ConvRot %d), head groups of "
                "%d, %llu B a layer, trunk %zu B, loaded in %.1f s\n",
                fs::path(dir).filename().c_str(), cfg.expert_q,
                cfg.expert_convrot, dit->streamed_head_group(),
                (unsigned long long)dit->expert_layer_bytes(),
                genai::MetalMagi2Dit::trunk_bytes(*ws, cfg), sec);
    EXPECT_TRUE(cfg.expert_q != 0);
    const double bar = cfg.expert_q == 1   ? 4.0
                       : cfg.expert_q == 3 ? 30.0
                       : cfg.expert_q == 4 ? 40.0
                                           : 70.0;
    EXPECT_TRUE(run_base_cases(*dit, cfg, g, {"t2v", "i2v"}, bar));
    dit.reset();
    // The int8 tier (token, Sage's int8 P*V): the experts in int8.
    if (mc->supports_matrix_cores()) {
      genai::MetalMagi2Dit::Config ac = cfg;
      ac.i8_tier = genai::magi2::effective_i8_tier(2, true);
      ac.sage.enabled = true;
      ac.sage.pv8 = true;
      auto m = genai::MetalMagi2Dit::load(ws, mc, ac, &err);
      ASSERT_TRUE(m != nullptr);
      if (m != nullptr) {
        std::printf("[magi2] %s at the token tier + Sage P*V (int8 "
                    "experts %s):\n", fs::path(dir).filename().c_str(),
                    m->uses_i8_experts() ? "on" : "OFF");
        EXPECT_TRUE(m->uses_i8_experts());
        EXPECT_TRUE(run_base_cases(*m, ac, g, {"t2v", "i2v"}, 1.5 * bar));
      }
    }
    // SPLIT EVENLY across two ranks, the experts streamed a head group at
    // a time: the ranks bit-identical and the unsplit pack's distance
    // within a quarter.
    {
      BaseCase bc;
      ASSERT_TRUE(load_base_case(fs::path(g) / "t2v", &bc));
      const genai::MetalMagi2Dit::Sample sm = base_sample_of(bc);
      double uv = 0;
      {
        auto m = genai::MetalMagi2Dit::load(ws, mc, cfg, &err);
        ASSERT_TRUE(m != nullptr);
        if (m == nullptr) { continue; }
        force_base_routes(*m, fs::path(g) / "t2v");
        std::vector<float> v, au;
        ASSERT_TRUE(m->forward(sm, &v, &au, &err));
        uv = rel(v, bc.vv32);
      }
      std::unique_ptr<genai::MetalMagi2Dit> m[2];
      for (int r = 0; r < 2; ++r) {
        genai::MetalMagi2Dit::Config rc =
            magi2_rank_(cfg, r, cfg.n_q / 2, cfg.moe_heads / 2);
        rc.resident_moe = 0;
        m[r] = genai::MetalMagi2Dit::load(ws, mc, rc, &err);
        if (m[r] == nullptr) { std::printf("[magi2] %s\n", err.c_str()); }
        ASSERT_TRUE(m[r] != nullptr);
      }
      if (m[0] == nullptr || m[1] == nullptr) { continue; }
      auto link = std::make_shared<Magi2PairLink>();
      std::shared_ptr<Magi2PairChannel> ch[2];
      for (int r = 0; r < 2; ++r) {
        ch[r] = std::make_shared<Magi2PairChannel>(link, r);
        std::string be;
        ASSERT_TRUE(m[r]->begin_tp_generation(ch[r], {}, &be));
        force_base_routes(*m[r], fs::path(g) / "t2v");
      }
      std::vector<float> v[2], au[2];
      std::string e0, e1;
      bool ok1 = false;
      std::thread t([&]() { ok1 = m[1]->forward(sm, &v[1], &au[1], &e1); });
      const bool ok0 = m[0]->forward(sm, &v[0], &au[0], &e0);
      t.join();
      for (int r = 0; r < 2; ++r) { m[r]->end_tp_generation(); }
      if (!ok0 || !ok1) {
        std::printf("[magi2] split: %s | %s\n", e0.c_str(), e1.c_str());
      }
      ASSERT_TRUE(ok0 && ok1);
      if (!ok0 || !ok1) { continue; }
      const bool same = v[0] == v[1] && au[0] == au[1];
      const double dv = rel(v[0], bc.vv32);
      std::printf("[magi2] %s split evenly (head groups of %d): ranks %s, "
                  "video %.5f (unsplit %.5f)\n",
                  fs::path(dir).filename().c_str(),
                  m[0]->streamed_head_group(),
                  same ? "IDENTICAL" : "DIFFERENT", dv, uv);
      EXPECT_TRUE(same && dv <= 1.25 * uv);
    }
  }
}

// SOL-ATTN ON THE PREVIEW'S ATTENTION, over the small golden's weights at
// a sample long enough to route (5 x 16 x 24 latent cells, ~2,200 rows:
// 34 key blocks), every layer routed:
//   * every block exact (a local band over the whole sequence): the dense
//     model's velocities to bf16 rounding -- the head-major copies, the
//     per-head sinks at Sol's merge and the audio and text as its sink
//     range all as the dense kernel has them;
//   * a THRESHOLD A STEP (sol_tau_steps "-0.5, 2"): step 0 the constant
//     -0.5 model's to the bit, step 1 -- and step 5, past the list -- the
//     constant 2's, keeping fewer blocks there;
//   * the bag: sol_tau_steps read as written, a step's tau the list's.
TEST(magi2, sol_routes_the_preview_attention_a_step_at_a_time)
{
  {
    FlexData bag = FlexData::make_object();
    genai::accel::set_text(&bag, genai::accel::kSolTauSteps, "1,1.5,1.75");
    const std::vector<float> st = genai::sol::tau_steps_from_flex(&bag);
    EXPECT_TRUE(st == std::vector<float>({1.0f, 1.5f, 1.75f}));
    EXPECT_TRUE(genai::sol::tau_at(0.3f, st, 0) == 1.0f &&
                genai::sol::tau_at(0.3f, st, 2) == 1.75f &&
                genai::sol::tau_at(0.3f, st, 9) == 1.75f &&
                genai::sol::tau_at(0.3f, st, -1) == 0.3f &&
                genai::sol::tau_at(0.3f, {}, 4) == 0.3f);
  }
  const char* g = std::getenv("VPIPE_MAGI2_GOLDEN");
  if (g == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  auto ws = genai::WeightSet::open(g, nullptr);
  ASSERT_TRUE(ws != nullptr);
  genai::MetalMagi2Dit::Config cfg;
  std::string err;
  ASSERT_TRUE(genai::MetalMagi2Dit::config_from_weights(*ws, &cfg, &err));
  const int T = 5, H = 16, W = 24;
  const int L = genai::magi2::audio_latents_of(4 * (T - 1) + 1);
  std::vector<float> video((std::size_t)cfg.video_c * T * H * W);
  std::vector<float> audio((std::size_t)L * cfg.audio_c);
  std::vector<float> rows((std::size_t)64 * cfg.text_c);
  std::uint32_t st = 23;
  for (std::vector<float>* v : {&video, &audio, &rows}) {
    for (float& x : *v) {
      st = st * 1664525u + 1013904223u;
      x = ((float)(st >> 8) / 16777216.0f - 0.5f) * 2.0f;
    }
  }
  genai::MetalMagi2Dit::Sample smp;
  smp.T = T; smp.H = H; smp.W = W;
  smp.video = video.data();
  smp.audio_len = L;
  smp.audio = audio.data();
  smp.text = rows.data();
  smp.text_len = 64;
  smp.t = 0.5f;
  struct Out {
    std::vector<float> v, a;
    double kept = 0.0;
    long calls = 0;
    int qb = 0, ku = 0;   // Sol's query block, its exact kernel's tile
    std::vector<std::pair<int, std::vector<int>>> picks;   // kept routes
  };
  std::vector<int> moe_idx;
  for (std::size_t i = 0; i < cfg.layers.size(); ++i) {
    if (cfg.moe[i]) { moe_idx.push_back(cfg.layers[i]); }
  }
  // `pin`: every MoE layer's picks forced to these (a dense run's kept).
  auto run = [&](const genai::MetalMagi2Dit::Config& c, int step, Out* o,
                 const Out* pin = nullptr) {
    auto m = genai::MetalMagi2Dit::load(ws, mc, c, &err);
    if (m == nullptr) {
      std::printf("[magi2] %s\n", err.c_str());
      return false;
    }
    m->keep_routes(true);
    if (pin != nullptr) {
      for (const auto& [idx, p] : pin->picks) { m->force_routes(idx, p); }
    }
    genai::MetalMagi2Dit::Sample s = smp;
    s.step = step;
    std::vector<std::vector<float>> vv, va;
    if (!m->forward({&s}, &vv, &va, &err)) {
      std::printf("[magi2] %s\n", err.c_str());
      return false;
    }
    o->v = vv[0];
    o->a = va[0];
    o->kept = m->sol_kept();
    o->calls = m->sol_calls();
    o->qb = m->sol_query_block();
    o->ku = m->sol_key_unit();
    for (int idx : moe_idx) { o->picks.emplace_back(idx, m->routes(idx)); }
    return true;
  };
  genai::MetalMagi2Dit::Config sol = cfg;
  sol.sol.enabled = true;
  sol.sol.dense_layers = 0;
  Out dense, all, pinned;
  ASSERT_TRUE(run(cfg, 0, &dense));
  genai::MetalMagi2Dit::Config every = sol;
  every.sol.local_radius = 1000;
  ASSERT_TRUE(run(every, 0, &all));
  const double e_all =
      std::max(rel(all.v, dense.v), rel(all.a, dense.a));
  // ...and with every MoE pick pinned to the dense run's: what is left is
  // the attention's own rounding (Sol's partials and merge in bf16, where
  // dense rounds once) -- its sinks and its exact rows wrong would show.
  ASSERT_TRUE(run(every, 0, &pinned, &dense));
  const double e_pin =
      std::max(rel(pinned.v, dense.v), rel(pinned.a, dense.a));
  // ...the last layer alone routed (the others dense), pinned: one
  // attention's rounding, not compounded through the stack.
  genai::MetalMagi2Dit::Config last = every;
  last.sol.dense_layers = (int)cfg.layers.size() - 1;
  Out one;
  ASSERT_TRUE(run(last, 0, &one, &dense));
  const double e_one = std::max(rel(one.v, dense.v), rel(one.a, dense.a));
  genai::MetalMagi2Dit::Config low = sol, high = sol, sched = sol;
  low.sol.tau = -0.5f;
  high.sol.tau = 2.0f;
  sched.sol.tau = 7.0f;   // unread: the list has every step
  sched.sol_tau_steps = {-0.5f, 2.0f};
  Out l0, h1, s0, s1, s5;
  ASSERT_TRUE(run(low, 0, &l0));
  ASSERT_TRUE(run(high, 1, &h1));
  ASSERT_TRUE(run(sched, 0, &s0));
  ASSERT_TRUE(run(sched, 1, &s1));
  ASSERT_TRUE(run(sched, 5, &s5));
  // Leading steps dense (sol_dense_steps 2): step 1 the dense model's
  // bits with no Sol call, step 2 the constant 2's.
  genai::MetalMagi2Dit::Config lead = high;
  lead.sol_dense_steps = 2;
  Out d1, d2, h2, plain1;
  ASSERT_TRUE(run(cfg, 1, &plain1));
  ASSERT_TRUE(run(lead, 1, &d1));
  ASSERT_TRUE(run(lead, 2, &d2));
  ASSERT_TRUE(run(high, 2, &h2));
  // THE EXACT FLOOR: at a tau that keeps nothing it need not (100), each
  // query block's local band (radius 1 key block either side of its own),
  // the audio and text tail (the kv sink, rounded outward to whole
  // 64-key blocks) and the last block stay exact -- the kept share at
  // least theirs, counted as Sol counts it: at its query block (64 on the
  // matrix cores, 32 on steel), in its exact kernel's key tiles (32 /
  // 16), the short last block's tiles that exist.
  genai::MetalMagi2Dit::Config none = sol;
  none.sol.tau = 100.0f;
  Out f0;
  ASSERT_TRUE(run(none, 0, &f0));
  const int nvid = T * H * W, ntok = nvid + L + 64, blk = 64;
  const int bq = std::max(1, f0.qb), ku = std::max(1, f0.ku);
  const int nkb = (ntok + blk - 1) / blk, sink_lo = nvid / blk;
  const int nqb = (ntok + bq - 1) / bq, nks = (ntok + ku - 1) / ku;
  const int per = blk / ku;
  long long floor_kept = 0;
  for (int q = 0; q < nqb; ++q) {
    const int own = q * bq / blk;
    for (int k = 0; k < nkb; ++k) {
      if (std::abs(k - own) <= 1 || k >= sink_lo || k == nkb - 1) {
        floor_kept += std::min(k * per + per, nks) - k * per;
      }
    }
  }
  const double floor_share = (double)floor_kept / ((double)nqb * nks);
  std::printf("[magi2] Sol on the preview: every block exact %.2e from "
              "dense, %.2e with the dense run's picks pinned (%.2e the "
              "last layer alone routed); tau 100 "
              "keeps %.1f%% (the local band and the tail alone %.1f%%); "
              "dense steps: step 1 %s (%ld calls), step 2 %s\n",
              e_all, e_pin, e_one, 100.0 * f0.kept, 100.0 * floor_share,
              d1.v == plain1.v ? "the dense bits" : "DIFFERS", d1.calls,
              d2.v == h2.v ? "the routed bits" : "DIFFERS");
  std::printf("[magi2] Sol on the preview: every block exact %.2e from "
              "dense (%ld calls, %.0f%% exact); a step's tau: step 0 "
              "%.1f%% kept (-0.5's %.1f%%) %s, step 1 %.1f%% (2's %.1f%%) "
              "%s, step 5 %s\n",
              e_all, all.calls, 100.0 * all.kept, 100.0 * s0.kept,
              100.0 * l0.kept, s0.v == l0.v ? "the same bits" : "DIFFERS",
              100.0 * s1.kept, 100.0 * h1.kept,
              s1.v == h1.v ? "the same bits" : "DIFFERS",
              s5.v == h1.v ? "as step 1" : "DIFFERS");
  EXPECT_TRUE(all.calls > 0 && all.kept > 0.99);
  // Against the golden's fp32 reference, as the dense model is held: Sol
  // with every block exact within the same bar (its own bf16 roundings,
  // the partials' and the merge's, are not the dense kernel's -- and a
  // MoE pick that flips on them moves the whole row, so the two are
  // compared each against fp32, not against each other).
  {
    auto m = genai::MetalMagi2Dit::load(ws, mc, every, &err);
    ASSERT_TRUE(m != nullptr);
    EXPECT_TRUE(check_cases(*m, g, {"t2v", "i2v", "text1"}, 1.5));
    EXPECT_TRUE(m->sol_calls() > 0);
  }
  EXPECT_TRUE(s0.v == l0.v && s0.a == l0.a && s0.kept == l0.kept);
  EXPECT_TRUE(s1.v == h1.v && s1.a == h1.a && s1.kept == h1.kept);
  EXPECT_TRUE(s5.v == h1.v);
  EXPECT_TRUE(s1.kept < s0.kept);
  // One routed attention's own rounding (measured 1.6e-3), compounded
  // by the four layers it feeds (1.2e-2).
  EXPECT_TRUE(e_one < 5e-3);
  EXPECT_TRUE(e_pin < 3e-2);
  EXPECT_TRUE(f0.kept >= floor_share - 1e-9);
  EXPECT_TRUE(d1.v == plain1.v && d1.a == plain1.a && d1.calls == 0);
  EXPECT_TRUE(d2.v == h2.v && d2.a == h2.a);
}

// A TINY AUTOENCODER FOR MAGI-2's LATENT (its live preview): a real
// picture -- VPIPE_MAGI2_TAE_PICTURE=<raw RGB24 file>,<W>,<H> -- through
// the release's Wan2.2 encoder (the latent its DiT works in, whitened),
// then decoded by the release's turbo decoder and by the TAE file
// VPIPE_MAGI2_TAE (madebyollin's taew2_2: Wan 2.2's latent), each against
// the picture and against each other (PSNR, 8-bit). The release root:
// VPIPE_MAGI2_TEST_MODEL_PATH's parent, as the release tests take it.
TEST(magi2, a_tae_decodes_the_release_latent)
{
  const char* m = std::getenv("VPIPE_MAGI2_TEST_MODEL_PATH");
  const char* tae = std::getenv("VPIPE_MAGI2_TAE");
  const char* pic = std::getenv("VPIPE_MAGI2_TAE_PICTURE");
  if (m == nullptr || tae == nullptr || pic == nullptr) { return; }
  std::string path = pic;
  int W = 0, H = 0;
  {
    const std::size_t c1 = path.find(','), c2 = path.find(',', c1 + 1);
    ASSERT_TRUE(c1 != std::string::npos && c2 != std::string::npos);
    W = std::atoi(path.substr(c1 + 1, c2 - c1 - 1).c_str());
    H = std::atoi(path.substr(c2 + 1).c_str());
    path = path.substr(0, c1);
  }
  std::ifstream in(path, std::ios::binary);
  std::vector<std::uint8_t> rgb((std::size_t)W * H * 3);
  in.read(reinterpret_cast<char*>(rgb.data()), (std::streamsize)rgb.size());
  ASSERT_TRUE(in.gcount() == (std::streamsize)rgb.size());
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  const std::string root = fs::path(m).parent_path().string();
  genai::magi2::Layout l;
  ASSERT_TRUE(genai::magi2::resolve_layout(root, &l));
  std::string err;
  // planar [3, H, W] in [-1, 1]
  std::vector<float> x((std::size_t)3 * W * H);
  for (int c = 0; c < 3; ++c) {
    for (int i = 0; i < W * H; ++i) {
      x[(std::size_t)c * W * H + i] = rgb[(std::size_t)i * 3 + c] / 127.5f
                                      - 1.0f;
    }
  }
  std::vector<float> z;
  int h = 0, w = 0;
  {
    auto enc = genai::Magi2ImageEncoder::load(
        genai::WeightSet::open(l.wan_vae, nullptr), mc, &err);
    ASSERT_TRUE(enc != nullptr);
    ASSERT_TRUE(enc->encode(x.data(), H, W, &z, &h, &w, &err));
  }
  const int ow = 16 * w, oh = 16 * h;   // the 32-pixel floor's picture
  // [3, oh, ow] in [-1, 1] -> 8-bit, against the picture's top-left crop.
  auto psnr = [&](const std::vector<std::uint8_t>& a,
                  const std::vector<std::uint8_t>& b) {
    double se = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
      const double d = (double)a[i] - (double)b[i];
      se += d * d;
    }
    const double mse = se / (double)a.size();
    return mse <= 0.0 ? 99.0 : 10.0 * std::log10(255.0 * 255.0 / mse);
  };
  std::vector<std::uint8_t> ref((std::size_t)3 * oh * ow);
  for (int c = 0; c < 3; ++c) {
    for (int y = 0; y < oh; ++y) {
      for (int xx = 0; xx < ow; ++xx) {
        ref[((std::size_t)c * oh + y) * ow + xx] =
            rgb[((std::size_t)y * W + xx) * 3 + c];
      }
    }
  }
  std::vector<std::uint8_t> turbo8(ref.size());
  {
    auto dec = genai::MetalMagi2Turbo::load(l.turbo, mc, &err);
    ASSERT_TRUE(dec != nullptr);
    std::vector<float> out;
    ASSERT_TRUE(dec->decode(z.data(), 1, h, w, &out, &err));
    ASSERT_TRUE(out.size() >= ref.size());
    for (std::size_t i = 0; i < ref.size(); ++i) {
      const float v = std::clamp((out[i] + 1.0f) * 127.5f, 0.0f, 255.0f);
      turbo8[i] = (std::uint8_t)std::lround(v);
    }
  }
  std::vector<std::uint8_t> tae8;
  genai::MetalTaeDecoder::Frames fr;
  {
    auto dec = genai::MetalTaeDecoder::load(
        genai::open_weight_set(tae, &sess), mc, &err);
    if (dec == nullptr) { std::printf("[magi2] %s\n", err.c_str()); }
    ASSERT_TRUE(dec != nullptr);
    const auto& inf = dec->info();
    std::printf("[magi2] TAE %s: %d latent channels, %dx spatial, %d "
                "frames a latent frame, patch %d, %s\n", tae,
                inf.latent_channels, inf.spatial, inf.time_upscale,
                inf.patch, inf.temporal ? "temporal" : "2D");
    ASSERT_TRUE(inf.latent_channels == 48 && inf.spatial == 16);
    ASSERT_TRUE(dec->decode(z.data(), 48, 1, h, w,
                            genai::MetalTaeDecoder::Trim::kLeading, 0, 1,
                            &fr, &err));
    ASSERT_TRUE(fr.frames >= 1 && fr.height == oh && fr.width == ow);
    // planar U8 RGB a frame: the first
    tae8.assign(fr.rgb.begin(), fr.rgb.begin() + (long)ref.size());
  }
  const double p_turbo = psnr(turbo8, ref), p_tae = psnr(tae8, ref),
               p_tt = psnr(tae8, turbo8);
  std::printf("[magi2] a %dx%d picture through the Wan2.2 encoder (%dx%d "
              "latent): the turbo decoder %.2f dB, the TAE %.2f dB from it; "
              "the TAE %.2f dB from the turbo decoder\n",
              ow, oh, w, h, p_turbo, p_tae, p_tt);
  EXPECT_TRUE(p_tae > 20.0);
}

// ...and a CLIP's latent, as generate-video wrote it (save-tensor's
// VPTENSOR file, VPIPE_MAGI2_TAE_LATENT: [48, T, h, w] f32, a leading 1
// allowed): decoded by the turbo decoder and by the TAE, frame against
// frame (PSNR, 8-bit) -- the TAE's temporal blocks against the release's
// own decode of the same latent. VPIPE_MAGI2_TAE_OUT=<dir>: both written
// there as raw RGB24 frames (turbo.rgb, tae.rgb), for a look.
TEST(magi2, a_tae_decodes_a_release_clip_latent)
{
  const char* m = std::getenv("VPIPE_MAGI2_TEST_MODEL_PATH");
  const char* tae = std::getenv("VPIPE_MAGI2_TAE");
  const char* lat = std::getenv("VPIPE_MAGI2_TAE_LATENT");
  if (m == nullptr || tae == nullptr || lat == nullptr) { return; }
  std::ifstream in(lat, std::ios::binary);
  char magic[8];
  std::uint32_t ver = 0, dt = 0, rank = 0, pad = 0;
  std::uint64_t count = 0;
  in.read(magic, 8);
  in.read(reinterpret_cast<char*>(&ver), 4);
  in.read(reinterpret_cast<char*>(&dt), 4);
  in.read(reinterpret_cast<char*>(&rank), 4);
  in.read(reinterpret_cast<char*>(&pad), 4);
  in.read(reinterpret_cast<char*>(&count), 8);
  ASSERT_TRUE(std::memcmp(magic, "VPTENSOR", 8) == 0 && dt == 3);
  std::vector<std::int64_t> dims(rank);
  for (auto& d : dims) { in.read(reinterpret_cast<char*>(&d), 8); }
  std::vector<float> z(count);
  in.read(reinterpret_cast<char*>(z.data()), (std::streamsize)(count * 4));
  ASSERT_TRUE(in.gcount() == (std::streamsize)(count * 4));
  while (dims.size() > 4 && dims[0] == 1) { dims.erase(dims.begin()); }
  ASSERT_TRUE(dims.size() == 4 && dims[0] == 48);
  const int T = (int)dims[1], h = (int)dims[2], w = (int)dims[3];
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  const std::string root = fs::path(m).parent_path().string();
  genai::magi2::Layout l;
  ASSERT_TRUE(genai::magi2::resolve_layout(root, &l));
  std::string err;
  const int F = genai::MetalMagi2Turbo::frames_of(T);
  const int oh = 16 * h, ow = 16 * w;
  const std::size_t plane = (std::size_t)oh * ow;
  // [F, H, W, 3] U8, each decoder's.
  std::vector<std::uint8_t> turbo8((std::size_t)F * plane * 3);
  {
    auto dec = genai::MetalMagi2Turbo::load(l.turbo, mc, &err);
    ASSERT_TRUE(dec != nullptr);
    std::vector<float> out;   // [3, F, oh, ow]
    ASSERT_TRUE(dec->decode(z.data(), T, h, w, &out, &err));
    ASSERT_TRUE(out.size() == (std::size_t)3 * F * plane);
    for (int c = 0; c < 3; ++c) {
      for (int f = 0; f < F; ++f) {
        for (std::size_t i = 0; i < plane; ++i) {
          const float v = out[((std::size_t)c * F + f) * plane + i];
          turbo8[((std::size_t)f * plane + i) * 3 + c] = (std::uint8_t)
              std::lround(std::clamp((v + 1.0f) * 127.5f, 0.0f, 255.0f));
        }
      }
    }
  }
  std::vector<std::uint8_t> tae8(turbo8.size());
  int tf = 0;
  double ms = 0.0;
  {
    auto dec = genai::MetalTaeDecoder::load(
        genai::open_weight_set(tae, &sess), mc, &err);
    ASSERT_TRUE(dec != nullptr);
    genai::MetalTaeDecoder::Frames fr;   // [F, 3, H, W] planar
    const auto t0 = std::chrono::steady_clock::now();
    ASSERT_TRUE(dec->decode(z.data(), 48, T, h, w,
                            genai::MetalTaeDecoder::Trim::kLeading, 0, 1,
                            &fr, &err));
    ms = std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - t0).count();
    ASSERT_TRUE(fr.height == oh && fr.width == ow);
    tf = fr.frames;
    for (int f = 0; f < std::min(F, tf); ++f) {
      for (int c = 0; c < 3; ++c) {
        for (std::size_t i = 0; i < plane; ++i) {
          tae8[((std::size_t)f * plane + i) * 3 + c] =
              fr.rgb[((std::size_t)f * 3 + c) * plane + i];
        }
      }
    }
  }
  auto psnr = [&](int f) {
    double se = 0.0;
    const std::size_t o = (std::size_t)f * plane * 3;
    for (std::size_t i = 0; i < plane * 3; ++i) {
      const double d = (double)tae8[o + i] - (double)turbo8[o + i];
      se += d * d;
    }
    const double mse = se / (double)(plane * 3);
    return mse <= 0.0 ? 99.0 : 10.0 * std::log10(255.0 * 255.0 / mse);
  };
  double lo = 1e9, sum = 0.0;
  std::string by;
  for (int f = 0; f < std::min(F, tf); ++f) {
    const double p = psnr(f);
    lo = std::min(lo, p);
    sum += p;
    if (f % 16 == 0 || f == F - 1) { by += fmt(" {}:{:.1f}", f, p)(); }
  }
  std::printf("[magi2] a %dx%dx%d latent (%d frames, %dx%d): the TAE "
              "makes %d frames in %.0f ms; against the turbo decoder mean "
              "%.2f dB, worst %.2f; by frame%s\n",
              T, h, w, F, ow, oh, tf, ms, sum / std::max(1, std::min(F, tf)),
              lo, by.c_str());
  if (const char* od = std::getenv("VPIPE_MAGI2_TAE_OUT")) {
    std::ofstream(fs::path(od) / "turbo.rgb", std::ios::binary)
        .write(reinterpret_cast<const char*>(turbo8.data()),
               (std::streamsize)turbo8.size());
    std::ofstream(fs::path(od) / "tae.rgb", std::ios::binary)
        .write(reinterpret_cast<const char*>(tae8.data()),
               (std::streamsize)tae8.size());
  }
  EXPECT_TRUE(tf == F);
  EXPECT_TRUE(sum / std::max(1, tf) > 20.0);
}

// THE CHECKPOINT CHECK IS THE SHARE'S TO ASK FOR (tp_extra::kCheckpointId):
// a share's `checkpoint_id` true asks a rank to check, false or unsaid
// not -- an older peer's exchanges -- and not a boolean is refused; an
// unsplit model never checks. And the identity: one checkpoint's the
// same read twice, a pack's not its original's.
TEST(magi2, the_checkpoint_check_is_asked_by_the_share)
{
  std::string err;
  auto share = [&](const char* json, genai::TpShare* s) {
    return genai::TpShare::from_flex(FlexData::from_json(json), 24, 256, s, &err);
  };
  genai::TpShare yes, no, unsaid, bad, one;
  ASSERT_TRUE(share(R"({"rank": 0, "ranks": 2, "checkpoint_id": true})",
                    &yes));
  ASSERT_TRUE(share(R"({"rank": 1, "ranks": 2, "checkpoint_id": false})",
                    &no));
  ASSERT_TRUE(share(R"({"rank": 0, "ranks": 2})", &unsaid));
  EXPECT_FALSE(share(R"({"rank": 0, "ranks": 2, "checkpoint_id": 1})",
                     &bad));
  EXPECT_TRUE(genai::magi2::tp_checks_checkpoint(yes));
  EXPECT_FALSE(genai::magi2::tp_checks_checkpoint(no));
  EXPECT_FALSE(genai::magi2::tp_checks_checkpoint(unsaid));
  EXPECT_FALSE(genai::magi2::tp_checks_checkpoint(one));
  const char* g = std::getenv("VPIPE_MAGI2_GOLDEN");
  if (g == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  const fs::path pk = scratch_dir_("checkpoint-w8");
  ASSERT_TRUE(pack_dir_(mc, g, pk, "preview", 8));
  auto a = genai::WeightSet::open(g, nullptr);
  auto b = genai::WeightSet::open(g, nullptr);
  auto p = genai::WeightSet::open(pk.string(), nullptr);
  ASSERT_TRUE(a != nullptr && b != nullptr && p != nullptr);
  const std::uint64_t ia = genai::magi2::checkpoint_id(a->src());
  const std::uint64_t ib = genai::magi2::checkpoint_id(b->src());
  const std::uint64_t ip = genai::magi2::checkpoint_id(p->src());
  std::printf("[magi2] checkpoint ids: %016llx twice %s, its pack %016llx\n",
              (unsigned long long)ia, ia == ib ? "alike" : "DIFFER",
              (unsigned long long)ip);
  EXPECT_TRUE(ia == ib && ia != ip && ia != 0);
}

// ...and over an 8-bit MODEL-QUANTIZE PACK of it (a compressed copy): each
// rank's projections widened and cut to its share, its experts its run
// of each part of the pack (codes, scales, biases) -- the same checks,
// the bar the unsplit pack's own distance plus a quarter, each rank
// holding what the share plan books from the pack's headers.
TEST(magi2, a_split_pack_is_the_unsplit_pack)
{
  const char* g = std::getenv("VPIPE_MAGI2_GOLDEN");
  if (g == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  const fs::path pk = scratch_dir_("split-w8");
  ASSERT_TRUE(pack_dir_(mc, g, pk, "preview", 8));
  auto ws = genai::WeightSet::open(pk.string(), nullptr);
  ASSERT_TRUE(ws != nullptr);
  genai::MetalMagi2Dit::Config cfg;
  std::string err;
  ASSERT_TRUE(genai::MetalMagi2Dit::config_from_weights(*ws, &cfg, &err));
  ASSERT_TRUE(cfg.expert_bits == 8);
  EXPECT_TRUE(check_preview_split_(mc, ws, g, cfg, false,
                                   pk.string().c_str(), true));
  // A PAIR OF TWO CHECKPOINTS -- rank 0 the pack, rank 1 its bf16 original,
  // the same widths -- fails its first forward on both, naming it.
  auto bws = genai::WeightSet::open(g, nullptr);
  ASSERT_TRUE(bws != nullptr);
  genai::MetalMagi2Dit::Config bcfg;
  ASSERT_TRUE(genai::MetalMagi2Dit::config_from_weights(*bws, &bcfg, &err));
  const int h = cfg.n_q / 2, f = cfg.moe_heads / 2;
  // Unasked (`checkpoint_id` unsaid, as a host with a peer before
  // tensor-parallel-checkpoint-id/1 states it) no identity crosses: the
  // exchanges are an older rank's, the forwards run.
  Case cs;
  ASSERT_TRUE(load_case(fs::path(g) / "t2v", &cs));
  const auto smp = sample_of(cs, cfg);
  for (bool asked : {true, false}) {
    genai::MetalMagi2Dit::Config r0 = magi2_rank_(cfg, 0, h, f);
    genai::MetalMagi2Dit::Config r1 = magi2_rank_(bcfg, 1, h, f);
    if (!asked) {
      r0.tp.extra = FlexData{};
      r1.tp.extra = FlexData{};
    }
    auto m0 = genai::MetalMagi2Dit::load(ws, mc, r0, &err);
    auto m1 = genai::MetalMagi2Dit::load(bws, mc, r1, &err);
    ASSERT_TRUE(m0 != nullptr && m1 != nullptr);
    auto link = std::make_shared<Magi2PairLink>();
    auto c0 = std::make_shared<Magi2PairChannel>(link, 0);
    auto c1 = std::make_shared<Magi2PairChannel>(link, 1);
    std::string be;
    ASSERT_TRUE(m0->begin_tp_generation(c0, {}, &be) &&
                m1->begin_tp_generation(c1, {}, &be));
    Magi2Out o0, o1;
    std::string e0, e1;
    bool ok1 = true;
    std::thread t([&]() { ok1 = magi2_batch_(*m1, {&smp}, {}, &o1, &e1); });
    const bool ok0 = magi2_batch_(*m0, {&smp}, {}, &o0, &e0);
    t.join();
    m0->end_tp_generation();
    m1->end_tp_generation();
    std::printf("[magi2] a pack beside its original, %s: %s | %s; %llu "
                "exchanges\n", asked ? "checked" : "unchecked",
                ok0 ? "ran" : e0.c_str(), ok1 ? "ran" : e1.c_str(),
                (unsigned long long)c0->exchanges.load());
    if (asked) {
      EXPECT_TRUE(!ok0 && !ok1);
      EXPECT_TRUE(e0.find("different checkpoints") != std::string::npos &&
                  e1.find("different checkpoints") != std::string::npos);
    } else {
      EXPECT_TRUE(ok0 && ok1);
      EXPECT_TRUE(c0->exchanges.load() == 2 * cfg.layers.size());
    }
  }
}


// ...and the REFINER's 8-bit pack split (a compressed copy's refiner): its
// projections widened and cut to each rank's share -- an even share, and
// on matrix cores the int8 token tier and Sage's int8 P*V -- the ranks
// bit-identical, the bar the unsplit pack's distance plus a quarter (at
// least the bf16 bar; the tiers' own 5), each rank holding what
// weight_bytes books for its share.
TEST(magi2, a_split_refiner_pack_is_the_unsplit_pack)
{
  const char* g = std::getenv("VPIPE_MAGI2_REFINER_WIDE_GOLDEN");
  if (g == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  const fs::path pk = scratch_dir_("split-refiner-w8");
  ASSERT_TRUE(pack_dir_(mc, g, pk, "refiner", 8));
  auto ws = genai::WeightSet::open(pk.string(), nullptr);
  ASSERT_TRUE(ws != nullptr);
  genai::MetalMagi2Refiner::Config cfg;
  std::string err;
  ASSERT_TRUE(genai::MetalMagi2Refiner::config_from_weights(*ws, &cfg, &err));
  RefinerCase rc;
  ASSERT_TRUE(load_refiner_case(fs::path(g) / "release_blocks", &cfg, &rc));
  cfg.mlp_rows = 1024;
  double whole = 0.0;
  {
    auto m = genai::MetalMagi2Refiner::load(ws, mc, cfg, &err);
    if (m == nullptr) { std::printf("[magi2] %s\n", err.c_str()); }
    ASSERT_TRUE(m != nullptr);
    std::vector<float> v;
    ASSERT_TRUE(m->forward(rc.s, &v, &err));
    whole = rel(v, rc.v32) / rc.bar;
    EXPECT_TRUE(m->widened_projections() > 0);
  }
  const double bar = std::max(1.5, 1.25 * whole);
  const int h = cfg.n_q / 2, f = cfg.mlp_inter / 2;
  for (bool accel : {false, true}) {
    if (accel && !mc->supports_matrix_cores()) { continue; }
    std::unique_ptr<genai::MetalMagi2Refiner> m[2];
    bool booked = true;
    for (int r = 0; r < 2; ++r) {
      genai::MetalMagi2Refiner::Config c = cfg;
      c.tp = genai::TpShare{};
      c.tp.rank = r;
      c.tp.ranks = 2;
      c.tp.n_heads = cfg.n_q;
      c.tp.n_ffn = cfg.mlp_inter;
      c.tp.head0 = r == 0 ? 0 : h;
      c.tp.head1 = r == 0 ? h : cfg.n_q;
      c.tp.ffn0 = r == 0 ? 0 : f;
      c.tp.ffn1 = r == 0 ? f : cfg.mlp_inter;
      c.tp.extra = FlexData::make_object();
      c.tp.extra.as_object().insert_or_assign(
          genai::tp_extra::kCheckpointId, FlexData::make_bool(true));
      if (accel) {
        c.i8_tier = genai::magi2::effective_i8_tier(2, true);
        c.sage.enabled = true;
        c.sage.pv8 = true;
      }
      m[r] = genai::MetalMagi2Refiner::load(ws, mc, c, &err);
      if (m[r] == nullptr) {
        std::printf("[magi2] refiner pack rank %d: %s\n", r, err.c_str());
      }
      ASSERT_TRUE(m[r] != nullptr);
      booked = booked && m[r]->resident_bytes() ==
                             genai::MetalMagi2Refiner::weight_bytes(*ws, c);
    }
    auto link = std::make_shared<Magi2PairLink>();
    std::shared_ptr<Magi2PairChannel> ch[2];
    for (int r = 0; r < 2; ++r) {
      ch[r] = std::make_shared<Magi2PairChannel>(link, r);
      std::string be;
      ASSERT_TRUE(m[r]->begin_tp_generation(ch[r], {}, 0, &be));
    }
    std::vector<float> v[2];
    std::string e1;
    bool ok1 = false;
    std::thread t([&]() { ok1 = m[1]->forward(rc.s, &v[1], &e1); });
    std::string e0;
    const bool ok0 = m[0]->forward(rc.s, &v[0], &e0);
    t.join();
    for (int r = 0; r < 2; ++r) { m[r]->end_tp_generation(); }
    if (!ok0 || !ok1) {
      std::printf("[magi2] split refiner pack: %s | %s\n", e0.c_str(),
                  e1.c_str());
    }
    ASSERT_TRUE(ok0 && ok1);
    const double r = rel(v[0], rc.v32) / rc.bar;
    const int oos = ch[0]->out_of_step.load() + ch[1]->out_of_step.load();
    std::printf("[magi2] split refiner w8 %-5s: ranks %s; %.2fx ref bf16 "
                "from fp32 (bar %.1f; unsplit pack %.2fx); out of step %d, "
                "mismatched %d; widened %ld; held %s\n",
                accel ? "accel" : "even",
                v[0] == v[1] ? "IDENTICAL" : "DIFFER", r,
                accel ? 5.0 : bar, whole, oos, link->mismatched.load(),
                m[0]->widened_projections(),
                booked ? "as booked" : "NOT as booked");
    EXPECT_TRUE(v[0] == v[1]);
    EXPECT_TRUE(r <= (accel ? 5.0 : bar));
    EXPECT_TRUE(oos == 0 && link->mismatched.load() == 0);
    EXPECT_TRUE(m[0]->widened_projections() == 0);
    EXPECT_TRUE(booked);
  }
}


// A MODEL-QUANTIZE PACK OF THE PREVIEW (the small golden, every block
// projection and the routed experts packed at 8 and at 4 bits) runs AS ITS
// DEQUANTIZED TWIN TO THE BIT: the projections widened per call into the
// bf16 weight's own route, the experts by the packed twins of the expert
// kernels (the staged one without matrix cores, the matrix-core one with)
// -- with fp32's picks forced, every case, held and streamed. The plan off
// the pack's headers is what the load holds, and an expert layer is the
// pack's size. Against the fp32 reference w8 holds the bf16 bar's
// neighbourhood; w4 is reported.
TEST(magi2, a_pack_runs_as_its_dequantized_weights)
{
  const char* g = std::getenv("VPIPE_MAGI2_GOLDEN");
  if (g == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  std::error_code ec;
  auto base_ws = genai::WeightSet::open(g, nullptr);
  ASSERT_TRUE(base_ws != nullptr);
  genai::MetalMagi2Dit::Config base;
  std::string err;
  ASSERT_TRUE(genai::MetalMagi2Dit::config_from_weights(*base_ws, &base,
                                                         &err));
  genai::magi2::DitPlan bp;
  ASSERT_TRUE(genai::magi2::dit_plan(g, &bp));
  for (int bits : {8, 4}) {
    const fs::path pk = scratch_dir_(fmt("w{}", bits)());
    const fs::path tw = scratch_dir_(fmt("w{}-twin", bits)());
    ASSERT_TRUE(pack_dir_(mc, g, pk, "preview", bits));
    ASSERT_TRUE(dequant_twin_(pk, tw));
    auto pws = genai::WeightSet::open(pk.string(), nullptr);
    auto tws = genai::WeightSet::open(tw.string(), nullptr);
    ASSERT_TRUE(pws != nullptr && tws != nullptr);
    genai::MetalMagi2Dit::Config pc, tc;
    ASSERT_TRUE(genai::MetalMagi2Dit::config_from_weights(*pws, &pc, &err));
    ASSERT_TRUE(genai::MetalMagi2Dit::config_from_weights(*tws, &tc, &err));
    EXPECT_TRUE(pc.expert_bits == bits && tc.expert_bits == 0 &&
                pc.expert_inter == base.expert_inter &&
                pc.layers == base.layers);
    // Each load's device growth over what it holds, the twin's first: what
    // the pack's grows past its hold beyond the twin's is the code only a
    // pack loads (the packed expert kernels' and the widening's
    // libraries).
    std::unique_ptr<genai::MetalMagi2Dit> pd, td;
    const std::size_t tl = device_peak_of_(
        mc, [&] { td = genai::MetalMagi2Dit::load(tws, mc, tc, &err); });
    const std::size_t pl = device_peak_of_(
        mc, [&] { pd = genai::MetalMagi2Dit::load(pws, mc, pc, &err); });
    if (!pd) { std::printf("[magi2] w%d: %s\n", bits, err.c_str()); }
    if (pd && td) {
      std::printf("[magi2] w%d loads: the pack grew %.2f MB over its %.2f "
                  "held, the twin %.2f over %.2f\n", bits,
                  pl / 1048576.0, pd->resident_bytes() / 1048576.0,
                  tl / 1048576.0, td->resident_bytes() / 1048576.0);
      EXPECT_TRUE(pl <= pd->resident_bytes() + (4u << 20) &&
                  tl <= td->resident_bytes() + (4u << 20));
    }
    genai::MetalMagi2Dit::Config sc = pc;
    sc.resident_moe = 0;
    auto sd = genai::MetalMagi2Dit::load(pws, mc, sc, &err);
    ASSERT_TRUE(pd != nullptr && td != nullptr && sd != nullptr);
    EXPECT_TRUE(sd->moe_streamed() > 0 && sd->moe_held() == 0);
    // The plan off the headers is what the load holds.
    genai::magi2::DitPlan pp;
    ASSERT_TRUE(genai::magi2::dit_plan(pk.string(), &pp));
    const std::size_t want =
        pp.trunk() + (std::size_t)pd->moe_held() * pp.expert_layer;
    const std::size_t held = pd->resident_bytes();
    std::printf("[magi2] w%d pack: trunk %.2f MB (bf16 %.2f), an expert "
                "layer %.2f MB (bf16 %.2f); held %zu B against %zu "
                "planned\n", bits, pp.trunk() / 1048576.0,
                bp.trunk() / 1048576.0, pp.expert_layer / 1048576.0,
                bp.expert_layer / 1048576.0, held, want);
    EXPECT_TRUE(pp.expert_layer == pd->expert_layer_bytes());
    EXPECT_TRUE(held <= want && want - held <= want / 50);
    EXPECT_TRUE(pp.expert_layer * 16 < bp.expert_layer * (bits + 2));
    // Each model's FIRST forward's growth, the twin's first: what the
    // pack's first one grows past it is what only a pack runs -- its
    // expert kernels' library and the widening's, charged at a first
    // dispatch (a library's code costs its users then), which no plan
    // books for any library.
    std::size_t cold_p = 0, cold_t = 0;
    bool first = true;
    for (const char* nm : {"t2v", "i2v", "text1"}) {
      Case c;
      ASSERT_TRUE(load_case(fs::path(g) / nm, &c));
      const auto s = sample_of(c, pc);
      force_golden_routes(*pd, fs::path(g) / nm, s);
      force_golden_routes(*td, fs::path(g) / nm, s);
      force_golden_routes(*sd, fs::path(g) / nm, s);
      std::vector<float> pv, pa, tv, ta, sv, sa;
      bool okp = false, okt = false;
      const std::size_t gt = device_peak_of_(mc, [&] {
        okt = td->forward(s, &tv, &ta, &err);
      });
      const std::size_t gp = device_peak_of_(mc, [&] {
        okp = pd->forward(s, &pv, &pa, &err);
      });
      ASSERT_TRUE(okp && okt);
      if (first) {
        cold_p = gp;
        cold_t = gt;
        first = false;
      }
      ASSERT_TRUE(sd->forward(s, &sv, &sa, &err));
      const bool same = pv == tv && pa == ta;
      const bool streamed = pv == sv && pa == sa;
      const double bv = rel(c.vvbf, c.vv32), ba = rel(c.vabf, c.va32);
      const double dv = rel(pv, c.vv32), da = rel(pa, c.va32);
      std::printf("[magi2] w%d %s: pack %s twin, streamed %s held; from "
                  "fp32 video %.5f audio %.5f (%.2f / %.2f x ref bf16)\n",
                  bits, nm, same ? "==" : "!=", streamed ? "==" : "!=", dv,
                  da, dv / bv, da / ba);
      EXPECT_TRUE(same && streamed);
      if (bits == 8) { EXPECT_TRUE(dv <= 3.0 * bv && da <= 3.0 * ba); }
    }
    std::printf("[magi2] w%d: %s experts, %ld projections widened\n", bits,
                pd->uses_nax_experts()      ? "matrix-core"
                : pd->uses_staged_experts() ? "staged"
                                            : "simdgroup",
                pd->widened_projections());
    EXPECT_TRUE(pd->widened_projections() > 0 &&
                (pd->uses_nax_experts() || pd->uses_staged_experts()));
    // THE PLAN'S SCRATCH holds a pack's forward: two guided steps of the
    // t2v + i2v batch, held and streamed, within scratch_bytes -- the
    // widening made at load, in the hold, never grown at a call.
    {
      PreviewBatch pb;
      ASSERT_TRUE(load_preview_batch(fs::path(g), pc, &pb));
      const std::size_t booked = genai::MetalMagi2Dit::scratch_bytes(
          pc, pb.n, 2, pb.inputs, mc->supports_matrix_cores());
      for (auto* d : {pd.get(), sd.get()}) {
        d->release_scratch();
        bool ok = true;
        const std::size_t grew = device_peak_of_(mc, [&] {
          for (int step = 0; step < 2 && ok; ++step) {
            for (auto& sm : pb.smp) { sm.step = step; }
            std::vector<std::vector<float>> vv, va;
            ok = d->forward(
                std::vector<const genai::MetalMagi2Dit::Sample*>{
                    &pb.smp[0], &pb.smp[1]},
                &vv, &va, &err);
          }
        });
        std::printf("[magi2] w%d %s: two guided steps grew %.2f MB, "
                    "booked %.2f\n", bits,
                    d == pd.get() ? "held" : "streamed", grew / 1048576.0,
                    booked / 1048576.0);
        EXPECT_TRUE(ok && grew <= booked);
      }
      std::printf("[magi2] w%d: a first forward grew %.2f MB, its twin's "
                  "%.2f (the pack's first use %+.2f MB)\n", bits,
                  cold_p / 1048576.0, cold_t / 1048576.0,
                  ((double)cold_p - (double)cold_t) / 1048576.0);
    }
    pd.reset();
    td.reset();
    sd.reset();
    // THE INT8 TIERS (matrix cores): the accurate tier widens the pack
    // into the bf16 weight's per-call quantization -- the twin's bits; a
    // holding tier converts the pack's codes into its layout (the twin
    // converts its bf16), each value's rounding its own: close, not equal.
    for (int tier : {0, 2}) {
      if (!mc->supports_matrix_cores()) { break; }
      genai::MetalMagi2Dit::Config pt = pc, tt = tc;
      pt.i8_tier = tt.i8_tier = genai::magi2::effective_i8_tier(tier, true);
      auto p8 = genai::MetalMagi2Dit::load(pws, mc, pt, &err);
      // A 4-bit pack keeps its experts' own kernel on every tier: its
      // twin's are held as read too, for the two to be compared.
      if (bits == 4) { setenv("VPIPE_MAGI2_I8_EXPERTS", "0", 1); }
      auto t8 = genai::MetalMagi2Dit::load(tws, mc, tt, &err);
      unsetenv("VPIPE_MAGI2_I8_EXPERTS");
      ASSERT_TRUE(p8 != nullptr && t8 != nullptr);
      EXPECT_TRUE(p8->uses_i8_experts() == (tier >= 1 && bits == 8));
      Case c;
      ASSERT_TRUE(load_case(fs::path(g) / "t2v", &c));
      const auto s = sample_of(c, pt);
      force_golden_routes(*p8, fs::path(g) / "t2v", s);
      force_golden_routes(*t8, fs::path(g) / "t2v", s);
      std::vector<float> pv, pa, tv, ta;
      ASSERT_TRUE(p8->forward(s, &pv, &pa, &err));
      ASSERT_TRUE(t8->forward(s, &tv, &ta, &err));
      const double bv = rel(c.vvbf, c.vv32);
      const double d = rel(pv, tv);
      // The tier's plan off the pack's headers is what it holds: on a
      // holding tier the layout built from the pack, the pack consumed.
      genai::magi2::DitPlan pdp;
      ASSERT_TRUE(genai::magi2::dit_plan(pk.string(), &pdp));
      EXPECT_TRUE(pdp.held_expert(pt.i8_tier) ==
                  p8->held_expert_layer_bytes());
      const std::size_t pwant =
          genai::MetalMagi2Dit::trunk_bytes(*pws, pt) +
          (std::size_t)p8->moe_held() * p8->held_expert_layer_bytes();
      const std::size_t pheld = p8->resident_bytes();
      std::printf("[magi2] w%d on the %s tier: %ld int8 GEMMs, int8 "
                  "experts %d / %d (pack / twin); pack %.2e from twin (ref "
                  "bf16 %.2e); held %zu B, planned %zu\n",
                  bits, genai::magi2::tier_name(p8->i8_tier()),
                  p8->i8_gemms(), (int)p8->uses_i8_experts(),
                  (int)t8->uses_i8_experts(), d, bv, pheld, pwant);
      EXPECT_TRUE(pheld <= pwant && pwant - pheld <= pwant / 50);
      if (tier == 0) {
        EXPECT_TRUE(pv == tv && pa == ta);
      } else {
        EXPECT_TRUE(p8->i8_gemms() > 0 && d < 0.5 * bv);
      }
    }
    fs::remove_all(pk, ec);
    fs::remove_all(tw, ec);
  }
}

// THE REFINER'S PACK (its golden's layers packed at 8 bits; a depth group
// 64 does not divide stays bf16): the same forward as its dequantized
// twin, to the bit, and within the reference's bar.
TEST(magi2, a_refiner_pack_runs_as_its_dequantized_weights)
{
  const char* g = std::getenv("VPIPE_MAGI2_REFINER_GOLDEN");
  if (g == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  std::error_code ec;
  const fs::path pk = scratch_dir_("refiner-w8");
  const fs::path tw = scratch_dir_("refiner-w8-twin");
  ASSERT_TRUE(pack_dir_(mc, g, pk, "refiner", 8));
  ASSERT_TRUE(dequant_twin_(pk, tw));
  auto pws = genai::WeightSet::open(pk.string(), nullptr);
  auto tws = genai::WeightSet::open(tw.string(), nullptr);
  ASSERT_TRUE(pws != nullptr && tws != nullptr);
  genai::MetalMagi2Refiner::Config cfg;
  std::string err;
  ASSERT_TRUE(
      genai::MetalMagi2Refiner::config_from_weights(*pws, &cfg, &err));
  for (const char* nm : {"smallblocks", "release_blocks"}) {
    const fs::path d = fs::path(g) / nm;
    const FlexData meta = read_json(d / "meta.json");
    ASSERT_TRUE(meta.is_object());
    auto o = meta.as_object();
    genai::MetalMagi2Refiner::Config c = cfg;
    const FlexData blk = o.at("block");
    const FlexData rad = o.at("radius");
    for (int a = 0; a < 3; ++a) {
      c.block[a] = (int)blk.as_array()[(std::size_t)a].as_int(0);
      c.radius[a] = (int)rad.as_array()[(std::size_t)a].as_int(0);
    }
    const std::vector<float> video = read_f32(d / "video.bin");
    const std::vector<float> text = read_f32(d / "text.bin");
    const std::vector<float> v32 = read_f32(d / "vel_fp32.bin");
    genai::MetalMagi2Refiner::Sample s;
    s.T = (int)o.at("T").as_int(0);
    s.H = (int)o.at("H").as_int(0);
    s.W = (int)o.at("W").as_int(0);
    s.video = video.data();
    s.text_len = (int)o.at("text").as_int(0);
    s.text = text.data();
    const double bar = o.at("bar").as_real(0.0);
    auto pm = genai::MetalMagi2Refiner::load(pws, mc, c, &err);
    if (!pm) { std::printf("[magi2] refiner pack: %s\n", err.c_str()); }
    auto tm = genai::MetalMagi2Refiner::load(tws, mc, c, &err);
    ASSERT_TRUE(pm != nullptr && tm != nullptr);
    std::vector<float> pv, tv;
    bool okp = false, okt = false;
    const std::size_t gt =
        device_peak_of_(mc, [&] { okt = tm->forward(s, &tv, &err); });
    const std::size_t gp =
        device_peak_of_(mc, [&] { okp = pm->forward(s, &pv, &err); });
    ASSERT_TRUE(okp && okt);
    // The plan's scratch holds the pack's forward (its widening made at
    // load, in the hold).
    pm->release_scratch();
    std::vector<float> pw;
    bool okw = false;
    const std::size_t grew =
        device_peak_of_(mc, [&] { okw = pm->forward(s, &pw, &err); });
    const std::size_t booked = genai::MetalMagi2Refiner::scratch_bytes(
        c, s.T, s.H, s.W, s.text_len, pm->uses_nax_attention());
    std::printf("[magi2] refiner w8 %s: a forward grew %.2f MB, booked "
                "%.2f; a first forward %.2f MB, its twin's %.2f\n", nm,
                grew / 1048576.0, booked / 1048576.0, gp / 1048576.0,
                gt / 1048576.0);
    EXPECT_TRUE(okw && pw == pv && grew <= booked);
    const std::size_t planned =
        genai::MetalMagi2Refiner::weight_bytes(*pws, c);
    const std::size_t held = pm->resident_bytes();
    const double d32 = rel(pv, v32);
    std::printf("[magi2] refiner w8 %s: pack %s twin, %ld widened; %.5f "
                "from fp32 (ref bf16 %.5f); held %zu B, planned %zu\n", nm,
                pv == tv ? "==" : "!=", pm->widened_projections(), d32, bar,
                held, planned);
    EXPECT_TRUE(pv == tv && pm->widened_projections() > 0);
    EXPECT_TRUE(d32 <= 3.0 * bar);
    EXPECT_TRUE(held <= planned && planned - held <= planned / 50);
  }
  fs::remove_all(pk, ec);
  fs::remove_all(tw, ec);
}

// A QUANTIZED ROOT IS MAGI-2's AND LOADS. A synthetic root (the small
// golden as preview/, the codecs' and encoder's marker files beside it)
// through the model-quantize stage (target dit, 8 bits): the output is a
// root (its index names the same tensors), the video family claims it,
// detection reads it as magi2, the other components are linked as they
// were, and its preview loads -- its plan off the headers -- and forwards
// within the reference's bar.
// MAGI-2's BASE ROOT THROUGH model-quantize: a root of the small golden's
// weights (shards + index + the audio statistics) packed with the stage's
// defaults (format empty = int8_convrot for this model) -- the output a
// base root again, claimed by the magi2-base family and detected as it,
// its statistics linked, its plan the pack's (experts at int8, the
// staging set in the floor, the read-ahead ring), and the DiT loaded off
// it within 2x the reference's bf16 distance (fp32's routes forced).
TEST(magi2, a_base_root_quantizes_to_int8_convrot_and_loads)
{
  const char* g = std::getenv("VPIPE_MAGI2_BASE_GOLDEN");
  if (g == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  std::error_code ec;
  const fs::path root = scratch_dir_("base-root");
  const fs::path out = scratch_dir_("base-root-i8");
  fs::remove_all(root, ec);
  fs::remove_all(out, ec);
  fs::create_directories(root, ec);
  fs::create_symlink(fs::path(g) / "model.safetensors",
                     root / "model-00001-of-00001.safetensors", ec);
  fs::create_symlink(fs::path(g) / "config.json", root / "config.json", ec);
  {
    auto w = genai::MetalLlamaWeights::open_model(g);
    ASSERT_TRUE(w.has_value());
    std::string idx = "{\"metadata\":{},\"weight_map\":{";
    bool first = true;
    for (const std::string& n : w->tensor_names()) {
      idx += fmt("{}\"{}\":\"model-00001-of-00001.safetensors\"",
                 first ? "" : ",", n)();
      first = false;
    }
    idx += "}}";
    std::ofstream(root / "model.safetensors.index.json") << idx;
  }
  std::ofstream(root / "audio_latent_stats.safetensors") << "x";
  ASSERT_TRUE(genai::magi2::is_base_root(root.string()));
  FlexData cfg = FlexData::make_object();
  {
    auto o = cfg.as_object();
    o.insert("src_model", FlexData::make_string(root.string()));
    o.insert("output_name", FlexData::make_string(out.string()));
    o.insert("skip_existing", FlexData::make_bool(false));
  }
  {
    ModelQuantizeStage st(&sess, "mq", std::vector<InEdge>{},
                          std::move(cfg));
    ASSERT_TRUE(st.config_error().empty());
    ASSERT_TRUE(st.quantize_once());
  }
  ASSERT_TRUE(genai::magi2::is_base_root(out.string()));
  auto* vf = genai::VideoModelRegistry::get().claim_for(nullptr,
                                                        out.string(), "");
  ASSERT_TRUE(vf != nullptr);
  EXPECT_TRUE(vf->tag() == "magi2-base");
  const DetectedModel dm = detect_model_dir(out.string());
  std::printf("[magi2] the int8 base root detected as '%s'\n",
              dm.model_type.c_str());
  EXPECT_TRUE(dm.model_type == "magi2-base");
  EXPECT_TRUE(fs::exists(out / "audio_latent_stats.safetensors", ec));
  genai::magi2::DitPlan p;
  ASSERT_TRUE(genai::magi2::dit_plan(out.string(), &p));
  std::printf("[magi2] the pack's plan: experts %zu B a layer, staging "
              "%zu B, floor %zu B\n", p.expert_layer, p.staging,
              genai::magi2::dit_floor_bytes(p));
  EXPECT_TRUE(p.cfg.expert_convrot == 256 && p.staging > 0);
  auto ws = genai::WeightSet::open(out.string(), nullptr);
  ASSERT_TRUE(ws != nullptr);
  std::string err;
  auto dit = genai::MetalMagi2Dit::load(ws, mc, p.cfg, &err);
  if (!dit) { std::printf("[magi2] %s\n", err.c_str()); }
  ASSERT_TRUE(dit != nullptr);
  if (dit != nullptr) {
    EXPECT_TRUE(run_base_cases(*dit, p.cfg, g, {"t2v", "i2v"}, 2.0));
  }
  dit.reset();
  fs::remove_all(root, ec);
  fs::remove_all(out, ec);
}

TEST(magi2, a_quantized_root_is_detected_and_loads)
{
  const char* g = std::getenv("VPIPE_MAGI2_GOLDEN");
  if (g == nullptr) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  std::error_code ec;
  const fs::path root = scratch_dir_("root");
  const fs::path out = scratch_dir_("root-w8");
  fs::remove_all(root, ec);
  fs::remove_all(out, ec);
  fs::create_directories(root / "preview", ec);
  fs::create_directories(root / "turbo_vae", ec);
  fs::create_directories(root / "stable-audio-open-1.0", ec);
  fs::create_directories(root / "text_encoder", ec);
  fs::create_symlink(fs::path(g) / "model.safetensors",
                     root / "preview" / "model.safetensors", ec);
  {
    auto w = genai::MetalLlamaWeights::open_model(g);
    ASSERT_TRUE(w.has_value());
    std::string idx = "{\"metadata\":{},\"weight_map\":{";
    bool first = true;
    for (const std::string& n : w->tensor_names()) {
      idx += fmt("{}\"{}\":\"model.safetensors\"", first ? "" : ",", n)();
      first = false;
    }
    idx += "}}";
    std::ofstream(root / "preview" / "model.safetensors.index.json") << idx;
  }
  std::ofstream(root / "turbo_vae" / "checkpoint.ckpt") << "x";
  std::ofstream(root / "stable-audio-open-1.0" / "model_config.json") << "{}";
  std::ofstream(root / "text_encoder" / "config.json") << "{}";
  ASSERT_TRUE(genai::magi2::is_root(root.string()));

  FlexData cfg = FlexData::make_object();
  {
    auto o = cfg.as_object();
    o.insert("src_model", FlexData::make_string(root.string()));
    o.insert("output_name", FlexData::make_string(out.string()));
    o.insert("target", FlexData::make_string("dit"));
    o.insert("bits", FlexData::make_int(8));
    o.insert("skip_existing", FlexData::make_bool(false));
  }
  {
    ModelQuantizeStage st(&sess, "mq", std::vector<InEdge>{},
                          std::move(cfg));
    ASSERT_TRUE(st.config_error().empty());
    ASSERT_TRUE(st.quantize_once());
  }
  ASSERT_TRUE(genai::magi2::is_root(out.string()));
  auto* vf = genai::VideoModelRegistry::get().claim_for(nullptr,
                                                        out.string(), "");
  ASSERT_TRUE(vf != nullptr);
  EXPECT_TRUE(vf->tag() == "magi2");
  const DetectedModel dm = detect_model_dir(out.string());
  std::printf("[magi2] quantized root detected as '%s'\n",
              dm.model_type.c_str());
  EXPECT_TRUE(dm.model_type == "magi2");
  // Linked, not rewritten: the encoder's and codecs' files are the source's.
  EXPECT_TRUE(fs::equivalent(out / "turbo_vae" / "checkpoint.ckpt",
                             root / "turbo_vae" / "checkpoint.ckpt", ec));
  EXPECT_TRUE(fs::is_regular_file(out / "text_encoder" / "config.json", ec));
  genai::magi2::Layout l;
  ASSERT_TRUE(genai::magi2::resolve_layout(out.string(), &l));
  genai::magi2::DitPlan p;
  ASSERT_TRUE(genai::magi2::dit_plan(l.preview, &p));
  EXPECT_TRUE(p.cfg.expert_bits == 8);
  const auto h = vf->declare_holdings(out.string());
  ASSERT_TRUE(h.size() == 1);
  EXPECT_TRUE(h[0].floor == p.trunk() + 2 * p.expert_layer);
  auto ws = genai::WeightSet::open(l.preview, nullptr);
  ASSERT_TRUE(ws != nullptr);
  std::string err;
  auto dit = genai::MetalMagi2Dit::load(ws, mc, p.cfg, &err);
  if (!dit) { std::printf("[magi2] %s\n", err.c_str()); }
  ASSERT_TRUE(dit != nullptr);
  EXPECT_TRUE(check_cases(*dit, g, {"t2v", "i2v"}, 3.0));
  dit.reset();
  fs::remove_all(root, ec);
  fs::remove_all(out, ec);
}

// THE STEP COUNT: generate-video's `steps` defaults to 40, which is
// neither release's (base 16, cfg-distilled; preview 100). A family takes
// the stage's count only where the graph said it (gen_request::
// kStepsSaid); an older host, which says nothing, keeps the old reading.
TEST(magi2, the_release_step_count_unless_steps_is_said)
{
  namespace m = genai::magi2;
  FlexData said = FlexData::make_object(), unsaid = FlexData::make_object();
  said.as_object().insert_or_assign(
      std::string(genai::gen_request::kStepsSaid), FlexData::make_bool(true));
  unsaid.as_object().insert_or_assign(
      std::string(genai::gen_request::kStepsSaid),
      FlexData::make_bool(false));
  FlexData mc = FlexData::make_object();
  mc.as_object().insert_or_assign("steps", FlexData::make_int(12));
  EXPECT_TRUE(m::request_steps(nullptr, 40, &unsaid, 16) == 16);
  EXPECT_TRUE(m::request_steps(nullptr, 40, &said, 16) == 40);
  EXPECT_TRUE(m::request_steps(nullptr, 40, nullptr, 16) == 40);
  EXPECT_TRUE(m::request_steps(&mc, 40, &unsaid, 16) == 12);
  EXPECT_TRUE(m::request_steps(nullptr, 0, &said, 100) == 100);
}
