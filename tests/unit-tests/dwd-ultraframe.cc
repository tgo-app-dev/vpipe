// DWD UltraFrame (Relic-Studios/DWD-UltraFrame): a pi-Flow adapter on
// ComfyUI's PRUNED Ref2VA DiT, in this model's own tensor names, whose
// release samples in TWO STAGES -- a draft at the low size (the first
// `split` sigmas of a three- or four-step grid, its denoised estimate
// out), the LMS latent upscaler, then a refine of the upscaled draft on
// the rest of the grid, its soundtrack carried and denoised again.
//
//   the_grids_are_comfyuis           no model: the release's grids to
//                                    torch's float32 digits, both stages
//   the_carried_audio_is_euler_on_its_own_clock
//                                    no model: ComfyUI's carried audio
//                                    restated in double against the
//                                    scheduler's audio steps
//   the_release_reads_and_binds      VPIPE_DWD_ULTRAFRAME (the file) +
//                                    VPIPE_DWD_ULTRAFRAME_BASE (Comfy-Org's
//                                    minimax_h3_ref2va_pruned_* file)
//   the_two_stages_run_as_restated   the same two, two real blocks
//   the_two_stages_book_what_they_run
//                                    + VPIPE_MINIMAX_H3_TEST_MODEL_PATH,
//                                    configs only
//   a_second_pass_needs_its_drafts_sound
//                                    the base and the model path, no
//                                    adapter: real forwards, tiny clip
#include "minitest.h"
#include "apple-silicon/metal-compute/metal-compute.h"
#include "common/flex-data.h"
#include "common/perf-flops.h"
#include "common/session.h"
#include "generative-models/llama3/metal-llama-weights.h"
#include "generative-models/minimax-h3/metal-minimax-h3-audio-vae.h"
#include "generative-models/minimax-h3/metal-minimax-h3-fast-vae.h"
#include "generative-models/minimax-h3/metal-minimax-h3-transformer.h"
#include "generative-models/minimax-h3/minimax-h3-denoise.h"
#include "generative-models/minimax-h3/minimax-h3-layout.h"
#include "generative-models/minimax-h3/minimax-h3-scheduler.h"
#include "generative-models/shared/fp8-expand.h"
#include "minimax-h3-block-run.h"
#include "tp-pair-channel.h"
#include "pipeline/resource-plan.h"
#include "plugin/plugin-abi.h"
#include "plugin/plugin-context.h"
#include "stages/generate-video-stage.h"
#include "stages/vae-decode-stage.h"
#include "stages/model-memory.h"
#include "stages/model-select-stage.h"
#include "pipeline/pipeline.h"
#include "pipeline/pipeline-runtime.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace vpipe;
using namespace vpipe::genai;
using metal_compute::MetalCompute;

namespace {

namespace fs = std::filesystem;
namespace h3 = vpipe::genai::minimax_h3;
using H3 = MetalMiniMaxH3Transformer;

fs::path
tmp_(const std::string& name)
{
  return fs::temp_directory_path() /
         ("vpipe-ultraframe-" + std::to_string(::getpid()) + "-" + name);
}

// ComfyUI's time_shift_sigma, in double.
double
time_shift_(double s, double from, double to)
{
  const double b = s / (from + s * (1.0 - from));
  return to * b / (1.0 + (to - 1.0) * b);
}

// One tensor as a safetensors file stores it.
struct T {
  std::string               name;
  std::string               dtype;
  std::vector<std::int64_t> shape;
  std::vector<std::uint8_t> bytes;
};

// `src`'s tensors that `rename` keeps (renamed; "" drops), as stored,
// and its metadata.
bool
read_st_(const fs::path& src,
         const std::function<std::string(const std::string&)>& rename,
         std::vector<T>* out,
         std::map<std::string, std::string>* meta = nullptr)
{
  std::ifstream in(src, std::ios::binary);
  if (!in) { return false; }
  std::uint64_t n = 0;
  in.read(reinterpret_cast<char*>(&n), 8);
  std::string hj(n, '\0');
  in.read(hj.data(), (std::streamsize)n);
  if (!in) { return false; }
  const FlexData h = FlexData::from_json(hj);
  if (!h.is_object()) { return false; }
  std::vector<T>& ts = *out;
  for (const auto& [k, v] : h.as_object()) {
    if (k == "__metadata__") {
      for (const auto& [mk, mv] : v.as_object()) {
        if (meta != nullptr) {
          (*meta)[std::string(mk)] = std::string(mv.as_string());
        }
      }
      continue;
    }
    const std::string to = rename(std::string(k));
    if (to.empty()) { continue; }
    T t;
    t.name = to;
    t.dtype = std::string(v.as_object().at("dtype").as_string());
    const FlexData sh = v.as_object().at("shape");
    for (std::size_t i = 0; i < sh.as_array().size(); ++i) {
      t.shape.push_back(sh.as_array()[i].as_int());
    }
    const FlexData off = v.as_object().at("data_offsets");
    const auto a = (std::uint64_t)off.as_array()[0].as_int();
    const auto b = (std::uint64_t)off.as_array()[1].as_int();
    t.bytes.resize(b - a);
    in.seekg((std::streamoff)(8 + n + a));
    in.read(reinterpret_cast<char*>(t.bytes.data()),
            (std::streamsize)(b - a));
    if (!in) { return false; }
    ts.push_back(std::move(t));
  }
  return true;
}

// `src`'s tensors that `rename` keeps (renamed; "" drops), its metadata
// and the tensors `extra` adds, into `dst`; an `extra` tensor of a kept
// name is written in place of the source's.
bool
copy_st_(const fs::path& src, const fs::path& dst,
         const std::function<std::string(const std::string&)>& rename,
         const std::vector<T>& extra = {})
{
  std::vector<T> ts;
  std::map<std::string, std::string> meta;
  if (!read_st_(src, rename, &ts, &meta)) { return false; }
  for (const T& e : extra) {
    ts.erase(std::remove_if(ts.begin(), ts.end(),
                            [&](const T& t) { return t.name == e.name; }),
             ts.end());
    ts.push_back(e);
  }
  std::string hdr = "{";
  if (!meta.empty()) {
    hdr += "\"__metadata__\":{";
    bool first = true;
    for (const auto& [k, v] : meta) {
      std::string esc;
      for (char c : v) {
        if (c == '"' || c == '\\') { esc += '\\'; }
        esc += c;
      }
      hdr += (first ? "" : ",") + std::string("\"") + k + "\":\"" + esc +
             "\"";
      first = false;
    }
    hdr += "}";
    if (!ts.empty()) { hdr += ","; }
  }
  std::uint64_t o = 0;
  for (std::size_t i = 0; i < ts.size(); ++i) {
    std::string shp;
    for (std::size_t d = 0; d < ts[i].shape.size(); ++d) {
      shp += (d ? "," : "") + std::to_string(ts[i].shape[d]);
    }
    hdr += (i ? "," : "") + std::string("\"") + ts[i].name +
           "\":{\"dtype\":\"" + ts[i].dtype + "\",\"shape\":[" + shp +
           "],\"data_offsets\":[" + std::to_string(o) + "," +
           std::to_string(o + ts[i].bytes.size()) + "]}";
    o += ts[i].bytes.size();
  }
  hdr += "}";
  while (hdr.size() % 8 != 0) { hdr += ' '; }
  std::ofstream f(dst, std::ios::binary);
  if (!f) { return false; }
  const std::uint64_t hn = hdr.size();
  f.write(reinterpret_cast<const char*>(&hn), 8);
  f.write(hdr.data(), (std::streamsize)hdr.size());
  for (const T& t : ts) {
    f.write(reinterpret_cast<const char*>(t.bytes.data()),
            (std::streamsize)t.bytes.size());
  }
  return f.good();
}

// The release's block index of an adapter tensor, or -1.
int
block_of_(const std::string& nm)
{
  if (nm.compare(0, 7, "blocks.") != 0) { return -1; }
  return std::atoi(nm.c_str() + 7);
}

}  // namespace

// THE GRIDS (nodes.py's _compute_piflow_sigmas, its MODE_PRESETS; then
// ComfyUI's ModelSamplingDiscreteFlow at shift 12 and SplitSigmas at the
// mode's split), against torch's own float32 values -- printed by the
// release's arithmetic run as written. The draft runs the first `split`
// sigmas and lands on its denoised estimate (0 appended: ComfyUI's
// `denoised_output` is the last model call's x0, which one Euler step to
// 0 is); the refine runs the rest, 0 included.
TEST(dwd_ultraframe, the_grids_are_comfyuis)
{
  struct Case {
    const char*        mode;
    int                split;
    std::vector<float> raw;    // torch.linspace, float32
    std::vector<float> full;   // shifted, 0 appended
  };
  const std::vector<Case> cases = {
      {"fast", 2,
       {0.9599999785423279f, 0.568163275718689f, 0.17632652819156647f},
       {0.9965397715568542f, 0.9404346346855164f, 0.7198000550270081f, 0.0f}},
      {"cinema", 3,
       {0.9599999785423279f, 0.7005405426025391f, 0.44108110666275024f,
        0.18162162601947784f},
       {0.9965397715568542f, 0.9656028747558594f, 0.9044892191886902f,
        0.7270104885101318f, 0.0f}},
      {"draft", 1,
       {0.9300000071525574f, 0.42729729413986206f},
       {0.993766725063324f, 0.8995305895805359f, 0.0f}},
  };
  H3::SamplingContract c;
  ASSERT_TRUE(H3::ultraframe_grid("fast", &c.sigmas, &c.split));
  ASSERT_TRUE(!H3::ultraframe_grid("turbo", nullptr, nullptr));
  for (const Case& k : cases) {
    std::vector<double> raw;
    int split = 0;
    ASSERT_TRUE(H3::ultraframe_grid(k.mode, &raw, &split));
    bool raw_ok = split == k.split && raw.size() == k.raw.size() + 1 &&
                  raw.back() == 0.0;
    for (std::size_t i = 0; raw_ok && i < k.raw.size(); ++i) {
      raw_ok = raw[i] == (double)k.raw[i];
    }
    const auto s1 = H3::two_stage_sigmas(c, k.mode, 1, 12.0);
    const auto s2 = H3::two_stage_sigmas(c, k.mode, 2, 12.0);
    std::vector<double> w1(k.full.begin(), k.full.begin() + k.split);
    w1.push_back(0.0);
    const std::vector<double> w2(k.full.begin() + k.split, k.full.end());
    const bool s1_ok = s1 == w1, s2_ok = s2 == w2;
    // The audio's: the same sigmas on the audio's own clock, ComfyUI's
    // time_shift_sigma(s, 12, 6), float32 -- to an ulp.
    MiniMaxH3Scheduler sa(6.0);
    bool a_ok = sa.set_sigmas_mapped(s2, 12.0) &&
                sa.sigmas().size() == s2.size();
    for (std::size_t i = 0; a_ok && i + 1 < s2.size(); ++i) {
      const double want = time_shift_(s2[i], 12.0, 6.0);
      a_ok = std::fabs((double)sa.sigmas()[i] - want) <= 1.2e-7 * want;
    }
    std::printf("  %-6s raw %s, draft [", k.mode, raw_ok ? "==" : "!=");
    for (double x : s1) { std::printf(" %.10f", x); }
    std::printf(" ] %s, refine [", s1_ok ? "==" : "!=");
    for (double x : s2) { std::printf(" %.10f", x); }
    std::printf(" ] %s torch's; audio %s\n", s2_ok ? "==" : "!=",
                a_ok ? "time_shift_sigma's" : "OFF");
    EXPECT_TRUE(raw_ok && s1_ok && s2_ok && a_ok);
  }
  // The contract's own grid is `fast`; any other mode is refused, as is a
  // third stage; and a plan's AdaLN bake bound is the longest stage of
  // any mode (cinema's 3-step draft).
  EXPECT_TRUE(H3::two_stage_sigmas(c, "", 1, 12.0) ==
              H3::two_stage_sigmas(c, "fast", 1, 12.0));
  EXPECT_TRUE(H3::two_stage_sigmas(c, "turbo", 1, 12.0).empty());
  EXPECT_TRUE(H3::two_stage_sigmas(c, "fast", 3, 12.0).empty());
  EXPECT_TRUE(H3::contract_clip_steps(c) == 3);
  // A refine started elsewhere (`refine_start_sigma`): that level in the
  // contract's place, one step to 0; the draft untouched; out of (0, 1],
  // the contract's own.
  for (const char* m : {"fast", "cinema", "draft"}) {
    EXPECT_TRUE(H3::two_stage_sigmas(c, m, 2, 12.0, 0.55) ==
                (std::vector<double>{0.55, 0.0}));
    EXPECT_TRUE(H3::two_stage_sigmas(c, m, 1, 12.0, 0.55) ==
                H3::two_stage_sigmas(c, m, 1, 12.0));
    EXPECT_TRUE(H3::two_stage_sigmas(c, m, 2, 12.0, -1.0) ==
                H3::two_stage_sigmas(c, m, 2, 12.0));
  }
}

// THE CARRIED AUDIO. ComfyUI runs the soundtrack on the VIDEO's sigmas:
// the latent scaled by audio_scale = shift / audio_shift (2) going in,
// the sampler's variable y = (sigma_v / sigma_a) x_audio x scale, the
// network shown y x (sigma_a / sigma_v), its velocity turned into
// d y / d sigma_v. Restated in double for the release's two stages --
// the draft from a zero latent, its denoised estimate at the split, then
// the refine from that, noised again at the refine's first sigma --
// against what this tree runs: the audio's OWN sigmas (time_shift_sigma
// of the video's), the noise mixed at the audio's sigma, the scheduler's
// Euler step. A velocity of the network's input stands in for the DiT.
// Equal to float32's rounding: the carry is the audio clock's Euler, to
// the algebra (the restatement against itself in double: 9e-16).
TEST(dwd_ultraframe, the_carried_audio_is_euler_on_its_own_clock)
{
  H3::SamplingContract c;
  ASSERT_TRUE(H3::ultraframe_grid("fast", &c.sigmas, &c.split));
  const double scale = 12.0 / 6.0;
  std::mt19937 rng(7);
  std::normal_distribution<double> nd(0.0, 1.0);
  const std::size_t N = 512;
  std::vector<double> n1(N), n2(N), a(N), b(N);
  for (std::size_t i = 0; i < N; ++i) {
    n1[i] = nd(rng);
    n2[i] = nd(rng);
    a[i] = nd(rng);
    b[i] = 0.3 + 0.2 * nd(rng);
  }
  // The stand-in network, in ComfyUI's convention (its output points to
  // the noise: x0 = x - sigma out): a - b x of the latent it is shown.
  // This tree's velocity points to the clean latent (x0 = x + sigma v),
  // so it is the negative.
  auto net = [&](std::size_t i, double x) { return a[i] - b[i] * x; };
  double worst = 0.0;
  for (const char* mode : {"fast", "cinema", "draft"}) {
    const auto s1 = H3::two_stage_sigmas(c, mode, 1, 12.0);
    const auto s2 = H3::two_stage_sigmas(c, mode, 2, 12.0);
    ASSERT_TRUE(s1.size() >= 2 && s2.size() >= 2);
    // ComfyUI, in double.
    std::vector<double> comfy(N);
    for (std::size_t i = 0; i < N; ++i) {
      auto run = [&](const std::vector<double>& g, double y, bool denoised) {
        double x0 = 0.0;
        for (std::size_t k = 0; k + 1 < g.size(); ++k) {
          const double sv = g[k], sa = time_shift_(sv, 12.0, 6.0);
          const double carry = sa / sv;
          const double raw = net(i, y * carry);
          const double out = (1.0 - scale) * (y * carry) +
                             (1.0 + (scale - 1.0) * sa) * raw;
          x0 = y - sv * out;
          if (denoised && g[k + 1] == 0.0) { return x0; }
          y = y + (g[k + 1] - sv) * out;
        }
        return y;
      };
      // Stage 1: the empty latent noised at s1[0]; its denoised estimate
      // at the last sigma before the split (s1 runs to 0 there).
      const double y1 = s1[0] * n1[i] + (1.0 - s1[0]) * scale * 0.0;
      const double d1 = run(s1, y1, true) / scale;
      // Stage 2: the draft's audio scaled in, noised at s2[0].
      const double y2 = s2[0] * n2[i] + (1.0 - s2[0]) * scale * d1;
      comfy[i] = run(s2, y2, false) / scale;
    }
    // This tree: the audio's own sigmas, its Euler step, float32.
    std::vector<float> mine(N);
    {
      MiniMaxH3Scheduler sa1(6.0), sa2(6.0);
      ASSERT_TRUE(sa1.set_sigmas_mapped(s1, 12.0) &&
                  sa2.set_sigmas_mapped(s2, 12.0));
      std::vector<float> x(N), v(N);
      const float z1 = sa1.sigmas().front();
      for (std::size_t i = 0; i < N; ++i) { x[i] = z1 * (float)n1[i]; }
      for (int k = 0; k < sa1.num_inference_steps(); ++k) {
        for (std::size_t i = 0; i < N; ++i) { v[i] = -(float)net(i, x[i]); }
        ASSERT_TRUE(sa1.step(v.data(), k, x.data(), N));
      }
      const float z2 = sa2.sigmas().front();
      for (std::size_t i = 0; i < N; ++i) {
        x[i] = (1.0f - z2) * x[i] + z2 * (float)n2[i];
      }
      for (int k = 0; k < sa2.num_inference_steps(); ++k) {
        for (std::size_t i = 0; i < N; ++i) { v[i] = -(float)net(i, x[i]); }
        ASSERT_TRUE(sa2.step(v.data(), k, x.data(), N));
      }
      mine = x;
    }
    double num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
      num += ((double)mine[i] - comfy[i]) * ((double)mine[i] - comfy[i]);
      den += comfy[i] * comfy[i];
    }
    const double rel = std::sqrt(num / den);
    worst = std::max(worst, rel);
    std::printf("  %-6s draft %zu + refine %zu steps: this tree's audio "
                "%.3e from ComfyUI's carried audio (double)\n", mode,
                s1.size() - 1, s2.size() - 1, rel);
  }
  EXPECT_TRUE(worst < 1e-6);
}

// THE RELEASE'S FILE, on Comfy-Org's pruned Ref2VA DiT. Whole: its
// contract (two stages, `fast`, shifts 12 / 6), every LoRA module and
// overwrite bound in this model's own names, booked as held, and its DWD
// head the one vae-decode reads (pi-H3's layout). Cut to two blocks --
// block 0 as shipped, block 46's int8 ConvRot overwrites put on block 1
// -- the int8 tensors are their host-decoded twin's forward to the bit,
// strength 0 is the base's, and 1 moves it.
//
// Env: VPIPE_DWD_ULTRAFRAME (DWD_Ultraframe.safetensors) +
// VPIPE_DWD_ULTRAFRAME_BASE (minimax_h3_ref2va_pruned_{int8_convrot,
// bf16}.safetensors).
TEST(dwd_ultraframe, the_release_reads_and_binds)
{
  const std::string file = env_("VPIPE_DWD_ULTRAFRAME");
  const std::string base = env_("VPIPE_DWD_ULTRAFRAME_BASE");
  if (file.empty() || base.empty()) {
    std::printf("  SKIP: VPIPE_DWD_ULTRAFRAME / VPIPE_DWD_ULTRAFRAME_BASE "
                "unset\n");
    return;
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  ASSERT_TRUE(mc != nullptr);
  if (mc == nullptr) { return; }
  H3::SamplingContract sc;
  std::string cerr;
  ASSERT_TRUE(H3::contract_of(file, &sc, &cerr));
  std::printf("  contract: %s, %zu raw sigmas, split %d, shifts %.4g / "
              "%.4g, %s\n", sc.release.c_str(), sc.sigmas.size(), sc.split,
              sc.video_shift, sc.audio_shift,
              sc.renoise ? "re-noised" : "Euler");
  EXPECT_TRUE(sc.release == "DWD UltraFrame" && sc.split == 2 &&
              sc.sigmas.size() == 4 && sc.video_shift == 12.0 &&
              sc.audio_shift == 6.0 && !sc.renoise);
  H3::Config cfg;
  ASSERT_TRUE(H3::config_from_json(base, cfg, &cerr));
  ASSERT_TRUE(cfg.pruned());
  {
    // The DWD head, as vae-decode will read it.
    MetalMiniMaxH3FastVae::Config fc;
    std::string ferr;
    const bool head = MetalMiniMaxH3FastVae::config_from_dwd(file, &fc,
                                                             &ferr);
    std::printf("  DWD head: %s %s\n", head ? "read" : "REFUSED",
                ferr.c_str());
    EXPECT_TRUE(head);
  }
  using Spec = H3::LoraSpec;
  // The AdaLN patch scratch pruned_mod_ writes a block's overwrite into
  // (f32 [D * 9]), booked beside the slot's own buffers.
  const std::size_t kPatch =
      (std::size_t)std::max(cfg.adaln_out(), 2 * cfg.hidden) * 9 * 4;
  {
    // Whole: the streamed DiT (its trunk read, no block), the adapter
    // bound -- 46 blocks' three LoRA modules, every overwrite placed.
    auto m = H3::load(base, mc, cfg, true, {Spec{file, 1.0f}});
    ASSERT_TRUE(m != nullptr);
    if (m != nullptr) {
      const auto fp = H3::lora_footprint(file, cfg.n_layers, &cfg);
      const auto* live = m->sampling_contract();
      std::printf("  whole: %d modules (46 blocks' 3 factors + 117 "
                  "overwrites), %s overwrites, held %zu + the patch "
                  "scratch %zu = booked streamed %zu (whole %zu), contract "
                  "%s, DWD slot %d\n", m->lora_modules(0),
                  m->lora_overwrites() ? "with" : "NO", m->lora_bytes(),
                  kPatch, fp.streamed, fp.whole,
                  live != nullptr ? live->release.c_str() : "none",
                  m->dwd_slot());
      EXPECT_TRUE(m->lora_modules(0) == 46 * 3 + 117 &&
                  m->lora_overwrites() && live != nullptr &&
                  live->split == 2 && m->dwd_slot() == 0);
      EXPECT_TRUE(m->lora_bytes() + kPatch == fp.streamed &&
                  fp.streamed <= fp.whole);
    }
  }
  // Cut: block 0 as shipped, block 46 on block 1; the final layer's and
  // the head's modulation kept, the pixel refiner left out (not the DiT's).
  const fs::path cut = tmp_("cut.safetensors");
  const fs::path twin = tmp_("cut_twin.safetensors");
  auto keep = [](const std::string& nm) -> std::string {
    if (nm.compare(0, 18, "dwd_pixel_refiner.") == 0) { return ""; }
    const int L = block_of_(nm);
    if (L < 0 || L == 0) { return nm; }
    if (L != 46) { return ""; }
    return "blocks.1." + nm.substr(std::string("blocks.46.").size());
  };
  ASSERT_TRUE(copy_st_(file, cut, keep));
  {
    auto w = MetalLlamaWeights::open(cut.string());
    ASSERT_TRUE(w.has_value());
    if (!w) { return; }
    std::vector<T> extra;
    for (const char* p : {"attn.out_proj", "mlp.fc1", "mlp.fc2"}) {
      const std::string nm = std::string("blocks.1.") + p + ".weight";
      const auto* ti = w->info(nm);
      ASSERT_TRUE(ti != nullptr && ti->dtype == "I8" && ti->shape.size() == 2);
      if (ti == nullptr) { return; }
      T t{nm, "BF16", {(std::int64_t)ti->shape[0], (std::int64_t)ti->shape[1]},
          {}};
      const std::size_t n = (std::size_t)ti->shape[0] * ti->shape[1];
      t.bytes.resize(n * 2);
      std::string derr;
      ASSERT_TRUE(fp8::decode_tensor_bf16(
          *w, nm, reinterpret_cast<std::uint16_t*>(t.bytes.data()), n,
          &derr));
      extra.push_back(std::move(t));
    }
    auto drop_aux = [&](const std::string& nm) -> std::string {
      const std::string k = keep(nm);
      if (k.compare(0, 9, "blocks.1.") == 0 &&
          (k.find(".weight_scale") != std::string::npos ||
           k.find(".comfy_quant") != std::string::npos)) {
        return "";
      }
      return k;
    };
    ASSERT_TRUE(copy_st_(file, twin, drop_aux, extra));
  }
  cfg.n_layers = 2;
  const int latf = 2, lath = 8, latw = 8, naud = 8, ntext = 8;
  h3::PackedLayout L;
  const std::vector<int> tags((std::size_t)ntext, h3::kTextTag);
  ASSERT_TRUE(h3::build_packed_sequence(tags, latf, lath, latw, naud,
                                        cfg.patch_h, cfg.patch_w,
                                        h3::kAudioChannels, {}, &L));
  auto ramp = [](std::size_t n, float k, float a) {
    std::vector<float> v(n);
    for (std::size_t i = 0; i < n; ++i) { v[i] = a * std::sin(i * k); }
    return v;
  };
  const metal_compute::SharedBuffer vb = bf16_buf_(
      mc, ramp(L.video_indices.size() * cfg.video_patch_elems(), 0.017f,
               0.5f));
  const metal_compute::SharedBuffer ab = bf16_buf_(
      mc, ramp(L.audio_indices.size() * cfg.audio_channels, 0.031f, 0.5f));
  const metal_compute::SharedBuffer tb =
      bf16_buf_(mc, ramp((std::size_t)ntext * cfg.text_dim, 0.005f, 0.5f));
  std::vector<float> uniq;
  std::vector<int> ridx;
  h3::build_row_timesteps(L, 0.6f, 0.45f, 0.999f, &uniq, &ridx);
  struct Out {
    std::vector<float> v, a;
    bool loaded = false;
    int modules = 0;
    std::size_t held = 0;
  };
  auto run = [&](const std::vector<Spec>& lo, float live,
                 const std::string& dit) -> Out {
    Out o;
    std::unique_ptr<H3> m;
    try {
      m = H3::load(dit, mc, cfg, false, lo);
    } catch (const std::exception& e) {
      std::printf("  refused: %s\n", e.what());
    }
    if (m == nullptr) { return o; }
    o.loaded = true;
    o.modules = lo.empty() ? 0 : m->lora_modules(0);
    o.held = m->lora_bytes();
    if (live >= 0.0f) { m->set_lora_scale(0, live); }
    m->set_gemm_route(H3::GemmRoute::kSteelBm32);
    H3::Step st;
    st.video = &vb;
    st.audio = &ab;
    st.text = &tb;
    st.layout = &L;
    st.timesteps = &uniq;
    st.row_timestep_index = &ridx;
    std::string ferr;
    const H3::Velocity out = m->forward(st, &ferr);
    if (out.empty()) {
      std::printf("  forward: %s\n", ferr.c_str());
      return o;
    }
    const auto* p = static_cast<const std::uint16_t*>(out.video.contents());
    for (std::size_t i = 0; i < out.video.byte_size() / 2; ++i) {
      o.v.push_back(from_bf16_(p[i]));
    }
    const auto* q = static_cast<const std::uint16_t*>(out.audio.contents());
    for (std::size_t i = 0; i < out.audio.byte_size() / 2; ++i) {
      o.a.push_back(from_bf16_(q[i]));
    }
    return o;
  };
  const Out b0 = run({}, -1.0f, base);
  const Out q1 = run({Spec{cut.string(), 1.0f}}, -1.0f, base);
  const Out t1 = run({Spec{twin.string(), 1.0f}}, -1.0f, base);
  const Out q0 = run({Spec{cut.string(), 1.0f}}, 0.0f, base);
  ASSERT_TRUE(b0.loaded && q1.loaded && t1.loaded && q0.loaded &&
              !b0.v.empty());
  const auto fp = H3::lora_footprint(cut.string(), 2, &cfg);
  const double moved = rel_l2_(q1.v, b0.v);
  const bool twin_same = q1.v == t1.v && q1.a == t1.a;
  const bool off_same = q0.v == b0.v && q0.a == b0.a;
  std::printf("  cut: %d modules (3 factors + 12 overwrites), the int8 "
              "block %s its decoded twin, strength 0 %s the base, 1 moves "
              "it %.3e (audio %.3e); held %zu + patch, booked %zu\n",
              q1.modules,
              twin_same ? "IS" : "is NOT", off_same ? "IS" : "is NOT",
              moved, rel_l2_(q1.a, b0.a), q1.held, fp.whole);
  EXPECT_TRUE(q1.modules == 3 + 12);
  EXPECT_TRUE(twin_same);
  EXPECT_TRUE(off_same);
  EXPECT_TRUE(moved > 1e-3);
  EXPECT_TRUE(q1.held + kPatch == fp.whole);
  std::error_code ec;
  fs::remove(twin, ec);

  // AND THE BASE'S OWN READING OF THE SAME BYTES. The twin goes through
  // the binder as the file does, so an order the binder gets wrong (fc1's
  // halves: [gate; value] in these names, NOT swapped as diffusers'
  // spelling is) reads the same in both. The loader reading ComfyUI's
  // names is the definition: a base cut whose block 1 carries block 46's
  // out / fc1 / fc2 as the base stores its own (int8 codes, row scale,
  // record -- both files store them alike), under the adapter without
  // those three, is the base + the adapter's overwrites, bit for bit.
  const fs::path pbase = tmp_("patched_base.safetensors");
  const fs::path cut3 = tmp_("cut_without_projections.safetensors");
  auto proj1 = [](const std::string& nm) {
    for (const char* p : {"attn.out_proj.", "mlp.fc1.", "mlp.fc2."}) {
      for (const char* x : {"weight", "weight_scale", "comfy_quant"}) {
        if (nm == std::string("blocks.1.") + p + x) { return true; }
      }
    }
    return false;
  };
  std::vector<T> put;
  ASSERT_TRUE(read_st_(file, [&](const std::string& nm) -> std::string {
    if (block_of_(nm) != 46) { return ""; }
    const std::string r =
        "blocks.1." + nm.substr(std::string("blocks.46.").size());
    return proj1(r) ? r : "";
  }, &put));
  ASSERT_TRUE(put.size() == 9);
  ASSERT_TRUE(copy_st_(base, pbase, [](const std::string& nm) {
    const int L = block_of_(nm);
    return L <= 1 ? nm : std::string();
  }, put));
  put.clear();
  ASSERT_TRUE(copy_st_(file, cut3, [&](const std::string& nm) {
    const std::string k = keep(nm);
    return proj1(k) ? std::string() : k;
  }));
  const Out p1 = run({Spec{cut3.string(), 1.0f}}, -1.0f, pbase.string());
  ASSERT_TRUE(p1.loaded && !p1.v.empty());
  const bool base_same = p1.v == q1.v && p1.a == q1.a;
  std::printf("  the base read with block 46's projections %s the adapter's "
              "overwrites (%.3e / audio %.3e apart)\n",
              base_same ? "IS" : "is NOT", rel_l2_(p1.v, q1.v),
              rel_l2_(p1.a, q1.a));
  EXPECT_TRUE(base_same);
  fs::remove(cut, ec);
  fs::remove(pbase, ec);
  fs::remove(cut3, ec);
}

namespace {

// The release's loop restated on the DiT: each step's rows at their own
// timesteps (video 1 - sigma_v, audio 1 - sigma_a, the audio's sigmas
// ComfyUI's time_shift_sigma of the video's), the velocities read back,
// both stepped by the update the stage names: the draft by Euler on both
// clocks, the refine by its plain Euler on the video's as-run sigmas and
// Euler on the audio's.
bool
restated_(MetalCompute* mc, H3& m, const h3::PackedLayout& L,
          const metal_compute::SharedBuffer& text,
          const std::vector<double>& sig, bool refine,
          std::vector<float>* vid, std::vector<float>* aud)
{
  const auto& c = m.config();
  const int PE = c.video_patch_elems(), AC = c.audio_channels;
  const std::size_t vrows = L.video_indices.size();
  const std::size_t arows = L.audio_indices.size();
  MiniMaxH3Scheduler sv(12.0), sa(6.0);
  if (refine ? !sv.set_sigmas_as_run(sig)
             : !sv.set_sigmas_mapped(sig, 12.0)) {
    return false;
  }
  if (!sa.set_sigmas_mapped(sig, 12.0)) { return false; }
  metal_compute::SharedBuffer vb = mc->make_shared_buffer(vrows * PE * 2);
  metal_compute::SharedBuffer ab = mc->make_shared_buffer(arows * AC * 2);
  if (vb.empty() || ab.empty()) { return false; }
  for (int i = 0; i < sv.num_inference_steps(); ++i) {
    std::vector<float> ut;
    std::vector<int> idx;
    h3::build_row_timesteps(L, sv.timesteps()[(std::size_t)i],
                            sa.timesteps()[(std::size_t)i], 0.999f, &ut,
                            &idx, 1.0f);
    auto* vd = static_cast<std::uint16_t*>(vb.contents());
    for (std::size_t k = 0; k < vrows * PE; ++k) {
      vd[k] = to_bf16_((*vid)[k]);
    }
    auto* ad = static_cast<std::uint16_t*>(ab.contents());
    for (std::size_t k = 0; k < arows * AC; ++k) {
      ad[k] = to_bf16_((*aud)[k]);
    }
    H3::Step st;
    st.video = &vb;
    st.audio = &ab;
    st.text = &text;
    st.layout = &L;
    st.timesteps = &ut;
    st.row_timestep_index = &idx;
    std::string ferr;
    const auto v = m.forward(st, &ferr);
    if (v.empty()) {
      std::printf("  forward: %s\n", ferr.c_str());
      return false;
    }
    std::vector<float> gv(vrows * PE), ga(arows * AC);
    const auto* g = static_cast<const std::uint16_t*>(v.video.contents());
    for (std::size_t k = 0; k < gv.size(); ++k) { gv[k] = from_bf16_(g[k]); }
    const auto* h = static_cast<const std::uint16_t*>(v.audio.contents());
    for (std::size_t k = 0; k < ga.size(); ++k) { ga[k] = from_bf16_(h[k]); }
    const bool ok =
        (refine ? sv.step_plain(gv.data(), i, vid->data(), gv.size())
                : sv.step(gv.data(), i, vid->data(), gv.size())) &&
        sa.step(ga.data(), i, aud->data(), ga.size());
    if (!ok) { return false; }
  }
  return true;
}

}  // namespace

// THE TWO STAGES through denoise(), on two real blocks under the cut
// release (block 0 as shipped, block 46's int8 ConvRot on block 1): the
// draft -- the adapter's contract live, the draft's sigmas given -- and
// the refine of that clip -- the refine's sigmas, its soundtrack stepped
// (refine_audio) where Open-H3-Regenerate holds a silence -- are each the
// loop restated above to the BIT: the right grid on each clock, every
// row at its own timestep, both modalities stepped. A refine with the
// soundtrack held reads another clip (the audio rows ride at 1 there).
//
// Env: VPIPE_DWD_ULTRAFRAME + VPIPE_DWD_ULTRAFRAME_BASE.
TEST(dwd_ultraframe, the_two_stages_run_as_restated)
{
  const std::string file = env_("VPIPE_DWD_ULTRAFRAME");
  const std::string base = env_("VPIPE_DWD_ULTRAFRAME_BASE");
  if (file.empty() || base.empty()) {
    std::printf("  SKIP: VPIPE_DWD_ULTRAFRAME / VPIPE_DWD_ULTRAFRAME_BASE "
                "unset\n");
    return;
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  ASSERT_TRUE(mc != nullptr);
  if (mc == nullptr) { return; }
  H3::Config cfg;
  std::string cerr;
  ASSERT_TRUE(H3::config_from_json(base, cfg, &cerr));
  const fs::path cut = tmp_("loop.safetensors");
  ASSERT_TRUE(copy_st_(file, cut, [](const std::string& nm) -> std::string {
    if (nm.compare(0, 18, "dwd_pixel_refiner.") == 0) { return ""; }
    const int L = block_of_(nm);
    if (L < 0 || L == 0) { return nm; }
    if (L != 46) { return ""; }
    return "blocks.1." + nm.substr(std::string("blocks.46.").size());
  }));
  cfg.n_layers = 2;
  const int ntext = 10;
  const std::vector<int> tags((std::size_t)ntext, h3::kTextTag);
  h3::PackedLayout L;
  ASSERT_TRUE(h3::build_packed_sequence(tags, 2, 12, 20, 8, cfg.patch_h,
                                        cfg.patch_w, h3::kAudioChannels, {},
                                        &L));
  const int PE = cfg.video_patch_elems(), AC = cfg.audio_channels;
  auto ramp = [](std::size_t n, float k, float a) {
    std::vector<float> v(n);
    for (std::size_t i = 0; i < n; ++i) { v[i] = a * std::sin(i * k); }
    return v;
  };
  const std::vector<float> vid =
      ramp(L.video_indices.size() * PE, 0.013f, 0.8f);
  const std::vector<float> aud =
      ramp(L.audio_indices.size() * AC, 0.029f, 0.5f);
  const metal_compute::SharedBuffer tb = bf16_buf_(
      mc, ramp((std::size_t)ntext * cfg.text_dim, 0.005f, 0.5f));
  using Spec = H3::LoraSpec;
  ::setenv("VPIPE_H3_NO_FUSED_FF", "1", 1);
  ::setenv("VPIPE_H3_NO_ADALN_BAKE", "1", 1);
  auto m = H3::load(base, mc, cfg, false, {Spec{cut.string(), 1.0f}});
  ASSERT_TRUE(m != nullptr);
  if (m == nullptr) { return; }
  m->set_gemm_route(H3::GemmRoute::kSteelBm32);
  const H3::SamplingContract* sc = m->sampling_contract();
  ASSERT_TRUE(sc != nullptr && sc->split == 2);
  if (sc == nullptr) { return; }
  const auto s1 = H3::two_stage_sigmas(*sc, "", 1, 12.0);
  const auto s2 = H3::two_stage_sigmas(*sc, "", 2, 12.0);
  auto request = [&](std::vector<float>* dv, std::vector<float>* da) {
    DenoiseRequest req;
    req.dit = m.get();
    req.layout = &L;
    req.text = &tb;
    req.video = dv->data();
    req.audio = da->data();
    req.video_shift = 12.0;
    req.audio_shift = 6.0;
    req.condition_timestep = 0.999f;
    req.condition_audio_timestep = 1.0f;
    return req;
  };
  // The draft.
  std::vector<float> dv = vid, da = aud;
  DenoiseRequest r1 = request(&dv, &da);
  r1.video_sigmas = s1;
  r1.num_steps = (int)s1.size() - 1;
  DenoiseReport rep1;
  r1.report = &rep1;
  std::string derr;
  const bool ok1 = denoise(r1, &derr);
  if (!ok1) { std::printf("  draft: %s\n", derr.c_str()); }
  std::vector<float> rv = vid, ra = aud;
  const bool rok1 = restated_(mc, *m, L, tb, s1, false, &rv, &ra);
  // The refine, from the draft's output.
  std::vector<float> ev = dv, ea = da;
  DenoiseRequest r2 = request(&ev, &ea);
  r2.refine_sigmas = s2;
  r2.refine_audio = true;
  r2.num_steps = (int)s2.size() - 1;
  DenoiseReport rep2;
  r2.report = &rep2;
  const bool ok2 = denoise(r2, &derr);
  if (!ok2) { std::printf("  refine: %s\n", derr.c_str()); }
  std::vector<float> fv = dv, fa = da;
  const bool rok2 = restated_(mc, *m, L, tb, s2, true, &fv, &fa);
  // The refine with its soundtrack held (Open-H3-Regenerate's).
  std::vector<float> hv = dv, ha = da;
  DenoiseRequest r3 = request(&hv, &ha);
  r3.refine_sigmas = s2;
  r3.num_steps = (int)s2.size() - 1;
  const bool ok3 = denoise(r3, &derr);
  ::unsetenv("VPIPE_H3_NO_ADALN_BAKE");
  ::unsetenv("VPIPE_H3_NO_FUSED_FF");
  ASSERT_TRUE(ok1 && rok1 && ok2 && rok2 && ok3);
  const bool d_same = dv == rv && da == ra;
  const bool f_same = ev == fv && ea == fa;
  const bool held = ha == da;
  std::printf("  draft: %d forwards on [%.6f %.6f 0], %s the restated "
              "loop; refine: %d forward on [%.6f 0], %s, its soundtrack "
              "moved %.3e (held: %s, the clip %.3e away)\n", rep1.forwards,
              s1[0], s1[1], d_same ? "IS" : "is NOT", rep2.forwards, s2[0],
              f_same ? "IS" : "is NOT", rel_l2_(ea, da),
              held ? "untouched" : "WRITTEN", rel_l2_(hv, ev));
  EXPECT_TRUE(rep1.forwards == 2 && rep2.forwards == 1);
  EXPECT_TRUE(d_same);
  EXPECT_TRUE(f_same);
  EXPECT_TRUE(rel_l2_(ea, da) > 1e-2);
  EXPECT_TRUE(held && rel_l2_(hv, ev) > 1e-4);
  std::error_code ec;
  fs::remove(cut, ec);
}

// A SPLIT STACK IS THE UNSPLIT ONE. DWD UltraFrame on the two ranks of a
// split DiT (generate-video's `tensor_parallel`): the cut release over two
// real blocks (block 46's int8 ConvRot overwrites on block 1, the final
// layer's and the head's modulation kept; one tensor of the pixel head
// marks the slot DWD), each rank its share of the heads and feed-forward
// rows. The draft, then the refine with its soundtrack stepped and the
// DWD features asked -- through denoise(), a channel a stage, as
// generate-video opens one a clip -- come out of the two ranks the same
// to the BIT, and from the unsplit model's within what splitting the base
// alone costs (the bf16 rounding of two partial sums in place of one).
// Each rank holds what lora_footprint books for its share. On matrix
// cores the int8 Per Token tier too, where a rank runs the overwrites as
// their codes as the whole model does: its share of them cut on the
// rotation's group edges (before, a rank widened them to bf16 and ran
// them on the accurate route). And under the Neural Engine's FFN + QKV
// tier, which holds no int8 layout: a rank's overwrites their bf16 cut,
// half of every block's rows on each rank's ANE.
//
// Env: VPIPE_DWD_ULTRAFRAME + VPIPE_DWD_ULTRAFRAME_BASE.
TEST(dwd_ultraframe, a_split_stack_is_the_unsplit_one)
{
  const std::string file = env_("VPIPE_DWD_ULTRAFRAME");
  const std::string base = env_("VPIPE_DWD_ULTRAFRAME_BASE");
  if (file.empty() || base.empty()) {
    std::printf("  SKIP: VPIPE_DWD_ULTRAFRAME / VPIPE_DWD_ULTRAFRAME_BASE "
                "unset\n");
    return;
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  ASSERT_TRUE(mc != nullptr);
  if (mc == nullptr) { return; }
  H3::Config cfg;
  std::string cerr;
  ASSERT_TRUE(H3::config_from_json(base, cfg, &cerr));
  const fs::path cut = tmp_("split.safetensors");
  ASSERT_TRUE(copy_st_(file, cut, [](const std::string& nm) -> std::string {
    if (nm == "dwd_pixel_refiner.first_frame_proj_out.bias") { return nm; }
    if (nm.compare(0, 18, "dwd_pixel_refiner.") == 0) { return ""; }
    const int L = block_of_(nm);
    if (L < 0 || L == 0) { return nm; }
    if (L != 46) { return ""; }
    return "blocks.1." + nm.substr(std::string("blocks.46.").size());
  }));
  cfg.n_layers = 2;
  cfg.autotune = false;
  // Past the int8 route's 1,024-row floor: 4 x 16 x 32 video rows.
  const int ntext = 12;
  const std::vector<int> tags((std::size_t)ntext, h3::kTextTag);
  h3::PackedLayout L;
  ASSERT_TRUE(h3::build_packed_sequence(tags, 4, 32, 64, 16, cfg.patch_h,
                                        cfg.patch_w, h3::kAudioChannels, {},
                                        &L));
  const int PE = cfg.video_patch_elems(), AC = cfg.audio_channels;
  auto ramp = [](std::size_t n, float k, float a) {
    std::vector<float> v(n);
    for (std::size_t i = 0; i < n; ++i) { v[i] = a * std::sin(i * k); }
    return v;
  };
  const std::vector<float> vid =
      ramp(L.video_indices.size() * PE, 0.013f, 0.8f);
  const std::vector<float> aud =
      ramp(L.audio_indices.size() * AC, 0.029f, 0.5f);
  const metal_compute::SharedBuffer tb = bf16_buf_(
      mc, ramp((std::size_t)ntext * cfg.text_dim, 0.005f, 0.5f));
  // The shares: half the heads and half the feed-forward rows, each cut
  // on ConvRot's group edges (256 columns), as a split int8 DiT must be.
  int h = cfg.n_heads / 2;
  while (h > 1 && (h * cfg.head_dim) % 256 != 0) { --h; }
  const int f = cfg.ffn / 2 / 256 * 256;
  ASSERT_TRUE(h > 0 && f > 0);
  auto share = [&](int r) {
    TpShare s;
    s.rank = r;
    s.ranks = 2;
    s.n_heads = cfg.n_heads;
    s.n_ffn = cfg.ffn;
    s.head0 = r == 0 ? 0 : h;
    s.head1 = r == 0 ? h : cfg.n_heads;
    s.ffn0 = r == 0 ? 0 : f;
    s.ffn1 = r == 0 ? f : cfg.ffn;
    return s;
  };
  std::printf("  %zu video rows, %d in all; rank 0 heads [0, %d) ffn [0, "
              "%d) of %d / %d\n", L.video_indices.size(), L.seq_len, h, f,
              cfg.n_heads, cfg.ffn);
  using Spec = H3::LoraSpec;
  // STREAMED, every model: a preload maps the whole 21 GB file, which the
  // GPU then holds wired -- once a model, so two ranks at once wired ~42
  // GB of a 64 GB box. Streamed blocks are read into buffers of their
  // own (the same bits).
  const bool kStream = true;
  const std::size_t kPatch =
      (std::size_t)std::max(cfg.adaln_out(), 2 * cfg.hidden) * 9 * 4;
  // The draft's and the refine's sigmas, off the adapter's contract.
  std::vector<double> s1, s2;
  {
    auto m = H3::load(base, mc, cfg, kStream, {Spec{cut.string(), 1.0f}});
    ASSERT_TRUE(m != nullptr);
    if (m == nullptr) { return; }
    const H3::SamplingContract* sc = m->sampling_contract();
    ASSERT_TRUE(sc != nullptr && sc->split == 2 && m->dwd_slot() == 0);
    if (sc == nullptr) { return; }
    s1 = H3::two_stage_sigmas(*sc, "", 1, 12.0);
    s2 = H3::two_stage_sigmas(*sc, "", 2, 12.0);
  }
  const int st1 = (int)s1.size() - 1, st2 = (int)s2.size() - 1;
  struct Run {
    std::vector<float> dv, da, ev, ea, feat;
    std::uint64_t native = 0, exchanges = 0;
    std::int64_t ane_rows = 0, ane_qkv_rows = 0;
    std::size_t ane_held = 0, ane_booked = 0;
    int out_of_step = 0;
    std::size_t held = 0;
    bool ok = false;
  };
  // One stage on `m`: 0 the draft, 1 the refine of the draft `in`.
  auto stage = [&](H3& m, int which, bool dwd, Run* o) {
    std::vector<float> v = which == 0 ? vid : o->dv;
    std::vector<float> a = which == 0 ? aud : o->da;
    DenoiseRequest req;
    req.dit = &m;
    req.layout = &L;
    req.text = &tb;
    req.video = v.data();
    req.audio = a.data();
    req.video_shift = 12.0;
    req.audio_shift = 6.0;
    req.condition_timestep = 0.999f;
    req.condition_audio_timestep = 1.0f;
    req.seed = 7;
    metal_compute::SharedBuffer feat;
    if (which == 0) {
      req.video_sigmas = s1;
      req.num_steps = st1;
    } else {
      // As generate-video's refine asks: its steps after the draft's.
      req.refine_sigmas = s2;
      req.refine_audio = true;
      req.num_steps = st2;
      req.schedule_step0 = st1;
      req.schedule_steps = st1 + st2;
      if (dwd) { req.dwd_features = &feat; }
    }
    std::string derr;
    if (!denoise(req, &derr)) {
      std::printf("  %s: %s\n", which == 0 ? "draft" : "refine",
                  derr.c_str());
      return false;
    }
    if (which == 0) {
      o->dv = std::move(v);
      o->da = std::move(a);
    } else {
      o->ev = std::move(v);
      o->ea = std::move(a);
      if (dwd) {
        if (feat.empty()) { return false; }
        const auto* p = static_cast<const std::uint16_t*>(feat.contents());
        for (std::size_t i = 0; i < feat.byte_size() / 2; ++i) {
          o->feat.push_back(from_bf16_(p[i]));
        }
      }
    }
    return true;
  };
  auto whole = [&](const H3::Config& c, const std::vector<Spec>& lo) {
    Run o;
    auto m = H3::load(base, mc, c, kStream, lo);
    if (m == nullptr) { return o; }
    o.ok = stage(*m, 0, !lo.empty(), &o) && stage(*m, 1, !lo.empty(), &o);
    o.native = m->convrot_native_gemms();
    o.ane_rows = m->ane_rows_run();
    o.ane_qkv_rows = m->ane_rows_run(true);
    o.held = m->lora_bytes();
    return o;
  };
  struct Split {
    Run r[2];
    TpShare tp[2];
    bool ok = false;
  };
  auto split = [&](const H3::Config& c, const std::vector<Spec>& lo) {
    Split sp;
    std::unique_ptr<H3> m[2];
    for (int r = 0; r < 2; ++r) {
      H3::Config rc = c;
      rc.tp = share(r);
      sp.tp[r] = rc.tp;
      try {
        m[r] = H3::load(base, mc, rc, kStream, lo);
      } catch (const std::exception& e) {
        std::printf("  rank %d refused: %s\n", r, e.what());
      }
      if (m[r] == nullptr) { return sp; }
      sp.r[r].held = m[r]->lora_bytes();
    }
    // A channel a stage, as generate-video opens one a clip.
    bool ok[2] = {true, true};
    for (int which = 0; which < 2; ++which) {
      auto link = std::make_shared<PairLink>();
      std::shared_ptr<PairChannel> ch[2];
      for (int r = 0; r < 2; ++r) {
        ch[r] = std::make_shared<PairChannel>(link, r);
        std::string berr;
        if (!m[r]->begin_tp_generation(ch[r], &berr)) {
          std::printf("  begin: %s\n", berr.c_str());
          return sp;
        }
      }
      auto go = [&](int r) {
        ok[r] = ok[r] && stage(*m[r], which, !lo.empty(), &sp.r[r]);
      };
      std::thread t1([&]() { go(1); });
      go(0);
      t1.join();
      for (int r = 0; r < 2; ++r) {
        m[r]->end_tp_generation();
        sp.r[r].exchanges += ch[r]->exchanges.load();
        sp.r[r].out_of_step += ch[r]->out_of_step.load();
      }
    }
    for (int r = 0; r < 2; ++r) {
      sp.r[r].native = m[r]->convrot_native_gemms();
      sp.r[r].ane_rows = m[r]->ane_rows_run();
      sp.r[r].ane_qkv_rows = m[r]->ane_rows_run(true);
      // What generate-video's CoreML claim books a rank: its share's
      // modules at the configured chunk (h3_ane_bytes_).
      H3::Config rc = c;
      rc.tp = sp.tp[r];
      sp.r[r].ane_held = m[r]->ane_held_bytes();
      sp.r[r].ane_booked = H3::ane_runtime_bytes(rc, L.seq_len);
    }
    sp.ok = ok[0] && ok[1];
    return sp;
  };
  auto cat = [](const Run& o) {
    std::vector<float> v = o.dv;
    for (const auto* x : {&o.da, &o.ev, &o.ea}) {
      v.insert(v.end(), x->begin(), x->end());
    }
    return v;
  };
  const bool mx = mc->supports_matrix_cores();
  // The Neural Engine's tier holds no int8 layout (h3_i8_layout_): a rank
  // there keeps its overwrites as their bf16 cut, which the ANE stages
  // with its share of the base's codes widened. Half the rows pinned to
  // it, past a module's chunk.
  struct Arm { const char* name; int tier; bool ane; };
  for (const Arm arm : {Arm{"no int8", -1, false},
                        Arm{"i8 token", 2, false},
                        Arm{"ANE ffn + qkv", -1, true}}) {
    const char* name = arm.name;
    const int tier = arm.tier;
    if (tier >= 0 && !mx) {
      std::printf("  %s: SKIP (no matrix cores)\n", name);
      continue;
    }
    H3::Config c = cfg;
    c.i8_gemm = tier >= 0;
    c.i8_tier = std::max(0, tier);
    c.ane_ffn = c.ane_qkv = arm.ane;
    c.ane_rows = arm.ane ? 0.5f : 0.0f;
    const Run wb = whole(c, {});
    const Run wa = whole(c, {Spec{cut.string(), 1.0f}});
    const Split sb = split(c, {});
    const Split sa = split(c, {Spec{cut.string(), 1.0f}});
    ASSERT_TRUE(wb.ok && wa.ok && sb.ok && sa.ok);
    if (!wb.ok || !wa.ok || !sb.ok || !sa.ok) { continue; }
    const bool same = cat(sa.r[0]) == cat(sa.r[1]) &&
                      sa.r[0].feat == sa.r[1].feat;
    const double moved = rel_l2_(cat(wa), cat(wb));
    const double base_cost = rel_l2_(cat(sb.r[0]), cat(wb));
    const double cost = rel_l2_(cat(sa.r[0]), cat(wa));
    const double fcost = rel_l2_(sa.r[0].feat, wa.feat);
    std::printf("  %s: the ranks %s; split %.3e from the unsplit model "
                "(features %.3e; the base's own split %.3e, the adapter "
                "moves it %.3e); %llu + %llu exchanges, %d out of step; "
                "ConvRot GEMMs as stored, whole %llu / ranks %llu %llu; "
                "the refine's soundtrack moved %.3e\n",
                name, same ? "IDENTICAL" : "DIFFER", cost, fcost, base_cost,
                moved, (unsigned long long)sa.r[0].exchanges,
                (unsigned long long)sa.r[1].exchanges,
                sa.r[0].out_of_step + sa.r[1].out_of_step,
                (unsigned long long)wa.native,
                (unsigned long long)sa.r[0].native,
                (unsigned long long)sa.r[1].native,
                rel_l2_(sa.r[0].ea, sa.r[0].da));
    EXPECT_TRUE(same);
    EXPECT_TRUE(!wa.feat.empty() && sa.r[0].feat.size() == wa.feat.size());
    EXPECT_TRUE(moved > 1e-2);
    EXPECT_TRUE(cost < 2.0 * base_cost + 2e-3 && cost < moved / 10);
    EXPECT_TRUE(fcost < 2.0 * base_cost + 5e-3);
    EXPECT_TRUE(rel_l2_(sa.r[0].ea, sa.r[0].da) > 1e-2);
    if (arm.ane) {
      // The feed-forward's share is pinned, so every rank runs it in its
      // bands (the unsplit model's 2,092 rows are under one 2048-row
      // chunk at half, so it keeps the GPU); the qkv's balances itself
      // (VPIPE_H3_ANE_QKV_ROWS pins it) and may settle on the GPU, so it
      // is reported, not required.
      std::printf("  %s: ANE feed-forward rows whole %lld / ranks %lld "
                  "%lld; qkv rows whole %lld / ranks %lld %lld\n", name,
                  (long long)wa.ane_rows, (long long)sa.r[0].ane_rows,
                  (long long)sa.r[1].ane_rows, (long long)wa.ane_qkv_rows,
                  (long long)sa.r[0].ane_qkv_rows,
                  (long long)sa.r[1].ane_qkv_rows);
      EXPECT_TRUE(sa.r[0].ane_rows > 0 && sa.r[1].ane_rows > 0);
      for (int r = 0; r < 2; ++r) {
        std::printf("  %s: rank %d's ANE modules hold %.1f MB, claimed "
                    "%.1f\n", name, r, sa.r[r].ane_held / 1048576.0,
                    sa.r[r].ane_booked / 1048576.0);
        EXPECT_TRUE(sa.r[r].ane_held > 0 &&
                    sa.r[r].ane_held <= sa.r[r].ane_booked);
      }
    }
    for (int r = 0; r < 2; ++r) {
      EXPECT_TRUE(sa.r[r].exchanges > 0 && sa.r[r].out_of_step == 0);
      // The overwrites run as the whole model runs them.
      EXPECT_TRUE(sa.r[r].native == wa.native);
      const auto fp = H3::lora_footprint(cut.string(), 2, &c, &sa.tp[r], mc);
      std::printf("  %s: rank %d holds %zu + patch %zu, booked %zu\n",
                  name, r, sa.r[r].held, kPatch, fp.whole);
      EXPECT_TRUE(sa.r[r].held + kPatch == fp.whole);
    }
    if (tier >= 2) {
      // Block 0's four projections and block 1's q|k|v (the base's), its
      // out / fc1 / fc2 (the overwrites), every forward of the three.
      EXPECT_TRUE(wa.native == 3 * 8);
    }
  }
  std::error_code ec;
  fs::remove(cut, ec);
}

// A host asks a peer for the split before handing it an UltraFrame rank;
// listed after the feature before it (the list only grows at its end).
// A RANK READS ITS OVERWRITES ONE AT A TIME. Off the int8 layout a rank
// widens each projection overwrite to bf16 and keeps its share; reading
// all twelve of the release (blocks 46-49's out, fc1, fc2) before cutting
// any held 2,058 MiB whole where a half share books 1,029 -- a load
// transient no plan saw. Cut as each is read, the load rises past what
// the adapter books by at most ONE tensor's read and widening.
TEST(dwd_ultraframe, a_rank_reads_its_overwrites_one_at_a_time)
{
  const std::string file = env_("VPIPE_DWD_ULTRAFRAME");
  const std::string base = env_("VPIPE_DWD_ULTRAFRAME_BASE");
  if (file.empty() || base.empty()) {
    std::printf("  SKIP: VPIPE_DWD_ULTRAFRAME / VPIPE_DWD_ULTRAFRAME_BASE "
                "unset\n");
    return;
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  ASSERT_TRUE(mc != nullptr);
  if (mc == nullptr) { return; }
  H3::Config cfg;
  std::string cerr;
  ASSERT_TRUE(H3::config_from_json(base, cfg, &cerr));
  // Blocks 46-49, every overwrite the release has, as a 4-block DiT.
  const fs::path cut = tmp_("overwrites.safetensors");
  ASSERT_TRUE(copy_st_(file, cut, [](const std::string& nm) -> std::string {
    if (nm == "dwd_pixel_refiner.first_frame_proj_out.bias") { return nm; }
    if (nm.compare(0, 18, "dwd_pixel_refiner.") == 0) { return ""; }
    const int L = block_of_(nm);
    if (L < 0) { return nm; }
    if (L < 46) { return ""; }
    const std::string pre = "blocks." + std::to_string(L) + ".";
    return "blocks." + std::to_string(L - 46) + "." +
           nm.substr(pre.size());
  }));
  cfg.n_layers = 4;
  cfg.autotune = false;
  cfg.i8_gemm = false;   // the bf16 cut, on every GPU
  int h = cfg.n_heads / 2;
  while (h > 1 && (h * cfg.head_dim) % 256 != 0) { --h; }
  const int f = cfg.ffn / 2 / 256 * 256;
  TpShare tp;
  tp.rank = 0;
  tp.ranks = 2;
  tp.n_heads = cfg.n_heads;
  tp.n_ffn = cfg.ffn;
  tp.head0 = 0;
  tp.head1 = h;
  tp.ffn0 = 0;
  tp.ffn1 = f;
  H3::Config rc = cfg;
  rc.tp = tp;
  auto peak_of = [&](const std::vector<H3::LoraSpec>& lo,
                     std::size_t* held) {
    const std::size_t start = mc->memory_budget_settled().allocated;
    std::atomic<std::size_t> peak{start};
    std::atomic<bool> done{false};
    std::thread sampler([&] {
      while (!done.load()) {
        const std::size_t a = mc->memory_budget().allocated;
        if (a > peak.load()) { peak.store(a); }
        std::this_thread::sleep_for(std::chrono::microseconds(200));
      }
    });
    {
      auto m = H3::load(base, mc, rc, true, lo);
      if (m != nullptr && held != nullptr) { *held = m->lora_bytes(); }
      const std::size_t a = mc->memory_budget().allocated;
      if (a > peak.load()) { peak.store(a); }
    }
    done.store(true);
    sampler.join();
    return peak.load() > start ? peak.load() - start : 0;
  };
  std::size_t held = 0;
  const std::size_t bare = peak_of({}, nullptr);
  const std::size_t with = peak_of({H3::LoraSpec{cut.string(), 1.0f}},
                                   &held);
  const std::size_t booked =
      H3::lora_footprint(cut.string(), 4, &rc, &tp, mc).whole;
  // One tensor's read and widening: fc1, the widest -- its codes, its
  // bf16 and the rank's cut of it.
  const std::size_t fc1 = (std::size_t)2 * cfg.ffn * cfg.hidden;
  const std::size_t one = fc1 + fc1 * 2 + fc1 * 2 * f / cfg.ffn;
  const std::size_t over = with > bare ? with - bare : 0;
  const double MB = 1048576.0;
  std::printf("  a rank's load: %.1f MB over the bare DiT's peak, the "
              "adapter booking %.1f (held %.1f) and one tensor's read %.1f "
              "MB\n", over / MB, booked / MB, held / MB, one / MB);
  EXPECT_TRUE(held > 0 && held <= booked);
  EXPECT_TRUE(over <= booked + one + ((std::size_t)32 << 20));
}

TEST(dwd_ultraframe, the_split_feature_is_listed)
{
  EXPECT_TRUE(std::string_view(
                  VPIPE_FEATURE_TENSOR_PARALLEL_DWD_ULTRAFRAME) ==
              "tensor-parallel-dwd-ultraframe/1");
  EXPECT_TRUE(host_has_feature("tensor-parallel-dwd-ultraframe/1"));
  const auto fs = host_features();
  int at = -1, before = -1;
  for (std::size_t i = 0; i < fs.size(); ++i) {
    if (fs[i] == VPIPE_FEATURE_TENSOR_PARALLEL_DWD_ULTRAFRAME) {
      at = (int)i;
    }
    if (fs[i] == VPIPE_FEATURE_MINIMAX_H3_KEYFRAMES_WITH_REFERENCES) {
      before = (int)i;
    }
  }
  EXPECT_TRUE(before >= 0 && at == before + 1);
  // ...and its draft enlarged in pixel space (`dwd_output`, `defer_load`,
  // `refine_start_sigma` under the contract).
  EXPECT_TRUE(std::string_view(VPIPE_FEATURE_MINIMAX_H3_PIXEL_UPSCALE) ==
              "minimax-h3-pixel-upscale/1");
  EXPECT_TRUE(host_has_feature("minimax-h3-pixel-upscale/1"));
  EXPECT_TRUE(std::string_view(VPIPE_FEATURE_MINIMAX_H3_SECOND_PASS) ==
              "minimax-h3-second-pass/1");
  EXPECT_TRUE(host_has_feature("minimax-h3-second-pass/1"));
  EXPECT_TRUE(std::string_view(VPIPE_FEATURE_MINIMAX_H3_SECOND_PASS_GRID) ==
              "minimax-h3-second-pass-grid/1");
  EXPECT_TRUE(host_has_feature("minimax-h3-second-pass-grid/1"));
  // ...and Spark-Attn on its generate-video.
  EXPECT_TRUE(std::string_view(VPIPE_FEATURE_MINIMAX_H3_SPARK_ATTN) ==
              "minimax-h3-spark-attn/1");
  EXPECT_TRUE(host_has_feature("minimax-h3-spark-attn/1"));
}

// The two stages' PLAN, configs only. The draft decodes nothing: no VAE
// decode arena, no soundtrack decode, no DWD head asked of vae-decode,
// its latent alive only to the refine's denoise. The refine (init_latent
// and init_audio_latent wired) asks vae-decode for the head, books the
// features in the latent's place and the soundtrack decode -- it writes
// the draft's -- and claims no audio VAE (it holds no silence). A refine
// handed no soundtrack is an ordinary one: the silence's VAE claimed in
// the denoise, no soundtrack decode.
//   VPIPE_MINIMAX_H3_TEST_MODEL_PATH (the repository root or a
//   partition beside Ref2VA/), VPIPE_DWD_ULTRAFRAME_BASE,
//   VPIPE_DWD_ULTRAFRAME
TEST(dwd_ultraframe, the_two_stages_book_what_they_run)
{
  const std::string root = env_("VPIPE_MINIMAX_H3_TEST_MODEL_PATH");
  const std::string base = env_("VPIPE_DWD_ULTRAFRAME_BASE");
  const std::string file = env_("VPIPE_DWD_ULTRAFRAME");
  if (root.empty() || base.empty() || file.empty()) {
    std::printf("  SKIP: VPIPE_MINIMAX_H3_TEST_MODEL_PATH / "
                "VPIPE_DWD_ULTRAFRAME_BASE / VPIPE_DWD_ULTRAFRAME unset\n");
    return;
  }
  // The repository root or one of its partitions, as the H3 suites take
  // it: the Ref2VA partition beside or under it.
  std::error_code ec;
  std::string ref2va;
  for (const fs::path& c : {fs::path(root) / "Ref2VA",
                            fs::path(root).parent_path() / "Ref2VA",
                            fs::path(root)}) {
    if (fs::is_directory(c / "transformer", ec) &&
        c.filename() == "Ref2VA") {
      ref2va = c.string();
      break;
    }
  }
  ASSERT_TRUE(!ref2va.empty());
  if (ref2va.empty()) { return; }
  constexpr unsigned kModelCfgPort = 9;
  const int W = 768, Hpx = 1344, FR = 124;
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
  struct Plan {
    std::string head;
    std::size_t arena = 0, latent = 0, audio_decode = 0, pcm = 0;
    std::string latent_last;
    bool audio_vae = false, adapter = false;
  };
  const std::string adir = MetalMiniMaxH3AudioVae::resolve_vae_dir(ref2va);
  Session sess;
  auto cfg = [&](const std::string& dir) {
    FlexData c = FlexData::make_object();
    c.as_object().insert("hf_dir", FlexData::make_string(dir));
    return c;
  };
  ModelSelectStage src(&sess, "src", std::vector<InEdge>{}, cfg(ref2va));
  auto plan = [&](bool init, bool init_audio, const char* out = nullptr,
                  bool adapted = true) {
    std::vector<InEdge> edges(15, InEdge{nullptr, 0});
    if (init) { edges[11] = InEdge{&src, 0}; }
    if (init_audio) { edges[14] = InEdge{&src, 0}; }
    FlexData c = cfg(ref2va);
    c.as_object().insert("width", FlexData::make_int(W));
    c.as_object().insert("height", FlexData::make_int(Hpx));
    c.as_object().insert("frames", FlexData::make_int(FR));
    c.as_object().insert("fps", FlexData::make_real(24.0));
    c.as_object().insert("dit_dir", FlexData::make_string(base));
    if (out != nullptr) {
      c.as_object().insert("dwd_output", FlexData::make_string(out));
    }
    GenerateVideoStage gen(&sess, "gen",
                           init || init_audio ? edges : std::vector<InEdge>{},
                           c);
    FlexData mc = FlexData::make_object();
    if (adapted) {
      mc.as_object().insert("lora", FlexData::make_string(file));
    }
    gen.apply_constant(kModelCfgPort, mc);
    Plan p;
    p.head = gen.planned_dwd_head();
    const auto cs = gen.declare_resources();
    p.arena = bytes_of(cs, gen.decode_arena_label());
    // The refine's decode is booked apart from the draft's, whose decoder
    // would set it to its own small figure.
    EXPECT_TRUE(gen.decode_arena_label() ==
                (init ? "vae-decode:gen" : "vae-decode"));
    // ...and its decoder revises that one.
    VaeDecodeStage dec(&sess, "dec", std::vector<InEdge>{{&gen, 0}},
                       cfg(ref2va));
    EXPECT_TRUE(dec.arena_label() == gen.decode_arena_label());
    p.latent = bytes_of(cs, "gen-latent");
    p.audio_decode = bytes_of(cs, "gen-audio-decode");
    p.pcm = bytes_of(cs, "gen-pcm");
    for (const ResourceClaim& c : cs) {
      if (c.kind == model_memory::kScratchKind &&
          c.key.compare(0, 11, "gen-latent|") == 0) {
        p.latent_last = c.last_phase;
      }
      if (c.kind == model_memory::kWeightsKind && c.key == adir) {
        p.audio_vae = true;
      }
      if (c.kind == model_memory::kWeightsKind && c.key == file) {
        p.adapter = true;
      }
    }
    return p;
  };
  const Plan d = plan(false, false);
  const Plan r = plan(true, true);
  const Plan s = plan(true, false);
  std::printf("  draft: head '%s', vae-decode arena %zu MB, latent %zu MB "
              "to '%s', soundtrack decode %zu MB, adapter %s\n",
              d.head.c_str(), d.arena >> 20, d.latent >> 20,
              d.latent_last.c_str(), d.audio_decode >> 20,
              d.adapter ? "claimed" : "NOT claimed");
  std::printf("  refine: head %s, arena %zu MB, features %zu MB to '%s', "
              "soundtrack decode %zu MB, audio VAE %s\n",
              r.head.empty() ? "NOT asked" : "asked", r.arena >> 20,
              r.latent >> 20, r.latent_last.c_str(), r.audio_decode >> 20,
              r.audio_vae ? "CLAIMED" : "not claimed");
  std::printf("  refine with no soundtrack: soundtrack decode %zu MB, "
              "audio VAE %s\n", s.audio_decode >> 20,
              s.audio_vae ? "claimed" : "NOT claimed");
  EXPECT_TRUE(d.adapter && r.adapter);
  EXPECT_TRUE(d.head.empty() && d.arena == 0 && d.audio_decode == 0 &&
              d.pcm == 0);
  EXPECT_TRUE(d.latent > 0 && d.latent_last == model_memory::kPhaseDenoise);
  EXPECT_TRUE(!d.audio_vae);
  EXPECT_TRUE(r.head == file && r.arena > 0 && r.latent > 0 &&
              r.latent != d.latent &&
              r.latent_last == model_memory::kPhaseDecode);
  EXPECT_TRUE(r.audio_decode > 0 && r.pcm > 0 && !r.audio_vae);
  EXPECT_TRUE(s.audio_decode == 0 && s.audio_vae);
  // With NO adapter the soundtrack's port alone tells a second pass --
  // its soundtrack decoded, no silence encoded -- from a 2K refine.
  const Plan ps = plan(true, true, nullptr, false);
  const Plan pr = plan(true, false, nullptr, false);
  EXPECT_TRUE(ps.audio_decode == r.audio_decode && ps.pcm > 0 &&
              !ps.audio_vae && ps.head.empty());
  EXPECT_TRUE(pr.audio_decode == 0 && pr.audio_vae);
  // `dwd_output`: a draft asked for as PIXELS (a pixel-space upscaler
  // next) hands the head its features and books that decode, its
  // soundtrack still the refine's; a refine asked for its LATENT hands the
  // VAE one, and no head is asked for.
  const Plan dp = plan(false, false, "pixels");
  const Plan rl = plan(true, true, "latent");
  std::printf("  draft as pixels: head %s, arena %zu MB, features %zu MB to "
              "'%s'; refine as a latent: head '%s', latent %zu MB\n",
              dp.head.empty() ? "NOT asked" : "asked", dp.arena >> 20,
              dp.latent >> 20, dp.latent_last.c_str(), rl.head.c_str(),
              rl.latent >> 20);
  EXPECT_TRUE(dp.head == file && dp.arena == r.arena &&
              dp.latent == r.latent &&
              dp.latent_last == model_memory::kPhaseDecode &&
              dp.audio_decode == 0 && dp.pcm == 0 && !dp.audio_vae);
  EXPECT_TRUE(rl.head.empty() && rl.latent == d.latent &&
              rl.latent_last == model_memory::kPhaseDecode);
  {
    FlexData c = cfg(ref2va);
    c.as_object().insert("dwd_output", FlexData::make_string("frames"));
    GenerateVideoStage bad(&sess, "bad", std::vector<InEdge>{}, c);
    EXPECT_TRUE(!bad.config_error().empty());
  }
}

// THE GPU'S TIERS UNDER THE ADAPTER, on two real blocks at 4,096 video
// rows -- past the int8 tiers' 1,024-row floor, matmul2d's 64 and Sol's
// 16 key blocks -- block 0 as shipped and block 46 (its out / fc1 / fc2
// overwritten whole, as int8 ConvRot) on block 1. Each arm against the
// DEFINITION: the base whose block 1 STORES block 46's projections, read
// as the base reads its own, under the adapter without them. The two
// must be the same to the bit on every tier, which holds only where the
// overwrites take the route the base's blocks take -- on token /
// token_plain the file's codes run as stored (bind_sets_' convrot_
// native), counted alike in both (convrot_native_gemms: 2 blocks x 4).
// Each tier is then held to a gross bar against the dense forward under
// the adapter (rel-L2: 0.05 the int8 tiers and Sage, 0.1 token_plain,
// 0.15 Sol, 0.2 all together -- the H3 tiers' own figures at this
// geometry are 5e-3..4e-2), and must MOVE it, or the arm compared two
// dense runs. (The adapter replaces the heads and output modulation, so
// its velocity is on another scale from the bare 2-block base's: the
// move reads ~1.) The int8
// tiers and Sage need matrix cores (an M4 runs the Sol arms alone).
//
// Env: VPIPE_DWD_ULTRAFRAME + VPIPE_DWD_ULTRAFRAME_BASE.
TEST(dwd_ultraframe, the_tiers_take_the_overwrites)
{
  const std::string file = env_("VPIPE_DWD_ULTRAFRAME");
  const std::string base = env_("VPIPE_DWD_ULTRAFRAME_BASE");
  if (file.empty() || base.empty()) {
    std::printf("  SKIP: VPIPE_DWD_ULTRAFRAME / VPIPE_DWD_ULTRAFRAME_BASE "
                "unset\n");
    return;
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  ASSERT_TRUE(mc != nullptr);
  if (mc == nullptr) { return; }
  H3::Config cfg;
  std::string cerr;
  ASSERT_TRUE(H3::config_from_json(base, cfg, &cerr));
  auto keep = [](const std::string& nm) -> std::string {
    if (nm.compare(0, 18, "dwd_pixel_refiner.") == 0) { return ""; }
    const int L = block_of_(nm);
    if (L < 0 || L == 0) { return nm; }
    if (L != 46) { return ""; }
    return "blocks.1." + nm.substr(std::string("blocks.46.").size());
  };
  auto proj1 = [](const std::string& nm) {
    for (const char* p : {"attn.out_proj.", "mlp.fc1.", "mlp.fc2."}) {
      for (const char* x : {"weight", "weight_scale", "comfy_quant"}) {
        if (nm == std::string("blocks.1.") + p + x) { return true; }
      }
    }
    return false;
  };
  const fs::path cut = tmp_("tiers_cut.safetensors");
  const fs::path cut3 = tmp_("tiers_cut_without_projections.safetensors");
  const fs::path pbase = tmp_("tiers_patched_base.safetensors");
  ASSERT_TRUE(copy_st_(file, cut, keep));
  ASSERT_TRUE(copy_st_(file, cut3, [&](const std::string& nm) {
    const std::string k = keep(nm);
    return proj1(k) ? std::string() : k;
  }));
  std::vector<T> put;
  ASSERT_TRUE(read_st_(file, [&](const std::string& nm) -> std::string {
    if (block_of_(nm) != 46) { return ""; }
    const std::string r =
        "blocks.1." + nm.substr(std::string("blocks.46.").size());
    return proj1(r) ? r : "";
  }, &put));
  ASSERT_TRUE(put.size() == 9);
  ASSERT_TRUE(copy_st_(base, pbase, [](const std::string& nm) {
    return block_of_(nm) <= 1 ? nm : std::string();
  }, put));
  put.clear();
  cfg.n_layers = 2;
  cfg.autotune = false;
  const int ntext = 16;
  const std::vector<int> tags((std::size_t)ntext, h3::kTextTag);
  h3::PackedLayout L;
  ASSERT_TRUE(h3::build_packed_sequence(tags, 8, 32, 64, 32, cfg.patch_h,
                                        cfg.patch_w, h3::kAudioChannels, {},
                                        &L));
  auto ramp = [](std::size_t n, float k, float a) {
    std::vector<float> v(n);
    for (std::size_t i = 0; i < n; ++i) { v[i] = a * std::sin(i * k); }
    return v;
  };
  const metal_compute::SharedBuffer vb = bf16_buf_(
      mc, ramp(L.video_indices.size() * cfg.video_patch_elems(), 0.017f,
               0.5f));
  const metal_compute::SharedBuffer ab = bf16_buf_(
      mc, ramp(L.audio_indices.size() * cfg.audio_channels, 0.031f, 0.5f));
  const metal_compute::SharedBuffer tb =
      bf16_buf_(mc, ramp((std::size_t)ntext * cfg.text_dim, 0.005f, 0.5f));
  std::vector<float> uniq;
  std::vector<int> ridx;
  h3::build_row_timesteps(L, 0.6f, 0.45f, 0.999f, &uniq, &ridx);
  std::printf("  %zu video rows, %d in all\n", L.video_indices.size(),
              L.seq_len);
  using Spec = H3::LoraSpec;
  struct Out {
    std::vector<float> v;
    bool ok = false, mma = false, nax = false, layout = false;
    std::uint64_t native = 0;
    double kept = -1.0;
    // perf-flops: what the model counted (Sol's late credit in) and what
    // the meter was credited over the forward.
    std::uint64_t counted = 0, credited = 0;
  };
  auto run = [&](const H3::Config& c, const std::string& dit,
                 const std::vector<Spec>& lo) -> Out {
    Out o;
    std::unique_ptr<H3> m;
    try {
      m = H3::load(dit, mc, c, false, lo);
    } catch (const std::exception& e) {
      std::printf("  refused: %s\n", e.what());
    }
    if (m == nullptr) { return o; }
    H3::Step st;
    st.video = &vb;
    st.audio = &ab;
    st.text = &tb;
    st.layout = &L;
    st.timesteps = &uniq;
    st.row_timestep_index = &ridx;
    std::string ferr;
    namespace pf = vpipe::perf_flops;
    const pf::Totals g0 = pf::totals(pf::kGpu);
    const H3::Velocity out = m->forward(st, &ferr);
    if (out.empty()) {
      std::printf("  forward: %s\n", ferr.c_str());
      return o;
    }
    o.counted = m->flops_counted();
    for (int i = 0; i < 400; ++i) {   // credited as each buffer retires
      o.credited = pf::totals(pf::kGpu).flops - g0.flops;
      if (o.credited >= o.counted) { break; }
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    const auto* p = static_cast<const std::uint16_t*>(out.video.contents());
    for (std::size_t i = 0; i < out.video.byte_size() / 2; ++i) {
      o.v.push_back(from_bf16_(p[i]));
    }
    o.ok = true;
    o.mma = m->uses_matrix_cores();
    o.nax = m->uses_nax_attention();
    o.layout = m->i8_layout();
    o.native = m->convrot_native_gemms();
    o.kept = m->sol_kept_fraction();
    return o;
  };
  const Out none = run(cfg, base, {});
  const Out dense = run(cfg, base, {Spec{cut.string(), 1.0f}});
  ASSERT_TRUE(none.ok && dense.ok);
  if (!none.ok || !dense.ok) { return; }
  const double moved = rel_l2_(dense.v, none.v);
  const bool mx = mc->supports_matrix_cores();
  std::printf("  dense: matmul2d %s, NAX attention %s; the adapter moves "
              "the base %.3e\n", dense.mma ? "yes" : "no",
              dense.nax ? "yes" : "no", moved);
  EXPECT_TRUE(dense.mma == mx && dense.nax == mx);
  EXPECT_TRUE(moved > 1e-2);
  struct Arm {
    const char* name;
    int tier;    // -1: no int8
    bool sol, sage, pv8;
    double bar;  // rel-L2 from the dense forward under the adapter
  };
  std::vector<float> acc;
  for (const Arm& a : {Arm{"dense", -1, false, false, false, 0.0},
                       Arm{"i8 accurate", 0, false, false, false, 0.05},
                       Arm{"i8 fast", 1, false, false, false, 0.05},
                       Arm{"i8 token", 2, false, false, false, 0.05},
                       Arm{"i8 token_plain", 3, false, false, false, 0.1},
                       Arm{"sage", -1, false, true, false, 0.05},
                       Arm{"sage + int8 P*V", -1, false, true, true, 0.05},
                       Arm{"sol", -1, true, false, false, 0.15},
                       Arm{"sol + sage", -1, true, true, false, 0.15},
                       Arm{"token + sage + P*V + sol", 2, true, true, true,
                           0.2}}) {
    if ((a.tier >= 0 || a.sage) && !mx) {
      std::printf("  %s: SKIP (no matrix cores)\n", a.name);
      continue;
    }
    H3::Config tc = cfg;
    tc.i8_gemm = a.tier >= 0;
    tc.i8_tier = std::max(0, a.tier);
    tc.sol.enabled = a.sol;
    tc.sol.dense_layers = 0;
    tc.sage.enabled = a.sage;
    tc.sage.dense_layers = 0;
    tc.sage.pv8 = a.pv8;
    const Out q = run(tc, base, {Spec{cut.string(), 1.0f}});
    const Out p = run(tc, pbase.string(), {Spec{cut3.string(), 1.0f}});
    ASSERT_TRUE(q.ok && p.ok);
    if (!q.ok || !p.ok) { continue; }
    const bool same = q.v == p.v;
    const double d = rel_l2_(q.v, dense.v);
    // The base's own projections are int8 ConvRot codes: the token tiers
    // run them as stored, and the FAST tier converts nothing of a
    // quantized file (i8_linear_), so its arm is the accurate one.
    if (a.tier == 0) { acc = q.v; }
    if (a.tier == 1) {
      std::printf("  (fast %s the accurate route here: the file's int8 "
                  "projections are widened per GEMM on both)\n",
                  q.v == acc ? "IS" : "is NOT");
    }
    std::printf("  %s: %s the base storing the overwrites (%.3e); int8 "
                "layout %s, %llu / %llu ConvRot GEMMs as stored; Sol kept "
                "%.3f; %.3e from dense (bar %.2g); counted %.4f TFLOP, "
                "credited %.4f\n",
                a.name, same ? "IS" : "is NOT", rel_l2_(q.v, p.v),
                q.layout ? "held" : "none", (unsigned long long)q.native,
                (unsigned long long)p.native, q.kept, d, a.bar,
                q.counted * 1e-12, q.credited * 1e-12);
    // Every route is counted where it is asked for, so the int8 tiers and
    // Sage count what dense does; Sol counts less (its kept share); and
    // the meter is credited exactly the model's count.
    EXPECT_TRUE(q.counted > 0 && q.credited == q.counted);
    EXPECT_TRUE(p.credited == p.counted);
    if (!a.sol) { EXPECT_TRUE(q.counted == dense.counted); }
    if (a.sol) { EXPECT_TRUE(q.counted < dense.counted); }
    EXPECT_TRUE(same);
    EXPECT_TRUE(q.native == p.native);
    EXPECT_TRUE(q.layout == (a.tier >= 1));
    if (a.tier >= 2) { EXPECT_TRUE(q.native == 2 * 4); }
    if (a.tier < 2) { EXPECT_TRUE(q.native == 0); }
    if (a.sol) { EXPECT_TRUE(q.kept > 0.0 && q.kept < 1.0); }
    if (a.bar > 0.0) {
      EXPECT_TRUE(d > 0.0);
      EXPECT_TRUE(d < a.bar);
    } else {
      EXPECT_TRUE(d == 0.0);
    }
  }
  std::error_code ec;
  fs::remove(cut, ec);
  fs::remove(cut3, ec);
  fs::remove(pbase, ec);
}

// THE REFINE COUNTS ITS STEPS AFTER THE DRAFT'S. A two-stage contract's
// refine (one step in `fast`) is steps 2.. of one schedule, and every
// step-keyed knob reads it so (DenoiseRequest::schedule_step0): told it
// starts at step 2 of 3, a refine with `sol_dense_steps: 1` ROUTES its
// step -- the same velocity as `sol_dense_steps: 0` -- where counted from
// 0 it ran dense; and under Sage's int8 P*V (its default start the first
// quarter of the SCHEDULE's steps, step 1 of 3) the refine takes the P*V
// -- the same as `sage_pv8_from_step: 0` -- where a one-step request on
// its own counts (1 + 3) / 4 = 1 and never runs it. Two real blocks at
// 4,096 video rows (Sol's 16 key blocks); Sage needs matrix cores.
//
// Env: VPIPE_DWD_ULTRAFRAME + VPIPE_DWD_ULTRAFRAME_BASE.
TEST(dwd_ultraframe, the_refine_counts_its_steps_after_the_drafts)
{
  const std::string file = env_("VPIPE_DWD_ULTRAFRAME");
  const std::string base = env_("VPIPE_DWD_ULTRAFRAME_BASE");
  if (file.empty() || base.empty()) {
    std::printf("  SKIP: VPIPE_DWD_ULTRAFRAME / VPIPE_DWD_ULTRAFRAME_BASE "
                "unset\n");
    return;
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  ASSERT_TRUE(mc != nullptr);
  if (mc == nullptr) { return; }
  H3::Config cfg;
  std::string cerr;
  ASSERT_TRUE(H3::config_from_json(base, cfg, &cerr));
  const fs::path cut = tmp_("steps_cut.safetensors");
  ASSERT_TRUE(copy_st_(file, cut, [](const std::string& nm) -> std::string {
    if (nm.compare(0, 18, "dwd_pixel_refiner.") == 0) { return ""; }
    const int L = block_of_(nm);
    if (L < 0 || L == 0) { return nm; }
    if (L != 46) { return ""; }
    return "blocks.1." + nm.substr(std::string("blocks.46.").size());
  }));
  cfg.n_layers = 2;
  cfg.autotune = false;
  const int ntext = 16;
  const std::vector<int> tags((std::size_t)ntext, h3::kTextTag);
  h3::PackedLayout L;
  ASSERT_TRUE(h3::build_packed_sequence(tags, 8, 32, 64, 32, cfg.patch_h,
                                        cfg.patch_w, h3::kAudioChannels, {},
                                        &L));
  const int PE = cfg.video_patch_elems(), AC = cfg.audio_channels;
  auto ramp = [](std::size_t n, float k, float a) {
    std::vector<float> v(n);
    for (std::size_t i = 0; i < n; ++i) { v[i] = a * std::sin(i * k); }
    return v;
  };
  const std::vector<float> vid =
      ramp(L.video_indices.size() * PE, 0.013f, 0.8f);
  const std::vector<float> aud =
      ramp(L.audio_indices.size() * AC, 0.029f, 0.5f);
  const metal_compute::SharedBuffer tb = bf16_buf_(
      mc, ramp((std::size_t)ntext * cfg.text_dim, 0.005f, 0.5f));
  using Spec = H3::LoraSpec;
  H3::SamplingContract sc;
  ASSERT_TRUE(H3::contract_of(file, &sc, &cerr));
  const auto s1 = H3::two_stage_sigmas(sc, "", 1, 12.0);
  const auto s2 = H3::two_stage_sigmas(sc, "", 2, 12.0);
  ASSERT_TRUE(s1.size() == 3 && s2.size() == 2);
  const int d_steps = (int)s1.size() - 1;
  const int all = d_steps + (int)s2.size() - 1;
  // One refine forward: `step0` its place in the schedule (-1: none),
  // `dense` sol_dense_steps, `from` sage_pv8_from_step (-1: default).
  auto refine = [&](const H3::Config& c, int step0, int dense, int from,
                    std::vector<float>* v) {
    std::unique_ptr<H3> m;
    try {
      m = H3::load(base, mc, c, false, {Spec{cut.string(), 1.0f}});
    } catch (const std::exception& e) {
      std::printf("  refused: %s\n", e.what());
    }
    if (m == nullptr) { return false; }
    std::vector<float> dv = vid, da = aud;
    FlexData accel;
    accel::set_flag(&accel, accel::kSageAttn, c.sage.enabled);
    accel::set_flag(&accel, accel::kSagePv8, c.sage.pv8);
    accel::set_integer(&accel, accel::kSagePv8FromStep, from);
    DenoiseRequest req;
    req.dit = m.get();
    req.layout = &L;
    req.text = &tb;
    req.video = dv.data();
    req.audio = da.data();
    req.video_shift = 12.0;
    req.audio_shift = 6.0;
    req.condition_timestep = 0.999f;
    req.condition_audio_timestep = 1.0f;
    req.refine_sigmas = s2;
    req.refine_audio = true;
    req.num_steps = (int)s2.size() - 1;
    req.sol_dense_steps = dense;
    req.accel = &accel;
    if (step0 >= 0) {
      req.schedule_step0 = step0;
      req.schedule_steps = all;
    }
    std::string derr;
    if (!denoise(req, &derr)) {
      std::printf("  refine: %s\n", derr.c_str());
      return false;
    }
    *v = std::move(dv);
    return true;
  };
  H3::Config sol = cfg;
  sol.sol.enabled = true;
  sol.sol.dense_layers = 0;
  std::vector<float> after, routed, alone, dense;
  ASSERT_TRUE(refine(sol, d_steps, 1, -1, &after));
  ASSERT_TRUE(refine(sol, d_steps, 0, -1, &routed));
  ASSERT_TRUE(refine(sol, -1, 1, -1, &alone));
  ASSERT_TRUE(refine(cfg, -1, 0, -1, &dense));
  std::printf("  sol_dense_steps 1: after the draft's %d steps %s routed "
              "(%.3e); counted alone %s dense (%.3e), %.3e from routed\n",
              d_steps, after == routed ? "IS" : "is NOT",
              rel_l2_(after, routed), alone == dense ? "IS" : "is NOT",
              rel_l2_(alone, dense), rel_l2_(alone, routed));
  EXPECT_TRUE(after == routed);
  EXPECT_TRUE(alone == dense);
  EXPECT_TRUE(rel_l2_(alone, routed) > 0.0);
  if (!mc->supports_matrix_cores()) {
    std::printf("  sage: SKIP (no matrix cores)\n");
  } else {
    H3::Config sg = cfg;
    sg.sage.enabled = true;
    sg.sage.dense_layers = 0;
    sg.sage.pv8 = true;
    H3::Config qk = sg;
    qk.sage.pv8 = false;
    std::vector<float> p_after, p_on, p_alone, q_only;
    ASSERT_TRUE(refine(sg, d_steps, 0, -1, &p_after));
    ASSERT_TRUE(refine(sg, d_steps, 0, 0, &p_on));
    ASSERT_TRUE(refine(sg, -1, 0, -1, &p_alone));
    ASSERT_TRUE(refine(qk, -1, 0, -1, &q_only));
    std::printf("  sage P*V by default: after the draft %s on (%.3e); "
                "counted alone %s the int8 QK alone (%.3e), %.3e from "
                "P*V\n", p_after == p_on ? "IS" : "is NOT",
                rel_l2_(p_after, p_on), p_alone == q_only ? "IS" : "is NOT",
                rel_l2_(p_alone, q_only), rel_l2_(p_alone, p_on));
    EXPECT_TRUE(p_after == p_on);
    EXPECT_TRUE(p_alone == q_only);
    EXPECT_TRUE(rel_l2_(p_alone, p_on) > 0.0);
  }
  std::error_code ec;
  fs::remove(cut, ec);
}

namespace {

// `n` beats of one tensor (0: its stream ends with none), then the end.
class SpSource : public TypedStage<SpSource> {
public:
  static constexpr const char* kTypeName = "ut-sp-source";
  using TypedStage::TypedStage;
  TensorBeat beat;
  int left = 1;
  Job
  process(RuntimeContext& ctx) override
  {
    if (left <= 0) { ctx.signal_done(); co_return; }
    --left;
    TensorBeat tb = beat;
    co_await ctx.write(0, make_payload<TensorBeatPayload>(std::move(tb)));
    co_return;
  }
};

class SpCollector : public TypedStage<SpCollector> {
public:
  static constexpr const char* kTypeName = "ut-sp-collector";
  using TypedStage::TypedStage;
  std::vector<std::vector<float>> got;
  Job
  process(RuntimeContext& ctx) override
  {
    auto in = co_await ctx.read(0);
    if (!in) { ctx.signal_done(); co_return; }
    if (const auto* tb = dynamic_cast<const TensorBeatPayload*>(in.get())) {
      const auto v = tb->as_f32();
      got.emplace_back(v, v + tb->element_count());
    }
    co_return;
  }
};

TensorBeat
sp_f32_(std::vector<std::int64_t> shape, float k)
{
  TensorBeat t;
  t.dtype = TensorBeat::DType::F32;
  std::size_t n = 1;
  for (auto d : shape) { n *= (std::size_t)d; }
  t.shape.assign(shape.begin(), shape.end());
  t.resize_contiguous(n * 4);
  float* p = reinterpret_cast<float*>(t.data.data());
  for (std::size_t i = 0; i < n; ++i) { p[i] = 0.8f * std::sin(k * i); }
  return t;
}

}  // namespace

// A SECOND PASS THROUGH THE STAGE, on no adapter: handed an init latent
// and its draft's soundtrack, generate-video writes both, the soundtrack
// stepped. The port wired and no soundtrack on it -- an empty tensor, a
// source that ended -- makes no clip: the plan booked a second pass, and
// a held refine in its place would drop the keyframes and the sound. Not
// wired, it is that refine: a latent and no soundtrack.
//
// Env: VPIPE_MINIMAX_H3_TEST_MODEL_PATH + VPIPE_DWD_ULTRAFRAME_BASE.
TEST(dwd_ultraframe, a_second_pass_needs_its_drafts_sound)
{
  const std::string root = env_("VPIPE_MINIMAX_H3_TEST_MODEL_PATH");
  const std::string base = env_("VPIPE_DWD_ULTRAFRAME_BASE");
  if (root.empty() || base.empty()) {
    std::printf("  SKIP: VPIPE_MINIMAX_H3_TEST_MODEL_PATH / "
                "VPIPE_DWD_ULTRAFRAME_BASE unset\n");
    return;
  }
  H3::Config dc;
  std::string cerr;
  ASSERT_TRUE(H3::config_from_json(base, dc, &cerr));
  // 22 frames at 128 x 128, its soundtrack's latents at 24 fps.
  const int lt = 7, lh = 8, lw = 8;
  const int na = h3::audio_latent_num_frames(22);
  enum class Sound { kGiven, kEmpty, kEnded, kUnwired };
  auto run = [&](Sound how, std::vector<std::vector<float>>* lat,
                 std::vector<std::vector<float>>* snd) {
    Session sess;
    auto pl = std::make_unique<Pipeline>("p", &sess);
    auto source = [&](const char* id, TensorBeat b, int n) {
      auto u = std::make_unique<SpSource>(&sess, id, std::vector<InEdge>{},
                                          FlexData::make_object());
      u->beat = std::move(b);
      u->left = n;
      auto* s = static_cast<SpSource*>(pl->insert_stage(std::move(u)));
      s->allocate_oports(1);
      return s;
    };
    TensorBeat text = sp_f32_({8, dc.text_dim}, 0.005f);
    TensorBeat cond;
    cond.dtype = TensorBeat::DType::Bf16;
    cond.shape = text.shape;
    cond.resize_contiguous((std::size_t)8 * dc.text_dim * 2);
    for (std::size_t i = 0; i < (std::size_t)8 * dc.text_dim; ++i) {
      std::uint32_t u;
      std::memcpy(&u, text.data.data() + i * 4, 4);
      const std::uint16_t b = (std::uint16_t)(u >> 16);
      std::memcpy(cond.data.data() + i * 2, &b, 2);
    }
    std::vector<InEdge> edges(15, InEdge{nullptr, 0});
    edges[0] = InEdge{source("cond", std::move(cond), 1), 0};
    edges[11] = InEdge{source("init", sp_f32_({dc.video_channels, lt, lh,
                                               lw}, 0.37f), 1), 0};
    if (how != Sound::kUnwired) {
      edges[14] = InEdge{source(
          "sound", sp_f32_({h3::kAudioChannels, dc.audio_channels,
                            how == Sound::kEmpty ? 0 : na}, 0.11f),
          how == Sound::kEnded ? 0 : 1), 0};
    }
    FlexData c = FlexData::make_object();
    auto o = c.as_object();
    o.insert("hf_dir", FlexData::make_string(root));
    o.insert("dit_dir", FlexData::make_string(base));
    o.insert("width", FlexData::make_int(lw * 16));
    o.insert("height", FlexData::make_int(lh * 16));
    o.insert("frames", FlexData::make_int(22));
    o.insert("fps", FlexData::make_real(24.0));
    o.insert("steps", FlexData::make_int(1));
    auto gu = std::make_unique<GenerateVideoStage>(&sess, "gen", edges, c);
    auto* gen = static_cast<GenerateVideoStage*>(
        pl->insert_stage(std::move(gu)));
    auto collect = [&](const char* id, unsigned port) {
      return static_cast<SpCollector*>(pl->insert_stage(
          std::make_unique<SpCollector>(
              &sess, id, std::vector<InEdge>{{gen, port}},
              FlexData::make_object())));
    };
    auto* v = collect("v", 0);
    auto* a = collect("a", 1);
    PipelineRuntime rt(pl.get(), &sess);
    if (!rt.launch()) { return false; }
    rt.wait_idle();
    rt.stop();
    *lat = v->got;
    *snd = a->got;
    return true;
  };
  std::vector<std::vector<float>> v, a;
  ASSERT_TRUE(run(Sound::kGiven, &v, &a));
  EXPECT_TRUE(v.size() == 1 && a.size() == 1);
  if (a.size() == 1) {
    EXPECT_TRUE(a[0].size() ==
                (std::size_t)h3::kAudioChannels * dc.audio_channels * na);
  }
  ASSERT_TRUE(run(Sound::kEmpty, &v, &a));
  EXPECT_TRUE(v.empty() && a.empty());
  ASSERT_TRUE(run(Sound::kEnded, &v, &a));
  EXPECT_TRUE(v.empty() && a.empty());
  ASSERT_TRUE(run(Sound::kUnwired, &v, &a));
  EXPECT_TRUE(v.size() == 1 && a.empty());
}
