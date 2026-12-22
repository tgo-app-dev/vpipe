// AnyFlow 2.0's H3 adapters (NVlabs/AnyFlow): the curvature heads'
// bases against the reference's own arithmetic, the contract a release's
// inference.yml states, and the peft spelling its torch files take.
//
// The reference values are NVlabs' Anyflow2CurvatureHead._coefficients
// and H3FlowMapDiscreteScheduler, run in torch on the release's four-step
// grids. VPIPE_ANYFLOW2_TEST_ADAPTER=<a released .pt> also reads a real
// file: its contract and that every one of its modules resolves.

#include "minitest.h"

#include "apple-silicon/metal-compute/metal-compute.h"
#include "common/session.h"
#include "generative-models/minimax-h3/metal-minimax-h3-transformer.h"
#include "generative-models/minimax-h3/minimax-h3-scheduler.h"
#include "generative-models/minimax-h3/minimax-h3-denoise.h"
#include "generative-models/minimax-h3/minimax-h3-layout.h"
#include "generative-models/shared/accel-settings.h"
#include "common/flex-data.h"
#include "generative-models/shared/runtime-lora.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

using namespace vpipe;
using namespace vpipe::genai;

namespace {

namespace fs = std::filesystem;
using H3 = MetalMiniMaxH3Transformer;
namespace h3 = vpipe::genai::minimax_h3;

struct T {
  std::string               name;
  std::vector<std::int64_t> shape;
};

// A safetensors file of bf16 values: zeros -- names and shapes are all
// these readers look at before a bind -- or, given `seed`, small
// pseudo-random values of magnitude `amp` (a run's factors).
bool
write_st_(const fs::path& p, const std::vector<T>& ts, unsigned seed = 0,
          float amp = 0.0f)
{
  std::string hdr = "{";
  std::uint64_t off = 0;
  for (std::size_t i = 0; i < ts.size(); ++i) {
    std::string shp;
    std::uint64_t n = 2;
    for (std::size_t d = 0; d < ts[i].shape.size(); ++d) {
      shp += (d ? "," : "") + std::to_string(ts[i].shape[d]);
      n *= (std::uint64_t)ts[i].shape[d];
    }
    hdr += (i ? "," : "") + std::string("\"") + ts[i].name +
           "\":{\"dtype\":\"BF16\",\"shape\":[" + shp +
           "],\"data_offsets\":[" + std::to_string(off) + "," +
           std::to_string(off + n) + "]}";
    off += n;
  }
  hdr += "}";
  while (hdr.size() % 8 != 0) { hdr += ' '; }
  std::ofstream f(p, std::ios::binary);
  if (!f) { return false; }
  const std::uint64_t n = hdr.size();
  f.write(reinterpret_cast<const char*>(&n), 8);
  f.write(hdr.data(), (std::streamsize)hdr.size());
  std::vector<std::uint16_t> data((std::size_t)off / 2, 0);
  if (seed != 0) {
    std::uint32_t x = seed;
    for (std::uint16_t& d : data) {
      x = x * 1664525u + 1013904223u;
      const float u = (float)(x >> 8) / 16777216.0f * 2.0f - 1.0f;
      const float v = u * amp;
      std::uint32_t b;
      std::memcpy(&b, &v, 4);
      d = (std::uint16_t)((b + 0x7fffu + ((b >> 16) & 1u)) >> 16);
    }
  }
  f.write(reinterpret_cast<const char*>(data.data()),
          (std::streamsize)(data.size() * 2));
  return f.good();
}

float
from_bf16_(std::uint16_t b)
{
  const std::uint32_t u = (std::uint32_t)b << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

metal_compute::SharedBuffer
to_bf16_buf_(metal_compute::MetalCompute* mc, const std::vector<float>& v)
{
  metal_compute::SharedBuffer b = mc->make_shared_buffer(v.size() * 2);
  if (b.empty()) { return b; }
  auto* d = static_cast<std::uint16_t*>(b.contents());
  for (std::size_t i = 0; i < v.size(); ++i) {
    std::uint32_t u;
    std::memcpy(&u, &v[i], 4);
    d[i] = (std::uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
  }
  return b;
}

fs::path
tmp_(const std::string& name)
{
  return fs::temp_directory_path() /
         ("vpipe-h3-anyflow2-" + std::to_string(::getpid()) + "-" + name);
}

double
sum_(const std::vector<double>& w)
{
  double s = 0.0;
  for (double x : w) { s += x; }
  return s;
}

// The release's file names, under its `ema` and peft's wrapper.
std::vector<T>
adapter_(int H, int VPE, int AC, int rank, int basis, bool heads)
{
  const std::string P = "ema.base_model.model.";
  std::vector<T> ts;
  auto pair = [&](const std::string& m, int n, int k) {
    ts.push_back({P + m + ".lora_A.real.weight", {rank, k}});
    ts.push_back({P + m + ".lora_B.real.weight", {n, rank}});
  };
  pair("transformer_blocks.0.attn.to_q", 2 * H, H);
  pair("transformer_blocks.0.ff.net.2", H, 4 * H);
  pair("token_refiner.refiner_blocks.0.attn.to_out.0", H, 2 * H);
  if (heads) {
    pair("proj_out.basis_proj", basis * VPE, H);
    pair("audio_proj_out.basis_proj", basis * AC, H);
  }
  return ts;
}

}  // namespace

// The bases' weights against the reference's, on its own grids: the
// T2VA release's (final step 0.5) at the video's shift 12 and the
// audio's 3; and Ref2VA's (0.6). Each interval's weights sum to 1 --
// which is why a step's head is the checkpoint's plus one LoRA.
TEST(minimax_h3_anyflow2, the_bases_are_the_references_mean_over_a_step)
{
  struct Case {
    double t, r, shift;
    int first, last;           // the nonzero range
    double w_first, w_second, w_last;
  };
  // torch: H3 times 1 - shift(raw) in float32, the coefficients in
  // float64 then float32.
  const Case cases[] = {
      {0.0, 0.03225815296173096, 12.0, 0, 37, 0.010219781659543514,
       0.020638545975089073, 0.0015219495398923755},
      {0.03225815296173096, 0.10000002384185791, 12.0, 36, 73,
       0.004556027706712484, 0.017307201400399208, 0.006934325210750103},
      {0.10000002384185791, 0.3333333134651184, 12.0, 72, 109,
       0.0011438330402597785, 0.01055255625396967, 0.02207326702773571},
      {0.3333333134651184, 1.0, 12.0, 108, 127, 0.00021943109459243715,
       0.013929367065429688, 0.06702277064323425},
      {0.0, 0.11764711141586304, 3.0, 0, 37, 0.011194041930139065,
       0.02254609577357769, 0.0013879453763365746},
      {0.6666666269302368, 1.0, 3.0, 108, 127, 0.0004379732708912343,
       0.02738472819328308, 0.03506540507078171},
      {0.0943396091461181, 0.29411768913269043, 12.0, 70, 106,
       0.0013529302086681128, 0.011726713739335537, 0.020116252824664116},
      {0.625, 1.0, 3.0, 105, 127, 0.0004927727859467268,
       0.02335246466100216, 0.03116925247013569},
  };
  double worst = 0.0;
  bool shape_ok = true;
  for (const Case& c : cases) {
    const std::vector<double> w = H3::basis_weights(c.t, c.r, 128, c.shift);
    int first = -1, last = -1;
    for (int i = 0; i < 128; ++i) {
      if (w[(std::size_t)i] != 0.0) {
        if (first < 0) { first = i; }
        last = i;
      }
    }
    shape_ok = shape_ok && first == c.first && last == c.last &&
               std::fabs(sum_(w) - 1.0) < 1e-9;
    auto rel = [](double a, double b) { return std::fabs(a - b) / b; };
    worst = std::max({worst, rel(w[(std::size_t)c.first], c.w_first),
                      rel(w[(std::size_t)c.first + 1], c.w_second),
                      rel(w[(std::size_t)c.last], c.w_last)});
  }
  // An empty interval (a condition row's, r = t): the point value, two
  // neighbours at most, summing to 1.
  const std::vector<double> pt = H3::basis_weights(0.2, 0.2, 128, 12.0);
  int nz = 0;
  for (double x : pt) { nz += x != 0.0; }
  std::printf("[minimax_h3_anyflow2] bases: worst relative error %.3g "
              "against the reference (its float32 rounding), a point "
              "%d nonzero summing to %.9f\n", worst, nz, sum_(pt));
  EXPECT_TRUE(shape_ok);
  EXPECT_TRUE(worst < 1e-6);
  EXPECT_TRUE(nz >= 1 && nz <= 2 && std::fabs(sum_(pt) - 1.0) < 1e-6);
}

// The contract: the inference.yml beside the file, and -- the file alone
// -- its name. T2VA's grid is 1 - i / 3.5 (pi-H3 1.5's own), Ref2VA's
// 1 - i / 3.6, each cast to float32; Ref2VA on `transformer_ref`.
TEST(minimax_h3_anyflow2, its_contract_is_the_release_ymls)
{
  const int H = 64, VPE = 96, AC = 32, R = 8, B = 128;
  const fs::path dt = tmp_("H3-T2VA-33B");
  const fs::path dr = tmp_("H3-Ref2VA-33B");
  const fs::path dn = tmp_("plain");
  for (const fs::path& d : {dt, dr, dn}) { fs::create_directories(d); }
  const fs::path ft = dt / "AnyFlow2-H3-T2VA-33B-4step.safetensors";
  const fs::path fr = dr / "AnyFlow2-H3-Ref2VA-33B-4step.safetensors";
  const fs::path fn = dn / "AnyFlow2-H3-Ref2VA-33B-4step.safetensors";
  const fs::path fx = dn / "adapter.safetensors";
  const fs::path fp = dn / "plain-lora.safetensors";
  ASSERT_TRUE(write_st_(ft, adapter_(H, VPE, AC, R, B, true)));
  ASSERT_TRUE(write_st_(fr, adapter_(H, VPE, AC, R, B, true)));
  ASSERT_TRUE(write_st_(fn, adapter_(H, VPE, AC, R, B, true)));
  ASSERT_TRUE(write_st_(fx, adapter_(H, VPE, AC, R, B, true)));
  ASSERT_TRUE(write_st_(fp, adapter_(H, VPE, AC, R, B, false)));
  auto yml = [](const fs::path& d, bool ref, double f) {
    std::ofstream o(d / "inference.yml");
    o << "name: test\nmodels:\n  transformer_cfg:\n"
      << "    model_name: experiments/pretrained_models/MiniMax-H3\n"
      << (ref ? "    subfolder: transformer_ref\n" : "")
      << "    lora_config:\n      lora_rank: 256\n      lora_alpha: 256\n"
      << "      target_module_name: [\"attn\", \"ff\", \"proj_out\"]\n"
      << "    continuous_basis_cfg:\n      num_horizon_basis: 128\n"
      << "      video_shift: 12.0\n      audio_shift: 3.0\n"
      << "  scheduler_cfg:\n    shift: 12.0\n"
      << "    final_step_size_scale: " << f << "\n"
      << "  audio_scheduler_cfg:\n    shift: 3.0\n"
      << "    final_step_size_scale: " << f << "\n"
      << "# a comment\nval:\n  sample_cfg:\n    seed: [0, 1]\n"
      << "    num_inference_steps: [4]\n    num_frames: 124\n";
  };
  yml(dt, false, 0.5);
  yml(dr, true, 0.6);
  H3::SamplingContract ct, cr, cn, cp;
  std::string et, er, en, ex, ep;
  const bool ok_t = H3::contract_of(ft.string(), &ct, &et);
  const bool ok_r = H3::contract_of(fr.string(), &cr, &er);
  const bool ok_n = H3::contract_of(fn.string(), &cn, &en);
  const bool ok_x = H3::anyflow2_contract_of(fx.string(), nullptr, &ex);
  const bool ok_p = H3::anyflow2_contract_of(fp.string(), &cp, &ep);
  auto grid_is = [](const H3::SamplingContract& c, double f) {
    if (c.sigmas.size() != 5 || c.sigmas.back() != 0.0) { return false; }
    for (int i = 0; i < 4; ++i) {
      const double want = (double)(float)(1.0 - (double)i / (3.0 + f));
      if (c.sigmas[(std::size_t)i] != want) { return false; }
    }
    return true;
  };
  std::printf("[minimax_h3_anyflow2] T2VA %s %s %s, Ref2VA %s %s, by name "
              "%s %s; a nameless file '%s'; a plain LoRA %s\n",
              ct.release.c_str(), ct.task.c_str(), ct.trunk.c_str(),
              cr.task.c_str(), cr.trunk.c_str(), cn.task.c_str(),
              ok_n ? "read" : en.c_str(), ex.c_str(),
              ok_p || !ep.empty() ? "TAKEN" : "passed by");
  EXPECT_TRUE(ok_t && ct.release == "AnyFlow 2.0 4-step" &&
              ct.task == "fl2va" && ct.trunk == "transformer" &&
              grid_is(ct, 0.5) && ct.video_shift == 12.0 &&
              ct.audio_shift == 3.0 && ct.shift_f32 && !ct.renoise);
  EXPECT_TRUE(ok_r && cr.task == "ref2va" && cr.trunk == "transformer_ref" &&
              grid_is(cr, 0.6));
  EXPECT_TRUE(ok_n && cn.trunk == "transformer_ref" && grid_is(cn, 0.6));
  EXPECT_TRUE(!ok_x && ex.find("neither H3-T2VA nor H3-Ref2VA") !=
                           std::string::npos);
  EXPECT_TRUE(!ok_p && ep.empty());
  // T2VA's raw grid IS pi-H3 1.5's 4-step one.
  const std::vector<float> pi15 = H3::pi_flow_raw_grid(4, "1.5");
  bool same = pi15.size() == ct.sigmas.size();
  for (std::size_t i = 0; same && i < pi15.size(); ++i) {
    same = (double)pi15[i] == ct.sigmas[i];
  }
  EXPECT_TRUE(same);
  std::error_code ec;
  for (const fs::path& d : {dt, dr, dn}) { fs::remove_all(d, ec); }
}

// peft's own state_dict, under the release's `ema`: every module found
// by the model's name, its factors in peft's `lora_A.<adapter>` form.
TEST(minimax_h3_anyflow2, a_peft_state_dict_binds_by_the_models_names)
{
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  const int H = 64, VPE = 96, AC = 32, R = 8, B = 4;
  const fs::path f = tmp_("peft.safetensors");
  ASSERT_TRUE(write_st_(f, adapter_(H, VPE, AC, R, B, true)));
  std::string err;
  auto ad = lora::Adapter::open(f.string(), mc, &err);
  ASSERT_TRUE(ad != nullptr);
  if (ad == nullptr) { return; }
  lora::Factors q, head;
  const bool hq = ad->bind("transformer_blocks.0.attn.to_q", 2 * H, H, &q);
  const bool hh = ad->bind("proj_out.basis_proj", B * VPE, H, &head);
  const bool hr = ad->has("token_refiner.refiner_blocks.0.attn.to_out.0");
  std::printf("[minimax_h3_anyflow2] peft spelling: to_q %s (rank %d), the "
              "video head %s (rank %d), the refiner %s\n",
              hq ? "bound" : "MISSED", q.rank, hh ? "bound" : "MISSED",
              head.rank, hr ? "found" : "MISSED");
  EXPECT_TRUE(hq && q.rank == R && hh && head.rank == R && hr);
  std::error_code ec;
  fs::remove(f, ec);
}

// A RELEASED file (VPIPE_ANYFLOW2_TEST_ADAPTER): its torch archive read,
// its contract, and its 50 blocks' and the refiner's modules found.
TEST(minimax_h3_anyflow2, a_released_file_is_read)
{
  const char* path = std::getenv("VPIPE_ANYFLOW2_TEST_ADAPTER");
  if (path == nullptr || *path == '\0') {
    std::printf("[minimax_h3_anyflow2] SKIP: VPIPE_ANYFLOW2_TEST_ADAPTER "
                "unset\n");
    return;
  }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  H3::SamplingContract c;
  std::string err;
  const bool ok = H3::contract_of(path, &c, &err);
  H3::AnyFlow2 a;
  const bool ok_a = H3::anyflow2_of(path, &a, &err);
  auto ad = lora::Adapter::open(path, mc, &err);
  int blocks = 0, refiner = 0;
  if (ad != nullptr) {
    for (int i = 0; i < 50; ++i) {
      const std::string b = "transformer_blocks." + std::to_string(i) + ".";
      blocks += ad->has(b + "attn.to_q") && ad->has(b + "attn.to_k") &&
                ad->has(b + "attn.to_v") && ad->has(b + "attn.to_out.0") &&
                ad->has(b + "ff.net.0.proj") && ad->has(b + "ff.net.2");
    }
    for (int i = 0; i < 2; ++i) {
      refiner += ad->has("token_refiner.refiner_blocks." +
                         std::to_string(i) + ".attn.to_q");
    }
  }
  const bool heads = ad != nullptr && ad->has("proj_out.basis_proj") &&
                     ad->has("audio_proj_out.basis_proj");
  std::printf("[minimax_h3_anyflow2] %s: %s (%s, %s), basis %d, %d / 50 "
              "blocks, %d / 2 refiner blocks, heads %s%s\n", path,
              c.release.c_str(), c.task.c_str(), c.trunk.c_str(), a.basis,
              blocks, refiner, heads ? "found" : "MISSING",
              ok ? "" : (" -- " + err).c_str());
  EXPECT_TRUE(ok && ok_a && c.sigmas.size() == 5 && a.basis == 128);
  EXPECT_TRUE(blocks == 50 && refiner == 2 && heads);
}

// The reference refuses an interval (_coefficients) that runs backwards
// or lies outside [0, 1] in the bases' time; so does the fold.
TEST(minimax_h3_anyflow2, a_backward_or_outside_interval_is_refused)
{
  EXPECT_TRUE(H3::basis_interval_refused(0.2, 0.5, 12.0).empty());
  EXPECT_TRUE(H3::basis_interval_refused(0.0, 1.0, 12.0).empty());
  EXPECT_TRUE(H3::basis_interval_refused(0.3, 0.3, 3.0).empty());
  const std::string back = H3::basis_interval_refused(0.5, 0.2, 12.0);
  const std::string past = H3::basis_interval_refused(1.5, 1.6, 12.0);
  const std::string under = H3::basis_interval_refused(-0.5, 0.2, 3.0);
  std::printf("[minimax_h3_anyflow2] refused: %s | %s | %s\n",
              back.c_str(), past.c_str(), under.c_str());
  EXPECT_TRUE(!back.empty() && !past.empty() && !under.empty());
  // The reference's tolerance, 1e-5: a start a float32 grid node puts
  // ~5e-6 below 0 passes; ~2.4e-5 does not.
  EXPECT_TRUE(H3::basis_interval_refused(-4e-7, 0.5, 12.0).empty());
  EXPECT_TRUE(!H3::basis_interval_refused(-2e-6, 0.5, 12.0).empty());
}

// ONE head for every basis: a plain `proj_out` LoRA is AnyFlow 2.0's --
// its contract the release's -- only beside an inference.yml stating
// the bases; alone, or beside a yml that does not, a plain head LoRA.
TEST(minimax_h3_anyflow2, a_single_head_file_is_told_by_its_yml)
{
  const fs::path dir = tmp_("single");
  std::error_code ec;
  fs::create_directories(dir, ec);
  const std::string P = "ema.base_model.model.";
  const fs::path f = dir / "single.safetensors";
  ASSERT_TRUE(write_st_(f, {{P + "transformer_blocks.0.attn.to_q.lora_A."
                             "weight", {8, 64}},
                            {P + "transformer_blocks.0.attn.to_q.lora_B."
                             "weight", {128, 8}},
                            {P + "proj_out.lora_A.weight", {8, 64}},
                            {P + "proj_out.lora_B.weight", {96, 8}}}));
  H3::AnyFlow2 a;
  std::string err;
  const bool alone = H3::anyflow2_of(f.string(), &a, &err);
  {
    std::ofstream o(dir / "inference.yml");
    o << "val:\n  sample_cfg:\n    num_inference_steps: 4\n";
  }
  fs::last_write_time(dir / "inference.yml",
                      fs::file_time_type::clock::now() +
                          std::chrono::seconds(5), ec);
  const bool no_bases = H3::anyflow2_of(f.string(), &a, &err);
  {
    std::ofstream o(dir / "inference.yml");
    o << "models:\n  scheduler_cfg:\n    final_step_size_scale: 0.5\n"
         "  transformer_cfg:\n    continuous_basis_cfg:\n"
         "      num_horizon_basis: 128\nval:\n  sample_cfg:\n"
         "    num_inference_steps: 4\n";
  }
  fs::last_write_time(dir / "inference.yml",
                      fs::file_time_type::clock::now() +
                          std::chrono::seconds(10), ec);
  const bool told = H3::anyflow2_of(f.string(), &a, &err);
  H3::SamplingContract c;
  const bool contract = H3::contract_of(f.string(), &c, &err);
  std::printf("[minimax_h3_anyflow2] single head: alone %d, beside a yml "
              "with no bases %d, beside the release's %d (single %d, %d "
              "steps, contract %d: %zu sigmas)\n", alone, no_bases, told,
              a.single_head, a.steps, contract, c.sigmas.size());
  EXPECT_TRUE(!alone && !no_bases && told && a.single_head && a.steps == 4);
  EXPECT_TRUE(contract && c.sigmas.size() == 5);
  fs::remove_all(dir, ec);
}

// What a file states is read once, and again when its inference.yml
// changes.
TEST(minimax_h3_anyflow2, a_changed_yml_is_read_again)
{
  const fs::path dir = tmp_("cache");
  std::error_code ec;
  fs::create_directories(dir, ec);
  const fs::path f = dir / "adapter.safetensors";
  ASSERT_TRUE(write_st_(f, adapter_(64, 96, 32, 8, 4, true)));
  auto yml = [&](int steps) {
    std::ofstream o(dir / "inference.yml");
    o << "val:\n  sample_cfg:\n    num_inference_steps: " << steps << "\n";
  };
  yml(4);
  H3::AnyFlow2 a, b, c;
  std::string err;
  const bool r1 = H3::anyflow2_of(f.string(), &a, &err);
  const bool r2 = H3::anyflow2_of(f.string(), &b, &err);
  yml(6);
  fs::last_write_time(dir / "inference.yml",
                      fs::last_write_time(dir / "inference.yml", ec) +
                          std::chrono::seconds(5),
                      ec);
  const bool r3 = H3::anyflow2_of(f.string(), &c, &err);
  std::printf("[minimax_h3_anyflow2] steps read %d, again %d, after the "
              "yml changed %d\n", a.steps, b.steps, c.steps);
  EXPECT_TRUE(r1 && r2 && r3 && a.steps == 4 && b.steps == 4 &&
              c.steps == 6);
  fs::remove_all(dir, ec);
}

// The plan books what the heads hold: A at bf16, B whole in f32, and a
// step's folded B at bf16 a step of the run.
TEST(minimax_h3_anyflow2, its_heads_are_booked_as_held)
{
  const int H = 64, VPE = 96, AC = 32, R = 8, B = 4, S = 4;
  const fs::path dir = tmp_("book");
  std::error_code ec;
  fs::create_directories(dir, ec);
  const fs::path with = dir / "heads.safetensors";
  const fs::path without = dir / "plain.safetensors";
  ASSERT_TRUE(write_st_(with, adapter_(H, VPE, AC, R, B, true)));
  ASSERT_TRUE(write_st_(without, adapter_(H, VPE, AC, R, B, false)));
  {
    std::ofstream o(dir / "inference.yml");
    o << "models:\n  transformer_cfg:\n    continuous_basis_cfg:\n"
         "      num_horizon_basis: " << B << "\nval:\n  sample_cfg:\n"
         "    num_inference_steps: " << S << "\n";
  }
  const auto fw = H3::lora_footprint(with.string());
  const auto fo = H3::lora_footprint(without.string());
  std::size_t want = 0;
  for (int n : {VPE, AC}) {
    want += (std::size_t)R * H * 2 +                     // A, bf16
            (std::size_t)B * n * R * 4 +                 // B, f32
            (std::size_t)S * n * R * 2;                  // a step's B
  }
  std::printf("[minimax_h3_anyflow2] booked %zu with heads, %zu without: "
              "%zu for the heads, %zu wanted; rank %d\n", fw.whole,
              fo.whole, fw.whole - fo.whole, want, fw.rank);
  EXPECT_TRUE(fw.whole - fo.whole == want && fw.rank == R);
  fs::remove_all(dir, ec);
}

// ON THE REAL DiT (VPIPE_MINIMAX_H3_TEST_MODEL_PATH, a partition's
// folder; one block): the curvature heads on every row of a BANDED
// forward, past the rows the LoRA scratch holds -- linear in the
// strength on the rows before the first piece's end and after it; a
// plain head LoRA bound and applied; and the fold refused where another
// adapter replaces the head the copies repeat.
TEST(minimax_h3_anyflow2, the_heads_run_on_every_row_of_a_banded_forward)
{
  const char* root = std::getenv("VPIPE_MINIMAX_H3_TEST_MODEL_PATH");
  if (root == nullptr || *root == '\0') {
    std::printf("[minimax_h3_anyflow2] SKIP: "
                "VPIPE_MINIMAX_H3_TEST_MODEL_PATH unset\n");
    return;
  }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  H3::Config cfg;
  std::string err;
  ASSERT_TRUE(H3::config_from_json(root, cfg, &err));
  cfg.n_layers = 1;
  const int H = cfg.hidden, VPE = cfg.video_patch_elems();
  const int AC = cfg.audio_channels, R = 8, B = 4;
  const fs::path dir = tmp_("run");
  std::error_code ec;
  fs::create_directories(dir, ec);
  const std::string P = "ema.base_model.model.";
  const fs::path heads = dir / "AnyFlow2-H3-T2VA-test-4step.safetensors";
  ASSERT_TRUE(write_st_(heads, {
      {P + "proj_out.basis_proj.lora_A.weight", {R, H}},
      {P + "proj_out.basis_proj.lora_B.weight", {B * VPE, R}},
      {P + "audio_proj_out.basis_proj.lora_A.weight", {R, H}},
      {P + "audio_proj_out.basis_proj.lora_B.weight", {B * AC, R}}},
      7u, 0.25f));
  {
    std::ofstream o(dir / "inference.yml");
    o << "models:\n  transformer_cfg:\n    continuous_basis_cfg:\n"
         "      num_horizon_basis: " << B << "\nval:\n  sample_cfg:\n"
         "    num_inference_steps: 4\n";
  }
  const fs::path plain = dir / "plain-head.safetensors";
  ASSERT_TRUE(write_st_(plain, {
      {"proj_out.lora_A.weight", {R, H}},
      {"proj_out.lora_B.weight", {VPE, R}}}, 11u, 0.25f));
  const fs::path over = dir / "head-over.safetensors";
  ASSERT_TRUE(write_st_(over, {{"proj_out.weight", {VPE, H}},
                               {"proj_out.bias", {VPE}}}, 13u, 0.01f));

  // 8 x 96 x 176 latents: 33,792 video rows, past two bands.
  h3::PackedLayout L;
  const std::vector<int> tags(8, h3::kTextTag);
  ASSERT_TRUE(h3::build_packed_sequence(tags, 8, 96, 176, 8, cfg.patch_h,
                                        cfg.patch_w, h3::kAudioChannels,
                                        {}, &L));
  std::vector<float> uniq;
  std::vector<int> row_idx;
  h3::build_row_timesteps(L, 0.3125f, 0.5f, 1.0f, &uniq, &row_idx);
  const int n_video = (int)L.video_indices.size();
  auto ramp = [](std::size_t n, float k) {
    std::vector<float> v(n);
    for (std::size_t i = 0; i < n; ++i) {
      v[i] = std::sin((float)i * k) * 0.5f;
    }
    return v;
  };
  const auto vb = to_bf16_buf_(
      mc, ramp((std::size_t)n_video * VPE, 0.017f));
  const auto ab = to_bf16_buf_(
      mc, ramp((std::size_t)L.num_audio_rows * AC, 0.031f));
  const auto tb = to_bf16_buf_(
      mc, ramp((std::size_t)tags.size() * cfg.text_dim, 0.005f));
  ASSERT_TRUE(!vb.empty() && !ab.empty() && !tb.empty());
  auto run = [&](H3* m, int basis_step, std::vector<float>* out) {
    H3::Step st;
    st.video = &vb;  st.audio = &ab;  st.text = &tb;
    st.layout = &L;  st.timesteps = &uniq;
    st.row_timestep_index = &row_idx;
    st.basis_step = basis_step;
    std::string ferr;
    const auto v = m->forward(st, &ferr);
    if (v.empty()) {
      std::printf("[minimax_h3_anyflow2] forward: %s\n", ferr.c_str());
      return false;
    }
    const std::size_t n = (std::size_t)n_video * VPE;
    out->resize(n);
    const auto* p = static_cast<const std::uint16_t*>(v.video.contents());
    for (std::size_t i = 0; i < n; ++i) { (*out)[i] = from_bf16_(p[i]); }
    return true;
  };
  // ||(a - base) - k (b - base)|| / ||k (b - base)|| over rows [r0, r1).
  auto lin = [&](const std::vector<float>& base,
                 const std::vector<float>& one,
                 const std::vector<float>& two, int r0, int r1,
                 double* rms) {
    double num = 0.0, den = 0.0, dot = 0.0;
    for (std::size_t i = (std::size_t)r0 * VPE; i < (std::size_t)r1 * VPE;
         ++i) {
      const double d1 = (double)one[i] - base[i];
      const double d2 = (double)two[i] - base[i];
      num += (d2 - 2.0 * d1) * (d2 - 2.0 * d1);
      den += 4.0 * d1 * d1;
      dot += d2 * d1;
    }
    std::printf("[minimax_h3_anyflow2]   rows %d-%d: strength 2's delta "
                "is %.3f x strength 1's\n", r0, r1,
                den > 0.0 ? dot / (den / 4.0) : 0.0);
    *rms = std::sqrt(den / 4.0 / (double)((r1 - r0) * VPE));
    return den > 0.0 ? std::sqrt(num / den) : 1.0;
  };
  const auto kPin = H3::GemmRoute::kSteelBm32;

  // The curvature heads, folded for one interval.
  {
    auto m = H3::load(root, mc, cfg, false, {{heads.string(), 1.0f}});
    ASSERT_TRUE(m != nullptr);
    if (m == nullptr) { return; }
    m->set_gemm_route(kPin);
    ASSERT_TRUE(m->basis_heads());
    std::string berr;
    ASSERT_TRUE(m->set_basis_steps({0.3125f}, {0.6f}, {0.5f}, {0.5f},
                                   &berr));
    std::vector<float> v0, v1, v2;
    m->set_lora_scale(0, 0.0f);
    ASSERT_TRUE(run(m.get(), 0, &v0));
    m->set_lora_scale(0, 1.0f);
    ASSERT_TRUE(run(m.get(), 0, &v1));
    const int band = m->last_band_rows();
    m->set_lora_scale(0, 2.0f);
    ASSERT_TRUE(run(m.get(), 0, &v2));
    // The scratch holds a band's rows: the first piece's end.
    const int cut = std::min(band > 0 ? band : n_video, n_video);
    double rms_a = 0.0, rms_b = 0.0;
    const double ea = lin(v0, v1, v2, 0, cut, &rms_a);
    const double eb = cut < n_video ? lin(v0, v1, v2, cut, n_video, &rms_b)
                                    : 1.0;
    std::printf("[minimax_h3_anyflow2] banded forward: %d video rows, band "
                "%d | before the cut: delta rms %.3e, off linear %.3e | "
                "past it: delta rms %.3e, off linear %.3e\n", n_video,
                band, rms_a, ea, rms_b, eb);
    EXPECT_TRUE(band > 0 && band < n_video);
    EXPECT_TRUE(rms_a > 1e-3 && rms_b > 1e-3);
    EXPECT_TRUE(ea < 0.05 && eb < 0.05);
    // A backward interval refused, naming its step and head.
    const bool back = m->set_basis_steps({0.6f}, {0.3125f}, {0.5f}, {0.5f},
                                         &berr);
    std::printf("[minimax_h3_anyflow2] backward: %s\n", berr.c_str());
    EXPECT_TRUE(!back && berr.find("backwards") != std::string::npos);
  }
  // A plain head LoRA: bound, applied on every row.
  {
    auto m = H3::load(root, mc, cfg, false, {{plain.string(), 1.0f}});
    ASSERT_TRUE(m != nullptr);
    if (m == nullptr) { return; }
    m->set_gemm_route(kPin);
    std::vector<float> v0, v1, v2;
    m->set_lora_scale(0, 0.0f);
    ASSERT_TRUE(run(m.get(), -1, &v0));
    m->set_lora_scale(0, 1.0f);
    ASSERT_TRUE(run(m.get(), -1, &v1));
    m->set_lora_scale(0, 2.0f);
    ASSERT_TRUE(run(m.get(), -1, &v2));
    double rms = 0.0;
    const double e = lin(v0, v1, v2, 0, n_video, &rms);
    std::printf("[minimax_h3_anyflow2] plain head LoRA: %d modules, delta "
                "rms %.3e, off linear %.3e\n", m->lora_modules(), rms, e);
    EXPECT_TRUE(m->lora_modules() == 1 && rms > 1e-3 && e < 0.05);
  }
  // Blocks in this model's names, heads in diffusers': refused, not one
  // half dropped.
  {
    const fs::path mixed = dir / "mixed.safetensors";
    ASSERT_TRUE(write_st_(mixed, {
        {"blocks.0.attn.qkv_proj.lora_A.weight", {R, H}},
        {"blocks.0.attn.qkv_proj.lora_B.weight", {H, R}},
        {"proj_out.lora_A.weight", {R, H}},
        {"proj_out.lora_B.weight", {VPE, R}}}, 17u, 0.01f));
    std::string lerr;
    std::unique_ptr<H3> m;
    try {
      m = H3::load(root, mc, cfg, false, {{mixed.string(), 1.0f}});
    } catch (const std::exception& e) {
      lerr = e.what();
    }
    std::printf("[minimax_h3_anyflow2] two spellings: %s\n", lerr.c_str());
    EXPECT_TRUE(m == nullptr && lerr.find("one spelling") !=
                                    std::string::npos);
  }
  // The head the copies repeat replaced by another adapter: refused.
  {
    auto m = H3::load(root, mc, cfg, false,
                      {{heads.string(), 1.0f}, {over.string(), 1.0f}});
    ASSERT_TRUE(m != nullptr);
    if (m == nullptr) { return; }
    std::string berr;
    const bool ok = m->set_basis_steps({0.3125f}, {0.6f}, {0.5f}, {0.5f},
                                       &berr);
    std::printf("[minimax_h3_anyflow2] replaced head: %s\n", berr.c_str());
    EXPECT_TRUE(!ok && berr.find("replaces") != std::string::npos);
  }
  fs::remove_all(dir, ec);
}

// ON THE REAL DiT: AnyFlow 2.0's rules in the denoise -- its curvature
// heads, and a single-head file (no basis heads, the same contract):
// Euler on its grid alone (res_multistep and re-noising refused), and
// MotionCache asked for is never armed. Its window and warm-up as wide
// as they go, so it would arm on a release's four steps.
TEST(minimax_h3_anyflow2, the_denoise_keeps_its_rules)
{
  const char* root = std::getenv("VPIPE_MINIMAX_H3_TEST_MODEL_PATH");
  if (root == nullptr || *root == '\0') {
    std::printf("[minimax_h3_anyflow2] SKIP: "
                "VPIPE_MINIMAX_H3_TEST_MODEL_PATH unset\n");
    return;
  }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  H3::Config cfg;
  std::string err;
  ASSERT_TRUE(H3::config_from_json(root, cfg, &err));
  cfg.n_layers = 1;
  const int H = cfg.hidden, VPE = cfg.video_patch_elems();
  const int AC = cfg.audio_channels, R = 8, B = 4;
  const fs::path dir = tmp_("rules");
  std::error_code ec;
  fs::create_directories(dir, ec);
  {
    std::ofstream o(dir / "inference.yml");
    o << "models:\n  scheduler_cfg:\n    final_step_size_scale: 0.5\n"
         "  transformer_cfg:\n    continuous_basis_cfg:\n"
         "      num_horizon_basis: " << B << "\nval:\n  sample_cfg:\n"
         "    num_inference_steps: 4\n";
  }
  const std::string P = "ema.base_model.model.";
  const fs::path heads = dir / "heads.safetensors";
  ASSERT_TRUE(write_st_(heads, {
      {P + "proj_out.basis_proj.lora_A.weight", {R, H}},
      {P + "proj_out.basis_proj.lora_B.weight", {B * VPE, R}},
      {P + "audio_proj_out.basis_proj.lora_A.weight", {R, H}},
      {P + "audio_proj_out.basis_proj.lora_B.weight", {B * AC, R}}},
      7u, 0.05f));
  const fs::path single = dir / "single.safetensors";
  ASSERT_TRUE(write_st_(single, {
      {P + "proj_out.lora_A.weight", {R, H}},
      {P + "proj_out.lora_B.weight", {VPE, R}}}, 11u, 0.05f));

  h3::PackedLayout L;
  const std::vector<int> tags(8, h3::kTextTag);
  ASSERT_TRUE(h3::build_packed_sequence(tags, 2, 12, 20, 8, cfg.patch_h,
                                        cfg.patch_w, h3::kAudioChannels,
                                        {}, &L));
  const int vrows = (int)L.video_indices.size();
  std::vector<float> tf(tags.size() * (std::size_t)cfg.text_dim);
  for (std::size_t i = 0; i < tf.size(); ++i) {
    tf[i] = 0.02f * (float)((int)(i * 37 % 23) - 11);
  }
  const auto tb = to_bf16_buf_(mc, tf);
  ASSERT_TRUE(!tb.empty());
  namespace a = genai::accel;
  FlexData bag = FlexData::make_object();
  a::set_flag(&bag, a::kMotionCache, true);
  a::set_real(&bag, a::kMotionCacheThreshold, 1e9);
  a::set_integer(&bag, a::kMotionCacheWarmup, 1);
  a::set_integer(&bag, a::kMotionCacheMaxSkips, 2);
  a::set_real(&bag, a::kMotionCacheStart, 0.0);
  a::set_real(&bag, a::kMotionCacheEnd, 1.0);
  a::set_integer(&bag, a::kMotionCacheSubsample, 2);
  struct Run {
    genai::DenoiseReport rep;
    bool ok = false;
    std::string err;
  };
  auto run = [&](H3* m, genai::StepUpdate up) {
    Run r;
    std::vector<float> v((std::size_t)vrows * VPE),
        au((std::size_t)L.num_audio_rows * AC);
    for (std::size_t i = 0; i < v.size(); ++i) {
      v[i] = 0.1f * (float)((int)(i * 31 % 19) - 9);
    }
    for (std::size_t i = 0; i < au.size(); ++i) {
      au[i] = 0.1f * (float)((int)(i * 17 % 13) - 6);
    }
    genai::DenoiseRequest q;
    q.dit = m;
    q.layout = &L;
    q.text = &tb;
    q.video = v.data();
    q.audio = au.data();
    q.num_steps = 8;   // the contract's 4 run
    q.video_grid_h = 12 / cfg.patch_h;
    q.video_grid_w = 20 / cfg.patch_w;
    q.accel = &bag;
    q.update = up;
    q.report = &r.rep;
    r.ok = genai::denoise(q, &r.err);
    return r;
  };
  for (const fs::path& f : {heads, single}) {
    auto m = H3::load(root, mc, cfg, false, {{f.string(), 1.0f}});
    ASSERT_TRUE(m != nullptr);
    if (m == nullptr) { return; }
    const bool live = m->anyflow2_live(), basis = m->basis_heads();
    const Run e = run(m.get(), genai::StepUpdate::kAuto);
    const Run rm = run(m.get(), genai::StepUpdate::kResMultistep);
    const Run rn = run(m.get(), genai::StepUpdate::kRenoise);
    std::printf("[minimax_h3_anyflow2] %s: live %d, basis heads %d | Euler "
                "%s, %d steps, %d forwards, %d reused, MotionCache armed %d "
                "| res_multistep %s | renoise %s\n",
                f.filename().string().c_str(), live, basis,
                e.ok ? "ran" : e.err.c_str(), e.rep.steps, e.rep.forwards,
                e.rep.reused, e.rep.motion_cache,
                rm.ok ? "RAN" : rm.err.c_str(),
                rn.ok ? "RAN" : rn.err.c_str());
    EXPECT_TRUE(live && basis == (f == heads));
    EXPECT_TRUE(e.ok && e.rep.steps == 4 && e.rep.reused == 0 &&
                !e.rep.motion_cache);
    EXPECT_TRUE(!rm.ok && rm.err.find("Euler") != std::string::npos);
    EXPECT_TRUE(!rn.ok && rn.err.find("Euler") != std::string::npos);

    // A SECOND PASS over the grid's last 2 is the rest of the clip: its
    // heads those of steps 2 and 3, folded by interval, not steps 0 and 1.
    const auto* sc = m->sampling_contract();
    ASSERT_TRUE(sc != nullptr);
    std::vector<float> v0((std::size_t)vrows * VPE),
        a0((std::size_t)L.num_audio_rows * AC);
    for (std::size_t i = 0; i < v0.size(); ++i) {
      v0[i] = 0.1f * (float)((int)(i * 31 % 19) - 9);
    }
    for (std::size_t i = 0; i < a0.size(); ++i) {
      a0[i] = 0.1f * (float)((int)(i * 17 % 13) - 6);
    }
    auto go = [&](std::vector<float>* v, std::vector<float>* au, int stop,
                  const std::vector<double>& tail) {
      genai::DenoiseRequest q;
      q.dit = m.get();
      q.layout = &L;
      q.text = &tb;
      q.video = v->data();
      q.audio = au->data();
      q.num_steps = tail.empty() ? 4 : (int)tail.size() - 1;
      q.video_grid_h = 12 / cfg.patch_h;
      q.video_grid_w = 20 / cfg.patch_w;
      if (!tail.empty()) {
        q.refine_sigmas = tail;
        q.refine_audio = true;
        q.refine_contract = genai::DenoiseRequest::RefineContract::kGrid;
      }
      if (stop > 0) {
        q.progress = [stop](int s, int) { return s < stop; };
      }
      std::string e2;
      return genai::denoise(q, &e2);
    };
    auto wv = v0, wa = a0, sv = v0, sa = a0;
    ASSERT_TRUE(go(&wv, &wa, 0, {}));
    go(&sv, &sa, 2, {});
    ASSERT_TRUE(go(&sv, &sa, 0, MiniMaxH3Scheduler::contract_tail(
        sc->sigmas, sc->shift_f32, 12.0, 2)));
    double d = 0, n = 0, da = 0, na = 0;
    for (std::size_t i = 0; i < wv.size(); ++i) {
      d += std::pow((double)sv[i] - wv[i], 2);
      n += std::pow((double)wv[i], 2);
    }
    for (std::size_t i = 0; i < wa.size(); ++i) {
      da += std::pow((double)sa[i] - wa[i], 2);
      na += std::pow((double)wa[i], 2);
    }
    std::printf("  the grid's last 2 after a stop: picture %.2e, sound "
                "%.2e off the whole\n", std::sqrt(d / n), std::sqrt(da / na));
    EXPECT_TRUE(std::sqrt(d / n) < 1e-4 && std::sqrt(da / na) < 1e-4);
  }
  fs::remove_all(dir, ec);
}
