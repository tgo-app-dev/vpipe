// Qwen4 (model_type qwen4_moe; Qwen/Qwen4-35B-A3B): Qwen3.8-Flash-Next's
// modules (MetalQwenModel's hyper-connection mode) at 2048 wide, published
// in bf16 -- its routed experts read as Hugging Face stores them (the
// dense_moe_gather_* / dense_grouped_* kernels), its own chat protocol
// (Qwen4ChatTemplate).
//
// Env: VPIPE_QWEN4_TEST_MODEL_PATH (the repo root), VPIPE_QWEN4_GOLDEN
// (a dir written by tools/dump_qwen4_exp_golden.py over the release),
// VPIPE_QWEN4_CACHE_MB (the expert cache; 0 = every expert resident).

#include "minitest.h"
#include "apple-silicon/metal-compute/metal-compute.h"
#include "common/media-line.h"
#include "common/session.h"
#include "generative-models/chat-template.h"
#include "generative-models/model-loader.h"
#include "generative-models/moe-expert-cache.h"
#include "generative-models/llama3/metal-llama-weights.h"
#include "generative-models/qwen3/metal-qwen-model.h"
#include "generative-models/qwen3/metal-qwen-vision.h"
#include "generative-models/shared/dflash-drafter.h"
#include "generative-models/shared/gguf-convert.h"
#include "generative-models/shared/gguf-file.h"
#include "generative-models/tokenizer.h"
#include "generative-models/weight-set.h"
#include "stages/gpu-telemetry.h"
#include "stages/model-memory-host.h"
#include "generative-models/lm-run-memory.h"
#include "common/flex-bag.h"
#include "common/memory-owner.h"
#include "generative-models/generative-model-manager.h"
#include "generative-models/lm-gguf-head.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

using namespace vpipe;
using vpipe::metal_compute::MetalCompute;

namespace {

std::uint16_t
to_bf16_(float f)
{
  std::uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return (std::uint16_t)(u >> 16);
}

double
from_bf16_(std::uint16_t h)
{
  const std::uint32_t u = (std::uint32_t)h << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

std::uint16_t
to_f16_(double d)
{
  const _Float16 h = (_Float16)d;
  std::uint16_t u;
  std::memcpy(&u, &h, 2);
  return u;
}

double
from_f16_(std::uint16_t u)
{
  _Float16 h;
  std::memcpy(&h, &u, 2);
  return (double)h;
}

template <typename T>
std::vector<T>
read_raw_(const std::string& path)
{
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) { return {}; }
  const std::streamsize n = f.tellg();
  f.seekg(0);
  std::vector<T> v((std::size_t)n / sizeof(T));
  f.read(reinterpret_cast<char*>(v.data()), n);
  return v;
}

double
rel_l2_(const float* ref, const float* got, std::size_t n)
{
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double d = (double)got[i] - ref[i];
    num += d * d;
    den += (double)ref[i] * ref[i];
  }
  return den > 0.0 ? std::sqrt(num / den) : 0.0;
}

// The release's HF tokenizer (tokenizer-compat/: the reference's own is
// tiktoken + Python over the same vocabulary and added tokens) -- or a
// GGUF's own (VPIPE_QWEN4_TEST_MODEL_PATH a llama.cpp quantization's
// folder or first file).
std::unique_ptr<genai::Tokenizer>
tokenizer_of_(const std::string& dir, const Session& sess)
{
  std::string p = dir + "/tokenizer.json";
  if (!std::filesystem::exists(p)) {
    p = dir + "/tokenizer-compat/tokenizer.json";
  }
  if (!std::filesystem::exists(p)) {
    const std::string gp = genai::find_gguf_in_dir(dir);
    auto g = gp.empty() ? std::nullopt : genai::GgufFile::open(gp);
    if (g) { return genai::Tokenizer::from_gguf(*g, &sess); }
  }
  return genai::Tokenizer::from_huggingface_json(p, &sess);
}

// The release, loaded as the golden tests run it: bf16 (VPIPE_QWEN4_F16=1:
// f16), its routed experts through a cache of VPIPE_QWEN4_CACHE_MB (default
// 24 GB; 0 = every expert resident -- 64 GB of them).
std::unique_ptr<genai::MetalQwenModel>
load_q4_(Session& sess, genai::MetalQwenModel::Config* out = nullptr)
{
  const char* mp = std::getenv("VPIPE_QWEN4_TEST_MODEL_PATH");
  MetalCompute* mc = sess.metal_compute();
  if (mp == nullptr || mc == nullptr) { return nullptr; }
  genai::ModelLoader loader(&sess);
  const auto mcfg = loader.load_config(mp);
  if (!mcfg.has_value()) { return nullptr; }
  genai::MetalQwenModel::Config c =
      genai::MetalQwenModel::config_from(*mcfg);
  c.use_bf16 = std::getenv("VPIPE_QWEN4_F16") == nullptr;
  c.page_tokens = 256;
  c.max_pages = 64;
  c.max_seq = 8192;
  std::size_t cache_mb = 24576;
  if (const char* e = std::getenv("VPIPE_QWEN4_CACHE_MB")) {
    cache_mb = (std::size_t)std::atoll(e);
  }
  c.expert_cache_bytes = cache_mb << 20;
  // A standalone MTP head over the GGUF's own (VPIPE_QWEN4_MTP_HEAD: an
  // MTP/mtp-*.gguf), laid over it as MetalQwenModelExec lays it.
  const char* head = std::getenv("VPIPE_QWEN4_MTP_HEAD");
  c.gguf_head = head != nullptr ? head : "";
  if (out != nullptr) { *out = c; }
  genai::LmGgufHead scope(c.gguf_head);
  return genai::MetalQwenModel::load(mp, mc, c);
}

// The prompt the speculative tests decode after: the golden's ids less
// its last 20 (VPIPE_QWEN4_GOLDEN), else a passage of prose and code
// tokenized by the model's own tokenizer.
std::vector<std::int32_t>
spec_prompt_(const Session& sess)
{
  if (const char* gp = std::getenv("VPIPE_QWEN4_GOLDEN")) {
    const auto all = read_raw_<std::int32_t>(std::string(gp) + "/ids.i32");
    if (all.size() < 32) { return {}; }
    return {all.begin(), all.end() - 20};
  }
  const char* mp = std::getenv("VPIPE_QWEN4_TEST_MODEL_PATH");
  if (mp == nullptr) { return {}; }
  const auto tok = tokenizer_of_(mp, sess);
  if (tok == nullptr) { return {}; }
  static const char* kText =
      "The lighthouse keeper climbed the spiral stairs each evening, "
      "counting the steps as his father had taught him: one hundred and "
      "twelve, no more and no fewer. At the top he trimmed the wick, "
      "polished the great lens and wrote the hour in the log.\n\n"
      "Below is a Python function that returns the n-th Fibonacci number "
      "with memoization, followed by a short explanation of how it works."
      "\n\n```python\nfrom functools import lru_cache\n\n"
      "@lru_cache(maxsize=None)\ndef fib(n: int) -> int:\n";
  const auto ids = tok->encode(kText);
  return {ids.begin(), ids.end()};
}

std::int32_t
argmax_(const float* v, std::size_t n)
{
  std::size_t a = 0;
  for (std::size_t i = 1; i < n; ++i) {
    if (v[i] > v[a]) { a = i; }
  }
  return (std::int32_t)a;
}

}  // namespace

// The unquantized expert kernels against f64, at Qwen4's widths (H 2048,
// I 512): the pair gathers over the SPLIT gate|up (gate rows, then up rows
// -- experts.gate_up_proj as stored) and the down stack, the steel grouped
// GEMMs over 32-row sorted tiles, and their matrix-core twins where the
// GPU has them. The weights are bf16 values (exact in f16 at these
// magnitudes), so both element types see the same model.
TEST(qwen4_kernels, dense_experts_match_f64)
{
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  using metal_compute::CommandStream;
  using metal_compute::ComputeEncoder;
  using metal_compute::SharedBuffer;
  constexpr int E = 6, H = 2048, I = 512, M = 75, TOPK = 4;
  constexpr int NP = M * TOPK;
  std::uint32_t rng = 20261203u;
  auto next = [&]() {
    rng = rng * 1664525u + 1013904223u;
    return rng;
  };
  auto unif = [&]() { return (next() >> 8) * (1.0 / 16777216.0); };
  // gate_up [E, 2I, H] split, down [E, H, I]
  std::vector<std::uint16_t> wgu((std::size_t)E * 2 * I * H),
      wdn((std::size_t)E * H * I);
  for (auto& v : wgu) { v = to_bf16_((float)(0.06 * (unif() - 0.5))); }
  for (auto& v : wdn) { v = to_bf16_((float)(0.08 * (unif() - 0.5))); }
  std::vector<std::uint16_t> xb((std::size_t)M * H);
  for (auto& v : xb) { v = to_bf16_((float)(2.0 * unif() - 1.0)); }
  std::vector<std::int32_t> eid(NP);
  for (int p = 0; p < NP; ++p) {
    const int r = (int)(next() % 23u);
    eid[p] = r < 20 ? r % 5 : 5;      // expert 5 rare: mostly padding
  }
  // f64 gate|up -> silu(g) * u, unrounded.
  std::vector<double> act_ref((std::size_t)NP * I);
  for (int p = 0; p < NP; ++p) {
    const int e = eid[p], t = p / TOPK;
    for (int g = 0; g < I; ++g) {
      double a = 0.0, u = 0.0;
      const std::size_t rg = ((std::size_t)e * 2 * I + g) * H;
      const std::size_t ru = ((std::size_t)e * 2 * I + I + g) * H;
      for (int k = 0; k < H; ++k) {
        const double xv = from_bf16_(xb[(std::size_t)t * H + k]);
        a += xv * from_bf16_(wgu[rg + k]);
        u += xv * from_bf16_(wgu[ru + k]);
      }
      act_ref[(std::size_t)p * I + g] = a / (1.0 + std::exp(-a)) * u;
    }
  }
  // Sorted 32-row tiles: per expert its pairs in pair order, padded, then
  // one pad tile.
  std::vector<std::int32_t> srow, sdst, t2e;
  for (int e = 0; e < E; ++e) {
    std::vector<int> ps;
    for (int p = 0; p < NP; ++p) {
      if (eid[p] == e) { ps.push_back(p); }
    }
    const int tiles = ((int)ps.size() + 31) / 32;
    for (int t = 0; t < tiles; ++t) { t2e.push_back(e); }
    for (int k = 0; k < tiles * 32; ++k) {
      srow.push_back(k < (int)ps.size() ? ps[k] / TOPK : -1);
      sdst.push_back(k < (int)ps.size() ? ps[k] : -1);
    }
  }
  t2e.push_back(-1);
  for (int k = 0; k < 32; ++k) {
    srow.push_back(-1);
    sdst.push_back(-1);
  }
  const int npad = (int)srow.size();
  auto upload = [&](const void* p, std::size_t n) {
    SharedBuffer b = mc->make_shared_buffer(n);
    std::memcpy(b.contents(), p, n);
    return b;
  };
  SharedBuffer beid = upload(eid.data(), eid.size() * 4),
               bsrow = upload(srow.data(), srow.size() * 4),
               bsdst = upload(sdst.data(), sdst.size() * 4),
               bt2e = upload(t2e.data(), t2e.size() * 4);
  for (const bool bf16 : {false, true}) {
    auto conv = [&](const std::vector<std::uint16_t>& v) {
      std::vector<std::uint16_t> o(v.size());
      for (std::size_t i = 0; i < v.size(); ++i) {
        o[i] = bf16 ? v[i] : to_f16_(from_bf16_(v[i]));
      }
      return o;
    };
    auto rd = [&](std::uint16_t u) {
      return bf16 ? from_bf16_(u) : from_f16_(u);
    };
    auto rnd = [&](double d) {
      return bf16 ? from_bf16_(to_bf16_((float)d)) : from_f16_(to_f16_(d));
    };
    std::vector<double> part_ref((std::size_t)NP * H);
    for (int p = 0; p < NP; ++p) {
      const std::size_t r0 = (std::size_t)eid[p] * H;
      for (int n = 0; n < H; ++n) {
        double acc = 0.0;
        for (int k = 0; k < I; ++k) {
          acc += rnd(act_ref[(std::size_t)p * I + k]) *
                 from_bf16_(wdn[(r0 + n) * I + k]);
        }
        part_ref[(std::size_t)p * H + n] = acc;
      }
    }
    const auto c_gu = conv(wgu), c_dn = conv(wdn), c_x = conv(xb);
    SharedBuffer bgu = upload(c_gu.data(), c_gu.size() * 2),
                 bdn = upload(c_dn.data(), c_dn.size() * 2),
                 bx = upload(c_x.data(), c_x.size() * 2);
    const std::string sfx = bf16 ? "_bf16" : "";
    auto lib_d = mc->load_library("dense_gemm" + sfx);
    auto lib_q = mc->load_library("affine_qmm_steel" + sfx);
    auto f_gs = lib_d.function("dense_moe_gather_swiglu_split");
    auto f_gd = lib_d.function("dense_moe_gather_down_x");
    auto f_qs = lib_q.function("dense_grouped_swiglu_split");
    auto f_qd = lib_q.function("dense_grouped_down");
    const bool ok = f_gs.valid() && f_gd.valid() && f_qs.valid() &&
                    f_qd.valid();
    ASSERT_TRUE(ok);
    if (!ok) { return; }
    // The matrix-core twins: only on a GPU with matrix cores.
    metal_compute::ComputeLibrary lib_n;
    metal_compute::ComputeFunction f_ns, f_nd;
    if (mc->supports_matrix_cores()) {
      lib_n = mc->load_library("affine_qmm_grouped_nax" + sfx);
      f_ns = lib_n.function("dense_grouped_swiglu_split_nax");
      f_nd = lib_n.function("dense_grouped_down_nax");
      ASSERT_TRUE(f_ns.valid() && f_nd.valid());
    }
    const bool nax = f_ns.valid() && f_nd.valid();
    SharedBuffer act = mc->make_shared_buffer((std::size_t)NP * I * 2),
                 part = mc->make_shared_buffer((std::size_t)NP * H * 2),
                 gact = mc->make_shared_buffer((std::size_t)npad * I * 2),
                 gpart = mc->make_shared_buffer((std::size_t)NP * H * 2),
                 nact = mc->make_shared_buffer((std::size_t)npad * I * 2),
                 npart = mc->make_shared_buffer((std::size_t)NP * H * 2);
    CommandStream st = mc->make_command_stream();
    {
      ComputeEncoder enc = st.begin_compute();
      enc.set_function(f_gs);
      enc.set_buffer(0, bgu); enc.set_buffer(3, bx); enc.set_buffer(4, act);
      enc.set_constant(5, H); enc.set_constant(6, 2 * I);
      enc.set_buffer(7, beid); enc.set_constant(8, TOPK);
      enc.dispatch({32, (unsigned)(I / 2), (unsigned)NP}, {32, 2, 1});
      enc.set_function(f_gd);
      enc.set_buffer(0, bdn); enc.set_buffer(3, act); enc.set_buffer(4, part);
      enc.set_constant(5, I); enc.set_constant(6, H);
      enc.set_buffer(7, beid);
      enc.dispatch({32, (unsigned)(H / 4), (unsigned)NP}, {32, 2, 1});
      auto grouped = [&](const metal_compute::ComputeFunction& fs,
                         const metal_compute::ComputeFunction& fd,
                         const SharedBuffer& ga, const SharedBuffer& gp,
                         int bn) {
        const unsigned my = (unsigned)(((npad + 31) / 32) * 2);
        enc.set_function(fs);
        enc.set_buffer(0, bgu); enc.set_buffer(3, bx); enc.set_buffer(4, ga);
        enc.set_constant(5, H); enc.set_constant(6, 2 * I);
        enc.set_constant(7, npad); enc.set_buffer(8, bt2e);
        enc.set_buffer(9, bsrow);
        enc.dispatch({(unsigned)(((2 * I + bn - 1) / bn) * 32), my, 2},
                     {32, 2, 2});
        enc.set_function(fd);
        enc.set_buffer(0, bdn); enc.set_buffer(3, ga); enc.set_buffer(4, gp);
        enc.set_constant(5, I); enc.set_constant(6, H);
        enc.set_constant(7, npad); enc.set_buffer(8, bt2e);
        enc.set_buffer(9, bsdst);
        enc.dispatch({(unsigned)(((H + bn - 1) / bn) * 32), my, 2},
                     {32, 2, 2});
      };
      grouped(f_qs, f_qd, gact, gpart, 32);
      if (nax) { grouped(f_ns, f_nd, nact, npart, 64); }
    }
    ASSERT_TRUE(st.commit().wait_ok());
    auto rel = [&](const std::vector<double>& ref, const SharedBuffer& got,
                   int W, const std::vector<std::int32_t>* sd) {
      const auto* g = static_cast<const std::uint16_t*>(got.contents());
      std::vector<int> row_of(NP);
      for (int p = 0; p < NP; ++p) { row_of[p] = p; }
      if (sd != nullptr) {
        for (std::size_t k = 0; k < sd->size(); ++k) {
          if ((*sd)[k] >= 0) { row_of[(*sd)[k]] = (int)k; }
        }
      }
      double num = 0.0, den = 0.0;
      for (int p = 0; p < NP; ++p) {
        for (int c = 0; c < W; ++c) {
          const double r = ref[(std::size_t)p * W + c];
          const double v = rd(g[(std::size_t)row_of[p] * W + c]);
          num += (v - r) * (v - r);
          den += r * r;
        }
      }
      return std::sqrt(num / den);
    };
    const double ea = rel(act_ref, act, I, nullptr);
    const double ep = rel(part_ref, part, H, nullptr);
    const double qa = rel(act_ref, gact, I, &sdst);
    const double qp = rel(part_ref, gpart, H, nullptr);
    const double na = nax ? rel(act_ref, nact, I, &sdst) : 0.0;
    const double np_ = nax ? rel(part_ref, npart, H, nullptr) : 0.0;
    std::printf("[qwen4] bf16 experts vs f64 (%s): gather act %.2e part "
                "%.2e, steel %.2e / %.2e, matrix cores %s\n",
                bf16 ? "bf16" : "f16", ea, ep, qa, qp,
                nax ? (std::to_string(na) + " / " + std::to_string(np_))
                          .c_str()
                    : "n/a");
    // The outputs' storage rounding: ~2e-3 in bf16, ~3e-4 in f16. A gate
    // row read as an up row, a wrong expert or lane is O(1).
    const double bar = bf16 ? 6e-3 : 1.5e-3;
    EXPECT_TRUE(ea < bar && ep < bar);
    EXPECT_TRUE(qa < bar && qp < bar);
    EXPECT_TRUE(!nax || (na < bar && np_ < bar));
  }
}

// A decode step's and a verify's MoE in two launches over unquantized
// experts (dense_moe_up_fused / _down_fused): each pair's activations,
// the shared expert and its gate and the combine against f64 at the
// outputs' storage rounding -- a gate row read as an up row, a pair's
// weight on another pair, the shared expert ungated are each O(1) -- and
// the pairs beside the pair gather's (8 values a lane where the fused
// launch reads 32: other sums, the same values to a rounding).
// VPIPE_DENSE_MOE_BENCH=<layers> times the two launches at Qwen4's widths
// (VPIPE_MC_CMDBUF_SPLIT=0).
TEST(qwen4_kernels, dense_fused_moe_matches_f64)
{
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  using metal_compute::CommandStream;
  using metal_compute::ComputeEncoder;
  using metal_compute::SharedBuffer;
  constexpr int E = 12, H = 2048, I = 512, Sh = 512, TOPK = 8;
  std::uint32_t rng = 20261204u;
  auto next = [&]() {
    rng = rng * 1664525u + 1013904223u;
    return rng;
  };
  auto unif = [&]() { return (next() >> 8) * (1.0 / 16777216.0); };
  std::vector<std::uint16_t> wgu((std::size_t)E * 2 * I * H),
      wdn((std::size_t)E * H * I), sgu((std::size_t)2 * Sh * H),
      sdn((std::size_t)H * Sh), sg((std::size_t)H);
  for (auto& v : wgu) { v = to_bf16_((float)(0.06 * (unif() - 0.5))); }
  for (auto& v : wdn) { v = to_bf16_((float)(0.08 * (unif() - 0.5))); }
  for (auto& v : sgu) { v = to_bf16_((float)(0.06 * (unif() - 0.5))); }
  for (auto& v : sdn) { v = to_bf16_((float)(0.08 * (unif() - 0.5))); }
  for (auto& v : sg) { v = to_bf16_((float)(0.05 * (unif() - 0.5))); }
  auto upload = [&](const void* p, std::size_t n) {
    SharedBuffer b = mc->make_shared_buffer(n);
    std::memcpy(b.contents(), p, n);
    return b;
  };
  int ran = 0;
  for (const bool bf16 : {false, true}) {
    auto conv = [&](const std::vector<std::uint16_t>& v) {
      std::vector<std::uint16_t> o(v.size());
      for (std::size_t i = 0; i < v.size(); ++i) {
        o[i] = bf16 ? v[i] : to_f16_(from_bf16_(v[i]));
      }
      return o;
    };
    auto rd = [&](std::uint16_t u) {
      return bf16 ? from_bf16_(u) : from_f16_(u);
    };
    auto rnd = [&](double d) {
      return bf16 ? from_bf16_(to_bf16_((float)d)) : from_f16_(to_f16_(d));
    };
    const auto c_gu = conv(wgu), c_dn = conv(wdn), c_sgu = conv(sgu),
               c_sdn = conv(sdn), c_sg = conv(sg);
    SharedBuffer bgu = upload(c_gu.data(), c_gu.size() * 2),
                 bdn = upload(c_dn.data(), c_dn.size() * 2),
                 bsgu = upload(c_sgu.data(), c_sgu.size() * 2),
                 bsdn = upload(c_sdn.data(), c_sdn.size() * 2),
                 bsg = upload(c_sg.data(), c_sg.size() * 2);
    const std::string sfx = bf16 ? "_bf16" : "";
    auto lib_d = mc->load_library("dense_gemm" + sfx);
    auto lib_x = mc->load_library("dense_decode" + sfx);
    auto f_up = lib_x.function("dense_moe_up_fused");
    auto f_dn = lib_x.function("dense_moe_down_fused");
    auto f_gs = lib_d.function("dense_moe_gather_swiglu_split");
    const bool ok = f_up.valid() && f_dn.valid() && f_gs.valid();
    ASSERT_TRUE(ok);
    if (!ok) { return; }
    for (const int M : {1, 3, 8}) {
      const int NP = M * TOPK;
      std::vector<std::uint16_t> xb((std::size_t)M * H);
      for (auto& v : xb) { v = to_bf16_((float)(2.0 * unif() - 1.0)); }
      const auto c_x = conv(xb);
      // each row's picks distinct experts, weights summing to ~1
      std::vector<std::int32_t> eid(NP);
      std::vector<std::uint16_t> pw(NP);
      for (int m = 0; m < M; ++m) {
        std::vector<int> pool(E);
        for (int e = 0; e < E; ++e) { pool[e] = e; }
        for (int j = 0; j < TOPK; ++j) {
          const int k = j + (int)(next() % (unsigned)(E - j));
          std::swap(pool[j], pool[k]);
          eid[m * TOPK + j] = pool[j];
          const double wv = 0.05 + 0.2 * unif();
          pw[m * TOPK + j] = bf16 ? to_bf16_((float)wv) : to_f16_(wv);
        }
      }
      SharedBuffer bx = upload(c_x.data(), c_x.size() * 2),
                   beid = upload(eid.data(), eid.size() * 4),
                   bpw = upload(pw.data(), pw.size() * 2),
                   act = mc->make_shared_buffer((std::size_t)NP * I * 2),
                   gact = mc->make_shared_buffer((std::size_t)NP * I * 2),
                   ssg = mc->make_shared_buffer((std::size_t)M * Sh * 2),
                   gate = mc->make_shared_buffer((std::size_t)M * 2),
                   out = mc->make_shared_buffer((std::size_t)M * H * 2);
      CommandStream st = mc->make_command_stream();
      {
        ComputeEncoder enc = st.begin_compute();
        const int Y = std::max({2 * I / 8, 2 * Sh / 8, M});
        enc.set_function(f_up);
        enc.set_buffer(0, bgu); enc.set_buffer(3, bx);
        enc.set_buffer(4, act);
        enc.set_constant(5, H); enc.set_constant(6, 2 * I);
        enc.set_buffer(7, beid); enc.set_constant(8, TOPK);
        enc.set_buffer(9, bsgu); enc.set_buffer(12, ssg);
        enc.set_constant(13, 2 * Sh);
        enc.set_buffer(14, bsg); enc.set_buffer(17, gate);
        enc.set_constant(18, M);
        enc.dispatch({32u * (unsigned)(NP + M + 1), (unsigned)(2 * Y), 1},
                     {32, 2, 1});
        enc.set_function(f_dn);
        enc.set_buffer(0, bdn); enc.set_buffer(3, act);
        enc.set_buffer(4, beid); enc.set_buffer(5, bpw);
        enc.set_buffer(6, bsdn); enc.set_buffer(9, ssg);
        enc.set_buffer(10, gate); enc.set_buffer(11, out);
        enc.set_constant(12, I); enc.set_constant(13, H);
        enc.set_constant(14, Sh); enc.set_constant(15, TOPK);
        const unsigned sgn = 2u * (TOPK + 1);
        enc.dispatch({32u * (unsigned)M, sgn * (unsigned)(H / 8), 1},
                     {32, sgn, 1});
        // the pair gather alone, for the bits
        enc.set_function(f_gs);
        enc.set_buffer(0, bgu); enc.set_buffer(3, bx);
        enc.set_buffer(4, gact);
        enc.set_constant(5, H); enc.set_constant(6, 2 * I);
        enc.set_buffer(7, beid); enc.set_constant(8, TOPK);
        enc.dispatch({32, (unsigned)(I / 2), (unsigned)NP}, {32, 2, 1});
      }
      ASSERT_TRUE(st.commit().wait_ok());
      // the gather's pairs: within an output rounding of the fused ones
      double gd = 0.0;
      {
        const auto* a = static_cast<const std::uint16_t*>(act.contents());
        const auto* b = static_cast<const std::uint16_t*>(gact.contents());
        double num = 0.0, den = 0.0;
        for (int i = 0; i < NP * I; ++i) {
          const double d = rd(a[i]) - rd(b[i]);
          num += d * d;
          den += rd(b[i]) * rd(b[i]);
        }
        gd = std::sqrt(num / den);
      }
      // f64 restatement: each pair's act and the shared act rounded as
      // stored, each pair's down rounded, the combine in f64
      const auto* ga = static_cast<const std::uint16_t*>(act.contents());
      const auto* gs = static_cast<const std::uint16_t*>(ssg.contents());
      std::vector<double> sact((std::size_t)M * Sh), gref(M),
          ref((std::size_t)M * H);
      double an = 0.0, ad = 0.0, sn = 0.0, sd = 0.0;
      for (int m = 0; m < M; ++m) {
        double gl = 0.0;
        for (int k = 0; k < H; ++k) {
          gl += from_bf16_(xb[(std::size_t)m * H + k]) * from_bf16_(sg[k]);
        }
        gref[m] = 1.0 / (1.0 + std::exp(-gl));
        for (int f = 0; f < Sh; ++f) {
          double a = 0.0, u = 0.0;
          for (int k = 0; k < H; ++k) {
            const double xv = from_bf16_(xb[(std::size_t)m * H + k]);
            a += xv * from_bf16_(sgu[((std::size_t)2 * f) * H + k]);
            u += xv * from_bf16_(sgu[((std::size_t)2 * f + 1) * H + k]);
          }
          const double v = a / (1.0 + std::exp(-a)) * u;
          sact[(std::size_t)m * Sh + f] = v;
          const double got = rd(gs[(std::size_t)m * Sh + f]);
          sn += (got - v) * (got - v);
          sd += v * v;
        }
        for (int j = 0; j < TOPK; ++j) {
          const int p = m * TOPK + j, e = eid[p];
          for (int f = 0; f < I; ++f) {
            double a = 0.0, u = 0.0;
            for (int k = 0; k < H; ++k) {
              const double xv = from_bf16_(xb[(std::size_t)m * H + k]);
              a += xv * from_bf16_(wgu[((std::size_t)e * 2 * I + f) * H + k]);
              u += xv *
                   from_bf16_(wgu[((std::size_t)e * 2 * I + I + f) * H + k]);
            }
            const double v = a / (1.0 + std::exp(-a)) * u;
            const double got = rd(ga[(std::size_t)p * I + f]);
            an += (got - v) * (got - v);
            ad += v * v;
          }
        }
        for (int h = 0; h < H; ++h) {
          double moe = 0.0;
          for (int j = 0; j < TOPK; ++j) {
            const int p = m * TOPK + j, e = eid[p];
            double part = 0.0;
            for (int k = 0; k < I; ++k) {
              part += rd(ga[(std::size_t)p * I + k]) *
                      from_bf16_(wdn[((std::size_t)e * H + h) * I + k]);
            }
            moe += rd(pw[p]) * rnd(part);
          }
          double sh = 0.0;
          for (int k = 0; k < Sh; ++k) {
            sh += rd(gs[(std::size_t)m * Sh + k]) *
                  from_bf16_(sdn[(std::size_t)h * Sh + k]);
          }
          ref[(std::size_t)m * H + h] = moe + gref[m] * rnd(sh);
        }
      }
      const auto* go = static_cast<const std::uint16_t*>(out.contents());
      const auto* gg = static_cast<const std::uint16_t*>(gate.contents());
      double on = 0.0, od = 0.0, gmax = 0.0;
      for (int i = 0; i < M * H; ++i) {
        const double d = rd(go[i]) - ref[i];
        on += d * d;
        od += ref[i] * ref[i];
      }
      for (int m = 0; m < M; ++m) {
        gmax = std::max(gmax, std::fabs(rd(gg[m]) - gref[m]));
      }
      const double ea = std::sqrt(an / ad), es = std::sqrt(sn / sd),
                   eo = std::sqrt(on / od);
      std::printf("[qwen4] fused dense MoE (%s, %d rows): pairs %.2e "
                  "from the gather's, %.2e from f64; shared %.2e, gate "
                  "%.1e, out %.2e\n",
                  bf16 ? "bf16" : "f16", M, gd, ea, es, gmax, eo);
      const double bar = bf16 ? 6e-3 : 1.5e-3;
      EXPECT_TRUE(gd < bar);
      EXPECT_TRUE(ea < bar && es < bar && eo < bar);
      EXPECT_TRUE(gmax < (bf16 ? 4e-3 : 5e-4));
      ++ran;
    }
  }
  EXPECT_TRUE(ran == 6);

  // ---- the bench: Qwen4's widths, a decode step's routes ------------------
  const char* bench = std::getenv("VPIPE_DENSE_MOE_BENCH");
  if (bench == nullptr) { return; }
  const char* split = std::getenv("VPIPE_MC_CMDBUF_SPLIT");
  if (split == nullptr || std::atoi(split) != 0) {
    std::printf("[dense_moe] set VPIPE_MC_CMDBUF_SPLIT=0\n");
    return;
  }
  constexpr int BE = 256;
  const int L = std::max(1, std::atoi(bench));
  struct Ly { SharedBuffer gu, dn, sgu, sdn, sg; };
  std::vector<Ly> ly((std::size_t)L);
  // _UNTRACKED=1: the weights untracked (no hazard tracking on them)
  const auto ht = std::getenv("VPIPE_DENSE_MOE_BENCH_UNTRACKED") != nullptr
                      ? metal_compute::HazardTracking::Untracked
                      : metal_compute::HazardTracking::Tracked;
  for (Ly& l : ly) {
    l.gu = mc->make_shared_buffer((std::size_t)BE * 2 * I * H * 2, 64, ht);
    l.dn = mc->make_shared_buffer((std::size_t)BE * H * I * 2, 64, ht);
    l.sgu = mc->make_shared_buffer((std::size_t)2 * Sh * H * 2, 64, ht);
    l.sdn = mc->make_shared_buffer((std::size_t)H * Sh * 2, 64, ht);
    l.sg = mc->make_shared_buffer((std::size_t)H * 2, 64, ht);
    for (SharedBuffer* b : {&l.gu, &l.dn, &l.sgu, &l.sdn, &l.sg}) {
      ASSERT_TRUE(!b->empty());
      if (b->empty()) { return; }
      auto* p = static_cast<std::uint16_t*>(b->contents());
      for (std::size_t i = 0; i < b->byte_size() / 2; ++i) {
        p[i] = to_bf16_((float)(0.05 * (unif() - 0.5)));
      }
    }
  }
  auto lib_b = mc->load_library("dense_decode_bf16");
  auto f_up = lib_b.function("dense_moe_up_fused");
  auto f_dn = lib_b.function("dense_moe_down_fused");
  // _COMMIT=1: a command buffer a layer; _SAME=1: every layer reads layer
  // 0's weights (a working set of one layer).
  const bool b_commit = std::getenv("VPIPE_DENSE_MOE_BENCH_COMMIT") != nullptr;
  const bool b_same = std::getenv("VPIPE_DENSE_MOE_BENCH_SAME") != nullptr;
  for (const int M : {1, 2, 4}) {
    const int NP = M * TOPK;
    std::vector<std::int32_t> eid((std::size_t)L * NP);
    for (auto& e : eid) { e = (int)(next() % (unsigned)BE); }
    std::vector<std::uint16_t> pw((std::size_t)NP, to_bf16_(0.125f)),
        xb((std::size_t)M * H, to_bf16_(0.5f));
    SharedBuffer beid = upload(eid.data(), eid.size() * 4),
                 bpw = upload(pw.data(), pw.size() * 2),
                 bx = upload(xb.data(), xb.size() * 2),
                 act = mc->make_shared_buffer((std::size_t)NP * I * 2),
                 ssg = mc->make_shared_buffer((std::size_t)M * Sh * 2),
                 gate = mc->make_shared_buffer((std::size_t)M * 2),
                 out = mc->make_shared_buffer((std::size_t)M * H * 2);
    double t_up = 0.0, t_dn = 0.0;
    GpuTelemetrySampler tel;
    CommandStream st = mc->make_command_stream();   // one queue, reused
    for (int which = 0; which < 2; ++which) {
      auto run_once = [&]() -> double {
        const auto w0 = std::chrono::steady_clock::now();
        {
          ComputeEncoder enc = st.begin_compute();
          for (int l0 = 0; l0 < L; ++l0) {
            const std::size_t eo = (std::size_t)l0 * NP * 4;
            const int l = b_same ? 0 : l0;
            if (b_commit && l0 > 0) {
              metal_compute::CommandStream::commit_and_reopen(enc);
            }
            if (which == 0) {
              const int Y = std::max({2 * I / 8, 2 * Sh / 8, M});
              enc.set_function(f_up);
              enc.set_buffer(0, ly[l].gu); enc.set_buffer(3, bx);
              enc.set_buffer(4, act);
              enc.set_constant(5, H); enc.set_constant(6, 2 * I);
              enc.set_buffer(7, beid, eo); enc.set_constant(8, TOPK);
              enc.set_buffer(9, ly[l].sgu); enc.set_buffer(12, ssg);
              enc.set_constant(13, 2 * Sh);
              enc.set_buffer(14, ly[l].sg); enc.set_buffer(17, gate);
              enc.set_constant(18, M);
              enc.dispatch({32u * (unsigned)(NP + M + 1),
                            (unsigned)(2 * Y), 1}, {32, 2, 1});
            } else {
              enc.set_function(f_dn);
              enc.set_buffer(0, ly[l].dn); enc.set_buffer(3, act);
              enc.set_buffer(4, beid, eo); enc.set_buffer(5, bpw);
              enc.set_buffer(6, ly[l].sdn); enc.set_buffer(9, ssg);
              enc.set_buffer(10, gate); enc.set_buffer(11, out);
              enc.set_constant(12, I); enc.set_constant(13, H);
              enc.set_constant(14, Sh); enc.set_constant(15, TOPK);
              const unsigned sgn = 2u * (TOPK + 1);
              enc.dispatch({32u * (unsigned)M, sgn * (unsigned)(H / 8), 1},
                           {32, sgn, 1});
            }
          }
        }
        auto f = st.commit();
        EXPECT_TRUE(f.wait_ok());
        // wall: a split stream's Fence times its last buffer alone
        return std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - w0)
            .count();
      };
      // warm the GPU for 2 s first: a short run from idle measures the
      // clock's ramp, not the kernel
      const auto warm0 = std::chrono::steady_clock::now();
      while (std::chrono::duration<double>(
                 std::chrono::steady_clock::now() - warm0).count() < 2.0) {
        (void)run_once();
      }
      if (which == 0) { tel.start(); }
      constexpr int kReps = 8;
      double sum = 0.0;
      for (int r = 0; r < kReps; ++r) { sum += run_once(); }
      (which == 0 ? t_up : t_dn) = sum / kReps;
    }
    const GpuTelemetry tm = tel.stop();
    // bytes a layer: every distinct expert a row picked once (random
    // picks rarely repeat), the shared expert and gate
    const double bu = (double)NP * 2 * I * H * 2 + 2.0 * Sh * H * 2 + H * 2;
    const double bd = (double)NP * H * I * 2 + (double)H * Sh * 2;
    std::printf("[dense_moe] %d rows: up %.1f us (%.0f GB/s), down %.1f us "
                "(%.0f GB/s) a layer over %d layers; clock %.0f MHz\n",
                M, t_up * 1e3 / L, bu * L / (t_up * 1e-3) / 1e9,
                t_dn * 1e3 / L, bd * L / (t_dn * 1e-3) / 1e9, L,
                tm.freq_mhz.ok ? tm.freq_mhz.avg : 0.0);
  }
}

// The 8- and 32-values-a-lane GEMVs at Qwen4's decode projections
// (VPIPE_DENSE_GEMV_BENCH=1; VPIPE_DENSE_GEMV_BENCH_ONE=1 one command
// buffer, else one a dispatch, queued; _CONC=1..3 a concurrent encoder,
// with barriers at 2 / 3). Bandwidth only: no check. MEASURED M5 Ultra, a
// buffer a dispatch: 645 / 541 / 620 / 432 GB/s against 898 / 601 / 828 /
// 1149 at the GDN in-projection, an output projection, q|k|v, the head.
// A projection's few rows on the matrix units (qmv_nax_rows.metal):
// every format and split against f64, and a row's outputs the same bits
// whatever rows run beside it -- what lets a verify row stay a decode row.
namespace {

struct NaxFmt { const char* name; int bits, group; };
const NaxFmt kNaxFmts[] = {{"w4g64", 4, 64}, {"w8g64", 8, 64},
                           {"w8g32", 8, 32}, {"dense", 16, 64},
                           {"dense128", 16, 128}};

// The kernel for `rows` (1..8, or 9..16) at a K split.
std::string
nax_rows_name_(const NaxFmt& f, int sk, int rows)
{
  return std::string("qmv_nax_") + f.name + "_s" + std::to_string(sk) +
         (rows > 16 ? "_r32" : rows > 8 ? "_r16" : "");
}

// Random weights of a format: codes (or the dense values) and the
// group's scale / bias, as stored (elt-rounded); `wd` the dequantized
// weight the f64 reference reads.
struct NaxWeights {
  std::vector<std::uint32_t> codes;
  std::vector<std::uint16_t> dense, s, b;
  std::vector<double> wd;
};

NaxWeights
nax_weights_(const NaxFmt& f, int N, int K, bool bf16, std::uint32_t seed)
{
  NaxWeights w;
  std::uint32_t st = seed;
  auto rnd = [&]() {
    st = st * 1664525u + 1013904223u;
    return (st >> 8) / 16777216.0;
  };
  auto rt = [&](double d) {
    return bf16 ? to_bf16_((float)d) : to_f16_(d);
  };
  auto back = [&](std::uint16_t u) {
    return bf16 ? from_bf16_(u) : from_f16_(u);
  };
  w.wd.assign((std::size_t)N * K, 0.0);
  if (f.bits == 16) {
    w.dense.resize((std::size_t)N * K);
    for (std::size_t i = 0; i < w.dense.size(); ++i) {
      w.dense[i] = rt((rnd() - 0.5) * 0.08);
      w.wd[i] = back(w.dense[i]);
    }
    return w;
  }
  const int G = f.group, gpr = K / G, qmax = (1 << f.bits) - 1;
  w.s.resize((std::size_t)N * gpr);
  w.b.resize((std::size_t)N * gpr);
  w.codes.assign((std::size_t)N * K * f.bits / 32, 0u);
  for (int n = 0; n < N; ++n) {
    for (int g = 0; g < gpr; ++g) {
      const double sv = (0.5 + rnd()) * 0.01;
      w.s[(std::size_t)n * gpr + g] = rt(sv);
      w.b[(std::size_t)n * gpr + g] = rt(-sv * (qmax / 2.0) *
                                         (0.8 + 0.4 * rnd()));
    }
    for (int k = 0; k < K; ++k) {
      const std::uint32_t q = (std::uint32_t)(rnd() * (qmax + 1)) & qmax;
      const std::size_t bit = ((std::size_t)n * K + k) * f.bits;
      w.codes[bit / 32] |= q << (bit % 32);
      const std::size_t gi = (std::size_t)n * gpr + k / G;
      w.wd[(std::size_t)n * K + k] = back(w.s[gi]) * q + back(w.b[gi]);
    }
  }
  return w;
}

struct NaxBufs {
  metal_compute::SharedBuffer w, s, b;
};

NaxBufs
nax_upload_(MetalCompute* mc, const NaxWeights& w)
{
  NaxBufs o;
  auto up = [&](const void* p, std::size_t n) {
    auto buf = mc->make_shared_buffer(std::max<std::size_t>(n, 16));
    if (n > 0) { std::memcpy(buf.contents(), p, n); }
    return buf;
  };
  if (!w.dense.empty()) {
    o.w = up(w.dense.data(), w.dense.size() * 2);
    o.s = up(nullptr, 0);
    o.b = up(nullptr, 0);
  } else {
    o.w = up(w.codes.data(), w.codes.size() * 4);
    o.s = up(w.s.data(), w.s.size() * 2);
    o.b = up(w.b.data(), w.b.size() * 2);
  }
  return o;
}

void
nax_dispatch_(metal_compute::ComputeEncoder& enc,
              const metal_compute::ComputeFunction& f, const NaxBufs& w,
              const metal_compute::SharedBuffer& x,
              const metal_compute::SharedBuffer& y, int K, int N, int rows,
              int nt, int sk)
{
  enc.set_function(f);
  enc.set_buffer(0, w.w); enc.set_buffer(1, w.s); enc.set_buffer(2, w.b);
  enc.set_buffer(3, x); enc.set_buffer(4, y);
  enc.set_constant(5, K); enc.set_constant(6, N);
  enc.set_constant(7, rows);
  enc.dispatch({32u * (unsigned)sk,
                (unsigned)((N + 32 * nt - 1) / (32 * nt)), 1},
               {32u * (unsigned)sk, 1, 1});
}

}  // namespace

TEST(qwen4_kernels, matrix_rows_match_f64)
{
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr || !mc->supports_matrix_cores()) { return; }
  using metal_compute::CommandStream;
  using metal_compute::ComputeEncoder;
  using metal_compute::SharedBuffer;
  CommandStream st = mc->make_command_stream();
  const int kRows[] = {1, 3, 8, 13, 16, 17, 24, 32};
  for (const bool bf16 : {false, true}) {
    auto lib = mc->load_library(bf16 ? "qmv_nax_rows_bf16" : "qmv_nax_rows");
    ASSERT_TRUE(lib.valid());
    if (!lib.valid()) { return; }
    for (const NaxFmt& f : kNaxFmts) {
      const int K = f.group == 32    ? 1056
                    : f.group == 128 ? 2176
                                     : 2112;
      const int N = 208;
      const NaxWeights w = nax_weights_(f, N, K, bf16, 7u + f.bits);
      const NaxBufs wb = nax_upload_(mc, w);
      std::uint32_t sx = 99u;
      std::vector<std::uint16_t> xh((std::size_t)32 * K);
      std::vector<double> xd(xh.size());
      for (std::size_t i = 0; i < xh.size(); ++i) {
        sx = sx * 1664525u + 1013904223u;
        const double v = ((sx >> 8) / 16777216.0 - 0.5) * 4.0;
        xh[i] = bf16 ? to_bf16_((float)v) : to_f16_(v);
        xd[i] = bf16 ? from_bf16_(xh[i]) : from_f16_(xh[i]);
      }
      SharedBuffer x = mc->make_shared_buffer(xh.size() * 2);
      std::memcpy(x.contents(), xh.data(), xh.size() * 2);
      SharedBuffer x1 = mc->make_shared_buffer((std::size_t)K * 2);
      SharedBuffer y = mc->make_shared_buffer((std::size_t)32 * N * 2);
      SharedBuffer y1 = mc->make_shared_buffer((std::size_t)N * 2);
      const int nt = 1;
      {
        for (const int sk : {1, 2, 4, 8}) {
          auto fn1 = lib.function(nax_rows_name_(f, sk, 1));
          ASSERT_TRUE(fn1.valid());
          if (!fn1.valid()) { continue; }
          for (const int rows : kRows) {
            auto fn = lib.function(nax_rows_name_(f, sk, rows));
            ASSERT_TRUE(fn.valid());
            if (!fn.valid()) { continue; }
            std::memset(y.contents(), 0xFF, y.byte_size());
            {
              ComputeEncoder enc = st.begin_compute();
              nax_dispatch_(enc, fn, wb, x, y, K, N, rows, nt, sk);
            }
            EXPECT_TRUE(st.commit().wait_ok());
            const auto* yh = (const std::uint16_t*)y.contents();
            double e2 = 0.0, r2 = 0.0;
            for (int m = 0; m < rows; ++m) {
              for (int n = 0; n < N; ++n) {
                double ref = 0.0;
                for (int k = 0; k < K; ++k) {
                  ref += xd[(std::size_t)m * K + k] *
                         w.wd[(std::size_t)n * K + k];
                }
                const std::uint16_t u = yh[(std::size_t)m * N + n];
                const double got = bf16 ? from_bf16_(u) : from_f16_(u);
                e2 += (got - ref) * (got - ref);
                r2 += ref * ref;
              }
            }
            const double rel = std::sqrt(e2 / std::max(r2, 1e-30));
            // the output's own rounding: f16 ~3e-4, bf16 ~2.3e-3
            const double bar = bf16 ? 4e-3 : 6e-4;
            if (!(rel < bar) || (nt == 1 && sk == 4 && rows == 8)) {
              std::printf("[nax rows] %s %s n%d s%d rows %d: rel %.3g\n",
                          bf16 ? "bf16" : "f16", f.name, nt, sk, rows, rel);
            }
            EXPECT_TRUE(rel < bar);
            // Each row alone: the same bits.
            int diff = 0;
            for (int m = 0; m < rows; ++m) {
              std::memcpy(x1.contents(), xh.data() + (std::size_t)m * K,
                          (std::size_t)K * 2);
              {
                ComputeEncoder enc = st.begin_compute();
                nax_dispatch_(enc, fn1, wb, x1, y1, K, N, 1, nt, sk);
              }
              EXPECT_TRUE(st.commit().wait_ok());
              diff += std::memcmp(y1.contents(),
                                  yh + (std::size_t)m * N,
                                  (std::size_t)N * 2) != 0;
            }
            if (diff != 0) {
              std::printf("[nax rows] %s %s n%d s%d rows %d: %d rows "
                          "differ alone\n", bf16 ? "bf16" : "f16", f.name,
                          nt, sk, rows, diff);
            }
            EXPECT_TRUE(diff == 0);
          }
        }
      }
      std::printf("[nax rows] %s %s: checked\n", bf16 ? "bf16" : "f16",
                  f.name);
    }
  }
}

// The matrix-unit rows against the ALU GEMVs a decode and a verify run
// today, at Qwen4's shapes (VPIPE_NAX_ROWS_BENCH=1; with
// VPIPE_MC_CMDBUF_SPLIT=0). _FMT picks a format, _ROWS a row list.
TEST(qwen4_kernels, matrix_rows_bench)
{
  if (std::getenv("VPIPE_NAX_ROWS_BENCH") == nullptr) { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr || !mc->supports_matrix_cores()) { return; }
  using metal_compute::CommandStream;
  using metal_compute::ComputeEncoder;
  using metal_compute::SharedBuffer;
  const bool bf16 = std::getenv("VPIPE_NAX_ROWS_F16") == nullptr;
  const std::string sfx = bf16 ? "_bf16" : "";
  auto lnax = mc->load_library("qmv_nax_rows" + sfx);
  auto lqmv = mc->load_library("affine_qmv" + sfx);
  auto ldd = mc->load_library("dense_decode" + sfx);
  const char* fsel = std::getenv("VPIPE_NAX_ROWS_FMT");
  std::vector<int> rowl = {1, 2, 4, 8, 16};
  if (const char* e = std::getenv("VPIPE_NAX_ROWS_ROWS")) {
    rowl.clear();
    for (const char* p = e; *p != 0;) {
      rowl.push_back(std::atoi(p));
      while (*p != 0 && *p != ',') { ++p; }
      if (*p == ',') { ++p; }
    }
  }
  struct Shape { const char* what; int N, K, copies; };
  std::vector<Shape> shapes = {{"gdn in", 12352, 2048, 16},
                               {"out", 2048, 4096, 24},
                               {"attn qkv", 9216, 2048, 16},
                               {"lm head", 248320, 2048, 2}};
  // VPIPE_NAX_ROWS_SHAPES="NxK,NxK": these shapes instead (an A/B against
  // another library's kernels at the same weights).
  if (const char* e = std::getenv("VPIPE_NAX_ROWS_SHAPES")) {
    shapes.clear();
    for (const char* p = e; *p != 0;) {
      const int n = std::atoi(p);
      while (*p != 0 && *p != 'x') { ++p; }
      if (*p == 'x') { ++p; }
      const int k = std::atoi(p);
      while (*p != 0 && *p != ',') { ++p; }
      if (*p == ',') { ++p; }
      const long long wb = (long long)n * k;
      shapes.push_back({"env", n, k,
                        (int)std::max(2LL, std::min(24LL,
                                                    (1LL << 30) / wb))});
    }
  }
  CommandStream st = mc->make_command_stream();
  SharedBuffer x = mc->make_shared_buffer((std::size_t)16 * 4096 * 2);
  std::memset(x.contents(), 0, x.byte_size());
  SharedBuffer y = mc->make_shared_buffer((std::size_t)16 * 248320 * 2);
  for (const NaxFmt& f : kNaxFmts) {
    if (fsel != nullptr && std::string(fsel) != f.name) { continue; }
    for (const Shape& sh : shapes) {
      std::vector<NaxBufs> w((std::size_t)sh.copies);
      const std::size_t wbytes = (std::size_t)sh.N * sh.K * f.bits / 8;
      for (NaxBufs& b : w) {
        b.w = mc->make_shared_buffer(wbytes);
        std::memset(b.w.contents(), 0x5A, wbytes);
        const std::size_t sb =
            f.bits == 16 ? 16 : (std::size_t)sh.N * (sh.K / f.group) * 2;
        b.s = mc->make_shared_buffer(sb);
        b.b = mc->make_shared_buffer(sb);
        std::memset(b.s.contents(), 0, sb);
        std::memset(b.b.contents(), 0, sb);
      }
      constexpr int kPer = 24;
      auto time = [&](auto&& enc_one) {
        auto run = [&]() {
          const auto t0 = std::chrono::steady_clock::now();
          {
            ComputeEncoder enc = st.begin_compute();
            for (int i = 0; i < kPer; ++i) {
              enc_one(enc, w[(std::size_t)i % w.size()]);
            }
          }
          EXPECT_TRUE(st.commit().wait_ok());
          return std::chrono::duration<double>(
                     std::chrono::steady_clock::now() - t0).count();
        };
        const auto w0 = std::chrono::steady_clock::now();
        while (std::chrono::duration<double>(
                   std::chrono::steady_clock::now() - w0).count() < 0.5) {
          (void)run();
        }
        double best = 1e9;
        for (int r = 0; r < 6; ++r) { best = std::min(best, run()); }
        return best / kPer * 1e6;
      };
      for (const int rows : rowl) {
        std::string line;
        char buf[96];
        // Today's route: the one-row GEMV a row a threadgroup column
        // (dense: the 32-wide rows), the batched one for the head.
        double base = -1.0;
        if (f.bits == 16) {
          auto fn = ldd.function("dense_gemv_t_v32_f16");
          if (fn.valid() && rows <= 8) {
            base = time([&](ComputeEncoder& enc, const NaxBufs& b) {
              enc.set_function(fn);
              enc.set_buffer(0, x); enc.set_buffer(1, b.w);
              enc.set_buffer(2, y);
              enc.set_constant(3, sh.K); enc.set_constant(4, sh.N);
              enc.dispatch({32u * (unsigned)rows,
                            (unsigned)(((sh.N + 7) / 8) * 2), 1},
                           {32, 2, 1});
            });
          }
        } else {
          const std::string g = std::string("w") + std::to_string(f.bits) +
                                "g" + std::to_string(f.group);  // base
          const bool big = (std::size_t)sh.N * sh.K > (128u << 20);
          if (rows <= 8 && (rows == 1 || !big)) {
            auto fn = lqmv.function("affine_qmv_" + g);
            if (fn.valid()) {
              base = time([&](ComputeEncoder& enc, const NaxBufs& b) {
                enc.set_function(fn);
                enc.set_buffer(0, b.w); enc.set_buffer(1, b.s);
                enc.set_buffer(2, b.b); enc.set_buffer(3, x);
                enc.set_buffer(4, y);
                enc.set_constant(5, sh.K); enc.set_constant(6, sh.N);
                enc.dispatch({32u * (unsigned)rows,
                              (unsigned)((sh.N + 3) / 4), 1}, {32, 2, 1});
              });
            }
          } else if (rows <= 8) {
            auto fn = lqmv.function("affine_qmv_batch4_" + g);
            if (fn.valid()) {
              base = time([&](ComputeEncoder& enc, const NaxBufs& b) {
                enc.set_function(fn);
                enc.set_buffer(0, b.w); enc.set_buffer(1, b.s);
                enc.set_buffer(2, b.b); enc.set_buffer(3, x);
                enc.set_buffer(4, y);
                enc.set_constant(5, sh.K); enc.set_constant(6, sh.N);
                enc.set_constant(7, rows);
                enc.dispatch({32, (unsigned)((sh.N + 3) / 4),
                              (unsigned)((rows + 3) / 4)}, {32, 2, 1});
              });
            }
          }
        }
        std::snprintf(buf, sizeof buf, " alu %7.1f", base);
        line += buf;
        double bestn = 1e9;
        std::string bn;
        const int nt = 1;
        {
          for (const int sk : {1, 2, 4, 8}) {
            auto fn = lnax.function(nax_rows_name_(f, sk, rows));
            if (!fn.valid()) { continue; }
            const double t = time([&](ComputeEncoder& enc,
                                      const NaxBufs& b) {
              nax_dispatch_(enc, fn, b, x, y, sh.K, sh.N, rows, nt, sk);
            });
            std::snprintf(buf, sizeof buf, " n%ds%d %6.1f", nt, sk, t);
            line += buf;
            if (t < bestn) {
              bestn = t;
              bn = std::to_string(nt) + "/" + std::to_string(sk);
            }
          }
        }
        std::printf("[nax rows] %s %-8s rows %2d:%s | best %s %.1f us "
                    "(%.2fx)\n", f.name, sh.what, rows, line.c_str(),
                    bn.c_str(), bestn, base > 0 ? base / bestn : 0.0);
        std::fflush(stdout);
      }
    }
  }
}

TEST(qwen4_kernels, dense_gemv_bench)
{
  if (std::getenv("VPIPE_DENSE_GEMV_BENCH") == nullptr) { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  using metal_compute::CommandStream;
  using metal_compute::ComputeEncoder;
  using metal_compute::SharedBuffer;
  const bool one = std::getenv("VPIPE_DENSE_GEMV_BENCH_ONE") != nullptr;
  // _CONC=1 (with _ONE): a concurrent encoder, _CONC=2 with a barrier
  // between dispatches (on y alone: =3)
  const int conc = [] {
    const char* e = std::getenv("VPIPE_DENSE_GEMV_BENCH_CONC");
    return e != nullptr ? std::atoi(e) : 0;
  }();
  auto lib8 = mc->load_library("dense_gemm_bf16");
  auto lib32 = mc->load_library("dense_decode_bf16");
  struct V { metal_compute::ComputeLibrary* lib; const char* name;
             int rps, nsg; };
  const V vars[] = {{&lib8, "dense_gemv_t_f16", 4, 2},
                    {&lib32, "dense_gemv_t_v32_f16", 4, 2}};
  struct Shape { const char* what; int N, K, copies; };
  const Shape shapes[] = {{"gdn in", 12352, 2048, 24},
                          {"out", 2048, 4096, 24},
                          {"attn qkv", 9216, 2048, 24},
                          {"router", 256, 2048, 24},
                          {"lm head", 248320, 2048, 3}};
  CommandStream st = mc->make_command_stream();
  SharedBuffer x = mc->make_shared_buffer(4096 * 2),
               y = mc->make_shared_buffer((std::size_t)248320 * 2);
  std::memset(x.contents(), 0, 4096 * 2);
  for (const Shape& sh : shapes) {
    std::vector<SharedBuffer> w((std::size_t)sh.copies);
    for (SharedBuffer& b : w) {
      b = mc->make_shared_buffer((std::size_t)sh.N * sh.K * 2);
      std::memset(b.contents(), 0, b.byte_size());
    }
    for (const V& v : vars) {
      auto f = v.lib->function(v.name);
      if (!f.valid()) { continue; }
      constexpr int kPer = 24;
      auto run = [&]() {
        const auto t0 = std::chrono::steady_clock::now();
        {
          ComputeEncoder enc = st.begin_compute(
              conc > 0 ? metal_compute::DispatchType::Concurrent
                       : metal_compute::DispatchType::Serial);
          for (int i = 0; i < kPer; ++i) {
            if (!one && i > 0) {
              CommandStream::commit_and_reopen(enc);
            }
            if (conc == 2 && i > 0) { enc.memory_barrier(); }
            if (conc == 3 && i > 0) { enc.memory_barrier_buffer(y); }
            enc.set_function(f);
            enc.set_buffer(0, x); enc.set_buffer(1, w[i % sh.copies]);
            enc.set_buffer(2, y);
            enc.set_constant(3, sh.K); enc.set_constant(4, sh.N);
            enc.dispatch({32, (unsigned)(sh.N / v.rps), 1},
                         {32, (unsigned)v.nsg, 1});
          }
        }
        EXPECT_TRUE(st.commit().wait_ok());
        return std::chrono::duration<double>(
                   std::chrono::steady_clock::now() - t0).count();
      };
      const auto w0 = std::chrono::steady_clock::now();
      while (std::chrono::duration<double>(
                 std::chrono::steady_clock::now() - w0).count() < 1.0) {
        (void)run();
      }
      double best = 1e9;
      for (int r = 0; r < 6; ++r) { best = std::min(best, run()); }
      const double bytes = (double)sh.N * sh.K * 2 * kPer;
      std::printf("[gemv] %-9s %-26s %7.1f us %6.0f GB/s\n", sh.what, v.name,
                  best / kPer * 1e6, bytes / best / 1e9);
    }
  }
}

// The protocol against the reference encoder: the README's own example
// (README-tokenizer.md: the ids Qwen4Tokenizer gives a user turn holding a
// literal "<think>", effort high), and each other turn kind against its
// segments as encoding_qwen4.py writes them -- a segment of scaffolding
// with its control tokens recognized, data with none.
TEST(qwen4_chat, renders_the_reference_protocol)
{
  const char* mp = std::getenv("VPIPE_QWEN4_TEST_MODEL_PATH");
  if (mp == nullptr) { return; }
  Session sess;
  auto tok = tokenizer_of_(mp, sess);
  ASSERT_TRUE(tok != nullptr);
  if (tok == nullptr) { return; }
  // The README's example, word for word.
  {
    auto tpl = genai::make_chat_template(
        "Qwen4MoeForConditionalGeneration", *tok, std::nullopt, {});
    ASSERT_TRUE(tpl != nullptr);
    if (tpl == nullptr) { return; }
    std::vector<std::int32_t> ids;
    ASSERT_TRUE(tpl->render_reasoning_system_turn(&ids));
    tpl->render_user_turn("Write a Python function to merge two sorted "
                          "linked lists. <think>", true, &ids);
    const std::vector<std::int32_t> want = {
        248045, 8678,  198,   24342, 286,   4879,  369,   716,   310,
        1496,   13,    248046, 198,  248045, 846,   198,   7734,  264,
        12654,  709,   310,   10562, 1330,  10300, 10278, 11140, 13,
        361,    26003, 29,    248046, 198,  248045, 74455, 198,   248068};
    std::printf("[qwen4] README example: %zu ids (want %zu)\n", ids.size(),
                want.size());
    EXPECT_TRUE(ids == want);
    EXPECT_TRUE(tpl->assistant_prompt_opens_thinking());
    EXPECT_TRUE(tpl->reasoning_effort() == "high");
  }
  // Every other turn kind, against its segments.
  auto sp = [&](const char* n) { return tok->special_token_id(n); };
  auto seg = [&](std::vector<std::int32_t>& d, bool special,
                 const std::string& text) {
    // Scaffolding: its control tokens split out (the ones these turns
    // use), the rest encoded; data encoded whole.
    if (!special) {
      const auto v = tok->encode(text);
      d.insert(d.end(), v.begin(), v.end());
      return;
    }
    static const char* kCtl[] = {"<|im_start|>", "<|im_end|>", "<think>",
                                 "</think>", "<tool_call>", "</tool_call>"};
    std::size_t i = 0;
    while (i < text.size()) {
      std::size_t best = std::string::npos;
      const char* which = nullptr;
      for (const char* c : kCtl) {
        const std::size_t f = text.find(c, i);
        if (f < best) {
          best = f;
          which = c;
        }
      }
      const std::size_t end = best == std::string::npos ? text.size() : best;
      if (end > i) {
        const auto v = tok->encode(text.substr(i, end - i));
        d.insert(d.end(), v.begin(), v.end());
      }
      if (which == nullptr) { break; }
      d.push_back(sp(which));
      i = end + std::strlen(which);
    }
  };
  // Thinking off; a host's system text; a reply with reasoning and a
  // call, its result, the next generation turn.
  {
    auto tpl = genai::make_chat_template(
        "Qwen4MoeForConditionalGeneration", *tok, /*disable_thinking=*/true,
        {});
    const std::string tools =
        "{\"name\": \"get_weather\", \"description\": \"Weather\", "
        "\"parameters\": {\"type\": \"object\", \"properties\": {\"city\": "
        "{\"type\": \"string\"}}}}\n";
    std::vector<std::int32_t> got;
    tpl->render_system_message("You are terse.", tools, true, &got);
    tpl->render_message("user", "Weather in Paris?", false, &got);
    const std::string reply = std::string("Need the tool.") +
        std::string(media_line::kThinkEnd) +
        "\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\n"
        "Paris\n</parameter>\n</function>\n</tool_call>";
    tpl->render_message("assistant", reply, false, &got);
    const std::vector<std::string> results = {"{\"temp\": 21}"};
    const std::vector<std::string> names = {"get_weather"};
    tpl->render_tool_results_turn(names, results, &got);
    std::vector<std::int32_t> want;
    seg(want, true, "<|im_start|>system\n");
    seg(want, false, "Reasoning effort is set to off.");
    seg(want, true, "\n\n");
    seg(want, true,
        "# Tools\n\nYou may call one or more functions to assist with the "
        "user query.\n\nYou are provided with function signatures within "
        "<tools></tools> XML tags:\n<tools>\n");
    seg(want, false,
        "{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", "
        "\"description\": \"Weather\", \"parameters\": {\"type\": "
        "\"object\", \"properties\": {\"city\": {\"type\": \"string\"}}}}}");
    seg(want, true, "\n");
    seg(want, true,
        "</tools>\n\nIf you choose to call a function, use exactly this "
        "format:\n");
    seg(want, true, "<tool_call>\n");
    seg(want, false,
        "<function={function-name}>\n<parameter={parameter-name}>\n"
        "{parameter-value}\n</parameter>\n</function>\n");
    seg(want, true, "</tool_call>");
    seg(want, true, "<|im_end|>\n");
    seg(want, true, "<|im_start|>system\n");
    seg(want, false, "You are terse.");
    seg(want, true, "<|im_end|>\n");
    seg(want, true, "<|im_start|>user\n");
    seg(want, false, "Weather in Paris?");
    seg(want, true, "<|im_end|>\n");
    seg(want, true, "<|im_start|>assistant\n");
    seg(want, true, "<think>");
    seg(want, false, "Need the tool.");
    seg(want, true, "</think>");
    seg(want, true, "<tool_call>\n");
    seg(want, false,
        "<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n"
        "</function>\n");
    seg(want, true, "</tool_call>");
    seg(want, true, "<|im_end|>");
    seg(want, true, "\n");
    seg(want, true, "<|im_start|>tool\n");
    seg(want, false, "{\"temp\": 21}");
    seg(want, true, "\n<|im_end|>\n");
    seg(want, true, "<|im_start|>assistant\n");
    seg(want, true, "<think>");
    seg(want, true, "</think>");
    std::printf("[qwen4] tools turn: %zu ids (want %zu)\n", got.size(),
                want.size());
    if (got != want) {
      std::size_t k = 0;
      while (k < got.size() && k < want.size() && got[k] == want[k]) { ++k; }
      std::printf("[qwen4] first difference at %zu: got '%s', want '%s'\n",
                  k,
                  k < got.size() ? tok->decode(std::vector<std::int32_t>(
                                       got.begin() + (long)k,
                                       got.begin() +
                                           (long)std::min(got.size(), k + 6)))
                                       .c_str()
                                 : "(end)",
                  k < want.size()
                      ? tok->decode(std::vector<std::int32_t>(
                                        want.begin() + (long)k,
                                        want.begin() + (long)std::min(
                                                           want.size(), k + 6)))
                            .c_str()
                      : "(end)");
    }
    EXPECT_TRUE(got == want);
    EXPECT_TRUE(!tpl->assistant_prompt_opens_thinking());
    const auto calls = tpl->parse_tool_calls(
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n"
        "</parameter>\n</function>\n</tool_call>", tools);
    ASSERT_TRUE(calls.size() == 1);
    if (calls.size() == 1) { EXPECT_TRUE(calls[0].name == "get_weather"); }
  }
}

// The release loads and answers: a chat prompt prefilled, greedy decode,
// the reply printed. Routed experts through the cache (VPIPE_QWEN4_CACHE_MB,
// default 24 GB -- the bf16 experts are 64 GB), the n-gram table by row.
TEST(qwen4, loads_and_answers)
{
  const char* mp = std::getenv("VPIPE_QWEN4_TEST_MODEL_PATH");
  if (mp == nullptr) { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  using genai::MetalQwenModel;
  genai::ModelLoader loader(&sess);
  const auto mcfg = loader.load_config(mp);
  ASSERT_TRUE(mcfg.has_value());
  if (!mcfg.has_value()) { return; }
  MetalQwenModel::Config c = MetalQwenModel::config_from(*mcfg);
  std::printf("[qwen4] config: hc %d x %d rank %d, %d layers, %d experts "
              "top-%d inner %d, ple layer %d dim %d, qsa %d x %d budget %d "
              "ratio %d, heads %d/%d d %d rot %d, gdn %d/%d\n",
              c.hc_count, c.hidden, c.hc_lowrank, c.n_layers, c.n_experts,
              c.top_k, c.moe_inner, c.ple_layer, c.ple_dim, c.qsa_heads,
              c.qsa_head_dim, c.qsa_budget, c.qsa_ratio, c.n_heads,
              c.n_kv_heads, c.head_dim, c.rotary_dim, c.gdn_k_heads,
              c.gdn_v_heads);
  ASSERT_TRUE(c.hc() && c.ple_layer == 1 && c.n_experts == 256 &&
              c.hidden == 2048);
  c.use_bf16 = true;
  c.page_tokens = 256;
  c.max_pages = 64;
  c.max_seq = 8192;
  std::size_t cache_mb = 24576;
  if (const char* e = std::getenv("VPIPE_QWEN4_CACHE_MB")) {
    cache_mb = (std::size_t)std::atoll(e);
  }
  c.expert_cache_bytes = cache_mb << 20;
  auto tok = tokenizer_of_(mp, sess);
  ASSERT_TRUE(tok != nullptr);
  if (tok == nullptr) { return; }
  auto tpl = genai::make_chat_template(*mcfg, *tok, /*disable_thinking=*/
                                       true, {});
  ASSERT_TRUE(tpl != nullptr);
  if (tpl == nullptr) { return; }
  const auto t0 = std::chrono::steady_clock::now();
  auto m = MetalQwenModel::load(mp, mc, c);
  ASSERT_TRUE(m != nullptr);
  if (m == nullptr) { return; }
  const double load_s = std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - t0).count();
  std::vector<std::int32_t> ids;
  tpl->render_reasoning_system_turn(&ids);
  tpl->render_user_turn("What is the capital of France? Answer in one "
                        "sentence.", true, &ids);
  const auto t1 = std::chrono::steady_clock::now();
  std::vector<float> lg = m->prefill(ids);
  const double pre_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t1).count();
  ASSERT_TRUE(!lg.empty());
  std::vector<std::int32_t> out;
  const auto t2 = std::chrono::steady_clock::now();
  for (int step = 0; step < 32 && !lg.empty(); ++step) {
    const auto it = std::max_element(lg.begin(), lg.end());
    const std::int32_t nt = (std::int32_t)(it - lg.begin());
    if (tpl->is_stop_token(nt)) { break; }
    out.push_back(nt);
    lg = m->forward(nt);
  }
  const double dec_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t2).count();
  const std::string text = tok->decode(out);
  std::printf("[qwen4] load %.1f s, prefill %zu tokens %.0f ms, %zu tokens "
              "%.0f ms (%.1f ms/token): \"%s\"\n", load_s, ids.size(),
              pre_ms, out.size(), dec_ms,
              out.empty() ? 0.0 : dec_ms / (double)out.size(), text.c_str());
  EXPECT_TRUE(text.find("Paris") != std::string::npos);
}

// Every row of the golden's prompt in one prefill, against the reference
// (transformers' Qwen4ExpTextModel over the release, fp32 the truth, its
// bf16 run the bar): the logits' distance, and every decisive row's argmax
// (an fp32 margin over 1.0 in bf16, 0.5 in f16).
TEST(qwen4, prefill_matches_reference)
{
  const char* gp = std::getenv("VPIPE_QWEN4_GOLDEN");
  if (gp == nullptr || std::getenv("VPIPE_QWEN4_TEST_MODEL_PATH") == nullptr) {
    return;
  }
  Session sess;
  genai::MetalQwenModel::Config c;
  auto m = load_q4_(sess, &c);
  ASSERT_TRUE(m != nullptr);
  if (m == nullptr) { return; }
  const std::string g = gp;
  const auto ids = read_raw_<std::int32_t>(g + "/ids.i32");
  const auto ref = read_raw_<float>(g + "/logits_f32.f32");
  const auto ref16 = read_raw_<float>(g + "/logits_bf16.f32");
  const std::size_t T = ids.size();
  ASSERT_TRUE(T > 0 && ref.size() % T == 0 && ref16.size() == ref.size());
  if (T == 0 || ref.size() % T != 0 || ref16.size() != ref.size()) { return; }
  const std::size_t V = ref.size() / T;
  const auto t0 = std::chrono::steady_clock::now();
  const std::vector<float> got = m->prefill_all_logits(
      m->root_context(), std::vector<std::int32_t>(ids.begin(), ids.end()));
  const double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
  ASSERT_TRUE(got.size() == ref.size());
  if (got.size() != ref.size()) { return; }
  int decisive = 0, agree = 0, agree_all = 0;
  for (std::size_t t = 0; t < T; ++t) {
    const float* r = ref.data() + t * V;
    const float* o = got.data() + t * V;
    const std::size_t a = (std::size_t)argmax_(r, V);
    std::size_t b = a == 0 ? 1 : 0;
    for (std::size_t v = 0; v < V; ++v) {
      if (v != a && r[v] > r[b]) { b = v; }
    }
    const std::size_t ao = (std::size_t)argmax_(o, V);
    agree_all += ao == a;
    // (bf16's logits carry ~0.1 of noise at this width: its decisive rows
    // are an fp32 margin over 1.0, f16's over 0.5.)
    if (r[a] - r[b] > (c.use_bf16 ? 1.0f : 0.5f)) {
      ++decisive;
      agree += ao == a;
      if (ao != a) {
        std::printf("[qwen4]   row %zu missed: fp32 margin %.3f\n", t,
                    r[a] - r[b]);
      }
    }
  }
  const double e = rel_l2_(ref.data(), got.data(), ref.size());
  const double bar = rel_l2_(ref.data(), ref16.data(), ref.size());
  std::printf("[qwen4] prefill %zu rows (%s) in %.0f ms: logits %.4f from "
              "fp32 (the reference's bf16 %.4f); argmax %d/%zu, decisive "
              "%d/%d\n", T, c.use_bf16 ? "bf16" : "f16", ms, e, bar,
              agree_all, T, agree, decisive);
  EXPECT_TRUE(e < 1.5 * bar);
  EXPECT_TRUE(agree == decisive);
}

// The decode path over the same rows: the golden's first rows prefilled,
// its last 24 a one-token step each (the PLE's history and conv state,
// the GDN states, the KV carried between calls).
TEST(qwen4, decode_matches_reference)
{
  const char* gp = std::getenv("VPIPE_QWEN4_GOLDEN");
  if (gp == nullptr || std::getenv("VPIPE_QWEN4_TEST_MODEL_PATH") == nullptr) {
    return;
  }
  Session sess;
  genai::MetalQwenModel::Config c;
  auto m = load_q4_(sess, &c);
  ASSERT_TRUE(m != nullptr);
  if (m == nullptr) { return; }
  const std::string g = gp;
  const auto ids = read_raw_<std::int32_t>(g + "/ids.i32");
  const auto ref = read_raw_<float>(g + "/logits_f32.f32");
  const auto ref16 = read_raw_<float>(g + "/logits_bf16.f32");
  const std::size_t T = ids.size();
  if (T < 32 || ref.size() % T != 0 || ref16.size() != ref.size()) {
    return;
  }
  const std::size_t V = ref.size() / T;
  const std::size_t P = T - 24;
  const auto cid = m->root_context();
  std::vector<float> step = m->prefill(
      cid, std::vector<std::int32_t>(ids.begin(), ids.begin() + (long)P));
  ASSERT_TRUE(step.size() == V);
  if (step.size() != V) { return; }
  std::vector<float> got((T - P + 1) * V);
  std::memcpy(got.data(), step.data(), V * 4);   // row P - 1
  const auto t0 = std::chrono::steady_clock::now();
  for (std::size_t t = P; t < T; ++t) {
    step = m->forward(cid, ids[t]);
    ASSERT_TRUE(step.size() == V);
    if (step.size() != V) { return; }
    std::memcpy(got.data() + (t - P + 1) * V, step.data(), V * 4);
  }
  const double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
  const float* r0 = ref.data() + (P - 1) * V;
  const float* b0 = ref16.data() + (P - 1) * V;
  // Every DECISIVE row's argmax: the golden's continuation has near ties
  // (0.15, 0.29) the reference's own bf16 turns.
  int agree = 0, decisive = 0, dagree = 0;
  for (std::size_t t = 0; t <= T - P; ++t) {
    const float* r = r0 + t * V;
    const std::int32_t a = argmax_(r, V);
    std::size_t b = a == 0 ? 1 : 0;
    for (std::size_t v = 0; v < V; ++v) {
      if ((std::int32_t)v != a && r[v] > r[b]) { b = v; }
    }
    const bool same = a == argmax_(got.data() + t * V, V);
    agree += same;
    if (r[a] - r[b] > (c.use_bf16 ? 1.0f : 0.5f)) {
      ++decisive;
      dagree += same;
    }
  }
  if (std::getenv("VPIPE_QWEN4_ROWS") != nullptr) {
    for (std::size_t t = 0; t <= T - P; ++t) {
      const float* r = r0 + t * V;
      const std::size_t a = (std::size_t)argmax_(r, V);
      std::size_t b = a == 0 ? 1 : 0;
      for (std::size_t v = 0; v < V; ++v) {
        if (v != a && r[v] > r[b]) { b = v; }
      }
      std::printf("[qwen4]   row %zu: %.4f (ref bf16 %.4f), fp32 margin "
                  "%.3f, ours %s, ref bf16 %s\n", P - 1 + t,
                  rel_l2_(r, got.data() + t * V, V),
                  rel_l2_(r, b0 + t * V, V), r[a] - r[b],
                  argmax_(got.data() + t * V, V) == (std::int32_t)a ? "=" : "X",
                  argmax_(b0 + t * V, V) == (std::int32_t)a ? "=" : "X");
    }
  }
  const double e = rel_l2_(r0, got.data(), (T - P + 1) * V);
  const double bar = rel_l2_(r0, b0, (T - P + 1) * V);
  std::printf("[qwen4] %zu-row prefill + %zu decode steps (%s, %.0f ms a "
              "step): logits %.4f from fp32 (the reference's bf16 %.4f); "
              "argmax %d/%zu, decisive %d/%d\n", P, T - P,
              c.use_bf16 ? "bf16" : "f16", ms / (double)(T - P), e, bar,
              agree, T - P + 1, dagree, decisive);
  std::printf("[qwen4] matrix-unit rows: %llu projections\n",
              (unsigned long long)m->nax_rows_count());
  EXPECT_TRUE(e < 1.5 * bar);
  EXPECT_TRUE(dagree == decisive);
}

// The MTP head, teacher-forced as a prefill primes it: each (residual
// before the final mixer at row t, token t + 1) pair through the head
// (its norms and fuse, its hyper-connection layer over its own KV, its
// mixer, the shared lm_head), against the dumper's restatement of it.
TEST(qwen4, mtp_head_matches_reference)
{
  const char* gp = std::getenv("VPIPE_QWEN4_GOLDEN");
  if (gp == nullptr || std::getenv("VPIPE_QWEN4_TEST_MODEL_PATH") == nullptr) {
    return;
  }
  const std::string g = gp;
  const auto ref = read_raw_<float>(g + "/mtp_logits_f32.f32");
  const auto ref16 = read_raw_<float>(g + "/mtp_logits_bf16.f32");
  if (ref.empty()) { return; }
  Session sess;
  genai::MetalQwenModel::Config c;
  auto m = load_q4_(sess, &c);
  ASSERT_TRUE(m != nullptr && m->has_mtp());
  if (m == nullptr || !m->has_mtp()) { return; }
  const auto ids = read_raw_<std::int32_t>(g + "/ids.i32");
  const std::size_t T = ids.size();
  ASSERT_TRUE(T > 2 && ref.size() % (T - 1) == 0 &&
              ref16.size() == ref.size());
  if (T <= 2 || ref.size() % (T - 1) != 0) { return; }
  const std::size_t V = ref.size() / (T - 1);
  std::vector<float> got;
  const std::vector<float> all = m->prefill_all_logits(
      m->root_context(), std::vector<std::int32_t>(ids.begin(), ids.end()),
      &got);
  ASSERT_TRUE(!all.empty() && got.size() == ref.size());
  if (got.size() != ref.size()) { return; }
  int decisive = 0, agree = 0, agree16 = 0, hits = 0, hits_ref = 0;
  for (std::size_t t = 0; t + 1 < T; ++t) {
    const float* r = ref.data() + t * V;
    const float* o = got.data() + t * V;
    const std::size_t a = (std::size_t)argmax_(r, V);
    const std::size_t ao = (std::size_t)argmax_(o, V);
    const std::size_t a16 = (std::size_t)argmax_(ref16.data() + t * V, V);
    std::size_t b = a == 0 ? 1 : 0;
    for (std::size_t v = 0; v < V; ++v) {
      if (v != a && r[v] > r[b]) { b = v; }
    }
    if (t + 2 < T) {
      hits += (int)ao == ids[t + 2];
      hits_ref += (int)a == ids[t + 2];
    }
    if (r[a] - r[b] > 1.0f) {
      ++decisive;
      agree += ao == a;
      agree16 += a16 == a;
      if (ao != a) {
        std::printf("[qwen4]   pair %zu missed: fp32 margin %.3f, ours %.3f "
                    "over its pick (%.4f from fp32 there)\n", t,
                    r[a] - r[b], o[ao] - o[a], rel_l2_(r, o, V));
      }
    }
  }
  // Per pair: a pair whose head layer routes a near tie (256 experts,
  // top-8) the other way is far off in any precision -- the reference's
  // own bf16 shows a few -- so the bar is the MEDIAN pair's, beside the
  // whole set's at a looser 1.5x.
  std::vector<double> po, pr;
  for (std::size_t t = 0; t + 1 < T; ++t) {
    po.push_back(rel_l2_(ref.data() + t * V, got.data() + t * V, V));
    pr.push_back(rel_l2_(ref.data() + t * V, ref16.data() + t * V, V));
    if (std::getenv("VPIPE_QWEN4_ROWS") != nullptr) {
      std::printf("[qwen4]   pair %zu: %.4f (ref bf16 %.4f)\n", t, po.back(),
                  pr.back());
    }
  }
  auto median = [](std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
  };
  const double med = median(po), med16 = median(pr);
  const double e = rel_l2_(ref.data(), got.data(), ref.size());
  const double bar = rel_l2_(ref.data(), ref16.data(), ref.size());
  std::printf("[qwen4] MTP head over %zu pairs (%s): logits %.4f from fp32 "
              "(the reference's bf16 %.4f); decisive argmax %d/%d (its bf16 "
              "%d); drafts that hit the token two ahead %d/%zu (fp32 %d); "
              "the median pair %.4f (its bf16 %.4f)\n",
              T - 1, c.use_bf16 ? "bf16" : "f16", e, bar, agree, decisive,
              agree16, hits, T - 2, hits_ref, med, med16);
  EXPECT_TRUE(med < med16);
  EXPECT_TRUE(e < 1.5 * bar);
  EXPECT_TRUE(agree >= agree16);
}

// Speculative decode with the MTP head keeps the plain decode's tokens,
// greedy and sampled with penalties: the prompt (spec_prompt_) prefilled
// (the head primed with it), N tokens by the pipelined decode and by
// mtp_decode on contexts of their own. VPIPE_QWEN4_MTP_HEAD: a standalone
// head (MTP/mtp-*.gguf) over the GGUF's own -- the rounds it keeps are
// the head's measure.
TEST(qwen4, mtp_decode_keeps_the_plain_tokens)
{
  if (std::getenv("VPIPE_QWEN4_TEST_MODEL_PATH") == nullptr) { return; }
  Session sess;
  genai::MetalQwenModel::Config c;
  auto m = load_q4_(sess, &c);
  ASSERT_TRUE(m != nullptr && m->has_mtp());
  if (m == nullptr || !m->has_mtp()) { return; }
  const std::vector<std::int32_t> prompt = spec_prompt_(sess);
  if (prompt.size() < 12) { return; }
  int N = 48;
  if (const char* e = std::getenv("VPIPE_QWEN4_MTP_TOKENS")) {
    N = std::max(2, std::atoi(e));
  }
  m->set_mtp_prefix_seed(true);
  using clk = std::chrono::steady_clock;
  genai::GpuSamplerParams gs;
  auto first_of = [&](genai::ContextId cx) {
    const std::vector<float> lg = m->prefill(cx, prompt);
    return argmax_(lg.data(), lg.size());
  };
  auto run_plain = [&](genai::ContextId cx, const genai::GpuSamplerParams& sp,
                       int n, double* ms) {
    const std::int32_t f = first_of(cx);
    std::vector<std::int32_t> out{f};
    const auto t0 = clk::now();
    if (!m->pdecode_begin(cx, f, prompt, sp, n)) { return out; }
    for (int i = 1; i < n; ++i) {
      if (!m->pdecode_commit(cx)) { break; }
      const std::int32_t t = m->pdecode_next(cx);
      if (t < 0) { break; }
      out.push_back(t);
    }
    m->pdecode_end(cx);
    if (ms != nullptr) {
      *ms = std::chrono::duration<double, std::milli>(clk::now() - t0)
                .count();
    }
    return out;
  };
  double cold_ms = 0.0, plain_ms = 0.0;
  const std::vector<std::int32_t> plain =
      run_plain(m->root_context(), gs, N, &cold_ms);
  ASSERT_TRUE((int)plain.size() == N);
  const auto cb = m->context_manager()->acquire_root();
  const std::int32_t fb = first_of(cb);
  ASSERT_TRUE(fb == plain[0]);
  std::vector<std::int32_t> spec;
  long acc = 0, rounds = 0;
  const auto t1 = clk::now();
  ASSERT_TRUE(m->mtp_decode(cb, fb, N, spec, 1, &acc, &rounds));
  const double spec_ms =
      std::chrono::duration<double, std::milli>(clk::now() - t1).count();
  const auto cc = m->context_manager()->acquire_root();
  const std::vector<std::int32_t> again = run_plain(cc, gs, N, &plain_ms);
  EXPECT_TRUE(again == plain);
  int same = 0;
  while (same < (int)std::min(spec.size(), plain.size()) &&
         spec[(std::size_t)same] == plain[(std::size_t)same]) {
    ++same;
  }
  std::printf("[qwen4] MTP decode (%s): %zu tokens in %ld rounds (%.2f a "
              "round), %ld drafts kept; %.0f ms a token against the plain "
              "decode's %.0f warm (%.0f cold); the first %d of %zu tokens "
              "the plain decode's\n", c.use_bf16 ? "bf16" : "f16",
              spec.size(), rounds,
              rounds > 0 ? (double)spec.size() / (double)rounds : 0.0, acc,
              spec_ms / (double)spec.size(), plain_ms / (double)plain.size(),
              cold_ms / (double)plain.size(), same, plain.size());
  EXPECT_TRUE(spec.size() == plain.size());
  EXPECT_TRUE(same == (int)plain.size());
  EXPECT_TRUE(acc > 0);
  // Sampled, the chat pipelines' penalties.
  genai::GpuSamplerParams ss;
  ss.greedy = false;
  ss.temperature = 0.7f;
  ss.top_k = 20;
  ss.top_p = 0.8f;
  ss.presence_penalty = 1.5f;
  ss.seed = 42;
  const int Ns = std::min(N, 48);
  const auto cd = m->context_manager()->acquire_root();
  const std::vector<std::int32_t> ps = run_plain(cd, ss, Ns, nullptr);
  const auto ce = m->context_manager()->acquire_root();
  const std::int32_t f2 = first_of(ce);
  ASSERT_TRUE(f2 == ps[0]);
  genai::MtpDecodeCtl sc;
  sc.sampler = ss;
  sc.prime = prompt;
  std::vector<std::int32_t> sspec;
  long sacc = 0, srounds = 0;
  ASSERT_TRUE(m->mtp_decode(ce, f2, Ns, sspec, 1, &sacc, &srounds, sc));
  std::printf("[qwen4] MTP decode, sampled: %zu tokens in %ld rounds, %ld "
              "drafts kept; %s the pipelined sampler's\n", sspec.size(),
              srounds, sacc,
              sspec == ps ? "the same tokens as" : "NOT the same tokens as");
  EXPECT_TRUE(sspec == ps);
  // On an M5 every decode row's and verify row's QUANTIZED projection took
  // the matrix units (hc_nax_rows_), unless the A/B turned them off; dense
  // ones keep the GEMVs unless VPIPE_QWEN_NAX_DENSE asks (the release's).
  const char* nr = std::getenv("VPIPE_QWEN_NAX_ROWS");
  const char* nd = std::getenv("VPIPE_QWEN_NAX_DENSE");
  std::printf("[qwen4] matrix-unit rows: %llu projections\n",
              (unsigned long long)m->nax_rows_count());
  if (sess.metal_compute()->supports_matrix_cores() &&
      (nr == nullptr || std::atoi(nr) != 0) &&
      (m->hc_layout().rfind("projections dense", 0) != 0 ||
       (nd != nullptr && std::atoi(nd) != 0))) {
    EXPECT_TRUE(m->nax_rows_count() > 0);
  }
}

// RadixArk's DFlash 2 drafter (RadixArk/Qwen4-35B-A3B-Dflash2) speculating
// for the model: the golden's prompt decoded plain, then speculatively --
// greedy at the drafter's trained block (8), at block 4 and adaptive, and
// sampled with the chat pipelines' penalties -- every speculative run the
// plain decode's tokens EXACTLY, the drafter drafting (well over the one
// token a round a decode without drafts keeps), and attaching it changing
// nothing of the plain decode. Its taps (layers 19 / 23 / 27 / 31 / 35)
// are each as the next layer's attention reads it: MEASURED, not read off
// a reference (the mean of the four streams kept fewer). Env
// VPIPE_QWEN4_TEST_MODEL_PATH + VPIPE_QWEN4_DFLASH (the drafter's
// directory, or llama.cpp's GGUF of it: unsloth's MTP/dflash-*.gguf),
// VPIPE_QWEN4_GOLDEN (else a built-in passage, spec_prompt_);
// VPIPE_QWEN4_DFLASH_TOKENS (default 96).
TEST(qwen4, dflash_decode_keeps_the_plain_tokens)
{
  const char* dp = std::getenv("VPIPE_QWEN4_DFLASH");
  if (dp == nullptr ||
      std::getenv("VPIPE_QWEN4_TEST_MODEL_PATH") == nullptr) {
    return;
  }
  Session sess;
  genai::MetalQwenModel::Config c;
  auto m = load_q4_(sess, &c);
  ASSERT_TRUE(m != nullptr);
  if (m == nullptr) { return; }
  const std::vector<std::int32_t> prompt = spec_prompt_(sess);
  if (prompt.size() < 12) { return; }
  int N = 96;
  if (const char* e = std::getenv("VPIPE_QWEN4_DFLASH_TOKENS")) {
    N = std::max(8, std::atoi(e));
  }
  using clk = std::chrono::steady_clock;
  auto first_of = [&](genai::ContextId cx) {
    const std::vector<float> lg = m->prefill(cx, prompt);
    return argmax_(lg.data(), lg.size());
  };
  auto run_plain = [&](const genai::GpuSamplerParams& sp, int n,
                       double* ms) {
    const auto cx = m->context_manager()->acquire_root();
    const std::int32_t f = first_of(cx);
    std::vector<std::int32_t> out{f};
    const auto t0 = clk::now();
    if (m->pdecode_begin(cx, f, prompt, sp, n)) {
      for (int i = 1; i < n; ++i) {
        if (!m->pdecode_commit(cx)) { break; }
        const std::int32_t t = m->pdecode_next(cx);
        if (t < 0) { break; }
        out.push_back(t);
      }
      m->pdecode_end(cx);
    }
    if (ms != nullptr) {
      *ms = std::chrono::duration<double, std::milli>(clk::now() - t0)
                .count();
    }
    m->context_manager()->release(cx);
    return out;
  };
  genai::GpuSamplerParams gs;
  const std::vector<std::int32_t> pre = run_plain(gs, N, nullptr);
  genai::MetalDFlashDrafter::Options opt;
  opt.target_bf16 = c.use_bf16;
  std::string err;
  auto d = genai::MetalDFlashDrafter::load(
      genai::WeightSet::open(dp, &sess), sess.metal_compute(), opt, &err);
  ASSERT_TRUE(d != nullptr);
  if (d == nullptr) {
    std::printf("[qwen4] drafter: %s\n", err.c_str());
    return;
  }
  const int trained = d->config().block_size;
  ASSERT_TRUE(m->attach_dflash(std::move(d), &err) && m->has_dflash());
  if (!m->has_dflash()) {
    std::printf("[qwen4] attach: %s\n", err.c_str());
    return;
  }
  double plain_ms = 0.0;
  const std::vector<std::int32_t> plain = run_plain(gs, N, &plain_ms);
  ASSERT_TRUE((int)plain.size() == N);
  EXPECT_TRUE(plain == pre);
  auto run_spec = [&](const genai::GpuSamplerParams& sp, int n, int block,
                      genai::MetalQwenModel::SpecStats* ss, double* ms) {
    const auto cx = m->context_manager()->acquire_root();
    const std::int32_t f = first_of(cx);
    genai::MtpDecodeCtl ctl;
    ctl.sampler = sp;
    ctl.prime = prompt;
    std::vector<std::int32_t> out;
    const auto t0 = clk::now();
    const bool ok = m->dflash_decode(cx, f, n, out, ctl, block, ss);
    *ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
    m->context_manager()->release(cx);
    return ok ? out : std::vector<std::int32_t>{};
  };
  struct Arm {
    const char* name;
    int block;
  };
  const Arm arms[] = {{"trained", trained}, {"block 4", 4},
                      {"adaptive", 0}};
  for (const Arm& a : arms) {
    genai::MetalQwenModel::SpecStats ss;
    double ms = 0.0;
    const std::vector<std::int32_t> spec = run_spec(gs, N, a.block, &ss, &ms);
    int same = 0;
    while (same < (int)std::min(spec.size(), plain.size()) &&
           spec[(std::size_t)same] == plain[(std::size_t)same]) {
      ++same;
    }
    const double per_round =
        ss.rounds > 0 ? (double)spec.size() / (double)ss.rounds : 0.0;
    std::printf("[qwen4] DFlash 2 greedy, %s (%d): %zu tokens in %ld "
                "rounds (%.2f a round), %ld of %ld drafts kept, %.1f ms a "
                "token against the plain decode's %.1f; the first %d of "
                "%zu the plain decode's\n", a.name, a.block, spec.size(),
                ss.rounds, per_round, ss.accepted, ss.drafted,
                ms / std::max<std::size_t>(spec.size(), 1),
                plain_ms / (double)N, same, plain.size());
    EXPECT_TRUE(spec.size() == plain.size() && same == (int)plain.size());
    if (a.block != 0) { EXPECT_TRUE(per_round > 1.5); }
  }
  // Sampled, the chat pipelines' penalties: each verify row samples with
  // the seed and seen-set a decode step would hold there.
  genai::GpuSamplerParams ss;
  ss.greedy = false;
  ss.temperature = 0.7f;
  ss.top_k = 20;
  ss.top_p = 0.8f;
  ss.presence_penalty = 1.5f;
  ss.seed = 42;
  const int Ns = std::min(N, 64);
  const std::vector<std::int32_t> ps = run_plain(ss, Ns, nullptr);
  genai::MetalQwenModel::SpecStats sst;
  double sms = 0.0;
  const std::vector<std::int32_t> sspec = run_spec(ss, Ns, 4, &sst, &sms);
  std::printf("[qwen4] DFlash 2 sampled (temperature 0.7, top-k 20, top-p "
              "0.8, presence 1.5), block 4: %zu tokens in %ld rounds, %ld "
              "drafts kept; %s the pipelined sampler's\n", sspec.size(),
              sst.rounds, sst.accepted,
              sspec == ps ? "the same tokens as" : "NOT the same tokens as");
  EXPECT_TRUE(sspec == ps);
  std::printf("[qwen4] matrix-unit rows: %llu projections\n",
              (unsigned long long)m->nax_rows_count());
}

// A picture turn: the vision tower (the release's model.visual.*, Qwen3.5-
// VL's tower at out 2048) on the golden's 512^2 picture -- one neither
// processor resizes -- against the reference's tower, then the turn's
// rows through prefill_hc_spliced (the reference tower's rows at the
// placeholders, the ids WITH the pads for the n-gram hash, 3-axis mROPE)
// against the reference's logits. Env VPIPE_QWEN4_IMAGE_GOLDEN (the
// dumper's --image run, with the picture's bytes as image_rgb.u8).
TEST(qwen4, image_turn_matches_reference)
{
  const char* mp = std::getenv("VPIPE_QWEN4_TEST_MODEL_PATH");
  const char* gp = std::getenv("VPIPE_QWEN4_IMAGE_GOLDEN");
  if (mp == nullptr || gp == nullptr) { return; }
  const std::string g = gp;
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  using genai::MetalQwenVisionEncoder;
  genai::ModelLoader loader(&sess);
  const auto mcfg = loader.load_config(mp);
  ASSERT_TRUE(mcfg.has_value());
  if (!mcfg.has_value()) { return; }
  const int H = mcfg->hidden;
  const std::size_t V = (std::size_t)mcfg->vocab_size;
  constexpr int kSide = 512;
  constexpr std::int32_t kImagePad = 248056;
  const auto rgb = read_raw_<std::uint8_t>(g + "/image_rgb.u8");
  const auto img32 = read_raw_<float>(g + "/image_embeds_f32.f32");
  const auto img16 = read_raw_<float>(g + "/image_embeds_bf16.f32");
  ASSERT_TRUE(rgb.size() == (std::size_t)3 * kSide * kSide &&
              !img32.empty() && img16.size() == img32.size());
  if (rgb.size() != (std::size_t)3 * kSide * kSide || img32.empty() ||
      img16.size() != img32.size()) {
    return;
  }
  {
    const auto vc = MetalQwenVisionEncoder::config_from(*mcfg);
    std::printf("[qwen4] tower config: depth %d hidden %d heads %d patch %d "
                "merge %d temporal %d out %d pos %d inter %d mean %.2f std "
                "%.2f deepstack %zu, pixels %d..%d\n", vc.depth, vc.hidden,
                vc.n_heads, vc.patch_size, vc.spatial_merge, vc.temporal_patch,
                vc.out_hidden, vc.num_pos_embed, vc.intermediate,
                vc.image_mean[0], vc.image_std[0], vc.deepstack_indexes.size(),
                vc.min_pixels, vc.max_pixels);
    auto vis = MetalQwenVisionEncoder::load(mp, mc, vc);
    ASSERT_TRUE(vis != nullptr);
    if (vis == nullptr) { return; }
    const auto res = vis->encode(rgb.data(), kSide, kSide);
    const std::size_t n_img = img32.size() / (std::size_t)H;
    ASSERT_TRUE((std::size_t)res.n_tokens == n_img);
    if ((std::size_t)res.n_tokens != n_img) { return; }
    const auto* e =
        static_cast<const std::uint16_t*>(res.embeddings.contents());
    std::vector<float> ours(n_img * (std::size_t)H);
    for (std::size_t i = 0; i < ours.size(); ++i) {
      ours[i] = (float)(res.is_bf16 ? from_bf16_(e[i]) : from_f16_(e[i]));
    }
    const double et = rel_l2_(img32.data(), ours.data(), ours.size());
    const double bt = rel_l2_(img32.data(), img16.data(), img32.size());
    std::printf("[qwen4] vision tower (%s), %zu rows: %.4f from fp32 (the "
                "reference's bf16 %.4f)\n", res.is_bf16 ? "bf16" : "f16",
                n_img, et, bt);
    EXPECT_TRUE(et < std::max(0.02, 1.5 * bt));
  }
  genai::MetalQwenModel::Config c;
  auto m = load_q4_(sess, &c);
  ASSERT_TRUE(m != nullptr);
  if (m == nullptr) { return; }
  const auto ids = read_raw_<std::int32_t>(g + "/ids.i32");
  const auto pos = read_raw_<std::int32_t>(g + "/position_ids.i32");
  const auto ref = read_raw_<float>(g + "/logits_f32.f32");
  const auto ref16 = read_raw_<float>(g + "/logits_bf16.f32");
  const std::size_t T = ids.size();
  const std::size_t rows = V > 0 ? ref.size() / V : 0;
  ASSERT_TRUE(T > 0 && pos.size() == 3 * T && rows > 0 && rows <= T &&
              ref.size() == rows * V && ref16.size() == ref.size());
  if (T == 0 || pos.size() != 3 * T || rows == 0 || rows > T ||
      ref.size() != rows * V || ref16.size() != ref.size()) {
    return;
  }
  const std::size_t n_img = img32.size() / (std::size_t)H;
  std::vector<std::int32_t> tids;
  for (const std::int32_t t : ids) {
    if (t != kImagePad) { tids.push_back(t); }
  }
  ASSERT_TRUE(T - tids.size() == n_img);
  if (T - tids.size() != n_img) { return; }
  const std::vector<float> trows = m->embed_text(tids);
  ASSERT_TRUE(trows.size() == tids.size() * (std::size_t)H);
  if (trows.size() != tids.size() * (std::size_t)H) { return; }
  std::vector<float> emb(T * (std::size_t)H);
  for (std::size_t t = 0, ti = 0, ii = 0; t < T; ++t) {
    const float* src = ids[t] == kImagePad ? img32.data() + (ii++) * H
                                           : trows.data() + (ti++) * H;
    std::memcpy(emb.data() + t * H, src, (std::size_t)H * 4);
  }
  const auto cx = m->context_manager()->acquire_root();
  auto part = [&](std::size_t r0, std::size_t n, std::vector<float>* lg) {
    std::vector<float> e(emb.begin() + (long)(r0 * H),
                         emb.begin() + (long)((r0 + n) * H));
    std::vector<std::int32_t> id(ids.begin() + (long)r0,
                                 ids.begin() + (long)(r0 + n));
    std::vector<std::int32_t> p(3 * n);
    for (int a = 0; a < 3; ++a) {
      for (std::size_t t = 0; t < n; ++t) {
        p[(std::size_t)a * n + t] = pos[(std::size_t)a * T + r0 + t];
      }
    }
    return m->prefill_hc_spliced(cx, e, id, p, (int)n, lg);
  };
  const std::size_t n0 = T - rows;
  const auto t0 = std::chrono::steady_clock::now();
  if (n0 > 0) { ASSERT_TRUE(!part(0, n0, nullptr).empty()); }
  std::vector<float> got;
  ASSERT_TRUE(!part(n0, rows, &got).empty());
  const double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
  ASSERT_TRUE(got.size() == ref.size());
  if (got.size() != ref.size()) { return; }
  int decisive = 0, agree = 0, agree16 = 0;
  for (std::size_t t = 0; t < rows; ++t) {
    const float* r = ref.data() + t * V;
    const std::int32_t a = argmax_(r, V);
    std::size_t b = a == 0 ? 1 : 0;
    for (std::size_t v = 0; v < V; ++v) {
      if ((std::int32_t)v != a && r[v] > r[b]) { b = v; }
    }
    if (r[a] - r[b] > (c.use_bf16 ? 1.0f : 0.5f)) {
      ++decisive;
      agree += argmax_(got.data() + t * V, V) == a;
      agree16 += argmax_(ref16.data() + t * V, V) == a;
    }
  }
  const double e = rel_l2_(ref.data(), got.data(), ref.size());
  const double bar = rel_l2_(ref.data(), ref16.data(), ref.size());
  std::printf("[qwen4] image turn, %zu tokens (%zu image rows, %s) in %.0f "
              "ms: %zu rows' logits %.4f from fp32 (reference bf16 %.4f); "
              "decisive argmax %d/%d (reference bf16 %d)\n", T, n_img,
              c.use_bf16 ? "bf16" : "f16", ms, rows, e, bar, agree, decisive,
              agree16);
  EXPECT_TRUE(e < 1.5 * bar);
  EXPECT_TRUE(agree >= agree16);
}

// THE PLAN BOOKS WHAT THE LOAD HOLDS: the expert cache is sized, and the
// LM's claim floored, at the checkpoint's bytes less its routed experts
// (read as stored: bf16 stacks), its n-gram table (read by row, shard_<i>
// in Hugging Face's naming) and its vision tower (the stage's, not the
// model's) -- against the device memory a load allocates beside its cache.
TEST(qwen4, the_plan_books_what_the_load_holds)
{
  const char* mp = std::getenv("VPIPE_QWEN4_TEST_MODEL_PATH");
  if (mp == nullptr) { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  using genai::MetalQwenModel;
  genai::ModelLoader loader(&sess);
  const auto mcfg = loader.load_config(mp);
  ASSERT_TRUE(mcfg.has_value());
  if (!mcfg.has_value()) { return; }
  MetalQwenModel::Config c = MetalQwenModel::config_from(*mcfg);
  c.use_bf16 = true;
  c.page_tokens = 256;
  c.max_pages = 16;
  c.max_seq = 4096;
  c.expert_cache_bytes = (std::size_t)4 << 30;
  auto w = genai::MetalLlamaWeights::open_model(mp);
  ASSERT_TRUE(w.has_value());
  if (!w.has_value()) { return; }
  std::size_t disk = 0, vision = 0;
  for (const std::string& nm : w->tensor_names()) {
    const auto* ti = w->info(nm);
    if (ti == nullptr) { continue; }
    disk += (std::size_t)ti->nbytes;
    // (the release's "model.visual.", MLX's packs' "model.vision_tower.")
    if (nm.rfind("vision", 0) == 0 ||
        nm.find(".visual.") != std::string::npos ||
        nm.find(".vision_tower.") != std::string::npos) {
      vision += (std::size_t)ti->nbytes;
    }
  }
  const std::size_t ex = MetalQwenModel::routed_expert_bytes(*w, c);
  const std::size_t un = MetalQwenModel::unheld_bytes(*w, c);
  const std::size_t gr = MetalQwenModel::held_growth_bytes(*w, c);
  // The release's sizes (a pack -- model-quantize's w8g64 -- holds less):
  // the routed experts, every layer's and the MTP head's, 6 MB an expert;
  // the n-gram table, 128 shards of [1250028, 128] bf16, 40.96 GB.
  if (w->info(c.weight_prefix + c.model_seg +
              "layers.0.mlp.experts.gate_up_proj") != nullptr) {
    const std::size_t ex_want = (std::size_t)(c.n_layers + 1) *
                                c.n_experts * 3 * c.hidden * c.moe_inner * 2;
    ASSERT_TRUE(ex == ex_want);
    ASSERT_TRUE(un == (std::size_t)128 * 1250028 * 128 * 2);
  }
  const std::size_t plan = disk - ex - un - vision + gr;
  const std::size_t a0 = mc->memory_budget_settled().allocated;
  auto m = MetalQwenModel::load(mp, mc, c);
  ASSERT_TRUE(m != nullptr && m->expert_cache() != nullptr);
  if (m == nullptr || m->expert_cache() == nullptr) { return; }
  const std::size_t a1 = mc->memory_budget_settled().allocated;
  const std::size_t held = a1 - a0 - m->expert_cache()->bytes();
  std::printf("[qwen4] %s: the plan books %.0f MB beside the experts "
              "(disk %.0f less experts %.0f, n-gram table %.0f, vision "
              "%.0f; re-encoded +%.0f); the load holds %.0f MB beside its "
              "%.0f MB cache\n", m->hc_layout().c_str(), plan / 1e6,
              disk / 1e6, ex / 1e6, un / 1e6, vision / 1e6, gr / 1e6,
              held / 1e6, m->expert_cache()->bytes() / 1e6);
  EXPECT_TRUE((double)held < 1.10 * (double)plan &&
              (double)held > 0.85 * (double)plan);
}

// THE N-GRAM HASH TABLES BUILT FROM THE CONFIG (MetalQwenModel::
// ple_hash_tables, what a pack that does not store them -- MLX's of Qwen4
// -- is read with) are the ones the release stores (or a GGUF's view
// presents): the multipliers, every head's vocabulary and offset.
TEST(qwen4, the_ngram_hash_tables_are_the_releases)
{
  const char* mp = std::getenv("VPIPE_QWEN4_TEST_MODEL_PATH");
  if (mp == nullptr) { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  using genai::MetalQwenModel;
  genai::ModelLoader loader(&sess);
  const auto mcfg = loader.load_config(mp);
  ASSERT_TRUE(mcfg.has_value());
  if (!mcfg.has_value()) { return; }
  const MetalQwenModel::Config c = MetalQwenModel::config_from(*mcfg);
  auto w = genai::MetalLlamaWeights::open_model(mp);
  ASSERT_TRUE(w.has_value());
  if (!w.has_value()) { return; }
  std::string pre;
  for (const std::string& nm : w->tensor_names()) {
    const std::string t = "ple_embedding.layer_multipliers";
    if (nm.size() > t.size() &&
        nm.compare(nm.size() - t.size(), t.size(), t) == 0) {
      pre = nm.substr(0, nm.size() - std::string("layer_multipliers").size());
    }
  }
  if (pre.empty()) {
    std::printf("[qwen4] %s stores no n-gram hash tables: nothing to hold "
                "the built ones to\n", mp);
    return;
  }
  auto stored = [&](const std::string& nm) {
    std::vector<std::int64_t> v;
    const metal_compute::SharedBuffer b = w->load(pre + nm, mc);
    if (b.empty()) { return v; }
    const auto* p = static_cast<const std::int64_t*>(b.contents());
    v.assign(p, p + b.byte_size() / 8);
    return v;
  };
  std::vector<std::int64_t> mult, sizes, offsets;
  MetalQwenModel::ple_hash_tables(c, mult, sizes, offsets);
  const auto m0 = stored("layer_multipliers");
  const auto s0 = stored("ngram_heads_vocab_sizes");
  const auto o0 = stored("ngram_heads_offsets");
  std::printf("[qwen4] n-gram hash tables built: %zu multipliers (first "
              "%lld), %zu heads (sizes %lld .. %lld); the stored ones %s\n",
              mult.size(), mult.empty() ? 0LL : (long long)mult[0],
              sizes.size(), sizes.empty() ? 0LL : (long long)sizes[0],
              sizes.empty() ? 0LL : (long long)sizes.back(),
              mult == m0 && sizes == s0 && offsets == o0 ? "the same"
                                                         : "DIFFER");
  EXPECT_TRUE(!mult.empty() && mult == m0);
  EXPECT_TRUE(!sizes.empty() && sizes == s0);
  EXPECT_TRUE(!offsets.empty() && offsets == o0);
}

// A GGUF'S N-GRAM TABLE IN MEMORY (Config::ple_resident, a host's
// load_spec::kNgramResident; VPIPE_QWEN4_TEST_MODEL_PATH a llama.cpp
// quantization's folder): its one tensor (per_layer_token_embd, the
// second split file) read into 1 GB chunks -- the fill holds every chunk,
// the model's figure is what it holds -- and a prefill and a decode step
// read their rows from memory with the logits BIT-IDENTICAL to the rows
// read from the file. The loader's rule (lm_ngram_resident) counts the
// table, which the converted view leaves out: held within a limit that
// holds it, not within one that holds the table alone, and not under a
// cache asked for below every expert. And the claim books it (the
// view's `disk` leaves it out): asked for, the held figure is the
// table more than not.
TEST(qwen4, a_gguf_ngram_table_in_memory_reads_the_same_rows)
{
  const char* mp = std::getenv("VPIPE_QWEN4_TEST_MODEL_PATH");
  if (mp == nullptr || genai::find_gguf_in_dir(mp).empty()) { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  using genai::MetalQwenModel;
  genai::ModelLoader loader(&sess);
  const auto mcfg = loader.load_config(mp);
  ASSERT_TRUE(mcfg.has_value());
  if (!mcfg.has_value()) { return; }
  MetalQwenModel::Config c = MetalQwenModel::config_from(*mcfg);
  c.use_bf16 = true;
  c.page_tokens = 256;
  c.max_pages = 16;
  c.max_seq = 4096;
  c.expert_cache_bytes = 0;
  const std::size_t table = MetalQwenModel::gguf_ngram_table_bytes(mp);
  ASSERT_TRUE(table > 0);
  if (table == 0) { return; }
  // the golden's prompt where there is one, else ids of every range
  std::vector<std::int32_t> prompt;
  if (const char* gp = std::getenv("VPIPE_QWEN4_GOLDEN")) {
    const auto ids = read_raw_<std::int32_t>(std::string(gp) + "/ids.i32");
    prompt.assign(ids.begin(), ids.end());
  }
  if (prompt.size() < 16) {
    prompt.clear();
    for (int i = 0; i < 96; ++i) {
      prompt.push_back((std::int32_t)((i * 7919 + 13) % 240000 + 100));
    }
  }
  std::vector<float> got[2], step[2];
  for (const bool res : {false, true}) {
    c.ple_resident = res;
    auto m = MetalQwenModel::load(mp, mc, c);
    ASSERT_TRUE(m != nullptr);
    if (m == nullptr) { return; }
    if (res) {
      const auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < 24000 && !m->ple_resident_done(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }
      const double sec = std::chrono::duration<double>(
                             std::chrono::steady_clock::now() - t0).count();
      std::printf("[qwen4] the GGUF's n-gram table in memory: %zu bytes "
                  "held for its %zu (%.1f s after the load)\n",
                  m->ple_resident_bytes(), table, sec);
      EXPECT_TRUE(m->ple_resident_done());
      EXPECT_TRUE(m->ple_resident_bytes() == m->ple_table_bytes());
      // each 1 GB chunk on the 4 KB grid: at most two pages more a chunk
      const std::size_t chunks = (table + ((std::size_t)1 << 30) - 1) >> 30;
      EXPECT_TRUE(m->ple_table_bytes() >= table &&
                  m->ple_table_bytes() <= table + chunks * 8192);
    } else {
      EXPECT_TRUE(m->ple_resident_bytes() == 0);
      EXPECT_TRUE(m->ple_table_bytes() == 0);
    }
    const auto cx = m->context_manager()->acquire_root();
    got[res ? 1 : 0] = m->prefill_all_logits(cx, prompt, nullptr);
    step[res ? 1 : 0] = m->forward(cx, prompt[5]);
    m->context_manager()->release(cx);
  }
  ASSERT_TRUE(!got[0].empty() && got[0].size() == got[1].size());
  ASSERT_TRUE(!step[0].empty() && step[0].size() == step[1].size());
  if (got[0].empty() || got[0].size() != got[1].size() ||
      step[0].empty() || step[0].size() != step[1].size()) {
    return;
  }
  const bool same = std::memcmp(got[0].data(), got[1].data(),
                                got[0].size() * 4) == 0 &&
                    std::memcmp(step[0].data(), step[1].data(),
                                step[0].size() * 4) == 0;
  std::printf("[qwen4] rows from memory against rows from the file: a "
              "%zu-row prefill and a decode step %s\n", prompt.size(),
              same ? "bit-identical" : "DIFFERENT");
  EXPECT_TRUE(same);
  // The rule, with the table counted.
  const std::size_t experts = MetalQwenModel::gguf_native_expert_bytes(mp, c);
  const std::size_t roomy = (std::size_t)200 << 30;
  EXPECT_TRUE(MetalQwenModel::lm_ngram_resident(nullptr, mp, c, 0, roomy));
  EXPECT_TRUE(!MetalQwenModel::lm_ngram_resident(nullptr, mp, c, 0, table));
  EXPECT_TRUE(!MetalQwenModel::lm_ngram_resident(nullptr, mp, c, 0, roomy,
                                                 experts / 2));
  // The claim: the table booked where it is asked for, unbounded and
  // under a cache that holds every expert; not under one that does not.
  genai::LmRunShape shape;
  shape.kv_tokens = 4096;
  shape.max_pages = 16;
  auto booked = [&](std::size_t asked, bool ngram) {
    const auto claims = model_memory::lm_claims(&sess, mp, "chat", shape, -1,
                                                0, 0, asked, ngram);
    if (claims.empty()) { return (std::int64_t)-1; }
    return bag::integer(claims[0].extra, model_memory::kClaimHeldBytes, -1);
  };
  const std::int64_t whole = booked(0, false), whole_t = booked(0, true);
  const std::int64_t all = booked(experts, false), all_t =
      booked(experts, true);
  const std::int64_t half = booked(experts / 2, false), half_t =
      booked(experts / 2, true);
  std::printf("[qwen4] the claim's held figure: unbounded %lld / %lld MB, "
              "every expert asked %lld / %lld, half %lld / %lld (without / "
              "with the table)\n", (long long)(whole >> 20),
              (long long)(whole_t >> 20), (long long)(all >> 20),
              (long long)(all_t >> 20), (long long)(half >> 20),
              (long long)(half_t >> 20));
  EXPECT_TRUE(whole_t > 0 && all_t > 0 && half_t > 0);
  EXPECT_TRUE(all_t - all == (std::int64_t)table);
  EXPECT_TRUE(half_t == half);
  // unbounded, the claim (no held key without the table: it weighs the
  // view) holds the view's whole and the table
  EXPECT_TRUE(whole_t >= (std::int64_t)table);
}

// PAST THE SPARSE LINE: a ~2600-token prompt (2051 visible tokens is where
// the full layers stop attending every key: the QSA indexer picks the best
// 512 blocks of 4), prefilled in one forward; the last 48 rows' logits
// against the reference's, and the last row's picks in every full layer
// against the reference's own (VPIPE_QWEN_QSA_DUMP). Env
// VPIPE_QWEN4_LONG_GOLDEN (the dumper's --prompt-file run, --rows 48).
TEST(qwen4, long_context_matches_reference)
{
  const char* gp = std::getenv("VPIPE_QWEN4_LONG_GOLDEN");
  if (gp == nullptr || std::getenv("VPIPE_QWEN4_TEST_MODEL_PATH") == nullptr) {
    return;
  }
  const std::string g = gp;
  const auto ids = read_raw_<std::int32_t>(g + "/ids.i32");
  const auto ref = read_raw_<float>(g + "/logits_f32.f32");
  const auto ref16 = read_raw_<float>(g + "/logits_bf16.f32");
  const std::size_t T = ids.size();
  constexpr std::size_t kRows = 48;
  ASSERT_TRUE(T > 2100 && ref.size() % kRows == 0 &&
              ref16.size() == ref.size());
  if (T <= 2100 || ref.size() % kRows != 0 || ref16.size() != ref.size()) {
    return;
  }
  const std::size_t V = ref.size() / kRows;
  Session sess;
  genai::MetalQwenModel::Config c;
  auto m = load_q4_(sess, &c);
  ASSERT_TRUE(m != nullptr);
  if (m == nullptr) { return; }
  const std::string sel_path =
      std::string(std::getenv("TMPDIR") != nullptr ? std::getenv("TMPDIR")
                                                   : "/tmp") +
      "/qwen4_qsa_sel.i32";
  std::remove(sel_path.c_str());
  setenv("VPIPE_QWEN_QSA_DUMP", sel_path.c_str(), 1);
  const auto t0 = std::chrono::steady_clock::now();
  const std::vector<float> got = m->prefill_all_logits(
      m->root_context(), std::vector<std::int32_t>(ids.begin(), ids.end()));
  const double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
  unsetenv("VPIPE_QWEN_QSA_DUMP");
  ASSERT_TRUE(got.size() == T * V);
  if (got.size() != T * V) { return; }
  // Tokens picked by one run and not the other, a full layer each, against
  // the reference's fp32 -- its own bf16's count the bar.
  const auto sel = read_raw_<std::int32_t>(sel_path);
  const auto q32 = read_raw_<std::int32_t>(g + "/qsa_f32.i32");
  const auto q16 = read_raw_<std::int32_t>(g + "/qsa_bf16.i32");
  const int kFull = c.n_layers / c.full_attn_interval;
  const std::size_t W = q32.size() / (std::size_t)kFull;
  ASSERT_TRUE(q32.size() == (std::size_t)kFull * W &&
              q16.size() == q32.size() &&
              sel.size() >= (std::size_t)kFull * (W + 1));
  if (q32.size() != (std::size_t)kFull * W || q16.size() != q32.size() ||
      sel.size() < (std::size_t)kFull * (W + 1)) {
    return;
  }
  auto picks = [&](const std::int32_t* p, std::size_t w) {
    std::vector<char> on(T, 0);
    for (std::size_t i = 0; i < w; ++i) {
      if (p[i] >= 0 && (std::size_t)p[i] < T) { on[(std::size_t)p[i]] = 1; }
    }
    return on;
  };
  auto differ = [&](const std::vector<char>& a, const std::vector<char>& b) {
    int d = 0;
    for (std::size_t t = 0; t < T; ++t) { d += a[t] != b[t]; }
    return d / 2;
  };
  int ours_total = 0, ref_total = 0, picked = 0;
  for (int f = 0; f < kFull; ++f) {
    const std::int32_t cnt = sel[(std::size_t)f * (W + 1) + W];
    ASSERT_TRUE(cnt > 0 && (std::size_t)cnt <= W);
    if (cnt <= 0 || (std::size_t)cnt > W) { return; }
    picked += cnt;
    const auto r = picks(q32.data() + (std::size_t)f * W, W);
    ours_total += differ(
        picks(sel.data() + (std::size_t)f * (W + 1), (std::size_t)cnt), r);
    ref_total += differ(picks(q16.data() + (std::size_t)f * W, W), r);
  }
  const float* last = got.data() + (T - kRows) * V;
  int decisive = 0, agree = 0, agree16 = 0;
  for (std::size_t t = 0; t < kRows; ++t) {
    const float* r = ref.data() + t * V;
    const std::int32_t a = argmax_(r, V);
    std::size_t b = a == 0 ? 1 : 0;
    for (std::size_t v = 0; v < V; ++v) {
      if ((std::int32_t)v != a && r[v] > r[b]) { b = v; }
    }
    if (r[a] - r[b] <= (c.use_bf16 ? 1.0f : 0.5f)) { continue; }
    ++decisive;
    agree += argmax_(last + t * V, V) == a;
    agree16 += argmax_(ref16.data() + t * V, V) == a;
  }
  // The prompt's own text scored by every row (each row's log-loss of the
  // next prompt token): a perplexity over the whole prefill -- the int8
  // tiers' cost where the last rows' logits are bf16 noise.
  double nll = 0.0;
  for (std::size_t t = 0; t + 1 < T; ++t) {
    const float* r = got.data() + t * V;
    float mx = r[0];
    for (std::size_t v = 1; v < V; ++v) { mx = std::max(mx, r[v]); }
    double z = 0.0;
    for (std::size_t v = 0; v < V; ++v) { z += std::exp((double)(r[v] - mx)); }
    nll += std::log(z) + mx - r[(std::size_t)ids[t + 1]];
  }
  std::printf("[qwen4] the prompt's %zu rows read their next token at a "
              "mean log-loss of %.5f (perplexity %.4f)\n", T - 1,
              nll / (double)(T - 1), std::exp(nll / (double)(T - 1)));
  const double e = rel_l2_(ref.data(), last, kRows * V);
  const double e16 = rel_l2_(ref.data(), ref16.data(), kRows * V);
  std::printf("[qwen4] %zu-token prefill (%s) in %.0f ms: the last %zu "
              "rows' logits %.4f from fp32 (reference bf16 %.4f); decisive "
              "argmax %d/%d (reference bf16 %d); QSA picked %d tokens over "
              "%d full layers, %d off the fp32 reference's (its bf16 %d)\n",
              T, c.use_bf16 ? "bf16" : "f16", ms, kRows, e, e16, agree,
              decisive, agree16, picked, kFull, ours_total, ref_total);
  EXPECT_TRUE(e < 1.5 * e16);
  EXPECT_TRUE(agree + 1 >= agree16);
  EXPECT_TRUE(ours_total <= 2 * ref_total + 8);
}

// THE INT8 PREFILL'S TIERS against the same model in 16 bits, every row
// of the long golden's 2,605-token prompt (one piece, past the int8
// floor of 1024 rows): each row's logits' distance from the 16-bit run,
// the rows whose argmax moves, and the next-token log-loss over the
// prompt -- beside the model's own f16-vs-bf16 distance, the yardstick.
// Matrix cores only (the int8 context declines elsewhere). Heavy:
// VPIPE_QWEN4_I8_TIERS=1 with VPIPE_QWEN4_TEST_MODEL_PATH and
// VPIPE_QWEN4_LONG_GOLDEN; VPIPE_I8_GEMM / VPIPE_I8_TIER /
// VPIPE_I8_TOKEN_ROT unset (they override what the test asks).
TEST(qwen4, int8_prefill_tiers_stay_close)
{
  const char* gp = std::getenv("VPIPE_QWEN4_LONG_GOLDEN");
  if (std::getenv("VPIPE_QWEN4_I8_TIERS") == nullptr || gp == nullptr ||
      std::getenv("VPIPE_QWEN4_TEST_MODEL_PATH") == nullptr) {
    return;
  }
  if (std::getenv("VPIPE_I8_GEMM") != nullptr ||
      std::getenv("VPIPE_I8_TIER") != nullptr ||
      std::getenv("VPIPE_I8_TOKEN_ROT") != nullptr) {
    std::printf("[qwen4] VPIPE_I8_GEMM / _TIER / _TOKEN_ROT set -- skip\n");
    return;
  }
  const auto ids32 = read_raw_<std::int32_t>(std::string(gp) + "/ids.i32");
  const std::vector<std::int32_t> ids(ids32.begin(), ids32.end());
  const std::size_t T = ids.size();
  ASSERT_TRUE(T > 2100);
  if (T <= 2100) { return; }
  std::vector<float> base, half;
  std::size_t V = 0;
  struct Row { double med, p99, all, loss; int moved; };
  auto compare = [&](const std::vector<float>& got) {
    Row r{};
    std::vector<double> d(T);
    double num = 0.0, den = 0.0, nll = 0.0;
    for (std::size_t t = 0; t < T; ++t) {
      const float* a = got.data() + t * V;
      const float* b = base.data() + t * V;
      double n = 0.0, q = 0.0;
      std::size_t ia = 0, ib = 0;
      for (std::size_t v = 0; v < V; ++v) {
        const double e = (double)a[v] - (double)b[v];
        n += e * e;
        q += (double)b[v] * b[v];
        if (a[v] > a[ia]) { ia = v; }
        if (b[v] > b[ib]) { ib = v; }
      }
      d[t] = std::sqrt(n / std::max(q, 1e-30));
      num += n;
      den += q;
      r.moved += ia != ib;
      if (t + 1 < T) {
        float mx = a[0];
        for (std::size_t v = 1; v < V; ++v) { mx = std::max(mx, a[v]); }
        double z = 0.0;
        for (std::size_t v = 0; v < V; ++v) {
          z += std::exp((double)(a[v] - mx));
        }
        nll += std::log(z) + mx - a[(std::size_t)ids[t + 1]];
      }
    }
    r.all = std::sqrt(num / den);
    r.loss = nll / (double)(T - 1);
    std::sort(d.begin(), d.end());
    r.med = d[T / 2];
    r.p99 = d[(T * 99) / 100];
    return r;
  };
  auto report = [&](const char* what, const Row& r) {
    std::printf("[qwen4] %-22s every row's logits %.4f from 16-bit (median "
                "row %.4f, p99 %.4f); argmax moved on %d of %zu rows; "
                "log-loss %.5f\n", what, r.all, r.med, r.p99, r.moved, T,
                r.loss);
  };
  Row tiers[4] = {};
  std::uint64_t engaged[4] = {};
  {
    Session sess;
    genai::MetalQwenModel::Config c;
    auto m = load_q4_(sess, &c);
    ASSERT_TRUE(m != nullptr);
    if (m == nullptr) { return; }
    if (!sess.metal_compute()->supports_matrix_cores()) {
      std::printf("[qwen4] no matrix cores: the int8 prefill declines -- "
                  "skip\n");
      return;
    }
    V = (std::size_t)c.vocab;
    auto run = [&]() {
      const auto cx = m->context_manager()->acquire_root();
      std::vector<float> got = m->prefill_all_logits(cx, ids);
      m->context_manager()->release(cx);
      return got;
    };
    m->set_i8_gemm(false);
    base = run();
    ASSERT_TRUE(base.size() == T * V);
    if (base.size() != T * V) { return; }
    std::printf("[qwen4] 16-bit (%s) log-loss %.5f over the prompt\n",
                c.use_bf16 ? "bf16" : "f16", compare(base).loss);
    m->set_i8_gemm(true);
    for (int t = 0; t < 4; ++t) {
      m->set_i8_tier(t);
      const std::uint64_t n0 = m->i8_gemm_count();
      const std::vector<float> got = run();
      engaged[t] = m->i8_gemm_count() - n0;
      ASSERT_TRUE(got.size() == T * V);
      if (got.size() != T * V) { return; }
      tiers[t] = compare(got);
    }
  }
  // The yardstick: the same weights in the other 16-bit type.
  {
    const bool was = std::getenv("VPIPE_QWEN4_F16") != nullptr;
    if (was) { unsetenv("VPIPE_QWEN4_F16"); }
    else { setenv("VPIPE_QWEN4_F16", "1", 1); }
    Session sess;
    auto m = load_q4_(sess);
    if (was) { setenv("VPIPE_QWEN4_F16", "1", 1); }
    else { unsetenv("VPIPE_QWEN4_F16"); }
    ASSERT_TRUE(m != nullptr);
    if (m == nullptr) { return; }
    m->set_i8_gemm(false);
    const auto cx = m->context_manager()->acquire_root();
    half = m->prefill_all_logits(cx, ids);
    m->context_manager()->release(cx);
    ASSERT_TRUE(half.size() == T * V);
    if (half.size() != T * V) { return; }
  }
  const Row y = compare(half);
  report("f16 vs bf16 (yardstick)", y);
  const char* names[4] = {"int8 accurate", "int8 fast", "int8 token",
                          "int8 token_plain"};
  for (int t = 0; t < 4; ++t) {
    report(names[t], tiers[t]);
    std::printf("[qwen4]   (%llu int8 GEMMs)\n",
                (unsigned long long)engaged[t]);
    EXPECT_TRUE(engaged[t] > 0);
    // The rotated tiers add no more than the model's own f16-vs-bf16
    // distance (MEASURED, M5 Ultra: 1.01-1.06x its median row on the
    // release, UD-Q4_K_M and MLX's 4-bit pack); unrotated, 1.18-1.38x.
    if (t < 3) {
      EXPECT_TRUE(tiers[t].med <= 1.15 * y.med);
      EXPECT_TRUE(tiers[t].moved <= (int)(1.15 * y.moved) + 20);
    }
  }
}

// A LOAD BUILT ON SEVERAL THREADS IS THE SERIAL ONE (MetalQwenModel::load
// builds a resident hyper-connection stack's layers on four workers,
// VPIPE_QWEN_LOAD_THREADS): every layer's buffers BYTE-IDENTICAL
// (weight_digests), and through the manager with the weights wired as they
// load (text-chat's default) the same bytes charged to the wired pool and
// to each memory owner and use -- a worker joins the loading thread's
// WireOnAlloc scope and owner. VPIPE_QWEN4_TEST_MODEL_PATH; heavy (four
// loads): VPIPE_QWEN4_LOAD_TEST=1.
TEST(qwen4, a_parallel_load_is_the_serial_load)
{
  const char* mp = std::getenv("VPIPE_QWEN4_TEST_MODEL_PATH");
  if (mp == nullptr || std::getenv("VPIPE_QWEN4_LOAD_TEST") == nullptr) {
    return;
  }
  const char* was = std::getenv("VPIPE_QWEN_LOAD_THREADS");
  const std::string keep = was != nullptr ? was : "";
  std::vector<std::uint64_t> dig[2];
  double secs[2] = {};
  // THE LOAD'S TRANSIENT: its device allocations' peak past what it holds
  // once loaded (load temporaries: raw stacks before an interleave,
  // re-encoded scales, a worker's scratch), each arm.
  std::size_t transient[2] = {}, held[2] = {};
  for (int i = 0; i < 2; ++i) {
    setenv("VPIPE_QWEN_LOAD_THREADS", i == 0 ? "1" : "4", 1);
    Session sess;
    const std::size_t live0 =
        metal_compute::shared_buffer_memory_stats().live_bytes;
    metal_compute::shared_buffer_reset_peak();
    const auto t0 = std::chrono::steady_clock::now();
    auto m = load_q4_(sess);
    secs[i] = std::chrono::duration<double>(
                  std::chrono::steady_clock::now() - t0).count();
    ASSERT_TRUE(m != nullptr);
    if (m == nullptr) { return; }
    const auto ms = metal_compute::shared_buffer_memory_stats();
    held[i] = ms.live_bytes - std::min(ms.live_bytes, live0);
    transient[i] = ms.peak_bytes - std::min(ms.peak_bytes, ms.live_bytes);
    dig[i] = m->weight_digests();
  }
  std::printf("[qwen4] serial load %.2f s, four threads %.2f s; %zu "
              "buffers' "
              "digests %s\n", secs[0], secs[1], dig[0].size(),
              dig[0] == dig[1] ? "IDENTICAL" : "DIFFER");
  std::printf("[qwen4] load transient past what it holds: serial %zu MB "
              "(holding %zu MB), four threads %zu MB (holding %zu MB)\n",
              transient[0] >> 20, held[0] >> 20, transient[1] >> 20,
              held[1] >> 20);
  EXPECT_TRUE(!dig[0].empty() && dig[0] == dig[1]);
  // Through the manager, wired as it loads.
  struct Charge {
    std::size_t wired = 0;
    std::uint64_t by_use[kMemoryUses] = {};
    std::uint64_t none = 0;
  } ch[2];
  for (int i = 0; i < 2; ++i) {
    setenv("VPIPE_QWEN_LOAD_THREADS", i == 0 ? "1" : "4", 1);
    ::setenv("VPIPE_LLM_BACKEND", "metal", 1);
    Session sess;
    auto* mgr = sess.generative_model_manager();
    ASSERT_TRUE(mgr != nullptr);
    if (mgr == nullptr) { return; }
    genai::LoadSpec spec;
    spec.hf_dir = mp;
    spec.page_tokens = 256;
    spec.max_pages = 8;
    bag::set_flag(spec.extra, genai::load_spec::kWireWeights, true);
    std::uint64_t none0 = 0;
    (void)owned_memory(&none0);
    const std::size_t used0 = mgr->wired_pool_used();
    auto lm = mgr->load(spec);
    ::unsetenv("VPIPE_LLM_BACKEND");
    ASSERT_TRUE(lm != nullptr && lm->valid());
    if (!lm || !lm->valid()) { return; }
    ch[i].wired = mgr->wired_pool_used() - used0;
    std::uint64_t none1 = 0;
    for (const OwnedMemory& o : owned_memory(&none1)) {
      if (std::filesystem::path(o.dir).filename() ==
          std::filesystem::path(mp).filename()) {
        ch[i].by_use[(int)o.use] += o.bytes;
      }
    }
    ch[i].none = none1 - std::min(none1, none0);
  }
  if (was != nullptr) { setenv("VPIPE_QWEN_LOAD_THREADS", keep.c_str(), 1); }
  else { unsetenv("VPIPE_QWEN_LOAD_THREADS"); }
  auto mb = [](std::uint64_t b) { return (unsigned long long)(b >> 20); };
  // The owners' charges to the byte. Wired WITHIN A MEGABYTE: a request of
  // exactly 64 KB sub-allocates from MetalCompute's small heap where it
  // has room and is a buffer of its own (wired) where it does not, and
  // which depends on the order the load's threads (the vision tower's,
  // the table's, the layers') allocate and free in -- it moves run to run
  // in 64 KB steps, the one-thread load's too.
  const std::size_t wd = ch[0].wired > ch[1].wired
                             ? ch[0].wired - ch[1].wired
                             : ch[1].wired - ch[0].wired;
  bool same = wd <= ((std::size_t)1 << 20);
  for (int u = 0; u < kMemoryUses; ++u) {
    same = same && ch[0].by_use[u] == ch[1].by_use[u];
  }
  std::printf("[qwen4] wired as loaded: serial %zu MB, four threads %zu MB; "
              "the model's weights %llu / %llu MB, scratch %llu / %llu MB, "
              "experts %llu / %llu MB; no one's %llu / %llu MB\n",
              ch[0].wired >> 20, ch[1].wired >> 20,
              mb(ch[0].by_use[(int)MemoryUse::kWeights]),
              mb(ch[1].by_use[(int)MemoryUse::kWeights]),
              mb(ch[0].by_use[(int)MemoryUse::kScratch]),
              mb(ch[1].by_use[(int)MemoryUse::kScratch]),
              mb(ch[0].by_use[(int)MemoryUse::kExperts]),
              mb(ch[1].by_use[(int)MemoryUse::kExperts]),
              mb(ch[0].none), mb(ch[1].none));
  if (!same) {
    std::printf("[qwen4] wired %zu / %zu bytes\n", ch[0].wired, ch[1].wired);
    for (int u = 0; u < kMemoryUses; ++u) {
      if (ch[0].by_use[u] != ch[1].by_use[u]) {
        std::printf("[qwen4] use %d: %llu / %llu bytes\n", u,
                    (unsigned long long)ch[0].by_use[u],
                    (unsigned long long)ch[1].by_use[u]);
      }
    }
  }
  EXPECT_TRUE(ch[0].wired > 0 && same);
}

// THE EXPERT CACHE IS RESIDENT, BIT FOR BIT: the short golden's prompt
// prefilled (every row's logits) and its last 24 rows decoded a token at a
// time -- with the routed experts in a cache (24 GB: misses read from disk,
// the decode's picks through the GPU handshake) and with every expert held
// resident -- memcmp equal. The tuners pinned (their votes are timings).
// Needs a box that holds the 114 GB release: VPIPE_QWEN4_RESIDENT=1 with
// VPIPE_QWEN4_GOLDEN.
TEST(qwen4, the_expert_cache_is_resident)
{
  const char* gp = std::getenv("VPIPE_QWEN4_GOLDEN");
  if (gp == nullptr || std::getenv("VPIPE_QWEN4_RESIDENT") == nullptr ||
      std::getenv("VPIPE_QWEN4_TEST_MODEL_PATH") == nullptr) {
    return;
  }
  ::setenv("VPIPE_QWEN_GQA_AUTOTUNE", "0", 1);
  ::setenv("VPIPE_QWEN_PREFILL_AUTOTUNE", "0", 1);
  const auto ids = read_raw_<std::int32_t>(std::string(gp) + "/ids.i32");
  ASSERT_TRUE(ids.size() > 32);
  if (ids.size() <= 32) { return; }
  const std::size_t P = ids.size() - 24;
  auto run = [&](const char* cache_mb, bool* cached) {
    ::setenv("VPIPE_QWEN4_CACHE_MB", cache_mb, 1);
    Session sess;
    auto m = load_q4_(sess);
    std::vector<float> out;
    if (m == nullptr) { return out; }
    *cached = m->expert_cache() != nullptr;
    const auto cid = m->root_context();
    out = m->prefill_all_logits(
        cid, std::vector<std::int32_t>(ids.begin(), ids.begin() + (long)P));
    for (std::size_t t = P; t < ids.size(); ++t) {
      const std::vector<float> step = m->forward(cid, ids[t]);
      out.insert(out.end(), step.begin(), step.end());
    }
    return out;
  };
  bool c0 = false, c1 = true;
  const std::vector<float> cached = run("24576", &c0);
  const std::vector<float> resident = run("0", &c1);
  ::unsetenv("VPIPE_QWEN4_CACHE_MB");
  ::unsetenv("VPIPE_QWEN_GQA_AUTOTUNE");
  ::unsetenv("VPIPE_QWEN_PREFILL_AUTOTUNE");
  ASSERT_TRUE(c0 && !c1);
  ASSERT_TRUE(!cached.empty() && cached.size() == resident.size());
  if (cached.empty() || cached.size() != resident.size()) { return; }
  std::size_t differ = 0;
  for (std::size_t i = 0; i < cached.size(); ++i) {
    differ += std::memcmp(&cached[i], &resident[i], 4) != 0;
  }
  std::printf("[qwen4] expert cache vs resident: %zu of %zu logits differ "
              "(a %zu-row prefill, 24 decode steps)\n", differ,
              cached.size(), P);
  EXPECT_TRUE(differ == 0);
}

// A BATCHED DECODE STEP IS EACH CONTEXT'S OWN DECODE: three conversations
// of different lengths -- one past the QSA indexer's line (budget + ratio
// - 1 tokens), the others under it -- stepped together by
// decode_batched_step (forward_hc_'s batched rows: one context a row, the
// weights read once) give, step after step, the logits each gives decoded
// alone by forward() BIT FOR BIT: every per-row kernel (matrix-unit rows,
// the fused MoE and HC launches) computes a row as a decode step does, and
// each context's state, page table and keys are its own. Then the step's
// time against the serial decode's. Env VPIPE_QWEN4_TEST_MODEL_PATH
// (VPIPE_QWEN4_CACHE_MB=0 holds every expert); VPIPE_QWEN4_BATCH_STEPS
// (default 12).
TEST(qwen4, a_batched_step_is_each_contexts_decode)
{
  if (std::getenv("VPIPE_QWEN4_TEST_MODEL_PATH") == nullptr) { return; }
  Session sess;
  genai::MetalQwenModel::Config c;
  auto m = load_q4_(sess, &c);
  ASSERT_TRUE(m != nullptr);
  if (m == nullptr) { return; }
  const std::vector<std::int32_t> base = spec_prompt_(sess);
  if (base.size() < 24) { return; }
  int T = 12;
  if (const char* e = std::getenv("VPIPE_QWEN4_BATCH_STEPS")) {
    T = std::max(2, std::atoi(e));
  }
  // past QSA's line: the passage repeated to ~2300 tokens
  std::vector<std::int32_t> longp;
  while (longp.size() < 2300) {
    longp.insert(longp.end(), base.begin(), base.end());
  }
  // VPIPE_QWEN4_BATCH_LONG=1: every conversation past the line (a chat's
  // usual case), at three lengths
  std::vector<std::vector<std::int32_t>> prompts = {
      base, std::vector<std::int32_t>(base.begin(), base.begin() + 17),
      longp};
  if (std::getenv("VPIPE_QWEN4_BATCH_LONG") != nullptr) {
    prompts[0] = longp;
    prompts[0].insert(prompts[0].end(), base.begin(), base.end());
    prompts[1] = std::vector<std::int32_t>(longp.begin(), longp.end() - 40);
  }
  const std::size_t V = (std::size_t)m->config().vocab;
  const int B = (int)prompts.size();
  using clk = std::chrono::steady_clock;
  auto* cm = m->context_manager();
  // Alone.
  std::vector<std::vector<std::vector<float>>> alone((std::size_t)B);
  double serial_ms = 0.0;
  for (int b = 0; b < B; ++b) {
    const auto cx = cm->acquire_root();
    std::vector<float> lg = m->prefill(cx, prompts[(std::size_t)b]);
    alone[(std::size_t)b].push_back(lg);
    for (int t = 1; t < T; ++t) {
      const std::int32_t tok = argmax_(lg.data(), V);
      const auto t0 = clk::now();
      lg = m->forward(cx, tok);
      serial_ms +=
          std::chrono::duration<double, std::milli>(clk::now() - t0).count();
      ASSERT_TRUE(lg.size() == V);
      if (lg.size() != V) { return; }
      alone[(std::size_t)b].push_back(lg);
    }
  }
  // Together.
  std::vector<genai::ContextId> cxs;
  std::vector<std::int32_t> toks;
  for (int b = 0; b < B; ++b) {
    const auto cx = cm->acquire_root();
    const std::vector<float> lg = m->prefill(cx, prompts[(std::size_t)b]);
    ASSERT_TRUE(std::memcmp(lg.data(), alone[(std::size_t)b][0].data(),
                            V * 4) == 0);
    cxs.push_back(cx);
    toks.push_back(argmax_(lg.data(), V));
  }
  double batch_ms = 0.0;
  int differ_steps = 0;
  const bool no_batch = std::getenv("VPIPE_QWEN4_BATCH_ONLY_CONT") != nullptr;
  for (int t = 1; t < T && !no_batch; ++t) {
    std::vector<float> out;
    const auto t0 = clk::now();
    const bool ok = m->decode_batched_step(
        std::span<const genai::ContextId>(cxs.data(), cxs.size()),
        std::span<const std::int32_t>(toks.data(), toks.size()), {}, out);
    batch_ms +=
        std::chrono::duration<double, std::milli>(clk::now() - t0).count();
    ASSERT_TRUE(ok && out.size() == (std::size_t)B * V);
    if (!ok || out.size() != (std::size_t)B * V) { return; }
    for (int b = 0; b < B; ++b) {
      const float* row = out.data() + (std::size_t)b * V;
      const std::vector<float>& ref = alone[(std::size_t)b][(std::size_t)t];
      if (std::memcmp(row, ref.data(), V * 4) != 0) {
        ++differ_steps;
        std::printf("[qwen4] batched step %d, context %d (%zu-token "
                    "prompt): rel-L2 %.3g from its decode alone, argmax "
                    "%d / %d\n", t, b, prompts[(std::size_t)b].size(),
                    rel_l2_(ref.data(), row, V), argmax_(row, V),
                    argmax_(ref.data(), V));
      }
      toks[(std::size_t)b] = argmax_(row, V);
    }
  }
  // (a digest of every logit decoded alone: equal across builds and A/Bs
  // that claim the same bits)
  std::uint64_t dg = 1469598103934665603ull;
  for (const auto& per : alone) {
    for (const auto& v : per) {
      const auto* b = reinterpret_cast<const unsigned char*>(v.data());
      for (std::size_t i = 0; i < v.size() * 4; ++i) {
        dg = (dg ^ b[i]) * 1099511628211ull;
      }
    }
  }
  std::printf("[qwen4] logits decoded alone: digest %016llx\n",
              (unsigned long long)dg);
  // The same rows as ONE context's: a 3-token continuation (the decode
  // rows' kernels, one context's state) -- what three rows cost, apart
  // from three contexts' own work.
  double cont_ms = 0.0;
  if (std::getenv("VPIPE_QWEN4_BATCH_NO_CONT") == nullptr) {
    const auto cx = cm->acquire_root();
    (void)m->prefill(cx, prompts[0]);
    std::vector<std::int32_t> three(base.begin(), base.begin() + B);
    for (int t = 1; t < T; ++t) {
      const auto t0 = clk::now();
      (void)m->prefill(cx, three);
      cont_ms +=
          std::chrono::duration<double, std::milli>(clk::now() - t0).count();
    }
    cm->release(cx);
  }
  std::printf("[qwen4] a %d-row continuation of one context: %.2f ms\n", B,
              cont_ms / (double)(T - 1));
  const double steps = (double)(T - 1);
  std::printf("[qwen4] batched decode of %d contexts: %d of %d steps "
              "differ from each decoded alone; %.2f ms a step (%.0f tok/s) "
              "against %.2f ms a token alone (%.0f tok/s)\n", B,
              differ_steps, T - 1, batch_ms / steps,
              1000.0 * B * steps / batch_ms, serial_ms / (B * steps),
              1000.0 * B * steps / serial_ms);
  EXPECT_TRUE(differ_steps == 0);
}

// SPECULATIVE ROUNDS ACROSS CONTEXTS KEEP EACH CONTEXT'S TOKENS: three
// conversations, each decoded alone greedily (forward()), then together
// in rounds -- every context's DFlash block drafted in one buffer
// (hc_draft_many), every anchor + drafts verified in ONE forward, a
// segment a context (hc_verify_many: each row a decode row), the agreeing
// prefixes kept (hc_commit_many) -- must give every context's tokens.
// Then the rounds' aggregate rate against the batched plain step's.
// Env VPIPE_QWEN4_TEST_MODEL_PATH + VPIPE_QWEN4_DFLASH;
// VPIPE_QWEN4_SPEC_BATCH_TOKENS (default 96), _ROWS (a context's rows a
// round, default the verify's 8 shared out), VPIPE_QWEN4_BATCH_LONG=1
// (every conversation past QSA's line).
TEST(qwen4, batched_rounds_keep_each_contexts_tokens)
{
  const char* dp = std::getenv("VPIPE_QWEN4_DFLASH");
  if (dp == nullptr ||
      std::getenv("VPIPE_QWEN4_TEST_MODEL_PATH") == nullptr) {
    return;
  }
  Session sess;
  genai::MetalQwenModel::Config c;
  auto m = load_q4_(sess, &c);
  ASSERT_TRUE(m != nullptr);
  if (m == nullptr) { return; }
  const std::vector<std::int32_t> base = spec_prompt_(sess);
  if (base.size() < 40) { return; }
  int N = 96;
  if (const char* e = std::getenv("VPIPE_QWEN4_SPEC_BATCH_TOKENS")) {
    N = std::max(8, std::atoi(e));
  }
  std::vector<std::int32_t> longp;
  while (longp.size() < 2300) {
    longp.insert(longp.end(), base.begin(), base.end());
  }
  std::vector<std::vector<std::int32_t>> prompts = {
      base, std::vector<std::int32_t>(base.begin(), base.begin() + 29),
      std::vector<std::int32_t>(base.begin() + 7, base.end())};
  if (std::getenv("VPIPE_QWEN4_SPEC_BATCH_LONGER") != nullptr) {
    prompts[1] = std::vector<std::int32_t>(base.begin() + 20, base.end());
  }
  if (std::getenv("VPIPE_QWEN4_BATCH_LONG") != nullptr) {
    prompts[0] = longp;
    prompts[1] = std::vector<std::int32_t>(longp.begin(), longp.end() - 40);
    prompts[2] = longp;
    prompts[2].insert(prompts[2].end(), base.begin(), base.end());
  }
  if (const char* e = std::getenv("VPIPE_QWEN4_SPEC_BATCH_N")) {
    prompts.resize((std::size_t)std::clamp(std::atoi(e), 1, 3));
  }
  const int B = (int)prompts.size();
  const std::size_t V = (std::size_t)m->config().vocab;
  using clk = std::chrono::steady_clock;
  auto* cm = m->context_manager();
  auto ms_since = [](clk::time_point t0) {
    return std::chrono::duration<double, std::milli>(clk::now() - t0)
        .count();
  };
  // Alone, greedy.
  std::vector<std::vector<std::int32_t>> alone((std::size_t)B);
  for (int b = 0; b < B; ++b) {
    const auto cx = cm->acquire_root();
    std::vector<float> lg = m->prefill(cx, prompts[(std::size_t)b]);
    auto& out = alone[(std::size_t)b];
    out.push_back(argmax_(lg.data(), V));
    while ((int)out.size() < N) {
      lg = m->forward(cx, out.back());
      ASSERT_TRUE(lg.size() == V);
      if (lg.size() != V) { return; }
      out.push_back(argmax_(lg.data(), V));
    }
    cm->release(cx);
  }
  // The batched plain step's rate (no drafter yet).
  double plain_ms = 0.0;
  {
    std::vector<genai::ContextId> cxs;
    std::vector<std::int32_t> toks;
    for (int b = 0; b < B; ++b) {
      const auto cx = cm->acquire_root();
      const std::vector<float> lg = m->prefill(cx, prompts[(std::size_t)b]);
      cxs.push_back(cx);
      toks.push_back(argmax_(lg.data(), V));
    }
    for (int t = 1; t < N; ++t) {
      std::vector<float> out;
      const auto t0 = clk::now();
      const bool ok = m->decode_batched_step(cxs, toks, {}, out);
      plain_ms += ms_since(t0);
      ASSERT_TRUE(ok);
      if (!ok) { return; }
      for (int b = 0; b < B; ++b) {
        toks[(std::size_t)b] = argmax_(out.data() + (std::size_t)b * V, V);
      }
    }
    for (const auto cx : cxs) { cm->release(cx); }
  }
  genai::MetalDFlashDrafter::Options opt;
  opt.target_bf16 = c.use_bf16;
  std::string err;
  auto d = genai::MetalDFlashDrafter::load(
      genai::WeightSet::open(dp, &sess), sess.metal_compute(), opt, &err);
  ASSERT_TRUE(d != nullptr);
  if (d == nullptr) {
    std::printf("[qwen4] drafter: %s\n", err.c_str());
    return;
  }
  d->set_max_contexts(B + 1);
  const int bsz = d->config().block_size;
  std::printf("[qwen4] drafter: %.1f MB held (file %.1f MB), a "
              "conversation's cache %.1f MB\n",
              d->resident_bytes() / 1048576.0,
              (double)std::filesystem::file_size(dp) / 1048576.0,
              d->cache_bytes() / 1048576.0);
  ASSERT_TRUE(m->attach_dflash(std::move(d), &err));
  if (!m->has_dflash()) { return; }
  int R = genai::MetalQwenModel::kHcBatchRows;
  if (const char* e = std::getenv("VPIPE_QWEN4_SPEC_BATCH_CAP")) {
    R = std::clamp(std::atoi(e), B, R);
  }
  int rows_want = 0;
  if (const char* e = std::getenv("VPIPE_QWEN4_SPEC_BATCH_ROWS")) {
    rows_want = std::atoi(e);
  }
  // VPIPE_QWEN4_SPEC_BATCH_DEFER=0: each commit's work its own submission
  const char* de = std::getenv("VPIPE_QWEN4_SPEC_BATCH_DEFER");
  const bool defer = de == nullptr || std::atoi(de) != 0;
  genai::MetalQwenModel::HcDraftShare share;
  double theta = 0.3;
  if (const char* e = std::getenv("VPIPE_QWEN4_SPEC_BATCH_THETA")) {
    theta = std::atof(e);
  }
  // VPIPE_QWEN4_SPEC_BATCH_TREE=1: each drafted context a DRAFT TREE of
  // its rows off the candidates (hc_verify_many's parents, the kept path
  // by hc_commit_paths) -- the same tokens as its decode alone.
  const bool tree = std::getenv("VPIPE_QWEN4_SPEC_BATCH_TREE") != nullptr;
  if (tree) {
    ASSERT_TRUE(m->hc_tree_ready());
    std::printf("[qwen4] draft trees\n");
  }
  long tree_rounds = 0, branched = 0, off_chain = 0;
  // Together, in rounds.
  std::vector<genai::ContextId> cxs;
  std::vector<std::vector<std::int32_t>> got((std::size_t)B);
  for (int b = 0; b < B; ++b) {
    const auto cx = cm->acquire_root();
    const std::vector<float> lg = m->prefill(cx, prompts[(std::size_t)b]);
    cxs.push_back(cx);
    got[(std::size_t)b].push_back(argmax_(lg.data(), V));
  }
  std::vector<std::int32_t> anchor((std::size_t)B);
  for (int b = 0; b < B; ++b) { anchor[(std::size_t)b] = got[b][0]; }
  got.assign((std::size_t)B, {});
  double spec_ms = 0.0, draft_ms = 0.0, verify_ms = 0.0;
  long rounds = 0, drafted = 0, kept = 0;
  std::vector<long> ctx_d((std::size_t)B), ctx_k((std::size_t)B);
  bool failed = false;
  for (;;) {
    std::vector<int> live;
    for (int b = 0; b < B; ++b) {
      if ((int)got[(std::size_t)b].size() < N) { live.push_back(b); }
    }
    if (live.empty()) { break; }
    const int n = (int)live.size();
    const auto t0 = clk::now();
    std::vector<int> nd((std::size_t)n);
    if (rows_want > 0) {
      int left = R - n;
      for (int i = 0; i < n; ++i) {
        const int share = left / (n - i) + (left % (n - i) > 0 ? 1 : 0);
        const int need = N - (int)got[(std::size_t)live[(std::size_t)i]]
                                 .size() - 1;
        nd[(std::size_t)i] = std::max(
            0, std::min({share, bsz - 1, need, rows_want - 1}));
        left -= nd[(std::size_t)i];
      }
    } else {
      std::vector<genai::ContextId> lc;
      std::vector<int> maxd;
      for (int i = 0; i < n; ++i) {
        const int b = live[(std::size_t)i];
        lc.push_back(cxs[(std::size_t)b]);
        maxd.push_back(std::max(0, std::min(
            bsz - 1, N - (int)got[(std::size_t)b].size() - 1)));
      }
      share.plan(lc, maxd, R, theta, nd);
    }
    std::vector<std::vector<std::int32_t>> dr((std::size_t)n);
    std::vector<genai::MetalQwenModel::HcDraftReq> reqs;
    std::vector<int> req_of((std::size_t)n, -1);
    for (int i = 0; i < n; ++i) {
      if (nd[(std::size_t)i] > 0) {
        req_of[(std::size_t)i] = (int)reqs.size();
        reqs.push_back({cxs[(std::size_t)live[(std::size_t)i]],
                        anchor[(std::size_t)live[(std::size_t)i]],
                        nd[(std::size_t)i] + 1, &dr[(std::size_t)i]});
      }
    }
    if (!reqs.empty()) {
      ASSERT_TRUE(m->hc_draft_many(reqs));
    }
    const auto t1 = clk::now();
    std::vector<std::vector<int>> par((std::size_t)n);
    bool any_tree = false;
    for (int i = 0; i < n; ++i) {
      const int k = nd[(std::size_t)i];
      if (tree && k >= 2) {
        std::vector<std::int32_t> tk;
        if (m->dflash()->build_tree(
                anchor[(std::size_t)live[(std::size_t)i]], k + 1,
                m->hc_draft_cand_row((std::size_t)req_of[(std::size_t)i]),
                k, &tk, &par[(std::size_t)i])) {
          dr[(std::size_t)i] = std::move(tk);
          nd[(std::size_t)i] = (int)dr[(std::size_t)i].size();
          any_tree = true;
          for (int r = 1; r < (int)par[(std::size_t)i].size(); ++r) {
            if (par[(std::size_t)i][(std::size_t)r] != r - 1) {
              ++branched;
              break;
            }
          }
          continue;
        }
      }
      dr[(std::size_t)i].resize((std::size_t)k);
      par[(std::size_t)i].assign(1, -1);
      for (int r = 1; r <= k; ++r) { par[(std::size_t)i].push_back(r - 1); }
    }
    tree_rounds += any_tree;
    std::vector<int> parents;
    std::vector<genai::ContextId> sc;
    std::vector<int> rows, r0s;
    std::vector<std::int32_t> ids;
    for (int i = 0; i < n; ++i) {
      const int b = live[(std::size_t)i];
      parents.insert(parents.end(), par[(std::size_t)i].begin(),
                     par[(std::size_t)i].end());
      sc.push_back(cxs[(std::size_t)b]);
      rows.push_back(1 + nd[(std::size_t)i]);
      r0s.push_back((int)ids.size());
      ids.push_back(anchor[(std::size_t)b]);
      ids.insert(ids.end(), dr[(std::size_t)i].begin(),
                 dr[(std::size_t)i].end());
    }
    std::vector<std::int32_t> picks;
    const bool vok = m->hc_verify_many(
        sc, rows, ids, &picks, nullptr,
        any_tree ? std::span<const int>(parents) : std::span<const int>{});
    ASSERT_TRUE(vok);
    if (!vok) { failed = true; break; }
    const auto t2 = clk::now();
    std::vector<int> keep((std::size_t)n);
    std::vector<std::vector<int>> paths((std::size_t)n);
    std::vector<std::int32_t> nexts((std::size_t)n);
    for (int i = 0; i < n; ++i) {
      // each pick to the child holding it
      const int r0 = r0s[(std::size_t)i];
      auto& path = paths[(std::size_t)i];
      path.assign(1, 0);
      int cur = 0;
      for (;;) {
        const std::int32_t p = picks[(std::size_t)(r0 + cur)];
        int child = -1;
        for (int c = cur + 1; c <= nd[(std::size_t)i]; ++c) {
          if (par[(std::size_t)i][(std::size_t)c] == cur &&
              dr[(std::size_t)i][(std::size_t)(c - 1)] == p) {
            child = c;
            break;
          }
        }
        if (child < 0) { nexts[(std::size_t)i] = p; break; }
        path.push_back(child);
        cur = child;
      }
      keep[(std::size_t)i] = (int)path.size();
      for (int q = 1; q < (int)path.size(); ++q) {
        if (path[(std::size_t)q] != q) {
          ++off_chain;
          break;
        }
      }
    }
    ASSERT_TRUE(tree ? m->hc_commit_paths(paths, defer)
                     : m->hc_commit_many(keep, defer));
    spec_ms += ms_since(t0);
    draft_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    verify_ms += std::chrono::duration<double, std::milli>(t2 - t1).count();
    ++rounds;
    for (int i = 0; i < n; ++i) {
      const int b = live[(std::size_t)i];
      auto& g = got[(std::size_t)b];
      g.push_back(anchor[(std::size_t)b]);
      for (int q = 1; q < keep[(std::size_t)i]; ++q) {
        g.push_back(dr[(std::size_t)i][(std::size_t)(
            paths[(std::size_t)i][(std::size_t)q] - 1)]);
      }
      drafted += nd[(std::size_t)i];
      kept += keep[(std::size_t)i] - 1;
      share.note(cxs[(std::size_t)b], nd[(std::size_t)i],
                 keep[(std::size_t)i] - 1);
      ctx_d[(std::size_t)b] += nd[(std::size_t)i];
      ctx_k[(std::size_t)b] += keep[(std::size_t)i] - 1;
      anchor[(std::size_t)b] = nexts[(std::size_t)i];
    }
  }
  int wrong = 0;
  for (int b = 0; b < B && !failed; ++b) {
    auto& g = got[(std::size_t)b];
    g.resize(std::min(g.size(), (std::size_t)N));
    int first = -1;
    for (std::size_t i = 0; i < g.size(); ++i) {
      if (g[i] != alone[(std::size_t)b][i]) { first = (int)i; break; }
    }
    if (first >= 0 || (int)g.size() != N) {
      ++wrong;
      std::printf("[qwen4] context %d: rounds' tokens part from its "
                  "decode alone at %d (of %zu)\n", b, first, g.size());
    }
  }
  ASSERT_TRUE(m->hc_settle());
  for (const auto cx : cxs) { cm->release(cx); }
  for (int b = 0; b < B; ++b) {
    std::printf("[qwen4] context %d (%zu-token prompt): %ld of %ld drafts "
                "kept\n", b, prompts[(std::size_t)b].size(),
                ctx_k[(std::size_t)b], ctx_d[(std::size_t)b]);
  }
  const double toks = (double)B * N;
  std::printf("[qwen4] %d contexts x %d tokens: batched rounds %.0f tok/s "
              "(%ld rounds, %.2f ms a round: draft %.2f, verify %.2f; %ld "
              "of %ld drafts kept, %.2f tokens a context a round); batched "
              "plain step %.0f tok/s\n", B, N, 1000.0 * toks / spec_ms,
              rounds, spec_ms / rounds, draft_ms / rounds,
              verify_ms / rounds, kept, drafted,
              toks / ((double)rounds * B),
              1000.0 * B * (N - 1) / plain_ms);
  if (tree) {
    std::printf("[qwen4] %ld of %ld rounds verified a tree (%ld trees "
                "branched, %ld kept paths off the first branch)\n",
                tree_rounds, rounds, branched, off_chain);
    EXPECT_TRUE(tree_rounds > 0);
  }
  EXPECT_TRUE(wrong == 0);
}
