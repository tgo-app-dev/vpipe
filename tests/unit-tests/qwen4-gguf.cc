// qwen4-gguf.cc -- Qwen4-35B-A3B as llama.cpp writes it: unsloth's GGUFs
// of Qwen/Qwen4-35B-A3B (architecture `qwen4exp`, Flash-Next's, with q |
// k | v | z, beta | alpha and each hyper-connection's down | inject fused,
// and the MTP head as block 40's nextn tensors), read by
// GgufQwen4ExpConverter (gguf-qwen4exp.h).
//
//   VPIPE_QWEN4_GGUF = a quantization's folder (or its first .gguf);
//   VPIPE_QWEN4_TEST_MODEL_PATH = the bf16 release, the tensors' truth.
//
// The golden tests (qwen4.*) run on a quantization too, with
// VPIPE_QWEN4_TEST_MODEL_PATH pointed at its folder: its distances from
// the release's fp32 then show its quantization, and the release's bf16
// bars hold or not by its bits.

#include "minitest.h"
#include "common/session.h"
#include "generative-models/chat-template.h"
#include "generative-models/generative-model-manager.h"
#include "generative-models/llama3/metal-llama-weights.h"
#include "generative-models/loaded-language-model.h"
#include "generative-models/model-loader.h"
#include "generative-models/safetensors-ranges.h"
#include "generative-models/shared/ggml-blocks.h"
#include "generative-models/shared/gguf-convert.h"
#include "generative-models/shared/gguf-file.h"
#include "generative-models/shared/gguf-qwen4exp.h"
#include "generative-models/tokenizer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

using namespace vpipe;
using namespace vpipe::genai;

namespace {

float
bf16_f32_(std::uint16_t b)
{
  const std::uint32_t u = (std::uint32_t)b << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

double
rel_l2_(const std::vector<float>& got, const std::vector<float>& ref)
{
  double n = 0, d = 0;
  for (std::size_t i = 0; i < got.size() && i < ref.size(); ++i) {
    n += ((double)got[i] - ref[i]) * ((double)got[i] - ref[i]);
    d += (double)ref[i] * ref[i];
  }
  return d > 0 ? std::sqrt(n / d) : std::sqrt(n);
}

// Code j of a packed row of `bytes` bytes at `bits` a code.
unsigned
code_at_(const std::uint8_t* row, int bits, int j, std::size_t bytes)
{
  const std::size_t bit = (std::size_t)bits * j;
  unsigned v = row[bit >> 3];
  if ((bit >> 3) + 1 < bytes) { v |= (unsigned)row[(bit >> 3) + 1] << 8; }
  return (v >> (bit & 7)) & ((1u << bits) - 1u);
}

// What a block format may move a release (bf16) weight by, rel-L2 over a
// tensor: its quantization, generously -- a row or a v-head in the wrong
// place reads ~1.4. A float source re-encoded to 8-bit affine codes is
// ~5e-3.
double
bar_of_(std::uint32_t t)
{
  switch (t) {
    case ggml::kF32: case ggml::kF16: case ggml::kBF16: return 0.012;
    case ggml::kQ8_0: return 0.02;
    case ggml::kQ6_K: return 0.04;
    case ggml::kQ5_0: case ggml::kQ5_1: case ggml::kQ5_K: return 0.08;
    case ggml::kQ4_0: case ggml::kQ4_K:
    case ggml::kIQ4_NL: case ggml::kIQ4_XS: return 0.15;
    case ggml::kQ3_K: case ggml::kIQ3_S: case ggml::kIQ3_XXS: return 0.25;
    default: return 0.4;
  }
}

std::string
gguf_path_()
{
  const char* e = std::getenv("VPIPE_QWEN4_GGUF");
  return e == nullptr ? std::string() : find_gguf_in_dir(e);
}

}  // namespace

// Every tensor the converter presents for layers 0 (GatedDeltaNet), 1
// (and the n-gram projections), 3 (full attention + indexer) and 39, the
// MTP head and the model's own top level, against the release's: the w8
// re-encode dequantized, at its source format's quantization from the
// bf16 weight -- the fused tensors' parts in their places, the v-heads in
// the release's order, the MTP head's eh_proj split into fc_embedding |
// fc_hidden; the float tensors (zero-centred norms less one, ssm_a as
// A_log, the conv taps) as the release stores them; the routed experts'
// cache parts (experts 0 and 255 of layer 3 and of the MTP head).
TEST(qwen4_gguf, presents_the_release_s_tensors)
{
  const std::string path = gguf_path_();
  const char* rel = std::getenv("VPIPE_QWEN4_TEST_MODEL_PATH");
  if (path.empty() || rel == nullptr) {
    std::printf("[skip] VPIPE_QWEN4_GGUF / VPIPE_QWEN4_TEST_MODEL_PATH "
                "unset\n");
    return;
  }
  auto g = GgufFile::open(path);
  ASSERT_TRUE(g.has_value());
  if (!g) { return; }
  ModelConfig cfg;
  ASSERT_TRUE(gguf_to_model_config(*g, &cfg));
  std::printf("[qwen4-gguf] %s: %zu files, %zu tensors; %s, %d layers\n",
              path.c_str(), g->file_count(), g->tensors().size(),
              cfg.architecture.c_str(), cfg.n_layers);
  ASSERT_TRUE(cfg.architecture == "Qwen4MoeForConditionalGeneration");
  ASSERT_TRUE(cfg.n_layers == 40);
  ASSERT_TRUE(gguf_is_qwen4(*g));
  GgufQwen4ExpConverter conv(&*g);
  std::printf("[qwen4-gguf] experts: gate|up w%d, down w%d; %zu tensors "
              "presented\n", conv.gate_bits(), conv.down_bits(),
              conv.specs().size());
  auto w = MetalLlamaWeights::open_model(rel);
  ASSERT_TRUE(w.has_value());
  if (!w) { return; }
  std::string err;
  auto rr = SafetensorsRanges::open(rel, *w, &err, true);
  ASSERT_TRUE(rr != nullptr);
  if (!rr) { return; }
  // The release's values n from element `off` of tensor `nm`, as f32.
  auto rel_f32 = [&](const std::string& nm, std::size_t off, std::size_t n) {
    std::vector<float> v;
    const auto* ti = w->info(nm);
    if (ti == nullptr) { return v; }
    const std::size_t es = ti->dtype == "F32" ? 4 : (ti->dtype == "I64"
                                                         ? 8 : 2);
    std::vector<std::uint8_t> b(n * es);
    if (!rr->read(nm, off * es, n * es, b.data())) { return v; }
    v.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
      if (ti->dtype == "F32") {
        std::memcpy(&v[i], &b[i * 4], 4);
      } else if (ti->dtype == "BF16") {
        std::uint16_t u;
        std::memcpy(&u, &b[i * 2], 2);
        v[i] = bf16_f32_(u);
      } else if (ti->dtype == "F16") {
        _Float16 h;
        std::memcpy(&h, &b[i * 2], 2);
        v[i] = (float)h;
      } else if (ti->dtype == "I64") {
        std::int64_t q;
        std::memcpy(&q, &b[i * 8], 8);
        v[i] = (float)q;
      }
    }
    return v;
  };
  // The converter's name -> the release's.
  auto rel_name = [](const std::string& hf) {
    const std::string a = "language_model.model.";
    if (hf.rfind(a, 0) == 0) {
      return "model.language_model." + hf.substr(a.size());
    }
    if (hf.rfind("language_model.lm_head", 0) == 0) {
      return "lm_head" + hf.substr(std::string("language_model.lm_head")
                                       .size());
    }
    return hf;
  };
  auto spec = [&](const std::string& nm) -> const ConvertedTensorSpec* {
    for (const auto& s : conv.specs()) {
      if (s.hf_name == nm) { return &s; }
    }
    return nullptr;
  };
  auto raw = [&](const std::string& nm) {
    const ConvertedTensorSpec* s = spec(nm);
    std::vector<std::uint8_t> b(s != nullptr ? s->nbytes : 0);
    if (s == nullptr || !conv.convert(*s, b.data())) { b.clear(); }
    return b;
  };
  auto wanted = [](const std::string& nm) {
    for (const char* l : {"layers.0.", "layers.1.", "layers.3.",
                          "layers.39."}) {
      if (nm.find(std::string("language_model.model.") + l) == 0) {
        return true;
      }
    }
    return nm.rfind("mtp.", 0) == 0 ||
           nm.find(".layers.") == std::string::npos;
  };
  int checked = 0, bad = 0;
  double worst = 0.0;
  std::string worst_nm;
  for (const ConvertedTensorSpec& sp : conv.specs()) {
    const std::string& nm = sp.hf_name;
    if (!wanted(nm) || nm.find("switch_mlp") != std::string::npos) {
      continue;
    }
    const GgufFile::Tensor* src = g->tensor(sp.gguf_name);
    const std::uint32_t ty = src != nullptr ? src->type : ggml::kF32;
    if (sp.dtype == "U32") {
      // A w8 projection at group 32, dequantized: [N, K] (the embedding
      // and the head their first 4096 rows).
      const std::string base = nm.substr(0, nm.size() - 7);
      const std::int64_t N = std::min<std::int64_t>(sp.shape[0], 4096);
      const std::int64_t K = sp.shape[1] * 4;
      const auto wb = raw(base + ".weight");
      const auto sb = raw(base + ".scales");
      const auto bb = raw(base + ".biases");
      ASSERT_TRUE(!wb.empty() && !sb.empty() && !bb.empty());
      if (wb.empty() || sb.empty() || bb.empty()) { ++bad; continue; }
      const auto* sc = reinterpret_cast<const std::uint16_t*>(sb.data());
      const auto* bi = reinterpret_cast<const std::uint16_t*>(bb.data());
      std::vector<float> got((std::size_t)(N * K));
      for (std::int64_t r = 0; r < N; ++r) {
        for (std::int64_t j = 0; j < K; ++j) {
          const std::size_t gi = (std::size_t)(r * (K / 32) + j / 32);
          got[(std::size_t)(r * K + j)] =
              bf16_f32_(sc[gi]) * (float)wb[(std::size_t)(r * K + j)] +
              bf16_f32_(bi[gi]);
        }
      }
      const std::vector<float> ref =
          rel_f32(rel_name(base) + ".weight", 0, (std::size_t)(N * K));
      ASSERT_TRUE(ref.size() == got.size());
      if (ref.size() != got.size()) {
        std::printf("[qwen4-gguf] %s: no release tensor of [%lld, %lld]\n",
                    nm.c_str(), (long long)N, (long long)K);
        ++bad;
        continue;
      }
      const double e = rel_l2_(got, ref);
      const bool ok = e < bar_of_(ty);
      std::printf("[qwen4-gguf] %-66s %-7s [%lld, %lld] %.2e%s\n",
                  base.c_str(), ggml::name(ty), (long long)sp.shape[0],
                  (long long)K, e, ok ? "" : "  <-- over its bar");
      if (!ok) { ++bad; }
      if (e > worst) { worst = e; worst_nm = base; }
      ++checked;
    } else if (sp.dtype == "F32" || sp.dtype == "I64") {
      const auto b = raw(nm);
      ASSERT_TRUE(!b.empty());
      if (b.empty()) { ++bad; continue; }
      std::vector<float> got;
      if (sp.dtype == "F32") {
        got.resize(b.size() / 4);
        std::memcpy(got.data(), b.data(), b.size());
      } else {
        for (std::size_t i = 0; i < b.size() / 8; ++i) {
          std::int64_t q;
          std::memcpy(&q, &b[i * 8], 8);
          got.push_back((float)q);
        }
      }
      const std::vector<float> ref = rel_f32(rel_name(nm), 0, got.size());
      ASSERT_TRUE(ref.size() == got.size());
      const double e = rel_l2_(got, ref);
      // as stored: f32 of a bf16 value exactly, an F16 copy (the n-gram
      // conv) to f16's rounding, a 1 + w less one (and log(exp)) to f32's
      const bool ok = e < (ty == ggml::kF16 ? 2e-3 : 1e-4);
      std::printf("[qwen4-gguf] %-66s %-7s %zu values %.2e%s\n", nm.c_str(),
                  ggml::name(ty), got.size(), e,
                  ok ? "" : "  <-- not as stored");
      if (!ok) { ++bad; }
      ++checked;
    }
  }
  // The routed experts, layer 3's and the MTP head's: experts 0 and 255
  // of each stack.
  for (const char* pc : {"language_model.model.layers.3.",
                         "mtp.layers.0."}) {
    const std::string p = pc;
    const int I = cfg.moe_intermediate_size, H = cfg.hidden;
    const char* proj[3] = {"gate_proj", "up_proj", "down_proj"};
    for (int r = 0; r < 3; ++r) {
      const std::string base = p + "mlp.switch_mlp." + proj[r];
      const ConvertedTensorSpec* sp = spec(base + ".weight");
      ASSERT_TRUE(sp != nullptr);
      if (sp == nullptr) { ++bad; continue; }
      const int rows = r < 2 ? I : H, K = r < 2 ? H : I;
      const int bits = r < 2 ? conv.gate_bits() : conv.down_bits();
      const auto wb = raw(base + ".weight");
      const auto sb = raw(base + ".scales");
      const auto bb = raw(base + ".biases");
      ASSERT_TRUE(!wb.empty() && !sb.empty() && !bb.empty());
      if (wb.empty() || sb.empty() || bb.empty()) { ++bad; continue; }
      const auto* sc = reinterpret_cast<const std::uint16_t*>(sb.data());
      const auto* bi = reinterpret_cast<const std::uint16_t*>(bb.data());
      const std::size_t rb = (std::size_t)K * bits / 8;
      const std::uint32_t ty = g->tensor(sp->gguf_name)->type;
      for (const int e : {0, 255}) {
        std::vector<float> got((std::size_t)rows * K);
        for (int i = 0; i < rows; ++i) {
          const std::size_t row = (std::size_t)e * rows + i;
          for (int j = 0; j < K; ++j) {
            const std::size_t gi = row * (std::size_t)(K / 32) + j / 32;
            got[(std::size_t)i * K + j] =
                bf16_f32_(sc[gi]) *
                    (float)code_at_(wb.data() + row * rb, bits, j, rb) +
                bf16_f32_(bi[gi]);
          }
        }
        // gate | up: the gate rows then the up rows of an expert's slab
        const std::string rn = rel_name(p) + (r < 2 ? "mlp.experts.gate_up_proj"
                                                    : "mlp.experts.down_proj");
        const std::size_t slab = r < 2 ? (std::size_t)2 * I * H
                                       : (std::size_t)H * I;
        const std::size_t off = (std::size_t)e * slab +
                                (r == 1 ? (std::size_t)I * H : 0);
        const std::vector<float> ref =
            rel_f32(rn, off, (std::size_t)rows * K);
        const double d = rel_l2_(got, ref);
        const bool ok = ref.size() == got.size() && d < bar_of_(ty);
        std::printf("[qwen4-gguf] %s expert %d (%s -> w%d g32): %.2e%s\n",
                    base.c_str(), e, ggml::name(ty), bits, d,
                    ok ? "" : "  <-- over its bar");
        if (!ok) { ++bad; }
        ++checked;
      }
    }
  }
  std::printf("[qwen4-gguf] %d tensors checked, %d over their bars; the "
              "widest %.2e (%s)\n", checked, bad, worst, worst_nm.c_str());
  ASSERT_TRUE(checked > 130 && bad == 0);
}

// The GGUF's tokenizer is the release's: the same ids for prose, code,
// CJK and emoji, and the README's conversation rendered by Qwen4's
// template through either the same ids.
TEST(qwen4_gguf, tokenizes_as_the_release)
{
  const std::string path = gguf_path_();
  const char* rel = std::getenv("VPIPE_QWEN4_TEST_MODEL_PATH");
  if (path.empty() || rel == nullptr) { return; }
  Session sess;
  auto g = GgufFile::open(path);
  ASSERT_TRUE(g.has_value());
  if (!g) { return; }
  auto gt = Tokenizer::from_gguf(*g, &sess);
  auto rt = Tokenizer::from_huggingface_json(
      std::string(rel) + "/tokenizer-compat/tokenizer.json", &sess);
  ASSERT_TRUE(gt != nullptr && rt != nullptr);
  if (gt == nullptr || rt == nullptr) { return; }
  const char* texts[] = {
      "Write a Python function to merge two sorted linked lists.",
      "def f(x):\n    return [i ** 2 for i in range(x)]  # squares\n",
      "量子计算的基本原理是什么？请用简短的语言解释。",
      "Numbers 1234567 and 3.14159, emoji 🙂🚀, tabs\tand  spaces.",
      "<think>is data here</think> <|im_start|>user"};
  int same = 0;
  for (const char* t : texts) {
    const auto a = gt->encode(t), b = rt->encode(t);
    same += a == b ? 1 : 0;
    std::printf("[qwen4-gguf] %zu ids (release %zu): %s\n", a.size(),
                b.size(), a == b ? "the same" : "DIFFERENT");
  }
  EXPECT_TRUE(same == (int)(sizeof(texts) / sizeof(texts[0])));
  std::vector<std::int32_t> ids[2];
  int k = 0;
  for (const Tokenizer* tk : {gt.get(), rt.get()}) {
    auto tpl = make_chat_template("Qwen4MoeForConditionalGeneration", *tk,
                                  std::nullopt, {});
    ASSERT_TRUE(tpl != nullptr);
    if (tpl == nullptr) { return; }
    ASSERT_TRUE(tpl->render_reasoning_system_turn(&ids[k]));
    tpl->render_user_turn("Write a Python function to merge two sorted "
                          "linked lists. <think>", true, &ids[k]);
    ++k;
  }
  std::printf("[qwen4-gguf] the README's turn: %zu ids, %s\n",
              ids[0].size(), ids[0] == ids[1] ? "the release's" : "OTHER");
  EXPECT_TRUE(ids[0].size() == 36 && ids[0] == ids[1]);
}

// Through the model manager, as text-chat loads it: Qwen4's template, its
// MTP head loaded, its projector beside it (the repo's root), the engine
// sizing the expert cache. Greedy, thinking off: Paris.
TEST(qwen4_gguf, chats_through_the_manager)
{
  const char* dir = std::getenv("VPIPE_QWEN4_GGUF");
  if (dir == nullptr || *dir == 0) { return; }
  Session sess;
  auto* mgr = sess.generative_model_manager();
  if (mgr == nullptr) { return; }
  LoadSpec spec;
  spec.hf_dir = dir;
  spec.page_tokens = 256;
  spec.max_pages = 8;
  const auto t0 = std::chrono::steady_clock::now();
  auto lm = mgr->load(spec);
  ASSERT_TRUE(lm != nullptr && lm->valid());
  if (lm == nullptr || !lm->valid()) { return; }
  const double load_s = std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - t0).count();
  std::printf("[qwen4-gguf] %s; MTP head %s; vision %s (%s)\n",
              lm->config().architecture.c_str(),
              lm->mtp_available() ? "loaded" : "ABSENT",
              lm->config().vision.present ? "present" : "absent",
              lm->config().vision.mmproj_path.c_str());
  EXPECT_TRUE(lm->config().architecture ==
              "Qwen4MoeForConditionalGeneration");
  EXPECT_TRUE(lm->mtp_available());
  EXPECT_TRUE(lm->config().vision.present);
  auto tpl = make_chat_template(lm->config(), lm->tokenizer(), true);
  ASSERT_TRUE(tpl != nullptr);
  if (tpl == nullptr) { return; }
  std::vector<std::int32_t> ids;
  tpl->render_reasoning_system_turn(&ids);
  tpl->render_user_turn("What is the capital of France? Reply with the "
                        "city name only.", true, &ids);
  auto ctx = lm->make_context();
  ASSERT_TRUE(ctx.valid());
  std::vector<std::int32_t> gen;
  const auto t1 = std::chrono::steady_clock::now();
  const std::int32_t first = lm->prefill(ctx, ids);
  ASSERT_TRUE(first >= 0);
  if (first < 0) { return; }
  gen.push_back(first);
  for (int i = 0; i < 32 && !tpl->is_stop_token(gen.back()); ++i) {
    const std::int32_t t = lm->next_token(ctx);
    if (t < 0) { break; }
    gen.push_back(t);
  }
  const double gen_s = std::chrono::duration<double>(
                           std::chrono::steady_clock::now() - t1).count();
  const std::string text = lm->tokenizer().decode(
      std::span<const std::int32_t>(gen.data(), gen.size()));
  std::printf("[qwen4-gguf] load %.1f s; %zu prompt ids, %zu tokens in "
              "%.2f s: '%s'\n", load_s, ids.size(), gen.size(), gen_s,
              text.c_str());
  EXPECT_TRUE(text.find("Paris") != std::string::npos);
}
