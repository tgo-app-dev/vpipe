// inkling2.cc -- Inkling 2 Mini (a llama.cpp GGUF of it) against a torch
// restatement of transformers' modeling_inkling2_loop.py over the same
// file's weights (tools/dump_inkling2_golden.py), in float32 (the
// reference) with its bfloat16 run as the bar.
//
// Env (absolute paths; unset -> the test skips):
//   VPIPE_INKLING2_TEST_MODEL_PATH  the .gguf FILE (unsloth/Inkling-2-Mini-
//                                   GGUF's Inkling-2-Mini-UD-Q4_K_M.gguf)
//   VPIPE_INKLING2_GOLDEN           the dumper's output for that file
//   VPIPE_INKLING2_IMAGE_GOLDEN     the dumper's image case (--mmproj
//                                   --image --only-image); the mmproj is
//                                   the one beside the model's file
// The DSpark tests take the drafter beside the model's file and the
// golden's `dspark` part (the dumper's --dspark over VPIPE_INKLING2_GOLDEN).

#include "metal-lm-test-common.h"
#include "common/flex-bag.h"
#include "common/media-line.h"

#include <chrono>
#include <functional>
#include <thread>
#include <atomic>
#include <set>

#include "generative-models/inkling2/metal-inkling2-model.h"
#include "generative-models/inkling2/metal-inkling2-model-exec.h"
#include "generative-models/inkling2/metal-inkling2-vision.h"
#include "generative-models/lm-run-memory.h"
#include "generative-models/lm-vision-tower.h"
#include "generative-models/shared/ggml-blocks.h"
#include "generative-models/tokenizer-stream.h"

namespace {

const char*
model_path_()
{
  const char* p = std::getenv("VPIPE_INKLING2_TEST_MODEL_PATH");
  return (p && *p) ? p : nullptr;
}

const char*
golden_dir_()
{
  const char* p = std::getenv("VPIPE_INKLING2_GOLDEN");
  return (p && *p) ? p : nullptr;
}

const char*
image_golden_dir_()
{
  const char* p = std::getenv("VPIPE_INKLING2_IMAGE_GOLDEN");
  return (p && *p) ? p : nullptr;
}

std::unique_ptr<genai::MetalInkling2VisionEncoder>
load_tower_(metal_compute::MetalCompute* mc, const char* model)
{
  const std::string mmp = genai::MetalInkling2VisionEncoder::find_mmproj(
      model);
  if (mmp.empty()) {
    std::printf("[inkling2] no inkling2v mmproj beside %s\n", model);
    return nullptr;
  }
  std::string err;
  auto t = genai::MetalInkling2VisionEncoder::load(
      genai::open_weight_set(mmp, nullptr), mmp, mc, &err);
  if (!t) { std::printf("[inkling2] %s\n", err.c_str()); }
  return t;
}

FlexData
read_json_(const std::string& path)
{
  std::ifstream in(path);
  if (!in) { return FlexData(); }
  return FlexData::from_json(in);
}

std::vector<std::int32_t>
ids_of_(const FlexData& arr)
{
  std::vector<std::int32_t> out;
  if (!arr.is_array()) { return out; }
  for (const auto& v : arr.as_array()) {
    out.push_back((std::int32_t)v.as_int(-1));
  }
  return out;
}

std::vector<double>
reals_of_(const FlexData& arr)
{
  std::vector<double> out;
  if (!arr.is_array()) { return out; }
  for (const auto& v : arr.as_array()) { out.push_back(v.as_real(0.0)); }
  return out;
}

std::vector<float>
read_f32_(const std::string& path)
{
  std::ifstream in(path, std::ios::binary);
  std::vector<float> v;
  if (!in) { return v; }
  in.seekg(0, std::ios::end);
  const auto n = (std::size_t)in.tellg() / sizeof(float);
  in.seekg(0);
  v.resize(n);
  in.read(reinterpret_cast<char*>(v.data()), (std::streamsize)(n * 4));
  return v;
}

double
rel_l2_(const float* a, const float* b, std::size_t n)
{
  double d = 0.0, r = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double x = (double)a[i] - (double)b[i];
    d += x * x;
    r += (double)b[i] * (double)b[i];
  }
  return r > 0.0 ? std::sqrt(d / r) : 0.0;
}

int
argmax_(const float* v, int n)
{
  int b = 0;
  for (int i = 1; i < n; ++i) {
    if (v[i] > v[b]) { b = i; }
  }
  return b;
}

double
median_(std::vector<double> v)
{
  if (v.empty()) { return 0.0; }
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

// A pick the reference made by at least this much must agree.
constexpr double kDecisive = 0.5;

struct Golden {
  std::vector<std::int32_t> prompt, cont, argmax;
  std::vector<double> margins, bars;
  std::vector<float> logits, visits;   // [rows, vocab]; [visits + 1, H]
  int rows_from = 0;
  bool ok = false;
};

Golden
golden_(const char* gd, const std::string& name)
{
  Golden g;
  const FlexData j = read_json_(std::string(gd) + "/meta.json");
  if (!j.is_object()) { return g; }
  const FlexData cs = j.as_object().at("cases");
  if (!cs.is_object() || !cs.as_object().contains(name)) { return g; }
  const FlexData cf = cs.as_object().at(name);
  const auto o = cf.as_object();
  g.prompt = ids_of_(o.at("ids"));
  g.cont = ids_of_(o.at("greedy"));
  g.argmax = ids_of_(o.at("argmax"));
  g.margins = reals_of_(o.at("margins"));
  g.bars = reals_of_(o.at("bf16_rel"));
  g.rows_from = (int)o.at("rows_from").as_int(0);
  g.logits = read_f32_(std::string(gd) + "/" + name + "_logits.f32");
  g.visits = read_f32_(std::string(gd) + "/" + name + "_visits.f32");
  g.ok = !g.prompt.empty() && !g.logits.empty();
  return g;
}

std::unique_ptr<genai::MetalInkling2Model>
load_model_(metal_compute::MetalCompute* mc, const char* path)
{
  auto g = genai::GgufFile::open(path);
  if (!g) { return nullptr; }
  genai::MetalInkling2Model::Config cfg;
  std::string err;
  if (!genai::MetalInkling2Model::Config::from_gguf(*g, &cfg, &err)) {
    std::printf("[inkling2] %s\n", err.c_str());
    return nullptr;
  }
  auto m = genai::MetalInkling2Model::load(
      genai::open_weight_set(path, nullptr), path, mc, cfg, &err);
  if (!m) { std::printf("[inkling2] %s\n", err.c_str()); }
  return m;
}

// The rows' distances and the decisive picks they agree on.
struct Cmp {
  bool ok = false;
  double median = 0.0, bar = 0.0, worst = 0.0;
  int decisive = 0, agree = 0;
};

Cmp
compare_(const char* tag, const Golden& g, const std::vector<float>& lg,
         int V)
{
  Cmp out;
  const int rows = (int)g.margins.size();
  if ((int)lg.size() < rows * V || (int)g.logits.size() < rows * V) {
    std::printf("[inkling2] %s: %zu logits for %d rows\n", tag, lg.size(),
                rows);
    return out;
  }
  std::vector<double> d;
  for (int r = 0; r < rows; ++r) {
    const float* a = lg.data() + (std::size_t)r * V;
    const float* b = g.logits.data() + (std::size_t)r * V;
    d.push_back(rel_l2_(a, b, (std::size_t)V));
    out.worst = std::max(out.worst, d.back());
    if (g.margins[(std::size_t)r] >= kDecisive) {
      ++out.decisive;
      out.agree += argmax_(a, V) == g.argmax[(std::size_t)r] ? 1 : 0;
    }
  }
  if (std::getenv("VPIPE_INKLING2_PRINT_ROWS") != nullptr) {
    std::printf("[inkling2] %s rows:", tag);
    for (double x : d) { std::printf(" %.4f", x); }
    std::printf("\n");
  }
  out.median = median_(d);
  out.bar = median_(g.bars);
  std::printf("[inkling2] %s: %d rows, logits rel-L2 median %.4f worst "
              "%.4f (ref bf16 median %.4f), decisive picks %d / %d\n",
              tag, rows, out.median, out.worst, out.bar, out.agree,
              out.decisive);
  out.ok = true;
  return out;
}

}  // namespace

TEST(inkling2, prefill_matches_reference)
{
  const char* mp = model_path_();
  const char* gd = golden_dir_();
  if (!mp || !gd) { return; }
  Session sess;
  auto* mc = sess.services()->metal_compute();
  ASSERT_TRUE(mc != nullptr && mc->valid());
  if (!mc) { return; }
  auto m = load_model_(mc, mp);
  ASSERT_TRUE(m != nullptr);
  if (!m) { return; }
  const Golden g = golden_(gd, "text");
  ASSERT_TRUE(g.ok);
  if (!g.ok) { return; }
  std::vector<std::int32_t> ids = g.prompt;
  ids.insert(ids.end(), g.cont.begin(), g.cont.end());
  // the golden's rows: the prompt's last, then every continuation token's
  const int n = (int)ids.size();
  const int V = m->config().vocab, H = m->config().hidden;
  auto* cm = m->context_manager();
  const genai::ContextId cid = cm->acquire_root();
  const genai::MetalInkling2Model::Segment s{cid, 0, n};
  std::vector<float> logits;
  std::vector<std::vector<float>> vis;
  ASSERT_TRUE(m->forward(
      std::span<const genai::MetalInkling2Model::Segment>(&s, 1), ids,
      nullptr, g.rows_from, &logits, &vis));
  // every visit's input of the last row, and the final norm's output
  if ((int)vis.size() == m->config().visits() + 1 &&
      g.visits.size() == vis.size() * (std::size_t)H) {
    // a near tie in a late visit's routing (one row picking another
    // expert set) moves the visits after it, as the reference's own bf16
    // run's rows show: the median visit is the check, the worst the note
    double worst = 0.0;
    int at = -1;
    std::vector<double> ds;
    for (std::size_t i = 0; i < vis.size(); ++i) {
      const double d = rel_l2_(vis[i].data() + (std::size_t)(n - 1) * H,
                               g.visits.data() + i * H, (std::size_t)H);
      ds.push_back(d);
      if (std::getenv("VPIPE_INKLING2_VISITS") != nullptr) {
        std::printf("[inkling2]   visit %2zu: %.5f\n", i, d);
      }
      if (d > worst) {
        worst = d;
        at = (int)i;
      }
    }
    const double med = median_(ds);
    std::printf("[inkling2] the last row's visit inputs: median rel-L2 "
                "%.4f, worst %.4f (visit %d)\n", med, worst, at);
    EXPECT_TRUE(med < 0.01);
  }
  const Cmp r = compare_("prefill", g, logits, V);
  ASSERT_TRUE(r.ok);
  EXPECT_TRUE(r.median <= 1.25 * r.bar);
  EXPECT_TRUE(r.agree == r.decisive);
}

TEST(inkling2, decode_matches_reference)
{
  const char* mp = model_path_();
  const char* gd = golden_dir_();
  if (!mp || !gd) { return; }
  Session sess;
  auto* mc = sess.services()->metal_compute();
  ASSERT_TRUE(mc != nullptr && mc->valid());
  if (!mc) { return; }
  auto m = load_model_(mc, mp);
  ASSERT_TRUE(m != nullptr);
  if (!m) { return; }
  const Golden g = golden_(gd, "text");
  ASSERT_TRUE(g.ok);
  if (!g.ok) { return; }
  const int V = m->config().vocab;
  auto* cm = m->context_manager();
  const genai::ContextId cid = cm->acquire_root();
  std::vector<float> all, lg;
  ASSERT_TRUE(m->prefill(cid, g.prompt, nullptr, &lg));
  all = lg;
  for (std::size_t i = 0; i < g.cont.size(); ++i) {
    const std::int32_t t = g.cont[i];
    const genai::MetalInkling2Model::Segment s{cid, 0, 1};
    ASSERT_TRUE(m->forward(
        std::span<const genai::MetalInkling2Model::Segment>(&s, 1),
        std::span<const std::int32_t>(&t, 1), nullptr, 0, &lg));
    all.insert(all.end(), lg.begin(), lg.end());
  }
  const Cmp r = compare_("decode", g, all, V);
  ASSERT_TRUE(r.ok);
  EXPECT_TRUE(r.median <= 1.25 * r.bar);
  EXPECT_TRUE(r.agree == r.decisive);
}

// Development: one visit's intermediates against the dumper's
// (--debug-visit N writes them to GOLDEN/dbg).
TEST(inkling2, a_visit_s_stages_match_reference)
{
  const char* mp = model_path_();
  const char* gd = golden_dir_();
  const char* dv = std::getenv("VPIPE_INKLING2_DEBUG_VISIT");
  if (!mp || !gd || !dv) { return; }
  Session sess;
  auto* mc = sess.services()->metal_compute();
  ASSERT_TRUE(mc != nullptr && mc->valid());
  if (!mc) { return; }
  auto m = load_model_(mc, mp);
  ASSERT_TRUE(m != nullptr);
  if (!m) { return; }
  const Golden g = golden_(gd, "text");
  ASSERT_TRUE(g.ok);
  if (!g.ok) { return; }
  std::vector<std::int32_t> ids = g.prompt;
  ids.insert(ids.end(), g.cont.begin(), g.cont.end());
  const int n = (int)ids.size();
  genai::MetalInkling2Model::DebugTaps taps;
  m->set_debug_taps(&taps, std::atoi(dv));
  const genai::ContextId cid = m->context_manager()->acquire_root();
  const genai::MetalInkling2Model::Segment s{cid, 0, n};
  std::vector<float> lg;
  ASSERT_TRUE(m->forward(
      std::span<const genai::MetalInkling2Model::Segment>(&s, 1), ids,
      nullptr, n - 1, &lg));
  const auto& c = m->config();
  for (const auto& [name, ours] : taps) {
    std::vector<float> ref =
        read_f32_(std::string(gd) + "/dbg/" + name + ".f32");
    if (ref.empty()) { continue; }
    std::vector<float> a = ours;
    if (name == "kn" || name == "vn") {
      // ours head-major [nkv][n][hd]
      std::vector<float> t(a.size());
      for (int h = 0; h < c.n_kv_heads; ++h) {
        for (int r = 0; r < n; ++r) {
          for (int d = 0; d < c.head_dim; ++d) {
            t[((std::size_t)r * c.n_kv_heads + h) * c.head_dim + d] =
                a[((std::size_t)h * n + r) * c.head_dim + d];
          }
        }
      }
      a = t;
    }
    if (name == "idx" || name == "wt") {
      // sets, ordered by expert, per row
      const int k = c.top_k;
      std::vector<float> ri = read_f32_(std::string(gd) + "/dbg/idx.f32");
      std::vector<float> oi;
      for (const auto& [nm, v] : taps) {
        if (nm == "idx") { oi = v; }
      }
      int same = 0;
      for (int r = 0; r < n; ++r) {
        std::vector<int> x, y;
        for (int j = 0; j < k; ++j) {
          x.push_back((int)oi[(std::size_t)r * k + j]);
          y.push_back((int)ri[(std::size_t)r * k + j]);
        }
        std::sort(x.begin(), x.end());
        std::sort(y.begin(), y.end());
        same += x == y ? 1 : 0;
      }
      std::printf("[inkling2] %-6s rows with the same experts %d / %d\n",
                  name.c_str(), same, n);
      continue;
    }
    const std::size_t k = std::min(a.size(), ref.size());
    std::printf("[inkling2] %-6s %zu / %zu values, rel-L2 %.5f\n",
                name.c_str(), a.size(), ref.size(),
                rel_l2_(a.data(), ref.data(), k));
  }
}

// Through the manager, as a chat stage loads it: the GGUF's own
// tokenizer, the chat template, the exec. The rendered prompt is the
// reference's ids (tokenizer.json through `tokenizers`, the GGUF's
// template through jinja2), and the greedy reply its greedy reply; then
// on to the stop token, which answers.
// The tower over the golden's picture: the processor (padding to whole
// cells) and the projector's rows, against the reference's f32 tower
// with its bf16 run as the bar.
TEST(inkling2, vision_matches_reference)
{
  const char* mp = model_path_();
  const char* gd = image_golden_dir_();
  if (!mp || !gd) { return; }
  Session sess;
  auto* mc = sess.services()->metal_compute();
  ASSERT_TRUE(mc != nullptr && mc->valid());
  if (!mc) { return; }
  auto t = load_tower_(mc, mp);
  ASSERT_TRUE(t != nullptr);
  if (!t) { return; }
  const FlexData j = read_json_(std::string(gd) + "/meta.json");
  ASSERT_TRUE(j.is_object());
  if (!j.is_object()) { return; }
  // FlexData's views: each level bound to a local
  const FlexData cs = j.as_object().at("cases");
  const FlexData cf = cs.as_object().at("image");
  const auto o = cf.as_object();
  const int H = (int)o.at("image_h").as_int(0);
  const int W = (int)o.at("image_w").as_int(0);
  const int ntok = (int)o.at("image_tokens").as_int(0);
  const double vit_bar = o.at("vit_bf16_rel").as_real(0.0);
  const double proj_bar = o.at("proj_bf16_rel").as_real(0.0);
  std::vector<std::uint8_t> rgb((std::size_t)3 * H * W);
  {
    std::ifstream in(std::string(gd) + "/image_rgb.u8", std::ios::binary);
    in.read(reinterpret_cast<char*>(rgb.data()),
            (std::streamsize)rgb.size());
    ASSERT_TRUE((std::size_t)in.gcount() == rgb.size());
  }
  const std::vector<float> rvit = read_f32_(std::string(gd) +
                                            "/image_vit.f32");
  const std::vector<float> rproj = read_f32_(std::string(gd) +
                                             "/image_proj.f32");
  std::vector<float> px;
  int h = 0, w = 0;
  t->preprocess(rgb.data(), H, W, 0, &px, &h, &w);
  EXPECT_TRUE(h == (int)o.at("padded_h").as_int(0) &&
              w == (int)o.at("padded_w").as_int(0));
  std::vector<float> vit, proj;
  const auto r = t->encode_normalized(px.data(), h, w, &vit, &proj);
  ASSERT_TRUE(r.n_tokens == ntok);
  ASSERT_TRUE(vit.size() == rvit.size() && proj.size() == rproj.size());
  if (vit.size() != rvit.size() || proj.size() != rproj.size()) { return; }
  const double dv = rel_l2_(vit.data(), rvit.data(), vit.size());
  const double dp = rel_l2_(proj.data(), rproj.data(), proj.size());
  std::printf("[inkling2] vision %dx%d -> %d tokens: tower rel-L2 %.4f "
              "(ref bf16 %.4f), projector %.4f (%.4f)%s\n", W, H, ntok, dv,
              vit_bar, dp, proj_bar,
              t->uses_matrix_cores() ? ", matrix cores" : "");
  EXPECT_TRUE(dv <= vit_bar);
  EXPECT_TRUE(dp <= proj_bar);
  // the stages' entry (u8 in) is the same encode
  const auto r2 = t->encode(rgb.data(), H, W);
  ASSERT_TRUE(r2.n_tokens == ntok && !r2.embeddings.empty());
  if (!r2.embeddings.empty()) {
    const auto* a = static_cast<const _Float16*>(r.embeddings.contents());
    const auto* b = static_cast<const _Float16*>(r2.embeddings.contents());
    EXPECT_TRUE(std::memcmp(a, b, proj.size() * 2) == 0);
  }
}

// The BF16 projector twin (its matrices BF16, the patch embedding F32)
// read as the F16 one is: each narrowed to f16 at load, the same tower --
// Unsloth's two twins hold the same values, so the same rows to the bit.
//   VPIPE_INKLING2_MMPROJ_BF16 / VPIPE_INKLING2_MMPROJ_F16  the two files.
TEST(inkling2, a_bf16_projector_is_the_f16_one)
{
  const char* b = std::getenv("VPIPE_INKLING2_MMPROJ_BF16");
  const char* f = std::getenv("VPIPE_INKLING2_MMPROJ_F16");
  if (!b || !f) { return; }
  Session sess;
  auto* mc = sess.services()->metal_compute();
  ASSERT_TRUE(mc != nullptr && mc->valid());
  if (!mc) { return; }
  auto load = [&](const char* p) {
    std::string err;
    auto t = genai::MetalInkling2VisionEncoder::load(
        genai::open_weight_set(p, nullptr), p, mc, &err);
    if (!t) { std::printf("[inkling2] %s\n", err.c_str()); }
    return t;
  };
  auto tb = load(b);
  auto tf = load(f);
  ASSERT_TRUE(tb != nullptr && tf != nullptr);
  if (!tb || !tf) { return; }
  // a picture of gradients, 200 x 120
  const int H = 120, W = 200;
  std::vector<std::uint8_t> rgb((std::size_t)3 * H * W);
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      std::uint8_t* px = &rgb[((std::size_t)y * W + x) * 3];
      px[0] = (std::uint8_t)(x * 255 / W);
      px[1] = (std::uint8_t)(y * 255 / H);
      px[2] = (std::uint8_t)((x + y) % 256);
    }
  }
  std::vector<float> px;
  int h = 0, w = 0;
  tf->preprocess(rgb.data(), H, W, 0, &px, &h, &w);
  std::vector<float> vb, pb, vf, pf;
  const auto rb = tb->encode_normalized(px.data(), h, w, &vb, &pb);
  const auto rf = tf->encode_normalized(px.data(), h, w, &vf, &pf);
  ASSERT_TRUE(rb.n_tokens == rf.n_tokens && rb.n_tokens > 0);
  ASSERT_TRUE(pb.size() == pf.size() && !pf.empty());
  if (pb.size() != pf.size() || pf.empty()) { return; }
  const double d = rel_l2_(pb.data(), pf.data(), pf.size());
  std::printf("[inkling2] BF16 projector against F16: %d tokens, rel-L2 "
              "%.6f\n", rb.n_tokens, d);
  EXPECT_TRUE(d < 1e-3);
}

// A turn with the picture: the model fed the tower's rows at the image
// placeholders, teacher-forced over the reference's continuation.
TEST(inkling2, an_image_turn_matches_reference)
{
  const char* mp = model_path_();
  const char* gd = image_golden_dir_();
  if (!mp || !gd) { return; }
  Session sess;
  auto* mc = sess.services()->metal_compute();
  ASSERT_TRUE(mc != nullptr && mc->valid());
  if (!mc) { return; }
  auto t = load_tower_(mc, mp);
  auto m = load_model_(mc, mp);
  ASSERT_TRUE(t != nullptr && m != nullptr);
  if (!t || !m) { return; }
  const Golden g = golden_(gd, "image");
  ASSERT_TRUE(g.ok);
  if (!g.ok) { return; }
  const FlexData j = read_json_(std::string(gd) + "/meta.json");
  const FlexData cs = j.as_object().at("cases");
  const FlexData cf = cs.as_object().at("image");
  const auto o = cf.as_object();
  const int H = (int)o.at("image_h").as_int(0);
  const int W = (int)o.at("image_w").as_int(0);
  const int row0 = (int)o.at("image_row0").as_int(0);
  std::vector<std::uint8_t> rgb((std::size_t)3 * H * W);
  {
    std::ifstream in(std::string(gd) + "/image_rgb.u8", std::ios::binary);
    in.read(reinterpret_cast<char*>(rgb.data()),
            (std::streamsize)rgb.size());
  }
  const auto r = t->encode(rgb.data(), H, W);
  ASSERT_TRUE(r.n_tokens > 0);
  std::vector<std::int32_t> ids = g.prompt;
  ids.insert(ids.end(), g.cont.begin(), g.cont.end());
  const int n = (int)ids.size();
  const int V = m->config().vocab, Hd = m->config().hidden;
  std::vector<float> emb = m->embed_rows(ids);
  ASSERT_TRUE((int)emb.size() == n * Hd && r.out_hidden == Hd);
  if ((int)emb.size() != n * Hd) { return; }
  const auto* src = static_cast<const _Float16*>(r.embeddings.contents());
  for (int i = 0; i < r.n_tokens; ++i) {
    for (int d = 0; d < Hd; ++d) {
      emb[(std::size_t)(row0 + i) * Hd + d] =
          (float)src[(std::size_t)i * Hd + d];
    }
  }
  const genai::ContextId cid = m->context_manager()->acquire_root();
  const genai::MetalInkling2Model::Segment s{cid, 0, n};
  std::vector<float> logits;
  ASSERT_TRUE(m->forward(
      std::span<const genai::MetalInkling2Model::Segment>(&s, 1), ids,
      &emb, g.rows_from, &logits));
  const Cmp c = compare_("image turn", g, logits, V);
  ASSERT_TRUE(c.ok);
  EXPECT_TRUE(c.median <= 1.25 * c.bar);
  EXPECT_TRUE(c.agree == c.decisive);
}

TEST(inkling2, manager_chats)
{
  const char* mp = model_path_();
  const char* gd = golden_dir_();
  if (!mp || !gd) { return; }
  ::unsetenv("VPIPE_LLM_BACKEND");
  Session sess;
  auto* mgr = sess.generative_model_manager();
  ASSERT_TRUE(mgr != nullptr);
  if (!mgr) { return; }
  genai::LoadSpec spec;
  spec.hf_dir = mp;
  spec.page_tokens = 256;
  spec.max_pages = 32;
  auto lm = mgr->load(spec);
  ASSERT_TRUE(lm != nullptr && lm->valid());
  if (!lm) { return; }
  const genai::ChatTemplate* tpl = lm->chat_template();
  ASSERT_TRUE(tpl != nullptr);
  if (!tpl) { return; }
  EXPECT_TRUE(tpl->family_name() == "inkling2");
  const Golden g = golden_(gd, "text");
  ASSERT_TRUE(g.ok);
  if (!g.ok) { return; }
  std::vector<std::int32_t> ids;
  ASSERT_TRUE(tpl->render_reasoning_system_turn(&ids));
  tpl->render_user_turn(
      "What is the capital of France? Answer in one short sentence.", true,
      &ids);
  ASSERT_TRUE(tpl->render_generation_prompt(&ids));
  EXPECT_TRUE(ids == g.prompt);
  if (ids != g.prompt) {
    std::printf("[inkling2.manager] prompt ids differ (%zu vs %zu)\n",
                ids.size(), g.prompt.size());
    for (std::size_t i = 0; i < std::max(ids.size(), g.prompt.size());
         ++i) {
      std::printf("  %zu: %d %d\n", i,
                  i < ids.size() ? ids[i] : -1,
                  i < g.prompt.size() ? g.prompt[i] : -1);
    }
  }
  const auto& tok = lm->tokenizer();
  auto ctx = lm->make_context();
  std::int32_t t = lm->prefill(ctx, ids);
  std::vector<std::int32_t> out;
  while (t >= 0 && (int)out.size() < 400 && !tpl->is_stop_token(t)) {
    out.push_back(t);
    t = lm->next_token(ctx);
  }
  const std::string text =
      tok.decode(std::span<const std::int32_t>(out.data(), out.size()));
  std::printf("[inkling2.manager] %zu tokens%s: '%s'\n", out.size(),
              tpl->is_stop_token(t) ? " (stopped)" : "", text.c_str());
  ASSERT_TRUE(out.size() >= g.cont.size());
  EXPECT_TRUE(std::equal(g.cont.begin(), g.cont.end(), out.begin()));
  const std::string answer = tpl->sanitize_output(text);
  std::printf("[inkling2.manager] answer: '%s'\n", answer.c_str());
  EXPECT_TRUE(answer.find("Paris") != std::string::npos);
}

// A reply that goes from its reasoning straight to a tool call -- no text
// message between -- closes the reasoning at its message's end: the call
// is the answer's, read as a call, not lost inside the reasoning.
TEST(inkling2, reasoning_closes_at_its_message_end)
{
  const char* mp = model_path_();
  if (!mp) { return; }
  auto g = genai::GgufFile::open(mp);
  ASSERT_TRUE(g.has_value());
  if (!g) { return; }
  auto tok = genai::Tokenizer::from_gguf(*g, nullptr);
  ASSERT_TRUE(tok != nullptr);
  if (!tok) { return; }
  auto sp = [&](const char* n) { return tok->special_token_id(n); };
  std::vector<std::int32_t> ids = {sp("<|message_model|>"),
                                   sp("<|content_thinking|>")};
  for (auto t : tok->encode("Simple task.")) { ids.push_back(t); }
  ids.push_back(sp("<|end_message|>"));
  ids.push_back(sp("<|message_model|>"));
  for (auto t : tok->encode("make_card")) { ids.push_back(t); }
  ids.push_back(sp("<|content_invoke_tool_json|>"));
  for (auto t : tok->encode("{\"name\":\"make_card\",\"args\":{}}")) {
    ids.push_back(t);
  }
  ids.push_back(sp("<|end_message|>"));
  // the same through the in-tree streamers' decoder, which follows the
  // block (tokenizer-stream.h)
  std::string streamed;
  auto rs = genai::make_reasoning_stream(*tok);
  for (auto id : ids) { streamed += genai::step(*tok, rs, id); }
  const std::string text =
      tok->decode(std::span<const std::int32_t>(ids.data(), ids.size()));
  EXPECT_TRUE(text == streamed);
  // ...while Tokenizer::step -- StreamDecoder frozen in the plugin ABI --
  // keeps the rule a plugin was built against: the message's end silent,
  // the block left open.
  std::string plain;
  auto sd = tok->make_stream_decoder();
  for (auto id : ids) { plain += tok->step(sd, id); }
  EXPECT_TRUE(plain == std::string(media_line::kThinkStart) +
                           "Simple task.make_card<|content_invoke_tool_"
                           "json|>{\"name\":\"make_card\",\"args\":{}}");
  const std::string want =
      std::string(media_line::kThinkStart) + "Simple task." +
      std::string(media_line::kThinkEnd) +
      "make_card<|content_invoke_tool_json|>"
      "{\"name\":\"make_card\",\"args\":{}}";
  std::printf("[inkling2] decoded: '%s'\n", text.c_str());
  EXPECT_TRUE(text == want);
  // a text answer after it: one close, not two
  std::vector<std::int32_t> t2 = {sp("<|message_model|>"),
                                  sp("<|content_thinking|>")};
  for (auto t : tok->encode("Hm.")) { t2.push_back(t); }
  for (const char* n : {"<|end_message|>", "<|message_model|>",
                        "<|content_text|>"}) {
    t2.push_back(sp(n));
  }
  for (auto t : tok->encode("Hi.")) { t2.push_back(t); }
  t2.push_back(sp("<|end_message|>"));
  EXPECT_TRUE(tok->decode(std::span<const std::int32_t>(t2.data(),
                                                         t2.size())) ==
              std::string(media_line::kThinkStart) + "Hm." +
                  std::string(media_line::kThinkEnd) + "Hi.");
}

// The picture through the manager as the stages take it: the tower the
// model loaded beside its GGUF (vision_tower()), the template's media
// turn, the splice -- the golden's prompt ids and greedy continuation.
TEST(inkling2, manager_reads_a_picture)
{
  const char* mp = model_path_();
  const char* gd = image_golden_dir_();
  if (!mp || !gd) { return; }
  ::unsetenv("VPIPE_LLM_BACKEND");
  Session sess;
  auto* mgr = sess.generative_model_manager();
  ASSERT_TRUE(mgr != nullptr);
  if (!mgr) { return; }
  genai::LoadSpec spec;
  spec.hf_dir = mp;
  spec.page_tokens = 256;
  spec.max_pages = 32;
  auto lm = mgr->load(spec);
  ASSERT_TRUE(lm != nullptr && lm->valid());
  if (!lm) { return; }
  const genai::ChatTemplate* tpl = lm->chat_template();
  genai::LmVisionTower* vis = lm->vision_tower();
  ASSERT_TRUE(tpl != nullptr && vis != nullptr);
  if (!tpl || !vis) { return; }
  EXPECT_TRUE(std::string(vis->name()) == "metal-inkling2");
  const Golden g = golden_(gd, "image");
  ASSERT_TRUE(g.ok);
  if (!g.ok) { return; }
  const FlexData j = read_json_(std::string(gd) + "/meta.json");
  const FlexData cs = j.as_object().at("cases");
  const FlexData cf = cs.as_object().at("image");
  const auto o = cf.as_object();
  const int H = (int)o.at("image_h").as_int(0);
  const int W = (int)o.at("image_w").as_int(0);
  std::vector<std::uint8_t> rgb((std::size_t)3 * H * W);
  {
    std::ifstream in(std::string(gd) + "/image_rgb.u8", std::ios::binary);
    in.read(reinterpret_cast<char*>(rgb.data()),
            (std::streamsize)rgb.size());
  }
  const auto r = vis->encode(rgb.data(), H, W);
  ASSERT_TRUE(r.n_tokens == (int)o.at("image_tokens").as_int(0));
  std::vector<genai::MediaChunk> chunks(2);
  chunks[0].kind = genai::MediaChunk::Kind::Image;
  chunks[0].n_tokens = r.n_tokens;
  chunks[1].kind = genai::MediaChunk::Kind::Text;
  chunks[1].text =
      "What animal is in this picture? Answer in one short sentence.";
  std::vector<std::int32_t> ids;
  ASSERT_TRUE(tpl->render_reasoning_system_turn(&ids));
  ASSERT_TRUE(tpl->render_user_turn_media(chunks, true, &ids));
  ASSERT_TRUE(tpl->render_generation_prompt(&ids));
  EXPECT_TRUE(ids == g.prompt);
  if (ids != g.prompt) {
    std::printf("[inkling2.manager] prompt ids differ (%zu vs %zu)\n",
                ids.size(), g.prompt.size());
  }
  std::vector<genai::TokenRef> refs(ids.size());
  int k = 0;
  for (std::size_t i = 0; i < ids.size(); ++i) {
    refs[i].text_id = ids[i];
    if (ids[i] == tpl->image_pad_token_id()) {
      refs[i].kind = genai::TokenRef::Kind::ImageTokens;
      refs[i].image_token_offset = k++;
      refs[i].embeddings_buf = &r.embeddings;
      refs[i].host_hidden = r.out_hidden;
    }
  }
  auto ctx = lm->make_context();
  const std::pair<int, int> grid{r.grid_h, r.grid_w};
  std::int32_t t = lm->prefill_multimodal_metal(
      ctx, refs, std::span<const std::pair<int, int>>(&grid, 1));
  std::vector<std::int32_t> out;
  while (t >= 0 && (int)out.size() < 400 && !tpl->is_stop_token(t)) {
    out.push_back(t);
    t = lm->next_token(ctx);
  }
  const auto& tok = lm->tokenizer();
  const std::string text =
      tok.decode(std::span<const std::int32_t>(out.data(), out.size()));
  std::printf("[inkling2.manager] picture: %zu tokens: '%s'\n", out.size(),
              text.c_str());
  ASSERT_TRUE(out.size() >= g.cont.size());
  EXPECT_TRUE(std::equal(g.cont.begin(), g.cont.end(), out.begin()));
  const std::string answer = tpl->sanitize_output(text);
  std::printf("[inkling2.manager] answer: '%s'\n", answer.c_str());
  std::string lower = answer;
  for (char& ch : lower) { ch = (char)std::tolower((unsigned char)ch); }
  EXPECT_TRUE(lower.find("fox") != std::string::npos);
}

std::unique_ptr<genai::MetalInkling2Model>
load_with_dspark_(metal_compute::MetalCompute* mc, const char* mp)
{
  auto m = load_model_(mc, mp);
  if (!m) { return m; }
  const std::string dsp = genai::MetalInkling2Model::find_dspark(mp);
  if (dsp.empty()) {
    std::printf("[inkling2] no dspark drafter beside %s\n", mp);
    return nullptr;
  }
  std::string err;
  if (!m->attach_dspark(genai::open_weight_set(dsp, nullptr), dsp, &err)) {
    std::printf("[inkling2] %s\n", err.c_str());
    return nullptr;
  }
  return m;
}

// The drafter at the golden's anchors: the prompt and continuation up to
// P prefilled (the drafter's context injected by the prefill), the draft
// after the token at P -- its biased logits and tokens against the
// restatement of llama.cpp's graph, its bf16 run the bar.
TEST(inkling2, dspark_matches_reference)
{
  const char* mp = model_path_();
  const char* gd = golden_dir_();
  if (!mp || !gd) { return; }
  const FlexData j = read_json_(std::string(gd) + "/meta.json");
  if (!j.is_object() || !j.as_object().contains("dspark")) { return; }
  Session sess;
  auto* mc = sess.services()->metal_compute();
  ASSERT_TRUE(mc != nullptr && mc->valid());
  if (!mc) { return; }
  auto m = load_with_dspark_(mc, mp);
  ASSERT_TRUE(m != nullptr);
  if (!m) { return; }
  const Golden g = golden_(gd, "text");
  std::vector<std::int32_t> ids = g.prompt;
  ids.insert(ids.end(), g.cont.begin(), g.cont.end());
  const FlexData dsp = j.as_object().at("dspark");
  const FlexData cases = dsp.as_object().at("cases");
  const int V = m->config().vocab;
  int k = 0;
  for (const FlexData& cf : cases.as_array()) {
    const auto o = cf.as_object();
    const int P = (int)o.at("P").as_int(0);
    const std::vector<std::int32_t> want = ids_of_(o.at("drafts"));
    const std::vector<double> bars = reals_of_(o.at("bf16_rel"));
    const std::vector<double> margins = reals_of_(o.at("margins"));
    const int n = (int)want.size();
    const std::vector<float> ref = read_f32_(
        std::string(gd) + "/dspark" + std::to_string(k++) + "_cols.f32");
    ASSERT_TRUE((int)ref.size() == n * V);
    if ((int)ref.size() != n * V) { return; }
    auto* cm = m->context_manager();
    const genai::ContextId cid = cm->acquire_root();
    ASSERT_TRUE(m->prefill(cid, std::span<const std::int32_t>(ids.data(),
                                                              (size_t)P),
                           nullptr, nullptr));
    ASSERT_TRUE(m->dspark_ready(cid));
    std::vector<std::int32_t> got;
    std::vector<float> cols;
    ASSERT_TRUE(m->dspark_draft(cid, ids[(std::size_t)P], n, &got, &cols));
    ASSERT_TRUE((int)cols.size() == n * V);
    if ((int)cols.size() != n * V) { return; }
    std::vector<double> d;
    int same = 0, decisive = 0, agree = 0;
    for (int r = 0; r < n; ++r) {
      d.push_back(rel_l2_(cols.data() + (std::size_t)r * V,
                          ref.data() + (std::size_t)r * V, (std::size_t)V));
      if (got[(std::size_t)r] == want[(std::size_t)r]) { ++same; }
    }
    // a row's logits follow the chain's earlier picks: the rows up to the
    // first draft both pick apart are compared, decisive picks there
    int upto = 0;
    while (upto < n && got[(std::size_t)upto] == want[(std::size_t)upto]) {
      ++upto;
    }
    for (int r = 0; r < std::min(n, upto + 1); ++r) {
      if (margins[(std::size_t)r] >= kDecisive) {
        ++decisive;
        agree += got[(std::size_t)r] == want[(std::size_t)r] ? 1 : 0;
      }
    }
    std::vector<double> dk(d.begin(), d.begin() + std::min(n, upto + 1));
    const double med = median_(dk), bar = median_(bars);
    std::printf("[inkling2] dspark P %d: drafts %d / %d as the reference's, "
                "logits rel-L2 median %.4f (ref bf16 %.4f), decisive %d / "
                "%d\n", P, same, n, med, bar, agree, decisive);
    EXPECT_TRUE(med <= 1.25 * bar);
    EXPECT_TRUE(agree == decisive);
    m->drop_dspark_context(cid);
    cm->release(cid);
  }
}

// Speculative decode against the plain greedy decode, through the exec:
// the same tokens (every verify row a decode row), and how many a verify
// keeps.
TEST(inkling2, dspark_decode_is_the_plain_decode)
{
  const char* mp = model_path_();
  const char* gd = golden_dir_();
  if (!mp || !gd) { return; }
  const std::string dsp = genai::MetalInkling2Model::find_dspark(mp);
  if (dsp.empty()) { return; }
  Session sess;
  auto* mc = sess.services()->metal_compute();
  ASSERT_TRUE(mc != nullptr && mc->valid());
  if (!mc) { return; }
  genai::MetalInkling2ModelExec ex(mp, mc, 256, 64, nullptr, dsp);
  ASSERT_TRUE(ex.valid() && ex.drafter() == "dflash");
  if (!ex.valid()) { return; }
  const Golden g = golden_(gd, "text");
  const int N = 160;
  auto plain = [&](genai::ContextId c) {
    std::vector<std::int32_t> out;
    std::int32_t t = ex.prefill(c, g.prompt);
    while (t >= 0 && (int)out.size() < N) {
      out.push_back(t);
      t = ex.decode_one(c, t);
    }
    return out;
  };
  const genai::ContextId a{101}, b{102};
  (void)plain(b);   // a warm-up (pipelines, scratch)
  ex.release_context(b);
  auto t0 = std::chrono::steady_clock::now();
  const std::vector<std::int32_t> want = plain(a);
  const double plain_s = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - t0).count();
  std::printf("[inkling2] plain decode: %d tokens, %.1f tok/s (with the "
              "prefill)\n", N, N / plain_s);
  if (std::getenv("VPIPE_INKLING2_PRINT_TOKENS") != nullptr) {
    std::printf("[inkling2] plain tokens:");
    for (const std::int32_t t : want) { std::printf(" %d", t); }
    std::printf("\n");
  }
  ASSERT_TRUE((int)want.size() == N);
  // the fixed blocks, then the measured count (block 0) twice: it is kept
  // across decodes, so the second starts from the first's measurements
  for (int block : {4, 8, 2, 3, 5, 0, 0}) {
    static std::uint32_t next_ctx = 103;
    const genai::ContextId c{next_ctx++};
    std::vector<std::int32_t> got;
    const auto t1 = std::chrono::steady_clock::now();
    const std::int32_t first = ex.prefill(c, g.prompt);
    genai::SpecDecodeRequest rq;
    rq.ctx = c;
    rq.first_token = first;
    rq.max_tokens = N;
    rq.block = block;
    const std::function<bool(std::span<const std::int32_t>)> on =
        [&](std::span<const std::int32_t> t) {
          got.insert(got.end(), t.begin(), t.end());
          return true;
        };
    rq.on_tokens = &on;
    genai::SpecDecodeResult r;
    ASSERT_TRUE(ex.generate(rq, &r));
    const double spec_s = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t1).count();
    int same = 0;
    while (same < (int)std::min(got.size(), want.size()) &&
           got[(std::size_t)same] == want[(std::size_t)same]) {
      ++same;
    }
    std::printf("[inkling2] dspark block %d: %d tokens in %ld rounds "
                "(%.2f a round; %ld of %ld drafts kept), %.1f tok/s, the "
                "first %d the plain decode's\n", block, r.produced,
                r.rounds, r.rounds > 0 ? (double)r.produced / r.rounds : 0.0,
                r.accepted, r.drafted, N / spec_s, same);
    EXPECT_TRUE(r.produced == N && (int)got.size() == N);
    EXPECT_TRUE(got == want);
    ex.release_context(c);
  }
  ex.release_context(a);
  // sampled (temperature 1, as the model's generation config): the plain
  // decode's draws -- one a token, in order -- from the same seed
  {
    genai::SamplerParams sp;
    sp.temperature = 1.0f;
    sp.top_p = 0.95f;
    sp.seed = 1234;
    const int M = 96;
    const genai::ContextId c1{301}, c2{302};
    std::int32_t first = ex.prefill(c1, g.prompt);
    genai::Sampler s1(sp);
    s1.prime(g.prompt);
    {
      std::vector<float> lg = ex.last_logits_host();
      first = s1.sample(std::span<const float>(lg.data(), lg.size()));
    }
    genai::Sampler s2(sp);
    s2.prime(g.prompt);
    s2.prime(std::span<const std::int32_t>(&first, 1));
    std::vector<std::int32_t> ref{first};
    std::int32_t t = first;
    while ((int)ref.size() < M) {
      if (ex.decode_one(c1, t) < 0) { break; }
      std::vector<float> lg = ex.last_logits_host();
      t = s2.sample(std::span<const float>(lg.data(), lg.size()));
      ref.push_back(t);
    }
    (void)ex.prefill(c2, g.prompt);
    std::vector<std::int32_t> got;
    genai::SpecDecodeRequest rq;
    rq.ctx = c2;
    rq.first_token = first;
    rq.max_tokens = M;
    rq.block = 4;
    rq.prime = g.prompt;
    rq.sampler.greedy = false;
    rq.sampler.temperature = sp.temperature;
    rq.sampler.top_p = sp.top_p;
    rq.sampler.seed = sp.seed;
    const std::function<bool(std::span<const std::int32_t>)> on =
        [&](std::span<const std::int32_t> tk) {
          got.insert(got.end(), tk.begin(), tk.end());
          return true;
        };
    rq.on_tokens = &on;
    genai::SpecDecodeResult r;
    ASSERT_TRUE(ex.generate(rq, &r));
    std::printf("[inkling2] dspark sampled: %d in %ld rounds (%.2f a "
                "round), %s the plain decode's draws\n", r.produced,
                r.rounds, r.rounds > 0 ? (double)r.produced / r.rounds : 0.0,
                got == ref ? "all" : "NOT");
    EXPECT_TRUE(got == ref);
    ex.release_context(c1);
    ex.release_context(c2);
  }
  // past both windows (the target's sliding layers', the drafter's ring):
  // the text's tokens over and over, ~1500 of them, 96 decoded
  {
    std::vector<std::int32_t> base = g.prompt;
    base.insert(base.end(), g.cont.begin(), g.cont.end());
    std::vector<std::int32_t> longp;
    while (longp.size() < 1500) {
      longp.insert(longp.end(), base.begin(), base.end());
    }
    const int M = 96;
    const genai::ContextId c1{201}, c2{202};
    std::vector<std::int32_t> ref;
    std::int32_t t = ex.prefill(c1, longp);
    while (t >= 0 && (int)ref.size() < M) {
      ref.push_back(t);
      t = ex.decode_one(c1, t);
    }
    std::vector<std::int32_t> got;
    genai::SpecDecodeRequest rq;
    rq.ctx = c2;
    rq.first_token = ex.prefill(c2, longp);
    rq.max_tokens = M;
    rq.block = 4;
    const std::function<bool(std::span<const std::int32_t>)> on =
        [&](std::span<const std::int32_t> tk) {
          got.insert(got.end(), tk.begin(), tk.end());
          return true;
        };
    rq.on_tokens = &on;
    genai::SpecDecodeResult r;
    ASSERT_TRUE(ex.generate(rq, &r));
    std::printf("[inkling2] dspark at %zu tokens: %d in %ld rounds (%.2f a "
                "round), %s the plain decode's\n", longp.size(),
                r.produced, r.rounds,
                r.rounds > 0 ? (double)r.produced / r.rounds : 0.0,
                got == ref ? "all" : "NOT");
    EXPECT_TRUE(got == ref);
    ex.release_context(c1);
    ex.release_context(c2);
  }
  (void)b;
}

// What a run allocates against what the plan books: the model with its
// drafter (lm_run_bytes, draft_head) over a long prompt and a speculative
// decode at the widest verify; the tower's weights and an encode.
TEST(inkling2, the_plan_books_what_it_holds)
{
  const char* mp = model_path_();
  if (!mp) { return; }
  const std::string dsp = genai::MetalInkling2Model::find_dspark(mp);
  if (dsp.empty()) { return; }
  Session sess;
  auto* mc = sess.services()->metal_compute();
  ASSERT_TRUE(mc != nullptr && mc->valid());
  if (!mc) { return; }
  auto peak_of = [&](const std::function<void()>& run) {
    const std::size_t a0 = mc->memory_budget().allocated;
    std::atomic<std::size_t> peak{a0};
    std::atomic<bool> done{false};
    std::thread sampler([&] {
      while (!done.load()) {
        const std::size_t a = mc->memory_budget().allocated;
        if (a > peak.load()) { peak.store(a); }
        std::this_thread::sleep_for(std::chrono::microseconds(200));
      }
    });
    run();
    done.store(true);
    sampler.join();
    const std::size_t top = std::max(peak.load(),
                                     mc->memory_budget().allocated);
    return top > a0 ? top - a0 : (std::size_t)0;
  };
  const int kPrompt = 2500;
  std::vector<std::int32_t> ids((std::size_t)kPrompt);
  for (int i = 0; i < kPrompt; ++i) {
    ids[(std::size_t)i] = 1000 + (std::int32_t)((i * 7919) % 20000);
  }
  {
    // without the drafter: the model's own figure
    const int kPt = 256, kPages = 16;
    genai::MetalInkling2ModelExec ex(mp, mc, kPt, kPages, nullptr);
    ASSERT_TRUE(ex.valid());
    if (!ex.valid()) { return; }
    genai::LmRunShape shape;
    shape.page_tokens = kPt;
    shape.max_pages = kPages;
    shape.kv_tokens = (std::int64_t)kPt * kPages;
    const std::size_t booked = genai::lm_run_bytes(&sess, mp, shape);
    const std::size_t grew = peak_of([&] {
      const genai::ContextId c{7};
      std::int32_t t = ex.prefill(c, ids);
      for (int i = 0; i < 64 && t >= 0; ++i) { t = ex.decode_one(c, t); }
    });
    std::printf("[inkling2] plain: a %d-token prompt + 64 tokens grew "
                "%.1f MB past the load (K/V %.1f MB); booked %.1f MB\n",
                kPrompt, grew / 1048576.0, ex.kv_bytes() / 1048576.0,
                booked / 1048576.0);
    EXPECT_TRUE(booked + ((std::size_t)2 << 20) >= grew);
    EXPECT_TRUE((double)booked <= 1.5 * (double)grew + (64 << 20));
  }
  {
    const int kPt = 256, kPages = 16;
    genai::MetalInkling2ModelExec ex(mp, mc, kPt, kPages, nullptr, dsp);
    ASSERT_TRUE(ex.valid() && ex.drafter() == "dflash");
    if (!ex.valid()) { return; }
    genai::LmRunShape shape;
    shape.page_tokens = kPt;
    shape.max_pages = kPages;
    shape.kv_tokens = (std::int64_t)kPt * kPages;
    const std::size_t plain = genai::lm_run_bytes(&sess, mp, shape);
    shape.draft_head = true;
    const std::size_t booked = genai::lm_run_bytes(&sess, mp, shape);
    int produced = 0;
    const std::size_t grew = peak_of([&] {
      const genai::ContextId c{7};
      const std::int32_t first = ex.prefill(c, ids);
      genai::SpecDecodeRequest rq;
      rq.ctx = c;
      rq.first_token = first;
      rq.max_tokens = 64;
      rq.block = 8;
      genai::SpecDecodeResult r;
      if (ex.generate(rq, &r)) { produced = r.produced; }
    });
    std::printf("[inkling2] a %d-token prompt + %d speculative tokens grew "
                "%.1f MB past the load; booked %.1f MB (%.1f without the "
                "drafter)\n", kPrompt, produced, grew / 1048576.0,
                booked / 1048576.0, plain / 1048576.0);
    EXPECT_TRUE(produced == 64);
    EXPECT_TRUE(booked > plain);
    EXPECT_TRUE(booked + ((std::size_t)2 << 20) >= grew);
    EXPECT_TRUE((double)booked <= 1.5 * (double)grew + (64 << 20));
  }
  {
    auto t = load_tower_(mc, mp);
    ASSERT_TRUE(t != nullptr);
    if (!t) { return; }
    const std::string mmp =
        genai::MetalInkling2VisionEncoder::find_mmproj(mp);
    const std::size_t wb =
        genai::MetalInkling2VisionEncoder::weight_bytes(mmp);
    const int W = 1280, H = 960;
    std::vector<std::uint8_t> rgb((std::size_t)3 * H * W);
    for (std::size_t i = 0; i < rgb.size(); ++i) {
      rgb[i] = (std::uint8_t)((i * 2654435761u) >> 24);
    }
    const std::size_t booked =
        genai::MetalInkling2VisionEncoder::encode_scratch_bytes(
            t->config(), (std::int64_t)W * H);
    int tokens = 0;
    (void)t->encode(rgb.data(), H, W);   // a warm-up (pipelines)
    double enc_ms = 0.0;
    const std::size_t grew = peak_of([&] {
      const auto t0 = std::chrono::steady_clock::now();
      tokens = t->encode(rgb.data(), H, W).n_tokens;
      enc_ms = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t0).count();
    });
    std::printf("[inkling2] tower: a %dx%d picture in %.1f ms\n", W, H,
                enc_ms);
    std::printf("[inkling2] tower: holds %.1f MB (the mmproj's %.1f); a "
                "%dx%d encode (%d tokens) grew %.1f MB, booked %.1f\n",
                t->held_bytes() / 1048576.0, wb / 1048576.0, W, H, tokens,
                grew / 1048576.0, booked / 1048576.0);
    EXPECT_TRUE(t->held_bytes() == wb);
    EXPECT_TRUE(booked + ((std::size_t)2 << 20) >= grew);
    EXPECT_TRUE((double)booked <= 1.5 * (double)grew + (16 << 20));
  }
}

// VPIPE_INKLING2_BENCH=<prompt tokens>: a prefill of that many tokens,
// then 64 decode steps, timed (two rounds; the second the figure).
TEST(inkling2, bench)
{
  const char* mp = model_path_();
  const char* bn = std::getenv("VPIPE_INKLING2_BENCH");
  if (!mp || !bn) { return; }
  Session sess;
  auto* mc = sess.services()->metal_compute();
  ASSERT_TRUE(mc != nullptr && mc->valid());
  if (!mc) { return; }
  auto t0 = std::chrono::steady_clock::now();
  auto m = load_model_(mc, mp);
  ASSERT_TRUE(m != nullptr);
  if (!m) { return; }
  auto ms = [](auto a, auto b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
  };
  std::printf("[inkling2.bench] load %.0f ms, weights %.2f GB\n",
              ms(t0, std::chrono::steady_clock::now()),
              m->weight_bytes() / 1e9);
  const int n = std::max(1, std::atoi(bn));
  std::vector<std::int32_t> ids((std::size_t)n);
  std::mt19937 rng(7);
  for (auto& x : ids) { x = 1000 + (int)(rng() % 150000); }
  for (int round = 0; round < 2; ++round) {
    const genai::ContextId cid = m->context_manager()->acquire_root();
    std::vector<float> lg;
    const auto a = std::chrono::steady_clock::now();
    ASSERT_TRUE(m->prefill(cid, ids, nullptr, &lg));
    const auto b = std::chrono::steady_clock::now();
    std::int32_t t = argmax_(lg.data(), m->config().vocab);
    const int steps = 64;
    for (int i = 0; i < steps; ++i) {
      const genai::MetalInkling2Model::Segment s{cid, 0, 1};
      ASSERT_TRUE(m->forward(
          std::span<const genai::MetalInkling2Model::Segment>(&s, 1),
          std::span<const std::int32_t>(&t, 1), nullptr, 0, &lg));
      t = argmax_(lg.data(), m->config().vocab);
    }
    const auto c = std::chrono::steady_clock::now();
    std::printf("[inkling2.bench] round %d: prefill %d tokens %.0f ms "
                "(%.0f tok/s), decode %.1f ms a token (%.1f tok/s)\n",
                round, n, ms(a, b), n / (ms(a, b) / 1000.0),
                ms(b, c) / steps, steps / (ms(b, c) / 1000.0));
    m->context_manager()->release(cid);
  }
}

// A coding answer through the manager as text-chat runs it: the drafter
// beside the model (kMtpDir), the template's prompt, greedy. The plain
// decode, then DSpark at the measured count and at fixed blocks, each a
// round's tokens and time split at the answer (<|content_text|>: before
// it the reasoning). Then prefill over a real text's tokens at 1K..16K.
//   VPIPE_INKLING2_CODE_BENCH=<max new tokens>
//   VPIPE_INKLING2_CODE_THINK=0      thinking off (effort 0)
//   VPIPE_INKLING2_CODE_PROMPT       one prompt of your own
//   VPIPE_INKLING2_CODE_BLOCKS       "0,4,8" (0: the measured count)
//   VPIPE_INKLING2_CODE_PREFILL      a text file prefilled at 1K..16K
// VPIPE_MC_GPU_TIME=1 adds the GPU's busy time a token.
TEST(inkling2, coding_bench)
{
  const char* mp = model_path_();
  const char* bn = std::getenv("VPIPE_INKLING2_CODE_BENCH");
  if (!mp || !bn) { return; }
  const int N = std::max(16, std::atoi(bn));
  ::unsetenv("VPIPE_LLM_BACKEND");
  Session sess;
  auto* mgr = sess.generative_model_manager();
  ASSERT_TRUE(mgr != nullptr);
  if (!mgr) { return; }
  genai::LoadSpec spec;
  spec.hf_dir = mp;
  spec.page_tokens = 256;
  spec.max_pages = 160;
  bag::set_text(spec.extra, genai::load_spec::kMtpDir, mp);
  auto lm = mgr->load(spec);
  ASSERT_TRUE(lm != nullptr && lm->valid());
  if (!lm) { return; }
  ASSERT_TRUE(lm->spec_decode_available());
  std::optional<bool> off;
  if (const char* e = std::getenv("VPIPE_INKLING2_CODE_THINK")) {
    off = std::atoi(e) == 0;
  }
  const auto tpl = genai::make_chat_template(lm->config(), lm->tokenizer(),
                                             off, std::string_view());
  ASSERT_TRUE(tpl != nullptr);
  if (!tpl) { return; }
  const auto& tok = lm->tokenizer();
  const std::int32_t answer_id = tok.special_token_id("<|content_text|>");
  std::vector<std::string> prompts = {
      "Write a Python class LRUCache with O(1) get and put, using a "
      "dict and a doubly linked list. Include type hints, docstrings and "
      "a few unit tests with unittest.",
      "Implement an iterative quicksort in C++17 over std::vector<int> "
      "with median-of-three pivots and an insertion sort for small "
      "ranges, and a main() that checks it against std::sort on random "
      "input.",
      "Write a TypeScript function debounce<T extends (...args: any[]) "
      "=> void>(fn: T, wait: number) that returns a debounced function "
      "with cancel() and flush() methods, plus Jest tests.",
  };
  if (const char* p = std::getenv("VPIPE_INKLING2_CODE_PROMPT")) {
    prompts = {p};
  }
  std::vector<int> blocks = {0, 4, 8};
  if (const char* b = std::getenv("VPIPE_INKLING2_CODE_BLOCKS")) {
    blocks.clear();
    std::stringstream ss(b);
    std::string x;
    while (std::getline(ss, x, ',')) { blocks.push_back(std::atoi(x.c_str())); }
  }
  auto secs = [](auto a, auto b) {
    return std::chrono::duration<double>(b - a).count();
  };
  auto gpu_ms = [] {
    double ms = 0.0;
    unsigned long long n = 0;
    metal_compute::CommandStream::gpu_time_stats(&ms, &n);
    return ms;
  };
  const std::function<bool(std::int32_t)> is_stop =
      [&](std::int32_t t) { return tpl->is_stop_token(t); };
  genai::SamplerParams greedy;
  greedy.temperature = 0.0f;
  auto render = [&](const std::string& p) {
    std::vector<std::int32_t> ids;
    (void)tpl->render_reasoning_system_turn(&ids);
    tpl->render_user_turn(p, true, &ids);
    (void)tpl->render_generation_prompt(&ids);
    return ids;
  };
  // a warm-up: pipelines, scratch, the measured count's first rounds
  {
    auto ctx = lm->make_context();
    const std::vector<std::int32_t> ids = render(prompts[0]);
    const std::int32_t t = lm->prefill(ctx, ids);
    (void)lm->spec_generate(ctx, t, 64, greedy, is_stop, nullptr);
  }
  for (std::size_t pi = 0; pi < prompts.size(); ++pi) {
    const std::vector<std::int32_t> ids = render(prompts[pi]);
    // the plain decode
    std::vector<std::int32_t> want;
    double pf_s = 0.0, dec_s = 0.0, dec_gpu = 0.0;
    {
      auto ctx = lm->make_context();
      const auto a = std::chrono::steady_clock::now();
      std::int32_t t = lm->prefill(ctx, ids);
      const auto b = std::chrono::steady_clock::now();
      const double g0 = gpu_ms();
      while (t >= 0 && (int)want.size() < N && !tpl->is_stop_token(t)) {
        want.push_back(t);
        t = lm->next_token(ctx);
      }
      const auto c = std::chrono::steady_clock::now();
      dec_gpu = gpu_ms() - g0;
      pf_s = secs(a, b);
      dec_s = secs(b, c);
    }
    int ans = (int)want.size();
    for (std::size_t i = 0; i < want.size(); ++i) {
      if (want[i] == answer_id) {
        ans = (int)i;
        break;
      }
    }
    std::printf("[inkling2.code] prompt %zu: %zu tokens, prefill %.1f ms; "
                "plain %zu tokens (%d reasoning, %d answer) %.2f ms a token "
                "(%.1f tok/s), GPU busy %.2f ms a token\n", pi, ids.size(),
                pf_s * 1e3, want.size(), ans, (int)want.size() - ans,
                dec_s * 1e3 / std::max<std::size_t>(want.size(), 1),
                want.size() / dec_s,
                dec_gpu / std::max<std::size_t>(want.size(), 1));
    if (pi == 0 || std::getenv("VPIPE_INKLING2_CODE_PRINT") != nullptr) {
      const std::string text = tok.decode(
          std::span<const std::int32_t>(want.data(), want.size()));
      std::printf("[inkling2.code] text: <<<%s>>>\n", text.c_str());
    }
    for (int block : blocks) {
      auto ctx = lm->make_context();
      const std::int32_t first = lm->prefill(ctx, ids);
      std::vector<std::int32_t> got;
      // a round's tokens and the time since the previous round
      std::vector<std::pair<int, double>> rounds;
      auto last = std::chrono::steady_clock::now();
      const auto t0 = last;
      const double g0 = gpu_ms();
      const std::function<bool(std::span<const std::int32_t>)> on =
          [&](std::span<const std::int32_t> t) {
            const auto now = std::chrono::steady_clock::now();
            rounds.emplace_back((int)got.size(), secs(last, now));
            last = now;
            got.insert(got.end(), t.begin(), t.end());
            return true;
          };
      genai::SpecDecodeResult r;
      int produced = 0;
      bool hit = false;
      ASSERT_TRUE(lm->spec_generate(ctx, first, N, greedy, is_stop, on,
                                    &produced, &hit, ids, block, &r));
      const double all = secs(t0, std::chrono::steady_clock::now());
      const double gpu = gpu_ms() - g0;
      int same = 0;
      while (same < (int)std::min(got.size(), want.size()) &&
             got[(std::size_t)same] == want[(std::size_t)same]) {
        ++same;
      }
      // the rounds before the answer and in it (by a round's first token)
      double tr = 0.0, ta = 0.0;
      int nr = 0, na = 0, kr = 0, ka = 0;
      for (std::size_t i = 0; i < rounds.size(); ++i) {
        const int at = rounds[i].first;
        const int k = (i + 1 < rounds.size() ? rounds[i + 1].first
                                              : (int)got.size()) - at;
        if (at < ans) {
          tr += rounds[i].second;
          ++nr;
          kr += k;
        } else {
          ta += rounds[i].second;
          ++na;
          ka += k;
        }
      }
      std::printf("[inkling2.code]   dspark block %d: %d tokens in %ld "
                  "rounds (%.2f a round), %.1f tok/s, %.2f ms a round, GPU "
                  "busy %.2f ms a round; reasoning %.2f a round %.1f tok/s, "
                  "answer %.2f a round %.1f tok/s; the first %d the "
                  "plain's\n", block, produced, r.rounds,
                  r.rounds > 0 ? (double)produced / r.rounds : 0.0,
                  produced / all, all * 1e3 / std::max<long>(r.rounds, 1),
                  gpu / std::max<long>(r.rounds, 1),
                  nr > 0 ? (double)kr / nr : 0.0, tr > 0 ? kr / tr : 0.0,
                  na > 0 ? (double)ka / na : 0.0, ta > 0 ? ka / ta : 0.0,
                  same);
    }
  }
  // prefill over a real text's tokens
  if (const char* pf = std::getenv("VPIPE_INKLING2_CODE_PREFILL")) {
    std::ifstream in(pf);
    std::stringstream ss;
    ss << in.rdbuf();
    std::string text = ss.str();
    std::vector<std::int32_t> all = tok.encode(text);
    while (all.size() < 16384 && !all.empty()) {
      const std::size_t n = all.size();
      all.insert(all.end(), all.begin(), all.begin() + (long)n);
    }
    for (int n : {1024, 2048, 4096, 8192, 16384}) {
      if ((std::size_t)n > all.size()) { break; }
      const std::span<const std::int32_t> ids(all.data(), (std::size_t)n);
      double best = 1e9;
      for (int round = 0; round < 2; ++round) {
        auto ctx = lm->make_context();
        const double g0 = gpu_ms();
        const auto a = std::chrono::steady_clock::now();
        (void)lm->prefill(ctx, ids);
        const double s = secs(a, std::chrono::steady_clock::now());
        const double g = gpu_ms() - g0;
        best = std::min(best, s);
        std::printf("[inkling2.code] prefill %d tokens: %.0f ms (%.0f "
                    "tok/s), GPU busy %.0f ms\n", n, s * 1e3, n / s, g);
      }
      (void)best;
    }
  }
}

// ---- the routed experts' kernels (no model) --------------------------------
// Synthetic NVFP4 expert stacks at the model's widths (H 2304, I 1152):
// random codes, UE4M3 scales over a few octaves, a per-expert scale.

namespace {

struct InkExpertsBench {
  static constexpr int H = 2304, I = 1152, TK = 8;
  int E = 0;
  std::uint32_t ty_up = 40, ty_dn = 40;              // ggml types
  std::size_t gu_cw = 0, dn_cw = 0;                  // bytes an expert
  metal_compute::SharedBuffer gu, dn, gsc, dsc, tab;
  std::vector<std::uint8_t> h_gu, h_dn;              // host copies (small E)
  std::vector<float> h_gsc, h_dsc;
  std::uint64_t rs = 0x9e3779b97f4a7c15ull;
  std::uint64_t next() {
    rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17;
    return rs;
  }
  // a small positive half's bits: 2^-9 .. 2^-6 (a block scale)
  std::uint16_t small_half() {
    return (std::uint16_t)(((6 + next() % 4) << 10) | (next() & 0x3FF));
  }
  static std::size_t block_bytes(std::uint32_t t) {
    return t == 40 ? 36 : t == 8 ? 34 : t == 13 ? 176 : 0;
  }
  static int block_values(std::uint32_t t) {
    return t == 40 ? 64 : t == 8 ? 32 : 256;
  }
  void fill(std::uint32_t t, metal_compute::SharedBuffer& b, std::size_t n,
            bool keep, std::vector<std::uint8_t>* host) {
    auto* p = static_cast<std::uint8_t*>(b.contents());
    const std::size_t bb = block_bytes(t);
    for (std::size_t blk = 0; blk < n / bb; ++blk) {
      std::uint8_t* q = p + blk * bb;
      for (std::size_t j = 0; j < bb; ++j) { q[j] = (std::uint8_t)next(); }
      if (t == 40) {
        for (int s = 0; s < 4; ++s) {
          // UE4M3: exponent 4..9 (2^-3 .. 2^2), any mantissa
          const std::uint8_t e = (std::uint8_t)(4 + next() % 6);
          q[s] = (std::uint8_t)((e << 3) | (next() & 7));
        }
      } else {
        // Q8_0: d; Q5_K: d, dmin
        const std::uint16_t d = small_half();
        std::memcpy(q, &d, 2);
        if (t == 13) {
          const std::uint16_t m = small_half();
          std::memcpy(q + 2, &m, 2);
        }
      }
    }
    if (keep) { host->assign(p, p + n); }
  }
  bool init(metal_compute::MetalCompute* mc, int experts, bool keep,
            std::uint32_t up = 40, std::uint32_t dn_t = 40) {
    E = experts;
    ty_up = up;
    ty_dn = dn_t;
    gu_cw = (std::size_t)2 * I * (H / block_values(up)) * block_bytes(up);
    dn_cw = (std::size_t)H * (I / block_values(dn_t)) * block_bytes(dn_t);
    gu = mc->make_shared_buffer(gu_cw * E);
    dn = mc->make_shared_buffer(dn_cw * E);
    gsc = mc->make_shared_buffer((std::size_t)E * 4);
    dsc = mc->make_shared_buffer((std::size_t)E * 4);
    if (gu.empty() || dn.empty() || gsc.empty() || dsc.empty()) {
      return false;
    }
    fill(up, gu, gu_cw * E, keep, &h_gu);
    fill(dn_t, dn, dn_cw * E, keep, &h_dn);
    auto* g = static_cast<float*>(gsc.contents());
    auto* d = static_cast<float*>(dsc.contents());
    for (int e = 0; e < E; ++e) {
      g[e] = 0.5f + (float)(next() % 1000) / 1000.0f;
      d[e] = 0.5f + (float)(next() % 1000) / 1000.0f;
    }
    h_gsc.assign(g, g + E);
    h_dsc.assign(d, d + E);
    const std::vector<std::uint64_t> t =
        genai::ggml::gpu_iq_tables_native();
    tab = mc->make_shared_buffer(t.size() * 8);
    if (tab.empty()) { return false; }
    std::memcpy(tab.contents(), t.data(), t.size() * 8);
    return true;
  }
};

// An arm: the generic kernels ("gen" / "geno": lane sets of lpr_up and
// lpr_dn, the type pinned; "shipped" = "gen 32 32"), the NVFP4 ones a
// pair at a time ("nv": lane sets of `lpr` lanes, r rows a set), or
// either over the pairs in expert order ("geno", "nvo": the order
// ink_router_order writes, made on the host).
struct InkArm {
  std::string name;
  metal_compute::ComputeFunction up, dn;
  int kind = 0;                            // gen 0, nv 1, nvo 3, geno 4
  int lpr_up = 32, r_up = 2, lpr_dn = 32, r_dn = 2;
};

// The pairs in expert order, for an ordered arm (ink_router_order's rule,
// on the host).
struct InkGroups {
  metal_compute::SharedBuffer porder;
};

std::vector<std::int32_t>
ink_host_order_(const std::vector<std::int32_t>& eid)
{
  std::vector<std::int32_t> firsts, order;
  for (const std::int32_t e : eid) {
    if (std::find(firsts.begin(), firsts.end(), e) == firsts.end()) {
      firsts.push_back(e);
    }
  }
  for (const std::int32_t e : firsts) {
    for (std::size_t p = 0; p < eid.size(); ++p) {
      if (eid[p] == e) { order.push_back((std::int32_t)p); }
    }
  }
  return order;
}

void
ink_enc_up_(metal_compute::ComputeEncoder& enc, const InkArm& a,
            const InkExpertsBench& b, const metal_compute::SharedBuffer& x,
            const metal_compute::SharedBuffer& act,
            const metal_compute::SharedBuffer& eid, const InkGroups& g,
            int np)
{
  const int H = b.H, I = b.I, TK = b.TK, one = 1;
  const float gc = 4.0f, uc = 25.0f;
  const std::uint32_t ty = b.ty_up;
  const long cw = (long)b.gu_cw;
  enc.set_function(a.up);
  enc.set_buffer(0, b.gu);
  enc.set_buffer(1, b.tab);
  enc.set_buffer(2, x);
  enc.set_buffer(3, act);
  enc.set_buffer(4, eid);
  enc.set_buffer(5, b.gsc);
  enc.set_constant(6, H);
  enc.set_constant(7, I);
  enc.set_constant(8, TK);
  enc.set_constant(9, ty);
  enc.set_constant(10, cw);
  enc.set_constant(11, one);
  enc.set_constant(12, gc);
  enc.set_constant(13, uc);
  enc.set_constant(14, H);
  enc.set_buffer(15, g.porder);
  const int F = (32 / a.lpr_up) * a.r_up;
  const unsigned Y = (unsigned)(((I + 4 * F - 1) / (4 * F)) * 4);
  if (a.kind >= 3) {
    enc.dispatch({32u * (unsigned)np, Y, 1}, {32, 4, 1});
  } else {
    enc.dispatch({32, Y, (unsigned)np}, {32, 4, 1});
  }
}

void
ink_enc_dn_(metal_compute::ComputeEncoder& enc, const InkArm& a,
            const InkExpertsBench& b, const metal_compute::SharedBuffer& act,
            const metal_compute::SharedBuffer& part,
            const metal_compute::SharedBuffer& eid, const InkGroups& g,
            int np)
{
  const int H = b.H, I = b.I, one = 1;
  const std::uint32_t ty = b.ty_dn;
  const long cw = (long)b.dn_cw;
  enc.set_function(a.dn);
  enc.set_buffer(0, b.dn);
  enc.set_buffer(1, b.tab);
  enc.set_buffer(2, act);
  enc.set_buffer(3, part);
  enc.set_buffer(4, eid);
  enc.set_buffer(5, b.dsc);
  enc.set_constant(6, I);
  enc.set_constant(7, H);
  enc.set_constant(8, ty);
  enc.set_constant(9, cw);
  enc.set_constant(10, one);
  enc.set_buffer(11, g.porder);
  const int F = (32 / a.lpr_dn) * a.r_dn;
  const unsigned Y = (unsigned)(((H + 4 * F - 1) / (4 * F)) * 4);
  if (a.kind >= 3) {
    enc.dispatch({32u * (unsigned)np, Y, 1}, {32, 4, 1});
  } else {
    enc.dispatch({32, Y, (unsigned)np}, {32, 4, 1});
  }
}

// "shipped", "<gen|geno> <lpr_up> <lpr_dn>" or "<nv|nvo> <lpr_up> <r_up>
// <lpr_dn> <r_dn>" a spec; a generic arm's kernels pinned to the stacks'
// types.
std::vector<InkArm>
ink_arms_(metal_compute::MetalCompute* mc, const InkExpertsBench& b,
          const std::vector<std::string>& v)
{
  auto lib = mc->load_library("inkling2");
  std::vector<InkArm> arms;
  auto suf = [](int lpr) {
    return lpr == 32 ? std::string() : "_l" + std::to_string(lpr);
  };
  for (const std::string& spec : v) {
    InkArm a;
    std::istringstream is(spec);
    std::string k;
    is >> k;
    a.name = spec;
    if (k == "shipped" || k == "gen" || k == "geno") {
      a.kind = k == "geno" ? 4 : 0;
      if (k != "shipped") { is >> a.lpr_up >> a.lpr_dn; }
      const std::string o = a.kind == 4 ? "_ord" : "";
      metal_compute::FunctionConstants fu, fd;
      fu.set_uint(0, b.ty_up);
      fd.set_uint(0, b.ty_dn);
      a.up = lib.function("ink_gather_situ" + suf(a.lpr_up) + o, fu);
      a.dn = lib.function("ink_gather_down" + suf(a.lpr_dn) + o, fd);
      arms.push_back(std::move(a));
      continue;
    }
    a.kind = k == "nvo" ? 3 : 1;
    is >> a.lpr_up >> a.r_up >> a.lpr_dn >> a.r_dn;
    const std::string m = a.kind == 3 ? "_ord" : "";
    a.up = lib.function("ink_gather_situ_nv_l" + std::to_string(a.lpr_up) +
                        "_r" + std::to_string(a.r_up) + m);
    a.dn = lib.function("ink_gather_down_nv_l" + std::to_string(a.lpr_dn) +
                        "_r" + std::to_string(a.r_dn) + m);
    arms.push_back(std::move(a));
  }
  return arms;
}

double
ink_rel_(const float* a, const float* b, std::size_t n)
{
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double d = (double)a[i] - (double)b[i];
    num += d * d;
    den += (double)b[i] * (double)b[i];
  }
  return std::sqrt(num / std::max(den, 1e-30));
}

// M rows' picks: each row's TK distinct, a quarter of a later row's taken
// from the rows before it (as a verify's rows share experts).
std::vector<std::int32_t>
ink_picks_(InkExpertsBench& b, int M, int E)
{
  std::vector<std::int32_t> all;
  for (int m = 0; m < M; ++m) {
    std::vector<std::int32_t> row;
    while ((int)row.size() < InkExpertsBench::TK) {
      std::int32_t c = (std::int32_t)(b.next() % (std::uint64_t)E);
      if (m > 0 && (b.next() & 3) == 0) {
        c = all[(std::size_t)(b.next() % all.size())];
      }
      if (std::find(row.begin(), row.end(), c) == row.end()) {
        row.push_back(c);
      }
    }
    all.insert(all.end(), row.begin(), row.end());
  }
  return all;
}

}  // namespace

namespace {

// The arms over stacks of types (up, dn) against a CPU restatement
// (ggml's decode, f64 sums), 1 / 3 / 8 rows; the expert-ordered arms'
// pairs BIT-IDENTICAL to the pair-at-a-time kernels' at the same lane sets
// (what a decode row and a verify row each run).
// The count of failed checks (each printed).
#define INK_CHECK(c)                                                         \
  do {                                                                       \
    if (!(c)) {                                                              \
      std::printf("[inkling2_kernels] FAILED: %s (line %d)\n", #c,          \
                  __LINE__);                                                 \
      ++fails;                                                               \
    }                                                                        \
  } while (0)
#define INK_REQUIRE(c)                                                       \
  do {                                                                       \
    INK_CHECK(c);                                                            \
    if (!(c)) { return fails; }                                              \
  } while (0)

int
ink_check_gathers_(std::uint32_t up, std::uint32_t dn,
                   const std::vector<std::string>& specs)
{
  int fails = 0;
  Session sess;
  auto* mc = sess.services()->metal_compute();
  if (mc == nullptr || !mc->valid()) { return 0; }
  constexpr int E = 12;
  InkExpertsBench b;
  INK_REQUIRE(b.init(mc, E, true, up, dn));
  constexpr int H = InkExpertsBench::H, I = InkExpertsBench::I;
  constexpr int TK = InkExpertsBench::TK;
  const std::vector<InkArm> arms = ink_arms_(mc, b, specs);
  for (const InkArm& a : arms) { INK_REQUIRE(a.up.valid() && a.dn.valid()); }
  // the CPU: every expert's rows decoded once
  std::vector<float> wgu((std::size_t)E * 2 * I * H),
      wdn((std::size_t)E * H * I);
  INK_REQUIRE(genai::ggml::decode(up, b.h_gu.data(),
                                  (std::int64_t)wgu.size(), wgu.data()));
  INK_REQUIRE(genai::ggml::decode(dn, b.h_dn.data(),
                                  (std::int64_t)wdn.size(), wdn.data()));
  auto st = mc->make_command_stream();
  for (const int M : {1, 3, 8}) {
    const int np = M * TK;
    auto x = mc->make_shared_buffer((std::size_t)M * H * 2);
    auto eid = mc->make_shared_buffer((std::size_t)np * 4);
    auto act = mc->make_shared_buffer((std::size_t)np * I * 2);
    auto part = mc->make_shared_buffer((std::size_t)np * H * 4);
    InkGroups grp;
    grp.porder = mc->make_shared_buffer((std::size_t)np * 4);
    auto* xh = static_cast<_Float16*>(x.contents());
    std::vector<float> xf((std::size_t)M * H);
    for (int i = 0; i < M * H; ++i) {
      xh[i] = (_Float16)((float)((int)(b.next() % 2001) - 1000) / 1000.0f);
      xf[(std::size_t)i] = (float)xh[i];
    }
    const std::vector<std::int32_t> picks = ink_picks_(b, M, E);
    std::memcpy(eid.contents(), picks.data(), (std::size_t)np * 4);
    const std::vector<std::int32_t> ord = ink_host_order_(picks);
    std::memcpy(grp.porder.contents(), ord.data(), (std::size_t)np * 4);
    std::vector<float> ref_act((std::size_t)np * I),
        ref_part((std::size_t)np * H);
    auto situ = [](double g, double u) {
      const double gc = 4.0, uc = 25.0;
      return gc * std::tanh(g / gc) / (1.0 + std::exp(-g)) * uc *
             std::tanh(u / uc);
    };
    for (int p = 0; p < np; ++p) {
      const int e = picks[(std::size_t)p];
      const float* xr = xf.data() + (std::size_t)(p / TK) * H;
      for (int f = 0; f < I; ++f) {
        const float* wg = wgu.data() + ((std::size_t)e * 2 * I + f) * H;
        const float* wu = wg + (std::size_t)I * H;
        double g = 0.0, u = 0.0;
        for (int k = 0; k < H; ++k) {
          g += (double)wg[k] * xr[k];
          u += (double)wu[k] * xr[k];
        }
        g *= b.h_gsc[(std::size_t)e];
        u *= b.h_gsc[(std::size_t)e];
        ref_act[(std::size_t)p * I + f] = (float)(_Float16)situ(g, u);
      }
    }
    for (int p = 0; p < np; ++p) {
      const int e = picks[(std::size_t)p];
      const float* ar = ref_act.data() + (std::size_t)p * I;
      for (int o = 0; o < H; ++o) {
        const float* w = wdn.data() + ((std::size_t)e * H + o) * I;
        double s = 0.0;
        for (int k = 0; k < I; ++k) { s += (double)w[k] * ar[k]; }
        ref_part[(std::size_t)p * H + o] =
            (float)(s * b.h_dsc[(std::size_t)e]);
      }
    }
    // each arm's act and part (the down launch over the CPU's act, so a
    // launch is held to its own reference)
    std::vector<std::vector<std::uint16_t>> acts;
    std::vector<std::vector<float>> parts;
    for (const InkArm& a : arms) {
      std::memset(act.contents(), 0xFF, (std::size_t)np * I * 2);
      {
        auto enc = st.begin_compute();
        ink_enc_up_(enc, a, b, x, act, eid, grp, np);
      }
      INK_REQUIRE(st.commit().wait_ok());
      const auto* ah = static_cast<const std::uint16_t*>(act.contents());
      acts.emplace_back(ah, ah + (std::size_t)np * I);
      std::vector<float> got_act((std::size_t)np * I);
      for (std::size_t i = 0; i < got_act.size(); ++i) {
        got_act[i] = (float)((const _Float16*)ah)[i];
      }
      auto* aw = static_cast<_Float16*>(act.contents());
      for (std::size_t i = 0; i < ref_act.size(); ++i) {
        aw[i] = (_Float16)ref_act[i];
      }
      std::memset(part.contents(), 0xFF, (std::size_t)np * H * 4);
      {
        auto enc = st.begin_compute();
        ink_enc_dn_(enc, a, b, act, part, eid, grp, np);
      }
      INK_REQUIRE(st.commit().wait_ok());
      const auto* pp = static_cast<const float*>(part.contents());
      parts.emplace_back(pp, pp + (std::size_t)np * H);
      const double ra = ink_rel_(got_act.data(), ref_act.data(),
                                 ref_act.size());
      const double rp = ink_rel_(pp, ref_part.data(), ref_part.size());
      std::printf("[inkling2_kernels] %-18s M=%d: act %.2e, down %.2e\n",
                  a.name.c_str(), M, ra, rp);
      INK_CHECK(ra < 1e-3 && rp < 1e-5);
    }
    // expert order against pair-at-a-time at the same lane sets
    for (std::size_t i = 0; i < arms.size(); ++i) {
      const InkArm& g = arms[i];
      if (g.kind < 3 || acts[i].empty()) { continue; }
      for (std::size_t j = 0; j < arms.size(); ++j) {
        const InkArm& q = arms[j];
        if (q.kind != (g.kind == 3 ? 1 : 0)) { continue; }
        if (q.lpr_up == g.lpr_up) {
          const bool same = acts[i] == acts[j];
          std::printf("[inkling2_kernels] %s act == %s's: %s\n",
                      g.name.c_str(), q.name.c_str(), same ? "yes" : "NO");
          INK_CHECK(same);
        }
        if (q.lpr_dn == g.lpr_dn) {
          const bool same = std::memcmp(parts[i].data(), parts[j].data(),
                                        parts[i].size() * 4) == 0;
          std::printf("[inkling2_kernels] %s down == %s's: %s\n",
                      g.name.c_str(), q.name.c_str(), same ? "yes" : "NO");
          INK_CHECK(same);
        }
      }
    }
  }
  return fails;
}

#undef INK_CHECK
#undef INK_REQUIRE

}  // namespace

TEST(inkling2_kernels, nvfp4_gathers_match_the_cpu)
{
  EXPECT_TRUE(ink_check_gathers_(40, 40,
                                 {"shipped", "nv 16 1 8 1", "nv 32 1 32 2",
                                  "nv 8 2 16 2", "nvo 32 1 32 2",
                                  "nvo 16 2 8 2", "nvo 8 1 16 1"}) == 0);
}

// The Q4_K_M file's last four layers: Q5_K gate|up, Q8_0 down.
TEST(inkling2_kernels, generic_gathers_match_the_cpu)
{
  EXPECT_TRUE(ink_check_gathers_(13, 8,
                                 {"shipped", "gen 8 4", "gen 16 8",
                                  "geno 32 32", "geno 8 4", "geno 16 8",
                                  "geno 8 32"}) == 0);
}

// ink_router_order (a few rows in one threadgroup) against ink_router (a
// threadgroup a row): the same picks and weights to the bit, and its pair
// order the host's rule. Logits drawn from a few levels, so selection ties
// (broken to the lower index) occur.
TEST(inkling2_kernels, the_few_row_router_orders_its_pairs)
{
  Session sess;
  auto* mc = sess.services()->metal_compute();
  if (mc == nullptr || !mc->valid()) { return; }
  auto lib = mc->load_library("inkling2");
  auto f1 = lib.function("ink_router"), f8 = lib.function("ink_router_order");
  ASSERT_TRUE(f1.valid() && f8.valid());
  if (!f1.valid() || !f8.valid()) { return; }
  constexpr int E = 256, K = 8;
  const float scale = 2.5f;
  InkExpertsBench rng;
  auto st = mc->make_command_stream();
  for (const int M : {1, 2, 3, 5, 8}) {
    auto lg = mc->make_shared_buffer((std::size_t)M * E * 4);
    auto bias = mc->make_shared_buffer((std::size_t)E * 4);
    auto* lp = static_cast<float*>(lg.contents());
    auto* bp = static_cast<float*>(bias.contents());
    for (int i = 0; i < M * E; ++i) {
      lp[i] = (float)((int)(rng.next() % 9) - 4) * 0.5f;
    }
    for (int e = 0; e < E; ++e) { bp[e] = (float)(rng.next() % 3) * 0.1f; }
    metal_compute::SharedBuffer idx[2], wt[2];
    for (int a = 0; a < 2; ++a) {
      idx[a] = mc->make_shared_buffer((std::size_t)M * K * 4);
      wt[a] = mc->make_shared_buffer((std::size_t)M * K * 4);
    }
    auto po = mc->make_shared_buffer((std::size_t)64 * 4);
    {
      auto enc = st.begin_compute();
      for (int a = 0; a < 2; ++a) {
        enc.set_function(a == 0 ? f1 : f8);
        enc.set_buffer(0, lg);
        enc.set_buffer(1, bias);
        enc.set_buffer(2, idx[a]);
        enc.set_buffer(3, wt[a]);
        enc.set_constant(4, E);
        enc.set_constant(5, K);
        enc.set_constant(6, scale);
        if (a == 0) {
          enc.dispatch({128u * (unsigned)M, 1, 1}, {128, 1, 1});
        } else {
          enc.set_buffer(7, po);
          enc.dispatch({128u * (unsigned)M, 1, 1},
                       {128u * (unsigned)M, 1, 1});
        }
      }
    }
    ASSERT_TRUE(st.commit().wait_ok());
    const bool same_idx = std::memcmp(idx[0].contents(), idx[1].contents(),
                                      (std::size_t)M * K * 4) == 0;
    const bool same_wt = std::memcmp(wt[0].contents(), wt[1].contents(),
                                     (std::size_t)M * K * 4) == 0;
    const auto* ip = static_cast<const std::int32_t*>(idx[1].contents());
    const std::vector<std::int32_t> picks(ip, ip + M * K);
    const std::vector<std::int32_t> want = ink_host_order_(picks);
    const bool same_order =
        std::memcmp(po.contents(), want.data(), want.size() * 4) == 0;
    std::set<std::int32_t> distinct(picks.begin(), picks.end());
    std::printf("[inkling2_kernels] router, %d rows (%zu experts): picks %s, "
                "weights %s, order %s\n", M, distinct.size(),
                same_idx ? "equal" : "DIFFER", same_wt ? "equal" : "DIFFER",
                same_order ? "the host's" : "NOT the host's");
    EXPECT_TRUE(same_idx && same_wt && same_order);
  }
}

// VPIPE_INKLING2_EXPERT_BENCH=1 (with VPIPE_MC_CMDBUF_SPLIT=0): the arms
// over 44 visits (a token's NVFP4 layers, as a stand-in), 256 experts, random
// picks a visit, 1 / 2 / 4 / 8 rows; GB/s of the DISTINCT experts' bytes
// (what a launch must read). VPIPE_INKLING2_EXPERT_ARMS: arm specs, ';'
// apart (ink_arms_).
// A prefill piece's attention on the matrix cores (ink_attn_nax) against
// ink_attn over the same paged K / V, relative bias table and sinks:
// shuffled pages, a context before the piece, full and sliding windows,
// row counts off the 16-row tile. Needs matrix cores (else a skip).
TEST(inkling2_kernels, prefill_attention_on_matrix_cores_is_ink_attn)
{
  Session sess;
  auto* mc = sess.services()->metal_compute();
  if (mc == nullptr || !mc->valid() || !mc->supports_matrix_cores()) {
    std::printf("[inkling2_kernels] no matrix cores: skipped\n");
    return;
  }
  auto lib = mc->load_library("inkling2");
  auto nax = mc->load_library("inkling2_nax");
  auto fa = lib.function("ink_attn");
  auto fn = nax.function("ink_attn_nax");
  ASSERT_TRUE(fa.valid() && fn.valid());
  if (!fa.valid() || !fn.valid()) { return; }
  constexpr int nh = 24, nkv = 8, D = 128, PT = 256, ext = 1024;
  std::mt19937 rng(11);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  auto stream = mc->make_command_stream();
  struct Case { int p0, rows, window; };
  for (const Case cs : {Case{0, 21, 0}, Case{0, 40, 0}, Case{300, 100, 64},
                        Case{37, 16, 0}, Case{1500, 1024, 1024},
                        Case{0, 1024, 1024}}) {
    const int keys = cs.p0 + cs.rows;
    const int np = (keys + PT - 1) / PT;
    const long pstride = (long)PT * nkv * D;
    std::vector<int> order(np);
    for (int i = 0; i < np; ++i) { order[i] = i; }
    std::shuffle(order.begin(), order.end(), rng);
    auto kp = mc->make_shared_buffer((std::size_t)np * pstride * 2);
    auto vp = mc->make_shared_buffer((std::size_t)np * pstride * 2);
    for (auto* b : {&kp, &vp}) {
      auto* p = static_cast<_Float16*>(b->contents());
      for (long i = 0; i < np * pstride; ++i) {
        p[i] = (_Float16)(nd(rng) * 0.5f);
      }
    }
    auto pgt = mc->make_shared_buffer((std::size_t)np * 3 * 4);
    {
      auto* p = static_cast<std::int32_t*>(pgt.contents());
      for (int i = 0; i < np; ++i) {
        p[i * 3] = order[i];
        p[i * 3 + 1] = std::min(PT, keys - i * PT);
        p[i * 3 + 2] = i * PT;
      }
    }
    auto ri = mc->make_shared_buffer((std::size_t)cs.rows * 32);
    {
      auto* p = static_cast<std::int32_t*>(ri.contents());
      for (int r = 0; r < cs.rows; ++r) {
        const int pos = cs.p0 + r;
        std::int32_t* e = p + (std::size_t)r * 8;
        e[0] = 0;
        e[1] = np;
        e[2] = pos;
        e[3] = cs.window > 0 ? std::max(0, pos - cs.window + 1) : 0;
        e[4] = keys;
        e[5] = 1;
        e[6] = e[7] = 0;
      }
    }
    auto qa = mc->make_shared_buffer((std::size_t)cs.rows * nh * D * 2);
    {
      auto* p = static_cast<_Float16*>(qa.contents());
      for (long i = 0; i < (long)cs.rows * nh * D; ++i) {
        p[i] = (_Float16)(nd(rng) * 0.3f);
      }
    }
    auto tab = mc->make_shared_buffer((std::size_t)cs.rows * nh * ext * 4);
    {
      auto* p = static_cast<float*>(tab.contents());
      for (long i = 0; i < (long)cs.rows * nh * ext; ++i) {
        p[i] = nd(rng) * 0.5f;
      }
    }
    auto sk = mc->make_shared_buffer((std::size_t)cs.rows * nh * 2);
    {
      auto* p = static_cast<_Float16*>(sk.contents());
      for (int i = 0; i < cs.rows * nh; ++i) { p[i] = (_Float16)nd(rng); }
    }
    auto oa = mc->make_shared_buffer((std::size_t)cs.rows * nh * D * 2);
    auto on = mc->make_shared_buffer((std::size_t)cs.rows * nh * D * 2);
    auto part = mc->make_shared_buffer(64);
    {
      auto enc = stream.begin_compute();
      const int nsplit = 1;
      enc.set_function(fa);
      enc.set_buffer(0, qa);
      enc.set_buffer(1, kp);
      enc.set_buffer(2, vp);
      enc.set_buffer(3, pgt);
      enc.set_buffer(4, ri);
      enc.set_buffer(5, tab);
      enc.set_buffer(6, sk);
      enc.set_buffer(7, oa);
      enc.set_buffer(8, part);
      enc.set_constant(9, nh);
      enc.set_constant(10, nkv);
      enc.set_constant(11, ext);
      enc.set_constant(12, PT);
      enc.set_constant(13, pstride);
      enc.set_constant(15, nsplit);
      enc.set_constant(16, nh);
      enc.dispatch({(unsigned)(nkv * 128), (unsigned)cs.rows, 1},
                   {128, 1, 1});
      enc.set_function(fn);
      enc.set_buffer(0, qa);
      enc.set_buffer(1, kp);
      enc.set_buffer(2, vp);
      enc.set_buffer(3, pgt);
      enc.set_buffer(4, ri);
      enc.set_buffer(5, tab);
      enc.set_buffer(6, sk);
      enc.set_buffer(7, on);
      enc.set_constant(8, nh);
      enc.set_constant(9, nkv);
      enc.set_constant(10, ext);
      enc.set_constant(11, PT);
      enc.set_constant(12, pstride);
      enc.set_constant(13, nh);
      enc.set_constant(14, cs.rows);
      enc.dispatch({(unsigned)(nh / 4 * 128), (unsigned)((cs.rows + 15) / 16),
                    1}, {128, 1, 1});
      enc.end();
      ASSERT_TRUE(stream.commit().wait_ok(nullptr));
    }
    const auto* a = static_cast<const _Float16*>(oa.contents());
    const auto* b = static_cast<const _Float16*>(on.contents());
    double worst = 0.0;
    int worst_row = -1;
    std::vector<double> d;
    for (int r = 0; r < cs.rows; ++r) {
      double num = 0.0, den = 0.0;
      for (int i = 0; i < nh * D; ++i) {
        const double x = (double)a[(std::size_t)r * nh * D + i];
        const double y = (double)b[(std::size_t)r * nh * D + i];
        num += (x - y) * (x - y);
        den += x * x;
      }
      d.push_back(std::sqrt(num / std::max(den, 1e-30)));
      if (d.back() > worst) {
        worst = d.back();
        worst_row = r;
      }
    }
    std::printf("[inkling2_kernels] attention p0 %d rows %d window %d: "
                "rel-L2 median %.2e worst %.2e (row %d)\n", cs.p0, cs.rows,
                cs.window, median_(d), worst, worst_row);
    EXPECT_TRUE(worst < 5e-3);
  }
}

// A decode's row kernels in a chain (one command buffer, as a forward
// runs them): GPU us a dispatch. VPIPE_INKLING2_ROW_BENCH=1 (+
// VPIPE_MC_CMDBUF_SPLIT=0).
TEST(inkling2_kernels, row_kernel_bench)
{
  if (std::getenv("VPIPE_INKLING2_ROW_BENCH") == nullptr) { return; }
  const char* split = std::getenv("VPIPE_MC_CMDBUF_SPLIT");
  if (split == nullptr || std::atoi(split) != 0) {
    std::printf("[inkling2_kernels] set VPIPE_MC_CMDBUF_SPLIT=0\n");
    return;
  }
  Session sess;
  auto* mc = sess.services()->metal_compute();
  if (mc == nullptr || !mc->valid()) { return; }
  auto lib = mc->load_library("inkling2");
  auto fmix = lib.function("ink_mix");
  auto frms = lib.function("ink_rms");
  auto fcopy = lib.function("ink_copy_f32");
  ASSERT_TRUE(fmix.valid() && frms.valid() && fcopy.valid());
  constexpr int H = 2304;
  const unsigned rt = 576;
  std::vector<metal_compute::SharedBuffer> st;
  std::mt19937 rng(3);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  auto fill = [&](metal_compute::SharedBuffer& b, std::size_t n) {
    b = mc->make_shared_buffer(n * 4);
    auto* p = static_cast<float*>(b.contents());
    for (std::size_t i = 0; i < n; ++i) { p[i] = nd(rng); }
  };
  for (int i = 0; i < 6; ++i) {
    st.emplace_back();
    fill(st.back(), H);
  }
  metal_compute::SharedBuffer q, out, w, y;
  fill(q, 4 * H);
  fill(out, 4 * H);
  fill(w, H);
  y = mc->make_shared_buffer(H * 2);
  auto stream = mc->make_command_stream();
  constexpr int kReps = 200;
  auto run = [&](const char* name, auto&& one) {
    for (int round = 0; round < 2; ++round) {
      auto enc = stream.begin_compute();
      for (int i = 0; i < kReps; ++i) { one(enc); }
      enc.end();
      auto f = stream.commit();
      f.wait_ok(nullptr);
      if (round == 1) {
        std::printf("[inkling2_kernels] %s: %.2f us a dispatch\n", name,
                    f.gpu_times().gpu_s * 1e6 / kReps);
      }
    }
  };
  run("ink_copy_f32 (2304)", [&](metal_compute::ComputeEncoder& e) {
    e.set_function(fcopy);
    e.set_buffer(0, st[0]);
    e.set_buffer(1, out);
    e.set_constant(2, H);
    e.dispatch({(unsigned)H, 1, 1}, {256, 1, 1});
  });
  run("ink_rms", [&](metal_compute::ComputeEncoder& e) {
    const float eps = 1e-6f;
    const int one = 1;
    e.set_function(frms);
    e.set_buffer(0, st[0]);
    e.set_buffer(1, w);
    e.set_buffer(2, y);
    e.set_constant(3, H);
    e.set_constant(4, H);
    e.set_constant(5, H);
    e.set_constant(6, eps);
    e.set_constant(7, one);
    e.dispatch({rt, 1, 1}, {rt, 1, 1});
  });
  for (const auto& [n, nq] : std::vector<std::pair<int, int>>{
           {2, 1}, {5, 1}, {5, 3}, {2, 4}}) {
    char name[64];
    std::snprintf(name, sizeof name, "ink_mix n %d nq %d", n, nq);
    run(name, [&](metal_compute::ComputeEncoder& e) {
      e.set_function(fmix);
      for (int i = 0; i < 6; ++i) { e.set_buffer((unsigned)i, st[i]); }
      e.set_buffer(6, q);
      e.set_buffer(7, out);
      e.set_constant(8, n);
      e.set_constant(9, nq);
      e.set_constant(10, H);
      e.set_constant(11, 4 * H);
      e.dispatch({rt, 1, 1}, {rt, 1, 1});
    });
  }
}

TEST(inkling2_kernels, expert_bench)
{
  const char* env = std::getenv("VPIPE_INKLING2_EXPERT_BENCH");
  if (env == nullptr) { return; }
  const char* split = std::getenv("VPIPE_MC_CMDBUF_SPLIT");
  if (split == nullptr || std::atoi(split) != 0) {
    std::printf("[inkling2_kernels] set VPIPE_MC_CMDBUF_SPLIT=0\n");
    return;
  }
  Session sess;
  auto* mc = sess.services()->metal_compute();
  if (mc == nullptr || !mc->valid()) { return; }
  // VPIPE_INKLING2_EXPERT_TYPES="<up>,<down>" (ggml types; 40,40
  // default, 13,8 the Q4_K_M file's last layers)
  std::uint32_t tu = 40, td = 40;
  if (const char* ty = std::getenv("VPIPE_INKLING2_EXPERT_TYPES")) {
    std::sscanf(ty, "%u,%u", &tu, &td);
  }
  InkExpertsBench b;
  ASSERT_TRUE(b.init(mc, 256, false, tu, td));
  constexpr int H = InkExpertsBench::H, I = InkExpertsBench::I;
  constexpr int TK = InkExpertsBench::TK, V = 44;
  std::vector<std::string> specs = {"shipped", "nv 32 1 32 2",
                                    "nvo 32 1 32 2"};
  if (const char* a = std::getenv("VPIPE_INKLING2_EXPERT_ARMS")) {
    specs.clear();
    std::string s = a, cur;
    for (char c : s + ";") {
      if (c == ';') {
        if (!cur.empty()) { specs.push_back(cur); }
        cur.clear();
      } else {
        cur += c;
      }
    }
  }
  const std::vector<InkArm> arms = ink_arms_(mc, b, specs);
  for (const InkArm& a : arms) {
    ASSERT_TRUE(a.up.valid() && a.dn.valid());
    if (!a.up.valid() || !a.dn.valid()) { return; }
  }
  auto st = mc->make_command_stream();
  for (const int M : {1, 2, 4, 5, 8}) {
    const int np = M * TK;
    std::vector<metal_compute::SharedBuffer> eids(V);
    std::vector<InkGroups> grps(V);
    double distinct = 0.0;
    for (int v = 0; v < V; ++v) {
      eids[(std::size_t)v] = mc->make_shared_buffer((std::size_t)np * 4);
      grps[(std::size_t)v].porder =
          mc->make_shared_buffer((std::size_t)np * 4);
      std::vector<std::int32_t> all = ink_picks_(b, M, 256);
      std::memcpy(eids[(std::size_t)v].contents(), all.data(),
                  (std::size_t)np * 4);
      const std::vector<std::int32_t> ord = ink_host_order_(all);
      std::memcpy(grps[(std::size_t)v].porder.contents(), ord.data(),
                  (std::size_t)np * 4);
      std::sort(all.begin(), all.end());
      distinct += (double)(std::unique(all.begin(), all.end()) -
                           all.begin()) / V;
    }
    auto x = mc->make_shared_buffer((std::size_t)M * H * 2);
    auto act = mc->make_shared_buffer((std::size_t)np * I * 2);
    auto part = mc->make_shared_buffer((std::size_t)np * H * 4);
    auto* xh = static_cast<_Float16*>(x.contents());
    for (int i = 0; i < M * H; ++i) {
      xh[i] = (_Float16)((float)((int)(b.next() % 2001) - 1000) / 1000.0f);
    }
    std::memset(act.contents(), 0, (std::size_t)np * I * 2);
    auto run = [&](const InkArm& a, int what) {
      {
        auto enc = st.begin_compute();
        for (int v = 0; v < V; ++v) {
          const auto& e = eids[(std::size_t)v];
          const InkGroups& g = grps[(std::size_t)v];
          if (what != 2) { ink_enc_up_(enc, a, b, x, act, e, g, np); }
          if (what != 1) { ink_enc_dn_(enc, a, b, act, part, e, g, np); }
        }
      }
      auto f = st.commit();
      (void)f.wait_ok();
      return f.gpu_times().gpu_s * 1e3;
    };
    for (const InkArm& a : arms) { (void)run(a, 0); }
    const double gub = distinct * (double)b.gu_cw * V;
    const double dnb = distinct * (double)b.dn_cw * V;
    for (const InkArm& a : arms) {
      double best[3] = {1e30, 1e30, 1e30};
      for (int rep = 0; rep < 4; ++rep) {
        for (int w = 0; w < 3; ++w) { best[w] = std::min(best[w], run(a, w)); }
      }
      std::printf("[inkling2_kernels] %-18s M=%d (%.1f experts): %.2f ms "
                  "| gate|up %.2f ms %.0f GB/s | down %.2f ms %.0f GB/s\n",
                  a.name.c_str(), M, distinct, best[0], best[1],
                  gub / best[1] / 1e6, best[2], dnb / best[2] / 1e6);
    }
  }
}
