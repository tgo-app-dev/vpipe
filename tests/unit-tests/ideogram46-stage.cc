// Ideogram 4.6 through the stages: diffusion-conditioner's `ideogram46`
// family against the reference's text encode (tools/
// dump_ideogram46_golden.py `text`: the pipeline's _tokenize /
// _get_qwen3_vl_embeddings / _encode_text restated over the encoder's own
// decoder layers, fp32 the truth, its bf16 run the bar).
//
// Env:
//   VPIPE_IDEOGRAM46_GOLDEN        the dumper's --out root (text-caption/,
//                                  text-edit/ under it)
//   VPIPE_IDEOGRAM46_TEXT_ENCODER  the Qwen3-VL-8B text_encoder/ the
//                                  goldens were dumped from
//   VPIPE_IDEOGRAM46_TOKENIZER     the directory holding its tokenizer.json
// The test builds a root of its own around them -- a transformer/
// config.json naming the Ideogram 4.6 class, the encoder and tokenizer
// linked in -- since the conditioner reads its family off the class.

#include "minitest.h"

#include "apple-silicon/tensor-beat.h"
#include "common/beat-payload-intf.h"
#include "common/flex-data.h"
#include "common/job.h"
#include "common/session.h"
#include "generative-models/ideogram46/ideogram46-layout.h"
#include "pipeline/pipeline-runtime.h"
#include "pipeline/pipeline.h"
#include "pipeline/runtime-context.h"
#include "pipeline/typed-stage.h"
#include "stages/diffusion-conditioner-stage.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

using namespace vpipe;

namespace {

namespace fs = std::filesystem;

std::string
env_(const char* k)
{
  const char* v = std::getenv(k);
  return (v == nullptr || *v == '\0') ? std::string() : std::string(v);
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

std::vector<float>
read_f32_(const fs::path& p)
{
  std::vector<float> v;
  std::ifstream in(p, std::ios::binary);
  if (!in) { return v; }
  in.seekg(0, std::ios::end);
  const std::streamoff n = in.tellg();
  in.seekg(0, std::ios::beg);
  v.resize((std::size_t)n / 4);
  in.read(reinterpret_cast<char*>(v.data()), n);
  return v;
}

double
rel_l2_(const float* got, const float* want, std::size_t n,
        std::size_t stride = 1)
{
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double e = (double)got[i * stride] - (double)want[i * stride];
    num += e * e;
    den += (double)want[i * stride] * (double)want[i * stride];
  }
  return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

float
bf2f_(std::uint16_t h)
{
  const std::uint32_t u = (std::uint32_t)h << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

class SourceText : public TypedStage<SourceText> {
public:
  static constexpr const char* kTypeName = "ut-source-text-ideogram46";
  SourceText(const SessionContextIntf* s, std::string id,
             std::vector<InEdge> ip, FlexData c)
    : TypedStage(s, std::move(id), std::move(ip), std::move(c))
  { allocate_oports(1); }
  std::vector<std::string> prompts;
  std::size_t next = 0;
  Job
  process(RuntimeContext& ctx) override
  {
    if (next < prompts.size()) {
      co_await ctx.write(0, std::make_unique<FlexDataPayload>(
                                FlexData::make_string(prompts[next++])));
      co_return;
    }
    ctx.signal_done();
    co_return;
  }
};

// One U8 [3, H, W] grey picture, then the end: the conditioner only
// counts an Ideogram edit's pictures.
class SourcePicture : public TypedStage<SourcePicture> {
public:
  static constexpr const char* kTypeName = "ut-source-picture-ideogram46";
  SourcePicture(const SessionContextIntf* s, std::string id,
                std::vector<InEdge> ip, FlexData c)
    : TypedStage(s, std::move(id), std::move(ip), std::move(c))
  { allocate_oports(1); }
  bool done = false;
  Job
  process(RuntimeContext& ctx) override
  {
    if (!done) {
      done = true;
      constexpr int H = 64, W = 96;
      auto tb = std::make_unique<TensorBeatPayload>();
      tb->dtype = TensorBeat::DType::U8;
      tb->shape = {3, H, W};
      tb->resize_contiguous((std::size_t)3 * H * W);
      std::memset(tb->as_u8(), 128, (std::size_t)3 * H * W);
      co_await ctx.write(0, std::move(tb));
    }
    ctx.signal_done();
    co_return;
  }
};

class SinkCapture : public TypedStage<SinkCapture> {
public:
  static constexpr const char* kTypeName = "ut-sink-capture-ideogram46";
  using TypedStage::TypedStage;
  std::vector<std::unique_ptr<BeatPayloadIntf>> captured;
  Job
  process(RuntimeContext& ctx) override
  {
    auto p = co_await ctx.read(0);
    if (!p) { ctx.signal_done(); co_return; }
    captured.push_back(std::move(p));
  }
};

// A root the conditioner reads as Ideogram 4.6: its transformer's class,
// the encoder and its tokenizer linked in. Empty when the env is unset.
std::string
make_root_()
{
  const std::string enc = env_("VPIPE_IDEOGRAM46_TEXT_ENCODER");
  const std::string tok = env_("VPIPE_IDEOGRAM46_TOKENIZER");
  if (enc.empty() || tok.empty()) { return {}; }
  const fs::path root = fs::temp_directory_path() /
                        ("ideogram46-root-" + std::to_string(::getpid()));
  std::error_code ec;
  fs::remove_all(root, ec);
  fs::create_directories(root / "transformer", ec);
  {
    std::ofstream o(root / "transformer" / "config.json");
    o << "{\"_class_name\": \"Ideogram46Transformer2DModel\"}\n";
  }
  fs::create_directory_symlink(enc, root / "text_encoder", ec);
  if (ec) { return {}; }
  fs::create_directory_symlink(tok, root / "tokenizer", ec);
  if (ec) { return {}; }
  return root.string();
}

struct Checks {
  bool ran = false;
  bool ok = true;
  void
  add(bool v, const char* what)
  {
    if (!v) {
      std::printf("[ideogram46] check failed: %s\n", what);
      ok = false;
    }
  }
};

#define I46_CHECK(c, cond) (c).add((cond), #cond)

// The prompt in `case_dir` through the conditioner (with one picture on
// ref_image when the golden is an edit), against the golden's taps.
Checks
conditioning_case_(const std::string& root, const fs::path& case_dir)
{
  Checks c;
  FlexData man;
  if (!read_json_(case_dir / "text_manifest.json", &man)) { return c; }
  auto mo = man.as_object();
  const std::string prompt(mo.at("prompt").as_string(""));
  const bool refs = mo.at("refs").as_bool(false);
  const int L = (int)mo.at("text_len").as_int(0);
  const int Hd = (int)mo.at("hidden").as_int(0);
  const double bar = mo.at("bar").as_real(0.0);
  constexpr int NT = genai::ideogram46::kNumTaps;
  Session sess;
  if (sess.metal_compute() == nullptr) { return c; }
  c.ran = true;
  auto pl = std::make_unique<Pipeline>("ideogram46-cond", &sess);
  auto srcu = std::make_unique<SourceText>(&sess, "src",
                                           std::vector<InEdge>{},
                                           FlexData::make_object());
  srcu->prompts = {prompt};
  Stage* src = pl->insert_stage(std::move(srcu));
  std::vector<InEdge> in{{src, 0}, InEdge{nullptr, 0}, InEdge{nullptr, 0}};
  if (refs) {
    Stage* pic = pl->insert_stage(std::make_unique<SourcePicture>(
        &sess, "pic", std::vector<InEdge>{}, FlexData::make_object()));
    in.push_back({pic, 0});
  }
  FlexData cfg = FlexData::make_object();
  cfg.as_object().insert("hf_dir", FlexData::make_string(root));
  Stage* cond = pl->insert_stage(std::make_unique<DiffusionConditionerStage>(
      &sess, "cond", std::move(in), std::move(cfg)));
  auto* sink = static_cast<SinkCapture*>(pl->insert_stage(
      std::make_unique<SinkCapture>(&sess, "sink",
                                    std::vector<InEdge>{{cond, 0}},
                                    FlexData::make_object())));
  PipelineRuntime rt(pl.get(), &sess);
  I46_CHECK(c, rt.launch());
  rt.wait_idle();
  rt.stop();
  I46_CHECK(c, sink->captured.size() == 1);
  if (sink->captured.size() != 1) { return c; }
  const auto* tb =
      dynamic_cast<const TensorBeatPayload*>(sink->captured[0].get());
  I46_CHECK(c, tb != nullptr);
  if (tb == nullptr) { return c; }
  I46_CHECK(c, tb->dtype == TensorBeat::DType::Bf16);
  const bool shape_ok = tb->shape.size() == 2 && tb->shape[0] == L &&
                        tb->shape[1] == (std::int64_t)NT * Hd;
  if (!shape_ok) {
    std::printf("[ideogram46_cond] beat %s, the reference [%d, %d]\n",
                tb->describe().c_str(), L, NT * Hd);
  }
  I46_CHECK(c, shape_ok);
  if (!shape_ok) { return c; }
  const std::size_t n = (std::size_t)L * NT * Hd;
  std::vector<float> got(n);
  const auto* u =
      reinterpret_cast<const std::uint16_t*>((const void*)tb->as_u8());
  for (std::size_t k = 0; k < n; ++k) { got[k] = bf2f_(u[k]); }
  const std::vector<float> want = read_f32_(case_dir / "text_f32.f32");
  I46_CHECK(c, want.size() == n);
  if (want.size() != n) { return c; }
  if (const std::string d = env_("VPIPE_IDEOGRAM46_DUMP"); !d.empty()) {
    std::ofstream o(fs::path(d) / (case_dir.filename().string() + ".f32"),
                    std::ios::binary);
    o.write(reinterpret_cast<const char*>(got.data()),
            (std::streamsize)(n * 4));
  }
  const double rel = rel_l2_(got.data(), want.data(), n);
  std::printf("[ideogram46_cond] %s, %d tokens: raw rel-L2 %.5f from fp32 "
              "(the reference's own bf16 %.5f); per tap", refs ? "edit" : "t2i",
              L, rel, bar);
  // A tap is every NT-th feature of every row.
  for (int j = 0; j < NT; ++j) {
    double num = 0.0, den = 0.0;
    for (std::size_t r = 0; r < (std::size_t)L * Hd; ++r) {
      const double e = (double)got[r * NT + j] - (double)want[r * NT + j];
      num += e * e;
      den += (double)want[r * NT + j] * (double)want[r * NT + j];
    }
    std::printf(" %.4f", std::sqrt(num / den));
  }
  std::printf("\n");
  // WHAT THE DiT READS: it RMS-normalizes each row over all its features
  // (llm_cond_norm) before anything else, so a row's scale is not part
  // of the conditioning. The raw figure above is dominated by row 0,
  // Qwen's attention sink, whose one channel near 13,000 (bf16's step
  // there is 64) is 99.9% of the tensor's energy from layer 4 on -- and
  // after the norm that row is the closest of all. Each row is held to
  // unit RMS on both sides before comparing.
  const std::vector<float> ref = read_f32_(case_dir / "text_bf16.f32");
  I46_CHECK(c, ref.size() == n);
  if (ref.size() != n) { return c; }
  const std::size_t W = (std::size_t)NT * Hd;
  auto normed = [&](const std::vector<float>& x) {
    std::vector<double> y(n);
    for (int r = 0; r < L; ++r) {
      double ss = 0.0;
      for (std::size_t k = 0; k < W; ++k) {
        ss += (double)x[r * W + k] * (double)x[r * W + k];
      }
      const double inv = 1.0 / std::sqrt(ss / (double)W + 1e-12);
      for (std::size_t k = 0; k < W; ++k) {
        y[r * W + k] = (double)x[r * W + k] * inv;
      }
    }
    return y;
  };
  const std::vector<double> gn = normed(got), wn = normed(want),
                            rn = normed(ref);
  auto dist = [&](const std::vector<double>& a) {
    double num = 0.0, den = 0.0;
    for (std::size_t k = 0; k < n; ++k) {
      num += (a[k] - wn[k]) * (a[k] - wn[k]);
      den += wn[k] * wn[k];
    }
    return std::sqrt(num / den);
  };
  const double ours = dist(gn), bar_n = dist(rn);
  std::printf("[ideogram46_cond] rows at unit RMS (what the DiT reads): "
              "rel-L2 %.5f from fp32, the reference's own bf16 %.5f\n",
              ours, bar_n);
  I46_CHECK(c, ours <= 1.25 * bar_n);
  return c;
}

Checks
conditioning_test_(const char* name)
{
  Checks c;
  const std::string g = env_("VPIPE_IDEOGRAM46_GOLDEN");
  const std::string root = make_root_();
  if (g.empty() || root.empty()) { return c; }
  const fs::path dir = fs::path(g) / name;
  if (fs::exists(dir / "text_manifest.json")) {
    c = conditioning_case_(root, dir);
  }
  std::error_code ec;
  fs::remove_all(root, ec);
  return c;
}

}  // namespace

TEST(ideogram46_cond, a_caption_matches_the_reference)
{
  const Checks c = conditioning_test_("text-caption");
  if (!c.ran) { return; }
  EXPECT_TRUE(c.ok);
}

TEST(ideogram46_cond, an_edit_prompt_matches_the_reference)
{
  const Checks c = conditioning_test_("text-edit");
  if (!c.ran) { return; }
  EXPECT_TRUE(c.ok);
}
