// Ideogram 4.6 through generate-image: the family's own sampling loop
// against the reference's (tools/dump_ideogram46_golden.py `loop`: a
// SMALL random model of the real architecture in a repo root
// generate-image loads, and the pipeline's loop -- the CPU generator's
// noise at the seed, the resolution-aware logit-normal schedule, one
// forward a step, z += v (s - t) -- over it, float32 the truth and
// bfloat16 the bar). Three scenarios: a text-to-image, an edit with one
// reference latent, and a guided text-to-image against a shorter
// negative on its own text-only layout.
//
// Env: VPIPE_IDEOGRAM46_LOOP_GOLDEN -> the dumper's `loop` --out dir.
// No checkpoint needed. Unset, every test here skips vacuously -- check
// that they RAN.

#include "minitest.h"

#include "apple-silicon/tensor-beat.h"
#include "common/beat-keys.h"
#include "common/beat-payload-intf.h"
#include "common/flex-data.h"
#include "common/job.h"
#include "common/session.h"
#include "generative-models/ideogram46/ideogram46-layout.h"
#include "pipeline/pipeline-runtime.h"
#include "pipeline/pipeline.h"
#include "pipeline/runtime-context.h"
#include "pipeline/typed-stage.h"
#include "stages/audio-video/image-resample-stage.h"
#include "stages/generate-image-stage.h"
#include "stages/ideogram46-model-config-stage.h"
#include "stages/tensor-list-stage.h"
#include "stages/vae-decode-stage.h"
#include "stages/vae-encode-stage.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

using namespace vpipe;

namespace {

namespace fs = std::filesystem;
namespace ig = vpipe::genai::ideogram46;

fs::path
golden_()
{
  const char* v = std::getenv("VPIPE_IDEOGRAM46_LOOP_GOLDEN");
  return (v == nullptr || *v == '\0') ? fs::path() : fs::path(v);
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
rel_l2_(const float* got, const float* want, std::size_t n)
{
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double e = (double)got[i] - (double)want[i];
    num += e * e;
    den += (double)want[i] * (double)want[i];
  }
  return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

std::uint16_t
f2bf_(float f)
{
  std::uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return (std::uint16_t)(u >> 16);
}

// The reference's final tokens [gh gw, 128] in generate-image's output
// layout, FLUX.2's patchified [128, gh, gw].
std::vector<float>
patchify_(const std::vector<float>& tokens, int gh, int gw)
{
  if (tokens.size() != (std::size_t)gh * gw * ig::kTokenDim) { return {}; }
  std::vector<float> out(tokens.size());
  ig::tokens_to_patchified(tokens.data(), gh, gw, out.data());
  return out;
}

// Emits the negative on oport1, THEN the prompt on oport0, as the
// conditioner does; each [rows, llm_dim] bf16.
class SourceCond : public TypedStage<SourceCond> {
public:
  static constexpr const char* kTypeName = "ut-source-cond-ideogram46";
  SourceCond(const SessionContextIntf* s, std::string id,
             std::vector<InEdge> ip, FlexData c)
    : TypedStage(s, std::move(id), std::move(ip), std::move(c))
  { allocate_oports(2); }
  std::vector<float> pos, neg;
  int dim = 0;
  bool done = false;
  std::unique_ptr<TensorBeatPayload>
  beat_(const std::vector<float>& v) const
  {
    auto tb = std::make_unique<TensorBeatPayload>();
    tb->dtype = TensorBeat::DType::Bf16;
    tb->shape = {(std::int64_t)(v.size() / dim), dim};
    tb->resize_contiguous(v.size());
    auto* u = reinterpret_cast<std::uint16_t*>((void*)tb->as_u8());
    for (std::size_t i = 0; i < v.size(); ++i) { u[i] = f2bf_(v[i]); }
    return tb;
  }
  Job
  process(RuntimeContext& ctx) override
  {
    if (!done) {
      done = true;
      if (!neg.empty()) { co_await ctx.write(1, beat_(neg)); }
      co_await ctx.write(0, beat_(pos));
    }
    ctx.signal_done();
    co_return;
  }
};

// One f32 [C, H, W] beat (a vae-encode reference latent), then ends.
class SourceLatent : public TypedStage<SourceLatent> {
public:
  static constexpr const char* kTypeName = "ut-source-latent-ideogram46";
  SourceLatent(const SessionContextIntf* s, std::string id,
               std::vector<InEdge> ip, FlexData c)
    : TypedStage(s, std::move(id), std::move(ip), std::move(c))
  { allocate_oports(1); }
  std::vector<float> chw;
  int C = 0, H = 0, W = 0;
  bool done = false;
  Job
  process(RuntimeContext& ctx) override
  {
    if (!done) {
      done = true;
      auto tb = std::make_unique<TensorBeatPayload>();
      tb->dtype = TensorBeat::DType::F32;
      tb->shape = {C, H, W};
      tb->resize_contiguous(chw.size());
      std::memcpy(tb->as_f32(), chw.data(), chw.size() * sizeof(float));
      co_await ctx.write(0, std::move(tb));
    }
    ctx.signal_done();
    co_return;
  }
};

class SinkCapture : public TypedStage<SinkCapture> {
public:
  static constexpr const char* kTypeName = "ut-sink-capture-ideogram46-gen";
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

struct Run {
  bool model_config = true;   // steps / guidance on ideogram46-model-config
  bool wire_negative = true;
  double guidance = -1.0;     // < 0: the scenario's
  int steps = 0;              // > 0: in place of the scenario's
  bool negative_as_prompt = false;  // the golden's negative as the prompt,
                                    // nothing on the negative port
  bool untuned = false;       // `autotune` false: the same kernels a run
};

// One scenario through generate-image; empty on a failure.
std::vector<float>
run_(const fs::path& root, const FlexData& man, const FlexData& sc,
     const Run& r)
{
  Session sess;
  if (sess.metal_compute() == nullptr) { return {}; }
  const auto so = sc.as_object();
  const fs::path d = root / std::string(so.at("name").as_string());
  const int H = (int)so.at("h").as_int(0);
  const int W = (int)so.at("w").as_int(0);
  const int steps = r.steps > 0 ? r.steps : (int)so.at("steps").as_int(0);
  const double g = r.guidance >= 0.0 ? r.guidance : so.at("g").as_real(1.0);
  auto pl = std::make_unique<Pipeline>("ideogram46-loop", &sess);
  auto cu = std::make_unique<SourceCond>(&sess, "cond",
                                         std::vector<InEdge>{},
                                         FlexData::make_object());
  cu->dim = (int)man.as_object().at("llm_dim").as_int(0);
  if (r.negative_as_prompt) {
    cu->pos = read_f32_(d / "neg.f32");
  } else {
    cu->pos = read_f32_(d / "pos.f32");
    if (r.wire_negative && fs::exists(d / "neg.f32")) {
      cu->neg = read_f32_(d / "neg.f32");
    }
  }
  if (cu->dim <= 0 || cu->pos.empty() || cu->pos.size() % cu->dim != 0) {
    std::printf("[ideogram46_stage] the golden's conditioning is not "
                "[rows, %d]\n", cu->dim);
    return {};
  }
  Stage* cond = pl->insert_stage(std::move(cu));
  std::vector<InEdge> gin{{cond, 0}, {cond, 1}, InEdge{nullptr, 0},
                          InEdge{nullptr, 0}, InEdge{nullptr, 0}};
  const FlexData refs = so.at("refs");
  for (std::size_t k = 0; k < refs.as_array().size(); ++k) {
    const FlexData hw = refs.as_array().at(k);
    auto lu = std::make_unique<SourceLatent>(
        &sess, "lat" + std::to_string(k), std::vector<InEdge>{},
        FlexData::make_object());
    lu->C = 128;
    lu->H = (int)hw.as_array().at(0).as_int(0);
    lu->W = (int)hw.as_array().at(1).as_int(0);
    lu->chw = read_f32_(d / ("ref" + std::to_string(k) + ".f32"));
    if (lu->chw.size() != (std::size_t)128 * lu->H * lu->W) { return {}; }
    gin.push_back({pl->insert_stage(std::move(lu)), 0});
  }
  while (gin.size() < 7) { gin.push_back(InEdge{nullptr, 0}); }
  FlexData gc = FlexData::make_object();
  if (r.model_config) {
    FlexData mc = FlexData::make_object();
    mc.as_object().insert("steps", FlexData::make_int(steps));
    mc.as_object().insert("guidance_scale", FlexData::make_real(g));
    gin.push_back({pl->insert_stage(
                       std::make_unique<Ideogram46ModelConfigStage>(
                           &sess, "ideocfg", std::vector<InEdge>{},
                           std::move(mc))),
                   0});
  } else {
    gc.as_object().insert("steps", FlexData::make_int(steps));
    gc.as_object().insert("guidance_scale", FlexData::make_real(g));
  }
  if (r.untuned) {
    gc.as_object().insert("autotune", FlexData::make_bool(false));
  }
  gc.as_object().insert("hf_dir",
                        FlexData::make_string((root / "root").string()));
  gc.as_object().insert("seed", FlexData::make_int(so.at("seed").as_int(0)));
  gc.as_object().insert("width", FlexData::make_int(W));
  gc.as_object().insert("height", FlexData::make_int(H));
  auto* gen = static_cast<GenerateImageStage*>(pl->insert_stage(
      std::make_unique<GenerateImageStage>(&sess, "gen", std::move(gin),
                                           std::move(gc))));
  if (!gen->config_error().empty()) {
    std::printf("[ideogram46_stage] generate-image: %s\n",
                gen->config_error().c_str());
    return {};
  }
  auto* sink = static_cast<SinkCapture*>(pl->insert_stage(
      std::make_unique<SinkCapture>(&sess, "sink",
                                    std::vector<InEdge>{{gen, 0}},
                                    FlexData::make_object())));
  PipelineRuntime rt(pl.get(), &sess);
  if (!rt.launch()) {
    std::printf("[ideogram46_stage] the graph did not launch\n");
    return {};
  }
  rt.wait_idle();
  rt.stop();
  if (sink->captured.size() != 1) {
    std::printf("[ideogram46_stage] %zu latents out\n",
                sink->captured.size());
    return {};
  }
  const auto* tb =
      dynamic_cast<const TensorBeatPayload*>(sink->captured[0].get());
  if (tb == nullptr || tb->dtype != TensorBeat::DType::F32 ||
      tb->shape.size() != 3 || tb->shape[0] != ig::kTokenDim ||
      tb->shape[1] != H / ig::kTokenPixels ||
      tb->shape[2] != W / ig::kTokenPixels) {
    std::printf("[ideogram46_stage] the latent is not [128, %d, %d] f32\n",
                H / ig::kTokenPixels, W / ig::kTokenPixels);
    return {};
  }
  return std::vector<float>(tb->as_f32(), tb->as_f32() + tb->element_count());
}

// The scenario named `name`, null when the golden lacks it.
bool
scenario_(const FlexData& man, const std::string& name, FlexData* out)
{
  const FlexData scs = man.as_object().at("scenarios");
  for (std::size_t i = 0; i < scs.as_array().size(); ++i) {
    const FlexData sc = scs.as_array().at(i);
    if (std::string(sc.as_object().at("name").as_string()) == name) {
      *out = sc;
      return true;
    }
  }
  return false;
}

struct Checked {
  bool ran = false;       // the golden is set
  std::vector<float> got;
  double rel = 0.0, bar = 0.0;
};

// Runs scenario `name`: the latent and its distance from the reference's
// fp32 loop beside the reference's own bf16 distance.
Checked
check_(const std::string& name, const Run& r)
{
  Checked c;
  const fs::path root = golden_();
  if (root.empty()) {
    std::printf("  [skip] VPIPE_IDEOGRAM46_LOOP_GOLDEN unset\n");
    return c;
  }
  c.ran = true;
  FlexData man;
  FlexData sc;
  if (!read_json_(root / "loop.json", &man) ||
      !scenario_(man, name, &sc)) {
    return c;
  }
  const auto so = sc.as_object();
  const int gh = (int)so.at("h").as_int(0) / ig::kTokenPixels;
  const int gw = (int)so.at("w").as_int(0) / ig::kTokenPixels;
  const fs::path d = root / name;
  const std::vector<float> want = patchify_(read_f32_(d / "final.f32"),
                                            gh, gw);
  const std::vector<float> ref16 =
      patchify_(read_f32_(d / "final_bf16.f32"), gh, gw);
  std::vector<float> got = run_(root, man, sc, r);
  if (want.empty() || ref16.size() != want.size() ||
      got.size() != want.size()) {
    return c;
  }
  c.rel = rel_l2_(got.data(), want.data(), want.size());
  c.bar = rel_l2_(ref16.data(), want.data(), want.size());
  c.got = std::move(got);
  std::printf("[ideogram46_stage] %s (%d steps, g %g, %s): latent rel-L2 "
              "%.5f from fp32 (the reference's own bf16 %.5f, %.2fx)\n",
              name.c_str(), (int)so.at("steps").as_int(0),
              r.guidance >= 0.0 ? r.guidance : so.at("g").as_real(1.0),
              r.model_config ? "ideogram46-model-config" : "stage keys",
              c.rel, c.bar, c.bar > 0.0 ? c.rel / c.bar : 0.0);
  return c;
}

}  // namespace

// The text-to-image loop: the noise at the seed, the schedule, Euler.
// Steps from ideogram46-model-config.
TEST(ideogram46_stage, a_text_to_image_runs_the_reference_loop)
{
  Run r;
  const Checked c = check_("t2i", r);
  if (!c.ran) { return; }
  ASSERT_TRUE(!c.got.empty());
  EXPECT_TRUE(c.rel <= 1.5 * c.bar);
}

// An edit: one reference latent on iport5 read as 4x4-patch tokens
// between the text and the picture. Steps on the stage's own key.
TEST(ideogram46_stage, an_edit_runs_the_reference_loop)
{
  Run r;
  r.model_config = false;
  const Checked c = check_("edit", r);
  if (!c.ran) { return; }
  ASSERT_TRUE(!c.got.empty());
  EXPECT_TRUE(c.rel <= 1.5 * c.bar);
}

// Guidance against the reference's loop: three steps at g 4, the
// negative (48 rows) on its own text-only layout, held to the reference's
// own bf16 distance like the rest. On a random model that distance (a
// bf16 forward is ~8% from fp32 here, and guidance amplifies it) is as
// large as guidance's effect, so the golden cannot tell guided from
// unguided; the identity below does. One step, the tuners pinned:
//   guided(g) == neg + g (pos - neg)
// where pos / neg are unguided runs of each prompt -- the combination
// v_neg + g (v - v_neg) on one Euler step, BOTH passes on their own
// layouts at the same noise -- to f32 rounding. And guidance 1 with the
// negative wired is the unguided run bit for bit (one forward a step).
TEST(ideogram46_stage, a_guided_run_runs_the_reference_loop)
{
  Run r;
  const Checked c = check_("guided", r);
  if (!c.ran) { return; }
  ASSERT_TRUE(!c.got.empty());
  if (c.got.empty()) { return; }
  EXPECT_TRUE(c.rel <= 1.5 * c.bar);

  const fs::path root = golden_();
  FlexData man;
  FlexData sc;
  if (!read_json_(root / "loop.json", &man) ||
      !scenario_(man, "guided", &sc)) {
    return;
  }
  const double g = sc.as_object().at("g").as_real(1.0);
  Run gd;
  gd.steps = 1;
  gd.untuned = true;
  Run pos = gd;
  pos.guidance = 1.0;
  pos.wire_negative = false;
  Run neg = pos;
  neg.negative_as_prompt = true;
  Run one = pos;
  one.wire_negative = true;
  const std::vector<float> a = run_(root, man, sc, gd);
  const std::vector<float> p = run_(root, man, sc, pos);
  const std::vector<float> n = run_(root, man, sc, neg);
  const std::vector<float> o = run_(root, man, sc, one);
  ASSERT_TRUE(!a.empty() && p.size() == a.size() && n.size() == a.size() &&
              o.size() == a.size());
  if (a.empty() || p.size() != a.size() || n.size() != a.size() ||
      o.size() != a.size()) {
    return;
  }
  std::vector<float> want(a.size());
  for (std::size_t i = 0; i < a.size(); ++i) {
    want[i] = (float)((double)n[i] + g * ((double)p[i] - (double)n[i]));
  }
  const double rel = rel_l2_(a.data(), want.data(), want.size());
  const double moved = rel_l2_(a.data(), p.data(), p.size());
  const double apart = rel_l2_(n.data(), p.data(), p.size());
  std::size_t same = 0;
  for (std::size_t i = 0; i < o.size(); ++i) {
    same += (std::memcmp(&o[i], &p[i], 4) == 0) ? 1 : 0;
  }
  std::printf("[ideogram46_stage] one guided step at g %g: %.2e from neg + "
              "g (pos - neg); guidance moved it %.4f (the two prompts "
              "%.4f apart); guidance 1 with a negative wired: %zu of %zu "
              "values the unguided run's\n", g, rel, moved, apart, same,
              o.size());
  EXPECT_TRUE(rel < 1e-5);
  EXPECT_TRUE(apart > 1e-3 && moved > 1e3 * rel);
  EXPECT_TRUE(same == o.size());
}

namespace {

// One planar u8 [3, H, W] picture, then ends.
class SourcePicture : public TypedStage<SourcePicture> {
public:
  static constexpr const char* kTypeName = "ut-source-picture-ideogram46";
  SourcePicture(const SessionContextIntf* s, std::string id,
                std::vector<InEdge> ip, FlexData c)
    : TypedStage(s, std::move(id), std::move(ip), std::move(c))
  { allocate_oports(1); }
  std::vector<std::uint8_t> chw;
  int H = 0, W = 0;
  bool done = false;
  Job
  process(RuntimeContext& ctx) override
  {
    if (!done) {
      done = true;
      auto tb = std::make_unique<TensorBeatPayload>();
      tb->dtype = TensorBeat::DType::U8;
      tb->shape = {3, H, W};
      tb->resize_contiguous(chw.size());
      std::memcpy(tb->as_u8(), chw.data(), chw.size());
      co_await ctx.write(0, std::move(tb));
    }
    ctx.signal_done();
    co_return;
  }
};

// sideband::kResizeTo off a beat as [w, h]; empty when it has none.
std::vector<std::int64_t>
resize_to_(const BeatPayloadIntf* p)
{
  std::vector<std::int64_t> wh;
  const auto* tb = dynamic_cast<const TensorBeatPayload*>(p);
  if (tb == nullptr || !tb->sideband.is_object()) { return wh; }
  FlexData sb = tb->sideband;                // as_object() is a view
  auto o = sb.as_object();
  if (!o.contains(sideband::kResizeTo)) { return wh; }
  FlexData r = o.at(sideband::kResizeTo);
  for (const FlexData& e : r.as_array()) { wh.push_back(e.as_int(-1)); }
  return wh;
}

}  // namespace

// A picture off the reference grid is shrunk onto it (image-resample
// `shrink_to_grid`), and the size it came in at rides the beat through
// vae-encode, so the decode goes back to it. The release's VAE.
// Env: VPIPE_IDEOGRAM46_TEST_MODEL_PATH -> the repo root.
TEST(ideogram46_stage, a_picture_off_the_grid_comes_back_at_its_size)
{
  const char* rv = std::getenv("VPIPE_IDEOGRAM46_TEST_MODEL_PATH");
  if (rv == nullptr || *rv == '\0') {
    std::printf("  [skip] VPIPE_IDEOGRAM46_TEST_MODEL_PATH unset\n");
    return;
  }
  Session sess;
  if (sess.metal_compute() == nullptr) { return; }
  const int H = 150, W = 200;      // shrinks to 128 x 192 on the 32 grid
  auto pl = std::make_unique<Pipeline>("ideogram46-off-grid", &sess);
  auto pu = std::make_unique<SourcePicture>(&sess, "pic",
                                            std::vector<InEdge>{},
                                            FlexData::make_object());
  pu->H = H; pu->W = W;
  pu->chw.resize((std::size_t)3 * H * W);
  for (std::size_t i = 0; i < pu->chw.size(); ++i) {
    pu->chw[i] = (std::uint8_t)((i * 37) % 251);
  }
  auto* pic = pl->insert_stage(std::move(pu));
  FlexData rc = FlexData::make_object();
  rc.as_object().insert("fit", FlexData::make_string("shrink_to_grid"));
  rc.as_object().insert("grid", FlexData::make_int(32));
  rc.as_object().insert("algorithm", FlexData::make_string("bicubic"));
  auto* rs = pl->insert_stage(std::make_unique<ImageResampleStage>(
      &sess, "fit", std::vector<InEdge>{{pic, 0}}, std::move(rc)));
  auto* shrunk = static_cast<SinkCapture*>(pl->insert_stage(
      std::make_unique<SinkCapture>(&sess, "shrunk",
                                    std::vector<InEdge>{{rs, 0}},
                                    FlexData::make_object())));
  auto hf = [&] {
    FlexData c = FlexData::make_object();
    c.as_object().insert("hf_dir", FlexData::make_string(rv));
    return c;
  };
  auto* venc = pl->insert_stage(std::make_unique<VaeEncodeStage>(
      &sess, "venc", std::vector<InEdge>{{rs, 0}}, hf()));
  auto* lat = static_cast<SinkCapture*>(pl->insert_stage(
      std::make_unique<SinkCapture>(&sess, "lat",
                                    std::vector<InEdge>{{venc, 0}},
                                    FlexData::make_object())));
  auto* vdec = pl->insert_stage(std::make_unique<VaeDecodeStage>(
      &sess, "vdec", std::vector<InEdge>{{venc, 0}}, hf()));
  auto* img = static_cast<SinkCapture*>(pl->insert_stage(
      std::make_unique<SinkCapture>(&sess, "img",
                                    std::vector<InEdge>{{vdec, 0}},
                                    FlexData::make_object())));
  PipelineRuntime rt(pl.get(), &sess);
  EXPECT_TRUE(rt.launch());
  rt.wait_idle();
  rt.stop();
  ASSERT_TRUE(shrunk->captured.size() == 1 && lat->captured.size() == 1 &&
              img->captured.size() == 1);
  if (shrunk->captured.size() != 1 || lat->captured.size() != 1 ||
      img->captured.size() != 1) {
    return;
  }
  const auto* st =
      dynamic_cast<const TensorBeatPayload*>(shrunk->captured[0].get());
  const auto* lt =
      dynamic_cast<const TensorBeatPayload*>(lat->captured[0].get());
  const auto* it =
      dynamic_cast<const TensorBeatPayload*>(img->captured[0].get());
  ASSERT_TRUE(st != nullptr && lt != nullptr && it != nullptr);
  if (st == nullptr || lt == nullptr || it == nullptr) { return; }
  const auto rs_wh = resize_to_(st), lt_wh = resize_to_(lt);
  std::printf("[ideogram46_stage] %dx%d: shrunk [%lld, %lld, %lld] "
              "resize_to %s, latent [%lld, %lld, %lld] resize_to %s, "
              "decoded [%lld, %lld, %lld]\n", W, H,
              (long long)st->shape[0], (long long)st->shape[1],
              (long long)st->shape[2], rs_wh.size() == 2 ? "carried" : "NONE",
              (long long)lt->shape[0], (long long)lt->shape[1],
              (long long)lt->shape[2], lt_wh.size() == 2 ? "carried" : "NONE",
              (long long)it->shape[0], (long long)it->shape[1],
              (long long)it->shape[2]);
  EXPECT_TRUE(st->shape == (std::vector<std::int64_t>{3, 128, 192}));
  EXPECT_TRUE(rs_wh == (std::vector<std::int64_t>{W, H}));
  EXPECT_TRUE(lt->shape == (std::vector<std::int64_t>{128, 8, 12}));
  EXPECT_TRUE(lt_wh == (std::vector<std::int64_t>{W, H}));
  EXPECT_TRUE(it->shape == (std::vector<std::int64_t>{3, H, W}));
}

// The same through the `images` LIST, as an edit sends its pictures:
// each latent carries the size its own picture came in at (vae-encode's
// list path dropped it, and an edit of a picture off the grid came back
// at the grid's size, so diff-snapback restored nothing). Two pictures
// of different sizes, so a size taken from the wrong one shows.
TEST(ideogram46_stage, each_picture_of_a_list_keeps_its_size)
{
  const char* rv = std::getenv("VPIPE_IDEOGRAM46_TEST_MODEL_PATH");
  if (rv == nullptr || *rv == '\0') {
    std::printf("  [skip] VPIPE_IDEOGRAM46_TEST_MODEL_PATH unset\n");
    return;
  }
  Session sess;
  if (sess.metal_compute() == nullptr) { return; }
  struct Pic { int W, H; std::int64_t gw, gh; };
  const Pic pics[2] = {{200, 150, 192, 128}, {300, 260, 288, 256}};
  auto pl = std::make_unique<Pipeline>("ideogram46-off-grid-list", &sess);
  std::vector<InEdge> items;
  for (int k = 0; k < 2; ++k) {
    auto pu = std::make_unique<SourcePicture>(
        &sess, "pic" + std::to_string(k), std::vector<InEdge>{},
        FlexData::make_object());
    pu->H = pics[k].H; pu->W = pics[k].W;
    pu->chw.resize((std::size_t)3 * pics[k].H * pics[k].W);
    for (std::size_t i = 0; i < pu->chw.size(); ++i) {
      pu->chw[i] = (std::uint8_t)((i * (37 + k)) % 251);
    }
    auto* pic = pl->insert_stage(std::move(pu));
    FlexData rc = FlexData::make_object();
    rc.as_object().insert("fit", FlexData::make_string("shrink_to_grid"));
    rc.as_object().insert("grid", FlexData::make_int(32));
    rc.as_object().insert("algorithm", FlexData::make_string("bicubic"));
    items.push_back({pl->insert_stage(std::make_unique<ImageResampleStage>(
                         &sess, "fit" + std::to_string(k),
                         std::vector<InEdge>{{pic, 0}}, std::move(rc))),
                     0});
  }
  auto* list = pl->insert_stage(std::make_unique<TensorListStage>(
      &sess, "list", std::move(items), FlexData::make_object()));
  FlexData hf = FlexData::make_object();
  hf.as_object().insert("hf_dir", FlexData::make_string(rv));
  auto* venc = pl->insert_stage(std::make_unique<VaeEncodeStage>(
      &sess, "venc",
      std::vector<InEdge>{{nullptr, 0}, {nullptr, 0}, {list, 0}},
      std::move(hf)));
  auto* lat = static_cast<SinkCapture*>(pl->insert_stage(
      std::make_unique<SinkCapture>(&sess, "lat",
                                    std::vector<InEdge>{{venc, 1}},
                                    FlexData::make_object())));
  PipelineRuntime rt(pl.get(), &sess);
  EXPECT_TRUE(rt.launch());
  rt.wait_idle();
  rt.stop();
  ASSERT_TRUE(lat->captured.size() == 1);
  if (lat->captured.size() != 1) { return; }
  const auto* lp =
      dynamic_cast<const TensorListPayload*>(lat->captured[0].get());
  ASSERT_TRUE(lp != nullptr && lp->items.size() == 2);
  if (lp == nullptr || lp->items.size() != 2) { return; }
  for (int k = 0; k < 2; ++k) {
    const TensorBeat& item = lp->items[k];
    TensorBeatPayload one;
    one.sideband = item.sideband;
    const auto wh = resize_to_(&one);
    std::printf("[ideogram46_stage] list item %d: %dx%d -> latent "
                "[%lld, %lld, %lld] resize_to %s\n", k, pics[k].W,
                pics[k].H, (long long)item.shape[0],
                (long long)item.shape[1], (long long)item.shape[2],
                wh.size() == 2 ? "carried" : "NONE");
    EXPECT_TRUE(item.shape == (std::vector<std::int64_t>{
                                  128, pics[k].gh / 16, pics[k].gw / 16}));
    EXPECT_TRUE(wh == (std::vector<std::int64_t>{pics[k].W, pics[k].H}));
  }
}
