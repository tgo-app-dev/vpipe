// MAGI-2 (the base model) through the stages: diffusion-conditioner's
// `magi2-base` family against the reference's text encode
// (tools/dump_magi2_base_golden.py `text`: the release's chat turn through
// a cut of Qwen3.5-27B, hidden_states[-3] at the prompt's rows; fp32 the
// truth, its bf16 run the bar).
//
// Env:
//   VPIPE_MAGI2_BASE_TEXT_GOLDEN  the dumper's `text` --out dir
//   VPIPE_MAGI2_TEXT_ENCODER      Qwen/Qwen3.5-27B (the weights)
// The test builds a release-shaped ckpt/ of its own: base/ (an index
// naming the transformer's tensors, an empty latent-stats file) beside
// text_encoder/ (the encoder's files linked in, its config cut to the
// golden's layers -- so the stage's tap, three from the end, is the
// golden's).

#include "minitest.h"

#include "apple-silicon/tensor-beat.h"
#include "common/beat-payload-intf.h"
#include "common/flex-bag.h"
#include "common/flex-data.h"
#include "generative-models/gen-input.h"
#include "common/job.h"
#include "common/session.h"
#include "generative-models/llama3/metal-llama-weights.h"
#include "generative-models/magi2/magi2-base.h"
#include "generative-models/magi2/magi2-family.h"
#include "generative-models/magi2/magi2-layout.h"
#include "generative-models/magi2/magi2-refine.h"
#include "generative-models/magi2/metal-magi2-refiner.h"
#include "generative-models/magi2/metal-magi2-dit.h"
#include "generative-models/tensor-parallel.h"
#include "generative-models/vae-model-registry.h"
#include "generative-models/video-host-ext.h"
#include "generative-models/video-model-registry.h"
#include "generative-models/weight-set.h"
#include "pipeline/pipeline-runtime.h"
#include "pipeline/pipeline.h"
#include "pipeline/runtime-context.h"
#include "pipeline/typed-stage.h"
#include "stages/diffusion-conditioner-stage.h"
#include "stages/generate-video-stage.h"
#include "stages/magi2-references-stage.h"
#include "generative-models/magi2/magi2-ear.h"
#include "generative-models/magi2/magi2-accel.h"
#include "generative-models/quantize/safetensors-writer.h"
#include "generative-models/magi2/magi2-references.h"
#include "generative-models/vidu-s3/metal-vidu-s3-vae.h"
#include "common/beat-keys.h"
#include "stages/model-memory-host.h"
#include "stages/model-memory.h"

#include <algorithm>
#include <chrono>
#include <malloc/malloc.h>
#include <atomic>
#include <random>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <thread>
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

FlexData
read_json_(const fs::path& p)
{
  std::ifstream in(p);
  if (!in) { return {}; }
  try {
    return FlexData::from_json(in);
  } catch (...) {
    return {};
  }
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
rel_(const std::vector<float>& a, const std::vector<float>& b)
{
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < a.size() && i < b.size(); ++i) {
    const double e = (double)a[i] - (double)b[i];
    num += e * e;
    den += (double)b[i] * (double)b[i];
  }
  return den > 0.0 ? std::sqrt(num / den) : 1.0;
}

class SourceText : public TypedStage<SourceText> {
public:
  static constexpr const char* kTypeName = "ut-source-text-magi2-base";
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

class SourceFlex : public TypedStage<SourceFlex> {
public:
  static constexpr const char* kTypeName = "ut-source-flex-magi2-base";
  SourceFlex(const SessionContextIntf* s, std::string id,
             std::vector<InEdge> ip, FlexData c)
    : TypedStage(s, std::move(id), std::move(ip), std::move(c))
  { allocate_oports(1); }
  std::vector<FlexData> beats;
  std::size_t next = 0;
  Job
  process(RuntimeContext& ctx) override
  {
    if (next < beats.size()) {
      co_await ctx.write(0, std::make_unique<FlexDataPayload>(
                                beats[next++]));
      co_return;
    }
    ctx.signal_done();
    co_return;
  }
};

class SinkCapture : public TypedStage<SinkCapture> {
public:
  static constexpr const char* kTypeName = "ut-sink-capture-magi2-base";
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

// ckpt/{base, text_encoder}; `layers` cuts the encoder's config.
fs::path
make_ckpt_(const std::string& enc, int layers)
{
  const fs::path t = fs::temp_directory_path() /
                     ("magi2-base-ckpt-" + std::to_string(::getpid()));
  std::error_code ec;
  fs::remove_all(t, ec);
  const fs::path base = t / "ckpt" / "base";
  const fs::path te = t / "ckpt" / "text_encoder";
  fs::create_directories(base, ec);
  fs::create_directories(te, ec);
  std::ofstream(base / "model.safetensors.index.json")
      << "{\"weight_map\": {\"pre_adapter.video_embedder.weight\": \"a\", "
         "\"block.layers.0.mhc_attn.proj.weight\": \"a\"}}";
  std::ofstream(base / "audio_latent_stats.safetensors");
  for (const auto& e : fs::directory_iterator(enc)) {
    const std::string nm = e.path().filename().string();
    if (nm == "config.json") { continue; }
    fs::create_symlink(e.path(), te / nm, ec);
  }
  FlexData cfg = read_json_(fs::path(enc) / "config.json");
  if (!cfg.is_object()) { return {}; }
  {
    FlexData tc = cfg.as_object().at("text_config");
    auto to = tc.as_object();
    to.insert_or_assign("num_hidden_layers", FlexData::make_int(layers));
    FlexData lt = to.at("layer_types");
    FlexData cut = FlexData::make_array();
    for (int i = 0; i < layers; ++i) {
      cut.as_array().push_back(lt.as_array().at((std::size_t)i));
    }
    to.insert_or_assign("layer_types", cut);
    cfg.as_object().insert_or_assign("text_config", tc);
  }
  std::ofstream(te / "config.json") << cfg.to_json();
  return t;
}

}  // namespace

// THE CONDITIONER on MAGI-2's root: the family told by the files
// (`magi2-base`), the encoder found beside the transformer, the release's
// turn through it, and the PROMPT's rows of hidden_states[-3] out --
// within 1.25x the reference's bf16 distance from its fp32, the row count
// the golden's. And the claims: the encoder where it is found, its run
// booked in the condition phase.
TEST(magi2_base_stage, the_conditioner_emits_the_prompts_rows)
{
  const std::string g = env_("VPIPE_MAGI2_BASE_TEXT_GOLDEN");
  const std::string enc = env_("VPIPE_MAGI2_TEXT_ENCODER");
  if (g.empty() || enc.empty()) { return; }
  const FlexData meta = read_json_(fs::path(g) / "meta.json");
  ASSERT_TRUE(meta.is_object());
  auto mo = meta.as_object();
  const int layers = (int)mo.at("layers").as_int(0);
  const fs::path t = make_ckpt_(enc, layers);
  ASSERT_TRUE(!t.empty());
  const fs::path root = t / "ckpt" / "base";
  ASSERT_TRUE(genai::magi2::is_base_root(root.string()));
  int bad = 0;
  for (const char* nm : {"fox", "cjk"}) {
    const FlexData e = mo.at(nm);
    auto eo = e.as_object();
    const std::string prompt(eo.at("prompt").as_string(""));
    const int rows = (int)eo.at("rows").as_int(0);
    Session sess;
    if (sess.metal_compute() == nullptr) { return; }
    auto pl = std::make_unique<Pipeline>("magi2-base-cond", &sess);
    auto srcu = std::make_unique<SourceText>(&sess, "src",
                                             std::vector<InEdge>{},
                                             FlexData::make_object());
    srcu->prompts = {prompt};
    Stage* src = pl->insert_stage(std::move(srcu));
    FlexData cfg = FlexData::make_object();
    cfg.as_object().insert("hf_dir", FlexData::make_string(root.string()));
    auto condu = std::make_unique<DiffusionConditionerStage>(
        &sess, "cond",
        std::vector<InEdge>{{src, 0}, InEdge{nullptr, 0},
                            InEdge{nullptr, 0}},
        std::move(cfg));
    // The claims, before the launch: the encoder where it was found and
    // its run.
    bool enc_claimed = false, run_booked = false;
    for (const ResourceClaim& r : condu->declare_resources()) {
      std::error_code ec;
      if (r.kind == model_memory::kWeightsKind &&
          fs::equivalent(r.key, t / "ckpt" / "text_encoder", ec)) {
        enc_claimed = true;
      }
      if (r.key.rfind("magi2-text:", 0) == 0) {
        run_booked = true;
        std::string lb;
        std::size_t rb = 0;
        model_memory::scratch_key_parts(r.key, &lb, &rb);
        std::printf("[magi2-base] the encoder's run booked %.1f MB "
                    "(%d layers, the prompt at its cap)\n",
                    rb / 1048576.0, layers);
      }
    }
    Stage* cond = pl->insert_stage(std::move(condu));
    auto* sink = static_cast<SinkCapture*>(pl->insert_stage(
        std::make_unique<SinkCapture>(&sess, "sink",
                                      std::vector<InEdge>{{cond, 0}},
                                      FlexData::make_object())));
    PipelineRuntime rt(pl.get(), &sess);
    EXPECT_TRUE(rt.launch());
    rt.wait_idle();
    rt.stop();
    EXPECT_TRUE(sink->captured.size() == 1);
    if (sink->captured.size() != 1) {
      ++bad;
      continue;
    }
    const auto* tb =
        dynamic_cast<const TensorBeatPayload*>(sink->captured[0].get());
    EXPECT_TRUE(tb != nullptr && tb->dtype == TensorBeat::DType::Bf16 &&
                tb->shape.size() == 2);
    if (tb == nullptr || tb->shape.size() != 2) {
      ++bad;
      continue;
    }
    const int n = (int)tb->shape[0], H = (int)tb->shape[1];
    std::vector<float> got((std::size_t)n * H);
    const auto* p = reinterpret_cast<const std::uint16_t*>((const void*)tb->as_u8());
    for (std::size_t i = 0; i < got.size(); ++i) {
      const std::uint32_t u = (std::uint32_t)p[i] << 16;
      std::memcpy(&got[i], &u, 4);
    }
    const auto f32 = read_f32_(fs::path(g) / (std::string(nm) + "_fp32.bin"));
    const auto b16 = read_f32_(fs::path(g) / (std::string(nm) + "_bf16.bin"));
    const double d = rel_(got, f32), bar = rel_(b16, f32);
    std::printf("[magi2-base] %s: %d rows (the golden's %d), %d wide: %.5f "
                "(ref bf16 %.5f); encoder claimed %d, run booked %d\n", nm,
                n, rows, H, d, bar, enc_claimed ? 1 : 0, run_booked ? 1 : 0);
    const bool ok = n == rows && got.size() == f32.size() &&
                    d <= 1.25 * bar && enc_claimed && run_booked;
    bad += ok ? 0 : 1;
  }
  std::error_code ec;
  fs::remove_all(t, ec);
  EXPECT_TRUE(bad == 0);
}

// THE REFERENCES STAGE: a picture, a clip with its own track and a
// standalone soundtrack named on the config, through magi2-references --
// the latents on oport1 each the library's encode bit for bit (the
// release's preparation, Wan2.2 with f32 statistics, EAR), in the DiT's
// order with each kind and the track's clip; the prompt on oport0 with
// its groups; the run booked at what it holds and given back at the end.
//   VPIPE_MAGI2_BASE_TEST_MODEL_PATH     sand-ai/MAGI-2 (its VAEs beside)
//   VPIPE_MAGI2_BASE_REFS_ENCODE_GOLDEN  refs-encode (its picture, clip)
//   VPIPE_MAGI2_EAR_ENCODE_GOLDEN        ear-encode (its speech)
TEST(magi2_base_stage, the_references_stage_encodes_as_the_library)
{
  const std::string root = env_("VPIPE_MAGI2_BASE_TEST_MODEL_PATH");
  const std::string rg = env_("VPIPE_MAGI2_BASE_REFS_ENCODE_GOLDEN");
  const std::string eg = env_("VPIPE_MAGI2_EAR_ENCODE_GOLDEN");
  if (root.empty() || rg.empty() || eg.empty()) { return; }
  namespace R = genai::magi2::refs;
  const FlexData rm = read_json_(fs::path(rg) / "meta.json");
  const FlexData em = read_json_(fs::path(eg) / "meta.json");
  FlexData rmc = rm, emc = em;
  const std::string image(
      rmc.as_object().at("image").as_object().at("path").as_string(""));
  const std::string clip(
      rmc.as_object().at("video").as_object().at("path").as_string(""));
  const std::string speech(
      emc.as_object().at("speech").as_object().at("path").as_string(""));
  ASSERT_TRUE(!image.empty() && !clip.empty() && !speech.empty());
  FlexData groups = FlexData::make_array();
  {
    FlexData a = FlexData::make_object();
    bag::set_text(a, "image_path", image);
    FlexData b = FlexData::make_object();
    bag::set_text(b, "video_path", clip);
    bag::set_text(b, "audio_path", clip);
    FlexData c = FlexData::make_object();
    bag::set_text(c, "audio_path", speech);
    groups.as_array().push_back(a);
    groups.as_array().push_back(b);
    groups.as_array().push_back(c);
  }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  const FFmpegLibraries* libs = sess.ffmpeg_libraries();
  auto pl = std::make_unique<Pipeline>("magi2-refs", &sess);
  auto srcu = std::make_unique<SourceText>(&sess, "src",
                                           std::vector<InEdge>{},
                                           FlexData::make_object());
  const std::string prompt = "The figure in ref_1 walks through ref_2.";
  srcu->prompts = {prompt};
  Stage* src = pl->insert_stage(std::move(srcu));
  FlexData cfg = FlexData::make_object();
  bag::set_text(cfg, "hf_dir", root);
  bag::set_text(cfg, "references", groups.to_json());
  auto refu = std::make_unique<Magi2ReferencesStage>(
      &sess, "refs", std::vector<InEdge>{{src, 0}}, std::move(cfg));
  const std::uint64_t want_run = Magi2ReferencesStage::run_bytes(libs,
                                                                 groups);
  // Two condition-phase arenas and no weight claim: the files are other
  // stages' claims too (vae-encode's, audio-vae-decode's), and the
  // manager keeps one figure a checkpoint.
  std::uint64_t booked = 0, enc_booked = 0;
  int weight_claims = 0;
  for (const ResourceClaim& r : refu->declare_resources()) {
    std::string lb;
    std::size_t rb = 0;
    if (r.kind == model_memory::kWeightsKind) { ++weight_claims; }
    if (!model_memory::scratch_key_parts(r.key, &lb, &rb)) { continue; }
    if (lb.rfind("magi2-references:", 0) == 0) { booked = rb; }
    if (lb.rfind("magi2-references-encoders:", 0) == 0) { enc_booked = rb; }
  }
  auto* refs = static_cast<Magi2ReferencesStage*>(
      pl->insert_stage(std::move(refu)));
  // generate-video's LAUNCH books the denoise with the configured
  // references' rows (it asks the stage on its `references` port), as the
  // family figures them; without the edge, the clip alone.
  {
    int prv = 0, pra = 0;
    ASSERT_TRUE(refs->planned_rows(&prv, &pra));
    auto denoise_of = [&](bool wired) {
      std::vector<InEdge> ip(21, InEdge{nullptr, 0});
      if (wired) { ip[20] = InEdge{refs, 1}; }
      FlexData gc = FlexData::make_object();
      bag::set_text(gc, "hf_dir", root);
      bag::set_integer(gc, "width", 896);
      bag::set_integer(gc, "height", 512);
      bag::set_integer(gc, "frames", 121);
      GenerateVideoStage gv(&sess, wired ? "gv-r" : "gv", ip, gc);
      std::size_t den = 0;
      for (const ResourceClaim& r : gv.declare_resources()) {
        std::string lb;
        std::size_t rb = 0;
        if (model_memory::scratch_key_parts(r.key, &lb, &rb) &&
            lb.size() > 8 && lb.compare(lb.size() - 8, 8, "-denoise") == 0) {
          den = rb;
        }
      }
      return den;
    };
    genai::VideoModelFamily* fam =
        genai::VideoModelRegistry::get().find("magi2-base");
    ASSERT_TRUE(fam != nullptr);
    auto* cplan = static_cast<genai::VideoConfigPlan*>(
        fam->query_extension(genai::kVideoConfigPlanExt));
    ASSERT_TRUE(cplan != nullptr);
    genai::VideoPlanContext pc;
    const std::size_t plain =
        cplan->config_denoise_scratch_bytes(root, 896, 512, 121, pc);
    pc.ref_video_rows = prv;
    pc.ref_audio_rows = pra;
    const std::size_t with =
        cplan->config_denoise_scratch_bytes(root, 896, 512, 121, pc);
    const std::size_t d0 = denoise_of(false), d1 = denoise_of(true);
    std::printf("[magi2-base] the references make %d video + %d audio "
                "rows; the launch's denoise %.1f MB unwired, %.1f wired "
                "(the family: %.1f / %.1f)\n", prv, pra, d0 / 1048576.0,
                d1 / 1048576.0, plain / 1048576.0, with / 1048576.0);
    EXPECT_TRUE(prv > 0 && pra > 0 && d0 == plain && d1 == with &&
                with > plain);
  }
  auto* sp = static_cast<SinkCapture*>(pl->insert_stage(
      std::make_unique<SinkCapture>(&sess, "sp",
                                    std::vector<InEdge>{{refs, 0}},
                                    FlexData::make_object())));
  auto* sl = static_cast<SinkCapture*>(pl->insert_stage(
      std::make_unique<SinkCapture>(&sess, "sl",
                                    std::vector<InEdge>{{refs, 1}},
                                    FlexData::make_object())));
  // What the run grows, sampled through it: the device's allocation and
  // the host heap, over where each stood before.
  for (int k = 0; k < 3; ++k) { malloc_zone_pressure_relief(nullptr, 0); }
  auto heap_now = [] {
    malloc_statistics_t st{};
    malloc_zone_statistics(nullptr, &st);
    return (std::size_t)st.size_in_use;
  };
  const std::size_t dev0 = mc->memory_budget().allocated;
  const std::size_t heap0 = heap_now();
  std::atomic<std::size_t> dev_peak{dev0}, heap_peak{heap0};
  std::atomic<bool> sampling{true};
  std::thread sampler([&] {
    while (sampling.load()) {
      const std::size_t a = mc->memory_budget().allocated, h = heap_now();
      if (a > dev_peak.load()) { dev_peak.store(a); }
      if (h > heap_peak.load()) { heap_peak.store(h); }
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
  });
  PipelineRuntime rt(pl.get(), &sess);
  EXPECT_TRUE(rt.launch());
  rt.wait_idle();
  sampling.store(false);
  sampler.join();
  const std::uint64_t stated_end = refs->scratch_stated();
  // Given back once the prompt is encoded: nothing of the encoders held.
  const std::size_t dev_after = mc->memory_budget().allocated;
  rt.stop();
  const double dg = (double)(dev_peak.load() - dev0),
               hg = (double)(heap_peak.load() - heap0);
  std::printf("[magi2-base] references booked %.1f MB at the launch "
              "(run_bytes %.1f) + encoders %.1f MB (%d weight claims), %d "
              "load(s), %.1f MB stated after; grew device %.1f + heap %.1f "
              "MB = %.1f of %.1f booked; device %.1f MB over its start "
              "after the prompt\n", booked / 1048576.0,
              want_run / 1048576.0, enc_booked / 1048576.0, weight_claims,
              refs->loads(), stated_end / 1048576.0, dg / 1048576.0,
              hg / 1048576.0, (dg + hg) / 1048576.0,
              (booked + enc_booked) / 1048576.0,
              ((double)dev_after - (double)dev0) / 1048576.0);
  EXPECT_TRUE(booked == want_run && booked > 0 && stated_end == 0 &&
              weight_claims == 0);
  EXPECT_TRUE(dg + hg <= (double)(booked + enc_booked));
  EXPECT_TRUE((double)dev_after - (double)dev0 < 16.0 * 1048576.0);
  ASSERT_TRUE(sp->captured.size() == 1 && sl->captured.size() == 1);
  if (sp->captured.size() != 1 || sl->captured.size() != 1) { return; }
  // The prompt and its groups.
  const auto* fp =
      dynamic_cast<const FlexDataPayload*>(sp->captured[0].get());
  ASSERT_TRUE(fp != nullptr && fp->data.is_object());
  {
    FlexData d = fp->data;
    auto o = d.as_object();
    EXPECT_TRUE(o.at(beat::kText).as_string("") == prompt);
    FlexData gr = o.at(beat::kReferences);
    EXPECT_TRUE(gr.is_array() && gr.as_array().size() == 3);
  }
  // The latents against the library's.
  const auto* lp =
      dynamic_cast<const TensorListPayload*>(sl->captured[0].get());
  ASSERT_TRUE(lp != nullptr && lp->items.size() == 4);
  if (lp == nullptr || lp->items.size() != 4) { return; }
  std::string err;
  genai::magi2::BaseLayout L;
  ASSERT_TRUE(genai::magi2::resolve_base_layout(root, &L));
  auto vae = genai::MetalViduS3Vae::load(
      genai::WeightSet::open(L.wan_vae, nullptr), nullptr, mc, &err, true);
  auto ear = genai::magi2::EarEncoder::load(
      genai::WeightSet::open(L.ear, nullptr), L.stats, mc, &err);
  ASSERT_TRUE(vae != nullptr && ear != nullptr);
  if (vae == nullptr || ear == nullptr) { return; }
  std::printf("[magi2-base] encoders hold %.1f + %.1f MB (booked %.1f)\n",
              vae->held_bytes() / 1048576.0,
              ear->resident_bytes() / 1048576.0, enc_booked / 1048576.0);
  EXPECT_TRUE(vae->held_bytes() + ear->resident_bytes() == enc_booked);
  auto same = [](const TensorBeat& t, const std::vector<float>& v,
                 const char* kind, int parent) {
    FlexData sb = t.sideband;
    const bool k = sb.is_object() &&
                   sb.as_object().at(genai::reference::kKind).as_string("")
                       == kind;
    const int par = (int)bag::integer(sb, genai::reference::kParent, -1);
    const std::size_t n = v.size();
    return k && par == parent && t.dtype == TensorBeat::DType::F32 &&
           t.data.size() == n * 4 &&
           std::memcmp(t.as_f32(), v.data(), n * 4) == 0;
  };
  int bad = 0;
  {
    std::vector<std::uint8_t> rgb;
    int H = 0, W = 0;
    ASSERT_TRUE(R::prepare_image(libs, image, &rgb, &H, &W, &err));
    std::vector<float> x(rgb.size()), lat((std::size_t)48 * (H / 16) *
                                          (W / 16));
    for (std::size_t k = 0; k < x.size(); ++k) {
      x[k] = rgb[k] / 127.5f - 1.0f;
    }
    vae->encode_image(x.data(), H, W, lat.data(), &err);
    const bool ok = same(lp->items[0], lat, "image", -1) &&
                    lp->items[0].shape ==
                        std::vector<std::int64_t>{48, 1, H / 16, W / 16};
    std::printf("[magi2-base] picture [48, 1, %d, %d]: %s\n", H / 16,
                W / 16, ok ? "IDENTICAL" : "DIFFERENT");
    bad += ok ? 0 : 1;
  }
  {
    std::vector<std::uint8_t> rgb;
    int T = 0, H = 0, W = 0;
    ASSERT_TRUE(R::prepare_video(libs, clip, &rgb, &T, &H, &W, &err));
    const int h = H / 16, w = W / 16, Tz = (T - 1) / 4 + 1;
    const std::size_t plane = (std::size_t)H * W;
    std::vector<float> lat((std::size_t)48 * Tz * h * w), x,
        out((std::size_t)48 * h * w);
    vae->encode_begin(H, W, &err);
    for (int t0 = 0, z = 0; t0 < T; ++z) {
      const int n = t0 == 0 ? 1 : 4;
      x.assign((std::size_t)3 * n * plane, 0.0f);
      for (int c = 0; c < 3; ++c) {
        for (int f = 0; f < n; ++f) {
          for (std::size_t k = 0; k < plane; ++k) {
            x[((std::size_t)c * n + f) * plane + k] =
                rgb[((std::size_t)(t0 + f) * 3 + c) * plane + k] / 127.5f -
                1.0f;
          }
        }
      }
      vae->encode_chunk(x.data(), n, out.data(), &err);
      for (int c = 0; c < 48; ++c) {
        std::memcpy(lat.data() + ((std::size_t)c * Tz + z) * h * w,
                    out.data() + (std::size_t)c * h * w,
                    (std::size_t)h * w * 4);
      }
      t0 += n;
    }
    vae->encode_end();
    const bool ok = same(lp->items[1], lat, "video", -1);
    std::printf("[magi2-base] clip [48, %d, %d, %d]: %s\n", Tz, h, w,
                ok ? "IDENTICAL" : "DIFFERENT");
    bad += ok ? 0 : 1;
  }
  const struct {
    std::string path;
    int parent;
    std::size_t item;
  } tracks[] = {{clip, 0, 2}, {speech, -1, 3}};
  for (const auto& tr : tracks) {
    std::vector<float> pcm, lat;
    int S = 0;
    ASSERT_TRUE(R::load_audio(libs, tr.path, tr.parent >= 0, &pcm, &S,
                              &err));
    ear->encode(pcm.data(), S, &lat, &err);
    const bool ok = same(lp->items[tr.item], lat, "audio", tr.parent);
    std::printf("[magi2-base] soundtrack (clip %d) [%zu, 64]: %s\n",
                tr.parent, lat.size() / 64, ok ? "IDENTICAL" : "DIFFERENT");
    bad += ok ? 0 : 1;
  }
  EXPECT_TRUE(bad == 0);
}

// THE CONDITIONER WITH REFERENCES: a prompt object's groups (a picture,
// a clip with its own track, a standalone soundtrack) shown to Qwen3.5's
// vision tower as its processor would -- a clip a block a pair of frames
// behind its timestamp -- through the cut encoder with the 3-D positions,
// the prompt's rows of hidden_states[-3] within 1.25x the reference's
// bf16 distance from fp32.
//   VPIPE_MAGI2_BASE_JOINT_TEXT_GOLDEN  dump_magi2_base_golden.py
//                                       joint-text (over `joint`)
//   VPIPE_MAGI2_BASE_JOINT_GOLDEN       the `joint` golden it read
//   VPIPE_MAGI2_TEXT_ENCODER            Qwen/Qwen3.5-27B
TEST(magi2_base_stage, the_conditioner_presents_the_references)
{
  const std::string g = env_("VPIPE_MAGI2_BASE_JOINT_TEXT_GOLDEN");
  const std::string jg = env_("VPIPE_MAGI2_BASE_JOINT_GOLDEN");
  const std::string enc = env_("VPIPE_MAGI2_TEXT_ENCODER");
  if (g.empty() || jg.empty() || enc.empty()) { return; }
  const FlexData meta = read_json_(fs::path(g) / "meta.json");
  const FlexData jmeta = read_json_(fs::path(jg) / "meta.json");
  ASSERT_TRUE(meta.is_object() && jmeta.is_object());
  FlexData mc_ = meta, jc = jmeta;
  auto mo = mc_.as_object();
  const int layers = (int)mo.at("layers").as_int(0);
  const fs::path t = make_ckpt_(enc, layers);
  ASSERT_TRUE(!t.empty());
  const fs::path root = t / "ckpt" / "base";
  int bad = 0, cases = 0;
  for (const auto& kv : jc.as_object()) {
    const std::string nm(kv.first);
    FlexData jcase = kv.second;
    auto jo = jcase.as_object();
    Session sess;
    if (sess.metal_compute() == nullptr) { return; }
    auto pl = std::make_unique<Pipeline>("magi2-base-cond-refs", &sess);
    auto srcu = std::make_unique<SourceFlex>(&sess, "src",
                                             std::vector<InEdge>{},
                                             FlexData::make_object());
    FlexData beat = FlexData::make_object();
    bag::set_text(beat, beat::kText, jo.at("prompt").as_string(""));
    bag::set(beat, beat::kReferences, jo.at("groups"));
    srcu->beats = {beat};
    Stage* src = pl->insert_stage(std::move(srcu));
    FlexData cfg = FlexData::make_object();
    bag::set_text(cfg, "hf_dir", root.string());
    Stage* cond = pl->insert_stage(std::make_unique<DiffusionConditionerStage>(
        &sess, "cond",
        std::vector<InEdge>{{src, 0}, InEdge{nullptr, 0},
                            InEdge{nullptr, 0}},
        std::move(cfg)));
    auto* sink = static_cast<SinkCapture*>(pl->insert_stage(
        std::make_unique<SinkCapture>(&sess, "sink",
                                      std::vector<InEdge>{{cond, 0}},
                                      FlexData::make_object())));
    PipelineRuntime rt(pl.get(), &sess);
    EXPECT_TRUE(rt.launch());
    rt.wait_idle();
    rt.stop();
    ++cases;
    if (sink->captured.size() != 1) {
      std::printf("[magi2-base] %s: no conditioning\n", nm.c_str());
      ++bad;
      continue;
    }
    const auto* tb =
        dynamic_cast<const TensorBeatPayload*>(sink->captured[0].get());
    if (tb == nullptr || tb->shape.size() != 2) {
      ++bad;
      continue;
    }
    const int n = (int)tb->shape[0], H = (int)tb->shape[1];
    std::vector<float> got((std::size_t)n * H);
    const auto* q =
        reinterpret_cast<const std::uint16_t*>((const void*)tb->as_u8());
    for (std::size_t i = 0; i < got.size(); ++i) {
      const std::uint32_t u = (std::uint32_t)q[i] << 16;
      std::memcpy(&got[i], &u, 4);
    }
    const auto f32 = read_f32_(fs::path(g) / (nm + "_fp32.bin"));
    FlexData gm = mo.at(nm);
    auto go = gm.as_object();
    const double bar = go.at("bf16").as_real(1.0);
    const double d = rel_(got, f32);
    const int rows = (int)go.at("rows").as_int(0);
    std::printf("[magi2-base] %s: %d rows (the golden's %d), %.5f from "
                "fp32 (ref bf16 %.5f, %.2fx)\n", nm.c_str(), n, rows, d, bar,
                d / bar);
    bad += (n == rows && got.size() == f32.size() && d <= 1.25 * bar) ? 0
                                                                       : 1;
  }
  std::error_code ec;
  fs::remove_all(t, ec);
  EXPECT_TRUE(cases == 2 && bad == 0);
}

// THE REFINE'S CONDITIONING: on a base root with oport1 wired, the
// conditioner also encodes the prompt and the release's negative the
// PREVIEW's way (the raw prompt, every row) and emits them as one beat on
// oport1, [prompt | negative]; the base beat on oport0 is the same as
// without (bit for bit) and says the split (magi2::kRefineRows). The
// prompt's rows held to the preview's own text golden (its fp32, 1.25x
// its bf16's distance).
//   VPIPE_MAGI2_TEXT_GOLDEN   magi2/golden-text (the preview's)
//   VPIPE_MAGI2_TEXT_ENCODER  Qwen/Qwen3.5-27B
TEST(magi2_base_stage, the_conditioner_encodes_the_refines_rows)
{
  const std::string g = env_("VPIPE_MAGI2_TEXT_GOLDEN");
  const std::string enc = env_("VPIPE_MAGI2_TEXT_ENCODER");
  if (g.empty() || enc.empty()) { return; }
  const FlexData meta = read_json_(fs::path(g) / "meta.json");
  ASSERT_TRUE(meta.is_object());
  auto mo = meta.as_object();
  const fs::path t = make_ckpt_(enc, (int)mo.at("layers").as_int(0));
  ASSERT_TRUE(!t.empty());
  const fs::path root = t / "ckpt" / "base";
  int bad = 0;
  for (const char* nm : {"fox", "cjk"}) {
    const FlexData e = mo.at(nm);
    auto eo = e.as_object();
    const std::string prompt(eo.at("prompt").as_string(""));
    const int rows = (int)eo.at("rows").as_int(0);
    // [0]: oport0 alone; [1]: both ports.
    std::vector<std::unique_ptr<BeatPayloadIntf>> plain, base, refine;
    for (int arm = 0; arm < 2; ++arm) {
      Session sess;
      if (sess.metal_compute() == nullptr) { return; }
      auto pl = std::make_unique<Pipeline>("magi2-base-refine-cond", &sess);
      auto srcu = std::make_unique<SourceText>(&sess, "src",
                                               std::vector<InEdge>{},
                                               FlexData::make_object());
      srcu->prompts = {prompt};
      Stage* src = pl->insert_stage(std::move(srcu));
      FlexData cfg = FlexData::make_object();
      cfg.as_object().insert("hf_dir", FlexData::make_string(root.string()));
      Stage* cond = pl->insert_stage(
          std::make_unique<DiffusionConditionerStage>(
          &sess, "cond",
          std::vector<InEdge>{{src, 0}, InEdge{nullptr, 0},
                              InEdge{nullptr, 0}},
          std::move(cfg)));
      auto* s0 = static_cast<SinkCapture*>(pl->insert_stage(
          std::make_unique<SinkCapture>(&sess, "sink0",
                                        std::vector<InEdge>{{cond, 0}},
                                        FlexData::make_object())));
      SinkCapture* s1 = nullptr;
      if (arm == 1) {
        s1 = static_cast<SinkCapture*>(pl->insert_stage(
            std::make_unique<SinkCapture>(&sess, "sink1",
                                          std::vector<InEdge>{{cond, 1}},
                                          FlexData::make_object())));
      }
      PipelineRuntime rt(pl.get(), &sess);
      EXPECT_TRUE(rt.launch());
      rt.wait_idle();
      rt.stop();
      if (arm == 0) {
        plain = std::move(s0->captured);
      } else {
        base = std::move(s0->captured);
        refine = std::move(s1->captured);
      }
    }
    auto tensor = [](const std::vector<std::unique_ptr<BeatPayloadIntf>>& v)
        -> const TensorBeatPayload* {
      return v.size() == 1
                 ? dynamic_cast<const TensorBeatPayload*>(v[0].get())
                 : nullptr;
    };
    const TensorBeatPayload* a = tensor(plain);
    const TensorBeatPayload* b = tensor(base);
    const TensorBeatPayload* r = tensor(refine);
    EXPECT_TRUE(a != nullptr && b != nullptr && r != nullptr);
    if (a == nullptr || b == nullptr || r == nullptr ||
        r->shape.size() != 2) {
      ++bad;
      continue;
    }
    const bool same_base =
        a->shape == b->shape && a->data.size() == b->data.size() &&
        std::memcmp(a->data.data(), b->data.data(), a->data.size()) == 0;
    int P = -1;
    if (b->sideband.is_object()) {
      FlexData sb = b->sideband;
      auto so = sb.as_object();
      if (so.contains(genai::magi2::kRefineRows)) {
        P = (int)so.at(genai::magi2::kRefineRows).as_int(-1);
      }
    }
    const bool plain_unsaid =
        !a->sideband.is_object() ||
        !FlexData(a->sideband).as_object().contains(
            genai::magi2::kRefineRows);
    const int n = (int)r->shape[0], H = (int)r->shape[1];
    std::vector<float> got((std::size_t)std::max(P, 0) * H);
    const auto* p =
        reinterpret_cast<const std::uint16_t*>((const void*)r->as_u8());
    for (std::size_t i = 0; i < got.size(); ++i) {
      const std::uint32_t u = (std::uint32_t)p[i] << 16;
      std::memcpy(&got[i], &u, 4);
    }
    const auto f32 = read_f32_(fs::path(g) / (std::string(nm) + "_fp32.bin"));
    const auto b16 = read_f32_(fs::path(g) / (std::string(nm) + "_bf16.bin"));
    const double d = rel_(got, f32), bar = rel_(b16, f32);
    std::printf("[magi2-base] refine rows, %s: base beat %s; %d of %d rows "
                "the prompt's (the preview golden's %d), %d the negative's; "
                "%.5f from the preview's fp32 (its bf16 %.5f)\n", nm,
                same_base ? "IDENTICAL" : "DIFFERENT", P, n, rows, n - P, d,
                bar);
    const bool ok = same_base && plain_unsaid && P == rows && n > P &&
                    got.size() == f32.size() && d <= 1.25 * bar;
    bad += ok ? 0 : 1;
  }
  std::error_code ec;
  fs::remove_all(t, ec);
  EXPECT_TRUE(bad == 0);
}

// THE FAMILY on a root of its own (the small golden's DiT with an index
// beside it): told by its files, its claim the plan's, and a generation
// through load + generate -- the conditioning as a conditioner hands it
// (bf16), the frame count and rate a generate-video stage passes -- the
// SAME latents as magi2::base::run on the same inputs, text- and
// image-to-video, at 25 and 12.5 fps; the audio handed back channel-major,
// the clip's frames and rate on the sideband; the live preview's clean
// estimate handed through the host's output seam every step.
//   VPIPE_MAGI2_BASE_GOLDEN       the small golden (the model)
//   VPIPE_MAGI2_BASE_LOOP_GOLDEN  dump_magi2_base_golden.py loop
#include "tp-pair-channel.h"

namespace {

// A MAGI-2 root around the base golden's model: its file linked in, an
// index naming its tensors, the latent statistics' file beside it.
fs::path
base_root_(const std::string& g, const char* tag)
{
  const fs::path root =
      fs::temp_directory_path() /
      (std::string("magi2-base-") + tag + "-" + std::to_string(::getpid()));
  std::error_code ec;
  fs::remove_all(root, ec);
  fs::create_directories(root, ec);
  fs::create_symlink(fs::path(g) / "model.safetensors",
                     root / "model.safetensors", ec);
  fs::create_symlink(fs::path(g) / "config.json", root / "config.json", ec);
  const auto w = genai::MetalLlamaWeights::open_model(g);
  if (!w.has_value()) { return {}; }
  FlexData wm = FlexData::make_object();
  for (const std::string& nm : w->tensor_names()) {
    wm.as_object().insert(nm, FlexData::make_string("model.safetensors"));
  }
  FlexData idx = FlexData::make_object();
  idx.as_object().insert("weight_map", wm);
  std::ofstream(root / "model.safetensors.index.json") << idx.to_json();
  std::ofstream(root / "audio_latent_stats.safetensors");
  return root;
}

}  // namespace

TEST(magi2_base_stage, the_family_generates_as_the_loop)
{
  const std::string g = env_("VPIPE_MAGI2_BASE_GOLDEN");
  const std::string lg = env_("VPIPE_MAGI2_BASE_LOOP_GOLDEN");
  if (g.empty() || lg.empty()) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  // The root: the golden's file linked in, an index naming its tensors,
  // the latent statistics' file beside it.
  const fs::path root = fs::temp_directory_path() /
                        ("magi2-base-root-" + std::to_string(::getpid()));
  std::error_code ec;
  fs::remove_all(root, ec);
  fs::create_directories(root, ec);
  fs::create_symlink(fs::path(g) / "model.safetensors",
                     root / "model.safetensors", ec);
  fs::create_symlink(fs::path(g) / "config.json", root / "config.json", ec);
  {
    const auto w = genai::MetalLlamaWeights::open_model(g);
    ASSERT_TRUE(w.has_value());
    FlexData wm = FlexData::make_object();
    for (const std::string& nm : w->tensor_names()) {
      wm.as_object().insert(nm, FlexData::make_string("model.safetensors"));
    }
    FlexData idx = FlexData::make_object();
    idx.as_object().insert("weight_map", wm);
    std::ofstream(root / "model.safetensors.index.json") << idx.to_json();
  }
  std::ofstream(root / "audio_latent_stats.safetensors");
  ASSERT_TRUE(genai::magi2::is_base_root(root.string()));
  genai::VideoModelFamily* fam =
      genai::VideoModelRegistry::get().find("magi2-base");
  ASSERT_TRUE(fam != nullptr);
  if (fam == nullptr) { return; }
  EXPECT_TRUE(fam->claims(root.string(), ""));
  genai::magi2::DitPlan p;
  ASSERT_TRUE(genai::magi2::dit_plan(root.string(), &p));
  const auto hold = fam->declare_holdings(root.string());
  EXPECT_TRUE(hold.size() == 1 &&
              hold[0].preload == genai::magi2::dit_preload_bytes(p) &&
              hold[0].floor == genai::magi2::dit_floor_bytes(p));
  int bad = 0;
  for (const char* nm : {"t2v", "i2v"}) {
    const fs::path d = fs::path(lg) / nm;
    const FlexData meta = read_json_(d / "meta.json");
    auto o = meta.as_object();
    const int T = (int)o.at("T").as_int(0), h = (int)o.at("H").as_int(0),
              w = (int)o.at("W").as_int(0), A = (int)o.at("A").as_int(0),
              L = (int)o.at("L").as_int(0);
    const double fps = o.at("fps").as_real(25.0);
    const int tail = fps == 25.0 ? 1 : 0;
    const int frames = 1 + 4 * (T - 1) + tail;
    // The conditioning as a conditioner hands it: bf16.
    const auto tf = read_f32_(d / "text.f32");
    std::vector<std::uint16_t> tb(tf.size());
    std::vector<float> tr(tf.size());
    for (std::size_t i = 0; i < tf.size(); ++i) {
      std::uint32_t u;
      std::memcpy(&u, &tf[i], 4);
      u += 0x7FFF + ((u >> 16) & 1);
      tb[i] = (std::uint16_t)(u >> 16);
      const std::uint32_t v = (std::uint32_t)tb[i] << 16;
      std::memcpy(&tr[i], &v, 4);
    }
    std::vector<float> ff;
    if (o.at("i2v").as_bool(false)) { ff = read_f32_(d / "first_frame.f32"); }
    genai::VideoModelCreateArgs args;
    args.root = root.string();
    args.metal = mc;
    args.session = &sess;
    args.width = 16 * w;
    args.height = 16 * h;
    args.frames = frames;
    auto gen = fam->load(args);
    ASSERT_TRUE(gen != nullptr);
    if (gen == nullptr) { return; }
    genai::VideoGenRequest req;
    req.cond = tb.data();
    req.cond_rows = L;
    req.cond_dim = p.cfg.text_c;
    req.width = 16 * w;
    req.height = 16 * h;
    req.frames = fam->align_frames(root.string(), frames);
    req.fps = fps;
    req.steps = (int)o.at("steps").as_int(0);
    req.seed = (std::uint64_t)o.at("seed").as_int(0);
    if (!ff.empty()) {
      req.ref = ff.data();
      req.ref_shape = {p.cfg.video_c, 1, h, w};
    }
    // The live preview through the host's output seam: every step asked
    // for the clean estimate by its name, each handed [z, T, h, w] f32,
    // the last one the clip.
    int asked = 0, shown = 0;
    bool shaped = true;
    std::vector<float> last;
    req.output_wanted = [&](std::string_view name, int, int) {
      ++asked;
      return name == genai::kOutputPreviewX0;
    };
    req.output = [&](std::string_view name, int, int,
                     const genai::NamedTensor& t) {
      if (name != genai::kOutputPreviewX0) { return; }
      ++shown;
      shaped = shaped &&
               t.shape == std::vector<int>{p.cfg.video_c, T, h, w};
      const auto* f = static_cast<const float*>(t.data);
      last.assign(f, f + (std::size_t)p.cfg.video_c * T * h * w);
    };
    genai::VideoGenResult res;
    const bool ok = gen->generate(req, &res);
    EXPECT_TRUE(ok);
    EXPECT_TRUE(asked == req.steps && shown == req.steps && shaped &&
                last == res.video);
    gen.reset();
    // The loop itself, on the same inputs.
    auto ws = genai::WeightSet::open(root.string(), nullptr);
    genai::MetalMagi2Dit::Config cfg = p.cfg;
    std::string err;
    auto dit = genai::MetalMagi2Dit::load(ws, mc, cfg, &err);
    ASSERT_TRUE(dit != nullptr);
    if (dit == nullptr) { return; }
    genai::magi2::base::Run r;
    r.T = T;
    r.h = h;
    r.w = w;
    r.audio_len = A;
    r.steps = req.steps;
    r.fps = fps;
    r.seed = req.seed;
    r.text = tr.data();
    r.text_len = L;
    r.first_frame = ff.empty() ? nullptr : ff.data();
    std::vector<float> vid, aud;
    EXPECT_TRUE(genai::magi2::base::run(*dit, r, &vid, &aud, &err));
    bool same_v = res.video == vid &&
                  res.video_shape == std::vector<int>{p.cfg.video_c, T, h, w};
    bool same_a = res.audio.size() == aud.size() &&
                  res.audio_shape == std::vector<int>{1, 64, A};
    for (int t = 0; same_a && t < A; ++t) {
      for (int ch = 0; ch < 64; ++ch) {
        if (res.audio[(std::size_t)ch * A + t] !=
            aud[(std::size_t)t * 64 + ch]) {
          same_a = false;
          break;
        }
      }
    }
    int sf = -1;
    double sfps = 0.0;
    if (res.sideband.is_object()) {
      auto so = res.sideband.as_object();
      if (so.contains("frames")) { sf = (int)so.at("frames").as_int(0); }
      if (so.contains("fps")) { sfps = so.at("fps").as_real(0.0); }
    }
    // Against the reference's fp32 loop: printed, not held -- the family
    // cannot force fp32's MoE picks, and a random model's routing is full
    // of near ties (magi2.base_loop_is_the_releases holds the accuracy
    // with the picks forced).
    const auto v32 = read_f32_(d / "video_fp32.f32");
    const auto vb = read_f32_(d / "video_bf16.f32");
    const double dv = rel_(res.video, v32), bv = rel_(vb, v32);
    std::printf("[magi2-base] %s: video %s, audio %s the loop's; frames %d "
                "at %.1f fps (asked %d); %.5f from fp32 (ref bf16 %.5f)\n",
                nm, same_v ? "IDENTICAL to" : "DIFFERENT from",
                same_a ? "identical to" : "DIFFERENT from", sf, sfps,
                frames, dv, bv);
    bad += (same_v && same_a && sf == frames && sfps == fps) ? 0 : 1;
    if (std::string(nm) != "t2v") { continue; }
    // R2V: the same request with references on its list (a picture, a
    // clip with its own track, a standalone soundtrack), as generate-video
    // hands them -- the family's clip the loop's with the same references,
    // bit for bit, and not the clip without them.
    std::mt19937 rng(7);
    std::normal_distribution<float> nd;
    auto randv = [&](std::size_t n) {
      std::vector<float> v(n);
      for (float& x : v) { x = nd(rng); }
      return v;
    };
    const int C = p.cfg.video_c;
    std::vector<float> ri = randv((std::size_t)C * h * w);
    std::vector<float> rv = randv((std::size_t)C * 2 * h * w);
    std::vector<float> ra = randv((std::size_t)5 * 64);
    std::vector<float> rt = randv((std::size_t)4 * 64);
    auto item = [](std::vector<float>& v, std::vector<int> shape,
                   std::string_view kind, int parent) {
      genai::NamedTensor t;
      t.data = v.data();
      t.shape = std::move(shape);
      t.set_dtype(genai::named_tensor::kF32);
      bag::set_text(t.extra, genai::reference::kKind, kind);
      if (parent >= 0) {
        bag::set_integer(t.extra, genai::reference::kParent, parent);
      }
      return t;
    };
    const std::vector<genai::NamedTensor> refs{
        item(ri, {C, 1, h, w}, genai::reference::kImage, -1),
        item(rv, {C, 2, h, w}, genai::reference::kVideo, -1),
        item(rt, {4, 64}, genai::reference::kAudio, 0),
        item(ra, {5, 64}, genai::reference::kAudio, -1)};
    req.references = refs;
    req.output_wanted = nullptr;
    req.output = nullptr;
    auto gen2 = fam->load(args);
    genai::VideoGenResult r2;
    EXPECT_TRUE(gen2 != nullptr && gen2->generate(req, &r2));
    gen2.reset();
    r.ref_images = {{ri.data(), 1, h, w}};
    r.ref_videos = {{rv.data(), 2, h, w}};
    r.ref_audios = {{rt.data(), 4, 0}, {ra.data(), 5, -1}};
    std::vector<float> vid2, aud2;
    EXPECT_TRUE(genai::magi2::base::run(*dit, r, &vid2, &aud2, &err));
    const bool r2v_same = r2.video == vid2;
    const bool moved = rel_(r2.video, res.video) > 1e-3;
    std::printf("[magi2-base] r2v: video %s the loop's with the same "
                "references, %.4f from the clip without them\n",
                r2v_same ? "IDENTICAL to" : "DIFFERENT from",
                rel_(r2.video, res.video));
    bad += (r2v_same && moved) ? 0 : 1;
  }
  fs::remove_all(root, ec);
  EXPECT_TRUE(bad == 0);
}

// A DiT GIVEN APART (feature magi2-dit-dir/1): MAGI-2's FRAME -- its
// index and audio_latent_stats, no shards -- as the root, the DiT named by
// the model config's `dit_dir`, as a folder and as ONE file ComfyUI saved
// (every name under model.diffusion_model.). Each makes the clip the root
// holding its own DiT makes, BIT FOR BIT; the plan claims the DiT under its
// own path; the split's widths and the checkpoint id come from the given
// weights. A frame with no DiT given is refused by name, and so is a
// dit_dir that is not MAGI-2's base DiT.
//   VPIPE_MAGI2_BASE_GOLDEN, VPIPE_MAGI2_BASE_LOOP_GOLDEN
TEST(magi2_base_stage, a_dit_given_apart_makes_the_roots_clip)
{
  const std::string g = env_("VPIPE_MAGI2_BASE_GOLDEN");
  const std::string lg = env_("VPIPE_MAGI2_BASE_LOOP_GOLDEN");
  if (g.empty() || lg.empty()) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  const fs::path top = fs::temp_directory_path() /
                       ("magi2-dit-apart-" + std::to_string(::getpid()));
  std::error_code ec;
  fs::remove_all(top, ec);
  const fs::path root = top / "own", frame = top / "frame",
                 cdir = top / "comfy";
  for (const fs::path& d : {root, frame, cdir}) {
    fs::create_directories(d, ec);
  }
  const auto w = genai::MetalLlamaWeights::open_model(g);
  ASSERT_TRUE(w.has_value());
  if (!w.has_value()) { return; }
  {
    FlexData wm = FlexData::make_object();
    for (const std::string& nm : w->tensor_names()) {
      wm.as_object().insert(nm, FlexData::make_string("model.safetensors"));
    }
    FlexData idx = FlexData::make_object();
    idx.as_object().insert("weight_map", wm);
    for (const fs::path& d : {root, frame}) {
      std::ofstream(d / "model.safetensors.index.json") << idx.to_json();
      std::ofstream(d / "audio_latent_stats.safetensors");
    }
  }
  fs::create_symlink(fs::path(g) / "model.safetensors",
                     root / "model.safetensors", ec);
  fs::create_symlink(fs::path(g) / "config.json", root / "config.json", ec);
  // ComfyUI's save: one file, every name prefixed; its config beside it.
  const fs::path cfile = cdir / "magi2_comfy.safetensors";
  {
    const fs::path tmp = cdir / "w";
    genai::SafetensorsWriter wr(tmp.string(), ~0ull >> 1);
    for (const std::string& nm : w->tensor_names()) {
      const auto* ti = w->info(nm);
      std::vector<std::uint8_t> b((std::size_t)ti->nbytes);
      ASSERT_TRUE(w->read_into(nm, b.data(), b.size()));
      ASSERT_TRUE(wr.add("model.diffusion_model." + nm, ti->dtype, ti->shape,
                         b.data(), b.size()));
    }
    ASSERT_TRUE(wr.close());
    for (const auto& e : fs::directory_iterator(tmp)) {
      if (e.path().extension() == ".safetensors") {
        fs::rename(e.path(), cfile, ec);
      }
    }
    fs::remove_all(tmp, ec);
  }
  fs::create_symlink(fs::path(g) / "config.json", cdir / "config.json", ec);
  using genai::magi2::is_base_root;
  ASSERT_TRUE(is_base_root(root.string()) && is_base_root(frame.string()));
  EXPECT_TRUE(genai::magi2::base_root_has_dit(root.string()) &&
              !genai::magi2::base_root_has_dit(frame.string()));
  genai::VideoModelFamily* fam =
      genai::VideoModelRegistry::get().find("magi2-base");
  ASSERT_TRUE(fam != nullptr);
  if (fam == nullptr) { return; }
  auto cfg_of = [](const std::string& d) {
    FlexData c = FlexData::make_object();
    c.as_object().insert("model_family", FlexData::make_string("magi2-base"));
    if (!d.empty()) {
      c.as_object().insert("dit_dir", FlexData::make_string(d));
    }
    return c;
  };
  // Refusals, by name: a frame with no DiT, a dit_dir that is not one.
  std::string why;
  const FlexData none = cfg_of("");
  EXPECT_TRUE(!genai::magi2::base_dit_checked(frame.string(), &none,
                                              nullptr, &why) &&
              why.find("frame with no DiT") != std::string::npos);
  std::printf("[magi2-base] no DiT: %s\n", why.c_str());
  const FlexData bad = cfg_of(frame.string());
  EXPECT_TRUE(!genai::magi2::base_dit_checked(frame.string(), &bad, nullptr,
                                              &why) &&
              why.rfind("dit_dir: ", 0) == 0);
  std::printf("[magi2-base] not a DiT: %s\n", why.c_str());
  auto* tpx = static_cast<genai::VideoTensorParallel*>(
      fam->query_extension(genai::kVideoTensorParallelExt));
  int nh0 = 0, nf0 = 0, nh = 0, nf = 0;
  ASSERT_TRUE(tpx != nullptr &&
              tpx->tp_widths(root.string(), nullptr, &nh0, &nf0, &why));
  EXPECT_TRUE(!tpx->tp_widths(frame.string(), &none, &nh, &nf, &why));
  {
    genai::VideoModelCreateArgs a;
    a.root = frame.string();
    a.metal = mc;
    a.model_config = &none;
    EXPECT_TRUE(fam->load(a) == nullptr);   // said nowhere: no session
  }
  // The run: the root's own DiT, then the frame's two given DiTs.
  const fs::path d = fs::path(lg) / "t2v";
  const FlexData meta = read_json_(d / "meta.json");
  auto o = meta.as_object();
  const int T = (int)o.at("T").as_int(0), h = (int)o.at("H").as_int(0),
            wd = (int)o.at("W").as_int(0), L = (int)o.at("L").as_int(0);
  const double fps = o.at("fps").as_real(25.0);
  const int frames = 1 + 4 * (T - 1) + (fps == 25.0 ? 1 : 0);
  genai::magi2::DitPlan p;
  ASSERT_TRUE(genai::magi2::dit_plan(root.string(), &p));
  const auto tf = read_f32_(d / "text.f32");
  std::vector<std::uint16_t> tb(tf.size());
  for (std::size_t i = 0; i < tf.size(); ++i) {
    std::uint32_t u;
    std::memcpy(&u, &tf[i], 4);
    u += 0x7FFF + ((u >> 16) & 1);
    tb[i] = (std::uint16_t)(u >> 16);
  }
  auto run = [&](const fs::path& r, const FlexData* mcfg,
                 genai::VideoGenResult* res) {
    genai::VideoModelCreateArgs args;
    args.root = r.string();
    args.metal = mc;
    args.session = &sess;
    args.width = 16 * wd;
    args.height = 16 * h;
    args.frames = frames;
    args.model_config = mcfg;
    auto gen = fam->load(args);
    if (gen == nullptr) { return false; }
    genai::VideoGenRequest req;
    req.cond = tb.data();
    req.cond_rows = L;
    req.cond_dim = p.cfg.text_c;
    req.width = 16 * wd;
    req.height = 16 * h;
    req.frames = fam->align_frames(r.string(), frames);
    req.fps = fps;
    req.steps = (int)o.at("steps").as_int(0);
    req.seed = (std::uint64_t)o.at("seed").as_int(0);
    req.model_config = mcfg;
    return gen->generate(req, res);
  };
  genai::VideoGenResult own;
  ASSERT_TRUE(run(root, nullptr, &own));
  int bad_n = 0;
  for (const fs::path& dit : {fs::path(g), cfile}) {
    const FlexData mcfg = cfg_of(dit.string());
    genai::VideoGenResult res;
    const bool ok = run(frame, &mcfg, &res);
    const bool same = ok && res.video == own.video && res.audio == own.audio;
    // The plan: the DiT claimed and held under its own path.
    auto* plan = static_cast<genai::VideoConfigPlan*>(
        fam->query_extension(genai::kVideoConfigPlanExt));
    genai::VideoPlanContext ctx;
    ctx.model_config = &mcfg;
    const auto cl = plan != nullptr
                        ? plan->config_resources(frame.string(), ctx)
                        : std::vector<ResourceClaim>{};
    const auto hl = plan != nullptr
                        ? plan->config_holdings(frame.string(), ctx)
                        : std::vector<StageHolding>{};
    const bool claimed = !cl.empty() && cl[0].key == dit.string() &&
                         !hl.empty() && hl[0].source == dit.string() &&
                         hl[0].preload == genai::magi2::dit_preload_bytes(p);
    const bool widths =
        tpx->tp_widths(frame.string(), &mcfg, &nh, &nf, &why) &&
        nh == nh0 && nf == nf0;
    const auto wg = genai::MetalLlamaWeights::open_model(dit.string());
    const bool id = wg.has_value() &&
                    genai::magi2::checkpoint_id(*wg) ==
                        genai::magi2::checkpoint_id(*w);
    std::printf("[magi2-base] frame + dit_dir %s: clip %s the root's; "
                "claimed under it %s; widths %s; checkpoint id %s\n",
                dit.filename().c_str(),
                same ? "IDENTICAL to" : "DIFFERENT from",
                claimed ? "yes" : "NO", widths ? "the same" : "DIFFERENT",
                id ? "the same" : "DIFFERENT");
    bad_n += (same && claimed && widths && id) ? 0 : 1;
  }
  fs::remove_all(top, ec);
  EXPECT_TRUE(bad_n == 0);
}

// THE CODECS through the registered VAE family on MAGI-2's root (the
// release's transformer directory; TurboVAED and EAR found in the models
// directory): the turbo decoder within 1.5x the reference's bf16 distance
// with a 25 fps clip's tail frame -- the last frame again -- after it,
// and EAR's soundtrack as the release decodes it, from the channel-major
// latent generate-video hands on; each holding what it declares.
//   VPIPE_MAGI2_BASE_TEST_MODEL_PATH  sand-ai/MAGI-2 (beside its parts)
//   VPIPE_MAGI2_TURBO_GOLDEN          golden-turbo-9x6x8
//   VPIPE_MAGI2_EAR_GOLDEN            golden-ear
TEST(magi2_base_stage, the_codecs_decode_as_the_release)
{
  const std::string root = env_("VPIPE_MAGI2_BASE_TEST_MODEL_PATH");
  const std::string tg = env_("VPIPE_MAGI2_TURBO_GOLDEN");
  const std::string eg = env_("VPIPE_MAGI2_EAR_GOLDEN");
  if (root.empty() || tg.empty() || eg.empty()) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  genai::VaeModelFamily* fam =
      genai::VaeModelRegistry::get().find("magi2-base");
  ASSERT_TRUE(fam != nullptr);
  if (fam == nullptr) { return; }
  EXPECT_TRUE(fam->claims(root, root, ""));
  genai::VaeModelCreateArgs args;
  args.root = root;
  args.vae_dir = root;
  args.metal = mc;
  args.session = &sess;
  // The video decoder.
  {
    auto dec = fam->load_decoder(args);
    ASSERT_TRUE(dec != nullptr);
    if (dec == nullptr) { return; }
    const auto hv = fam->declare_holdings(root, genai::VaeModelFamily::kRoleVideo);
    EXPECT_TRUE(hv.size() == 1 && hv[0].preload == dec->resident_bytes());
    const FlexData meta = read_json_(fs::path(tg) / "meta.json");
    auto o = meta.as_object();
    const int T = (int)o.at("T").as_int(0), H = (int)o.at("H").as_int(0),
              W = (int)o.at("W").as_int(0), F = (int)o.at("frames").as_int(0);
    const auto lat = read_f32_(fs::path(tg) / "latent.bin");
    const auto v32 = read_f32_(fs::path(tg) / "video_fp32.bin");
    const double bar = o.at("bar").as_real(0.0);
    genai::VaeDecodeRequest req;
    req.latent = lat.data();
    req.shape = {48, T, H, W};
    req.fps = 25.0;
    std::vector<float> got;
    int n = 0;
    const std::size_t plane = (std::size_t)16 * H * 16 * W;
    std::string err;
    const bool ok = dec->decode(req, [&](const genai::VaeFrameChunk& c) {
      n = c.n;
      got.assign(c.rgb, c.rgb + (std::size_t)3 * c.n * plane);
      return true;
    }, &err);
    EXPECT_TRUE(ok && n == F + 1);
    // The clip's frames against the reference, the tail the last again.
    std::vector<float> head;
    bool tail_ok = n == F + 1;
    for (int ch = 0; ch < 3 && tail_ok; ++ch) {
      const float* c0 = got.data() + (std::size_t)ch * n * plane;
      head.insert(head.end(), c0, c0 + (std::size_t)F * plane);
      tail_ok = std::equal(c0 + (std::size_t)(F - 1) * plane,
                           c0 + (std::size_t)F * plane,
                           c0 + (std::size_t)F * plane);
    }
    const double d = rel_(head, v32);
    std::printf("[magi2-base] turbo: %d frames (%d + the tail, %s), %.5f "
                "from fp32 (ref bf16 %.5f); holds %zu B\n", n, F,
                tail_ok ? "the last again" : "NOT the last", d, bar,
                (std::size_t)dec->resident_bytes());
    EXPECT_TRUE(tail_ok && d <= 1.5 * bar);
  }
  // The soundtrack.
  {
    auto dec = fam->load_audio_decoder(args);
    ASSERT_TRUE(dec != nullptr);
    if (dec == nullptr) { return; }
    const auto ha = fam->declare_holdings(root, genai::VaeModelFamily::kRoleAudio);
    EXPECT_TRUE(ha.size() == 1 && ha[0].preload == dec->resident_bytes());
    const FlexData meta = read_json_(fs::path(eg) / "meta.json");
    auto o = meta.as_object();
    const int A = (int)o.at("frames").as_int(0);
    const auto lat = read_f32_(fs::path(eg) / "latent.bin");   // [A, 64]
    const auto want = read_f32_(fs::path(eg) / "pcm.bin");
    std::vector<float> cm((std::size_t)64 * A);
    for (int t = 0; t < A; ++t) {
      for (int ch = 0; ch < 64; ++ch) {
        cm[(std::size_t)ch * A + t] = lat[(std::size_t)t * 64 + ch];
      }
    }
    genai::AudioVaeDecodeRequest req;
    req.latent = cm.data();
    req.shape = {1, 64, A};
    std::vector<float> pcm;
    std::vector<int> shape;
    std::string err;
    EXPECT_TRUE(dec->decode(req, &pcm, &shape, &err));
    // The release's 16-bit file clips; the golden does not.
    std::vector<float> wc = want;
    for (float& v : wc) { v = std::clamp(v, -1.0f, 1.0f); }
    const double d = rel_(pcm, wc);
    const double bar = o.at("bar_f16").as_real(0.0);
    std::printf("[magi2-base] EAR: [%d, %d] at %d Hz, %.5f from the "
                "reference (f16 emulation %.5f); holds %zu B\n",
                shape.size() == 2 ? shape[0] : -1,
                shape.size() == 2 ? shape[1] : -1, dec->sample_rate(), d,
                bar, (std::size_t)dec->resident_bytes());
    const bool shape_ok = shape.size() == 2 && shape[0] == 2 &&
                          shape[1] == A * 1024;
    EXPECT_TRUE(shape_ok && dec->sample_rate() == 44100 && d <= 1.5 * bar);
  }
}

// MAGI-2 SPLIT THROUGH ITS FAMILY: VideoTensorParallel's widths and two
// ranks loaded by load_rank (an even share: half the query heads, half
// the MoE heads with all their experts), each generator answering VideoTpClip, a clip's
// channel each, the two clips generated at once on two threads -- with the
// experts held, and streamed one head a slot (VPIPE_MAGI2_RESIDENT_MOE=0,
// VPIPE_MAGI2_HEAD_GROUP=1). Each arm: the ranks' clips BIT-IDENTICAL,
// video and soundtrack; each rank holding what the family's plan of its
// share books (VideoConfigPlan's holding: the held figure within 2% of
// what is held; the claim's floor its trunk and two slots, its held figure
// the share's whole). The unsplit clip's distance printed (free routes on
// a random model: near ties).
TEST(magi2_base_stage, two_ranks_make_the_clip)
{
  const std::string g = env_("VPIPE_MAGI2_BASE_GOLDEN");
  const std::string lg = env_("VPIPE_MAGI2_BASE_LOOP_GOLDEN");
  if (g.empty() || lg.empty()) { return; }
  Session sess[2];
  metal_compute::MetalCompute* mc[2] = {sess[0].metal_compute(),
                                        sess[1].metal_compute()};
  if (mc[0] == nullptr || mc[1] == nullptr) { return; }
  const fs::path root = base_root_(g, "tp");
  ASSERT_TRUE(!root.empty() && genai::magi2::is_base_root(root.string()));
  genai::VideoModelFamily* fam =
      genai::VideoModelRegistry::get().find("magi2-base");
  ASSERT_TRUE(fam != nullptr);
  if (fam == nullptr) { return; }
  auto* tpx = static_cast<genai::VideoTensorParallel*>(
      fam->query_extension(genai::kVideoTensorParallelExt));
  auto* cplan = static_cast<genai::VideoConfigPlan*>(
      fam->query_extension(genai::kVideoConfigPlanExt));
  ASSERT_TRUE(tpx != nullptr && cplan != nullptr);
  if (tpx == nullptr || cplan == nullptr) { return; }
  int nh = 0, nf = 0;
  std::string err;
  ASSERT_TRUE(tpx->tp_widths(root.string(), nullptr, &nh, &nf, &err));
  genai::magi2::DitPlan p;
  ASSERT_TRUE(genai::magi2::dit_plan(root.string(), &p));
  EXPECT_TRUE(nh == p.cfg.n_q && nf == p.cfg.moe_heads);
  const fs::path d = fs::path(lg) / "t2v";
  const FlexData meta = read_json_(d / "meta.json");
  auto o = meta.as_object();
  const int T = (int)o.at("T").as_int(0), h = (int)o.at("H").as_int(0),
            w = (int)o.at("W").as_int(0), L = (int)o.at("L").as_int(0);
  const double fps = o.at("fps").as_real(25.0);
  const int frames = 1 + 4 * (T - 1) + (fps == 25.0 ? 1 : 0);
  const auto tf = read_f32_(d / "text.f32");
  std::vector<std::uint16_t> tb(tf.size());
  for (std::size_t i = 0; i < tf.size(); ++i) {
    std::uint32_t u;
    std::memcpy(&u, &tf[i], 4);
    u += 0x7FFF + ((u >> 16) & 1);
    tb[i] = (std::uint16_t)(u >> 16);
  }
  auto request = [&]() {
    genai::VideoGenRequest req;
    req.cond = tb.data();
    req.cond_rows = L;
    req.cond_dim = p.cfg.text_c;
    req.width = 16 * w;
    req.height = 16 * h;
    req.frames = frames;
    req.fps = fps;
    req.steps = (int)o.at("steps").as_int(0);
    req.seed = (std::uint64_t)o.at("seed").as_int(0);
    return req;
  };
  // ...and MAGI-2's FRAME with the DiT given apart (`dit_dir`): the
  // split's widths, the share's plan and the ranks off the given weights.
  const fs::path frame = root.parent_path() / (root.filename().string() +
                                               "-frame");
  {
    std::error_code fec;
    fs::remove_all(frame, fec);
    fs::create_directories(frame, fec);
    fs::copy_file(root / "model.safetensors.index.json",
                  frame / "model.safetensors.index.json", fec);
    std::ofstream(frame / "audio_latent_stats.safetensors");
  }
  std::vector<float> split_clip;
  FlexData apart = FlexData::make_object();
  apart.as_object().insert("model_family",
                           FlexData::make_string("magi2-base"));
  apart.as_object().insert("dit_dir", FlexData::make_string(g));
  const FlexData* mcfg = nullptr;
  fs::path at = root;
  auto args_of = [&](int r) {
    genai::VideoModelCreateArgs a;
    a.root = at.string();
    a.model_config = mcfg;
    a.metal = mc[r];
    a.session = &sess[r];
    a.width = 16 * w;
    a.height = 16 * h;
    a.frames = frames;
    return a;
  };
  // The unsplit clip.
  genai::VideoGenResult whole;
  {
    auto gen = fam->load(args_of(0));
    ASSERT_TRUE(gen != nullptr);
    if (gen == nullptr) { return; }
    EXPECT_TRUE(gen->query_extension(genai::kVideoTpClipExt) == nullptr);
    ASSERT_TRUE(gen->generate(request(), &whole));
  }
  int bad = 0;
  for (int mode = 0; mode < 3; ++mode) {
    if (mode == 2) {
      at = frame;
      mcfg = &apart;
      int fh = 0, ff = 0;
      EXPECT_TRUE(tpx->tp_widths(frame.string(), &apart, &fh, &ff, &err) &&
                  fh == nh && ff == nf);
    }
    if (mode == 1) {
      ::setenv("VPIPE_MAGI2_RESIDENT_MOE", "0", 1);
      ::setenv("VPIPE_MAGI2_HEAD_GROUP", "1", 1);
    }
    std::unique_ptr<genai::VideoGenerator> gen[2];
    genai::TpShare sh[2];
    bool booked = true;
    for (int r = 0; r < 2; ++r) {
      sh[r].rank = r;
      sh[r].ranks = 2;
      sh[r].n_heads = nh;
      sh[r].n_ffn = nf;
      sh[r].head0 = r == 0 ? 0 : nh / 2;
      sh[r].head1 = r == 0 ? nh / 2 : nh;
      sh[r].ffn0 = r == 0 ? 0 : nf / 2;
      sh[r].ffn1 = r == 0 ? nf / 2 : nf;
      gen[r] = tpx->load_rank(args_of(r), sh[r]);
      ASSERT_TRUE(gen[r] != nullptr);
      if (gen[r] == nullptr) { break; }
      genai::VideoPlanContext ctx;
      ctx.tp = &sh[r];
      ctx.model_config = mcfg;
      const auto hold = cplan->config_holdings(at.string(), ctx);
      const auto cl = cplan->config_resources(at.string(), ctx);
      genai::magi2::DitPlan sp;
      genai::magi2::dit_plan(root.string(), sh[r], &sp);
      const std::size_t held = gen[r]->resident_bytes();
      const std::size_t want =
          mode != 1 ? hold.empty() ? 0 : hold[0].preload
                    : hold.empty() ? 0 : hold[0].floor;
      std::int64_t chb = -1;
      if (!cl.empty() && cl[0].extra.is_object() &&
          cl[0].extra.as_object().contains(model_memory::kClaimHeldBytes)) {
        chb = cl[0].extra.as_object()
                  .at(model_memory::kClaimHeldBytes)
                  .as_int(-1);
      }
      const bool ok = hold.size() == 1 && cl.size() == 1 &&
                      held <= want && want - held <= want / 50 &&
                      cl[0].floor_bytes == hold[0].floor &&
                      chb == (std::int64_t)hold[0].preload &&
                      hold[0].preload < genai::magi2::dit_preload_bytes(p);
      std::printf("[magi2-base] rank %d (%s): holds %zu B, the share's plan "
                  "%zu (whole model %zu)\n", r,
                  mode == 0   ? "experts held"
                  : mode == 1 ? "a head a slot"
                              : "a frame, its DiT given apart", held, want,
                  genai::magi2::dit_preload_bytes(p));
      booked = booked && ok;
    }
    ::unsetenv("VPIPE_MAGI2_RESIDENT_MOE");
    ::unsetenv("VPIPE_MAGI2_HEAD_GROUP");
    if (gen[0] == nullptr || gen[1] == nullptr) { break; }
    auto link = std::make_shared<PairLink>();
    genai::VideoGenResult res[2];
    bool ok[2] = {false, false};
    for (int r = 0; r < 2; ++r) {
      auto* clip = static_cast<genai::VideoTpClip*>(
          gen[r]->query_extension(genai::kVideoTpClipExt));
      ASSERT_TRUE(clip != nullptr);
      if (clip == nullptr) { return; }
      ASSERT_TRUE(clip->begin_tp_generation(
          std::make_shared<PairChannel>(link, r), {}, &err));
    }
    std::thread t([&]() { ok[1] = gen[1]->generate(request(), &res[1]); });
    ok[0] = gen[0]->generate(request(), &res[0]);
    t.join();
    for (int r = 0; r < 2; ++r) {
      static_cast<genai::VideoTpClip*>(
          gen[r]->query_extension(genai::kVideoTpClipExt))
          ->end_tp_generation();
    }
    const bool same = ok[0] && ok[1] && res[0].video == res[1].video &&
                      res[0].audio == res[1].audio;
    std::printf("[magi2-base] two ranks (%s): clips %s; %.5f from the "
                "unsplit clip (video), %.5f (soundtrack); held %s\n",
                mode == 0   ? "experts held"
                  : mode == 1 ? "a head a slot"
                              : "a frame, its DiT given apart",
                same ? "IDENTICAL" : "DIFFERENT",
                rel_(res[0].video, whole.video),
                rel_(res[0].audio, whole.audio),
                booked ? "as booked" : "NOT AS BOOKED");
    // The frame's ranks make the root's ranks' clip, bit for bit.
    if (mode == 0) { split_clip = res[0].video; }
    const bool as_root = mode != 2 || res[0].video == split_clip;
    if (mode == 2) {
      std::printf("[magi2-base] the frame's split clip %s the root's\n",
                  as_root ? "IDENTICAL to" : "DIFFERENT from");
    }
    bad += same && booked && as_root ? 0 : 1;
  }
  std::error_code ec;
  fs::remove_all(root, ec);
  fs::remove_all(frame, ec);
  EXPECT_TRUE(bad == 0);
}

// THE REFINE AS AN OPTION ON THE BASE MODEL: MAGI-2-preview's refiner
// after the base's denoise, as the preview family runs it. A ckpt/ of the
// release's shape -- base/ (the small base golden) beside refiner/ (the
// small refiner golden) -- the family told to refine by the model config,
// its refine conditioning ([prompt | negative] rows, the split on the
// conditioning's sideband) on the negative port. Held:
//   * the clip BIT-IDENTICAL to base::run then run_refine on the same
//     inputs (the re-noise from the seed + 1), video [48, 2T - 1, H, W];
//     the soundtrack the base's;
//   * the clip said 25 fps, 4 (2T - 2) + 1 frames and the tail frame;
//   * the progress over both stages' steps;
//   * the plan: the refiner claimed at what the load holds, its holding
//     apart (VideoHeldBySource == what it holds), the output clip the
//     refined one, the denoise scratch at least the refine's;
//   * refused: a 25 fps clip, a refine without its conditioning.
//   VPIPE_MAGI2_BASE_GOLDEN     magi2-base/golden-small
//   VPIPE_MAGI2_REFINER_GOLDEN  magi2/golden-refiner-small
TEST(magi2_base_stage, the_family_refines_as_the_preview_does)
{
  const std::string g = env_("VPIPE_MAGI2_BASE_GOLDEN");
  const std::string rg = env_("VPIPE_MAGI2_REFINER_GOLDEN");
  if (g.empty() || rg.empty()) { return; }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  const fs::path top = fs::temp_directory_path() /
                       ("magi2-base-refine-" + std::to_string(::getpid()));
  std::error_code ec;
  fs::remove_all(top, ec);
  auto link_dir = [&](const std::string& src, const fs::path& dst) {
    fs::create_directories(dst, ec);
    fs::create_symlink(fs::path(src) / "model.safetensors",
                       dst / "model.safetensors", ec);
    const auto w = genai::MetalLlamaWeights::open_model(src);
    if (!w.has_value()) { return false; }
    FlexData wm = FlexData::make_object();
    for (const std::string& nm : w->tensor_names()) {
      wm.as_object().insert(nm, FlexData::make_string("model.safetensors"));
    }
    FlexData idx = FlexData::make_object();
    idx.as_object().insert("weight_map", wm);
    std::ofstream(dst / "model.safetensors.index.json") << idx.to_json();
    return true;
  };
  const fs::path root = top / "ckpt" / "base";
  const fs::path rdir = top / "ckpt" / "refiner";
  ASSERT_TRUE(link_dir(g, root) && link_dir(rg, rdir));
  fs::create_symlink(fs::path(g) / "config.json", root / "config.json", ec);
  std::ofstream(root / "audio_latent_stats.safetensors");
  genai::magi2::BaseLayout bl;
  ASSERT_TRUE(genai::magi2::resolve_base_layout(root.string(), &bl));
  EXPECT_TRUE(bl.refiner == rdir.string());
  genai::VideoModelFamily* fam =
      genai::VideoModelRegistry::get().find("magi2-base");
  ASSERT_TRUE(fam != nullptr);
  if (fam == nullptr) { fs::remove_all(top, ec); return; }
  genai::magi2::DitPlan p;
  genai::magi2::RefinerPlan rp;
  ASSERT_TRUE(genai::magi2::dit_plan(root.string(), &p) &&
              genai::magi2::refiner_plan(rdir.string(), &rp));

  // The base clip: T 2 at 12.5 fps (5 frames), 3 x 5 cells; refined to
  // 6 x 10 cells, 3 latents.
  const int T = 2, h = 3, w = 5, A = 18, L = 9, H = 6, W = 10;
  const int steps = 2, rsteps = 2;
  const std::uint64_t seed = 3;
  FlexData mcfg = FlexData::make_object();
  {
    auto o = mcfg.as_object();
    o.insert_or_assign("model_family", FlexData::make_string("magi2-base"));
    o.insert_or_assign("refine_width", FlexData::make_int(16 * W));
    o.insert_or_assign("refine_height", FlexData::make_int(16 * H));
    o.insert_or_assign("refine_steps", FlexData::make_int(rsteps));
  }
  // bf16 rows, as a conditioner hands them, and their f32 values.
  auto bf16 = [](const std::vector<float>& f, std::vector<std::uint16_t>* b,
                 std::vector<float>* r) {
    b->resize(f.size());
    r->resize(f.size());
    for (std::size_t i = 0; i < f.size(); ++i) {
      std::uint32_t u;
      std::memcpy(&u, &f[i], 4);
      u += 0x7FFF + ((u >> 16) & 1);
      (*b)[i] = (std::uint16_t)(u >> 16);
      const std::uint32_t v = (std::uint32_t)(*b)[i] << 16;
      std::memcpy(&(*r)[i], &v, 4);
    }
  };
  std::vector<std::uint16_t> tb, rb;
  std::vector<float> tr, rr;
  bf16(read_f32_(fs::path(g) / "t2v_12" / "text.f32"), &tb, &tr);
  ASSERT_TRUE((int)tr.size() == L * p.cfg.text_c);
  const int P = 4, N = 3, tc = rp.cfg.text_c;
  {
    std::vector<float> f((std::size_t)(P + N) * tc);
    std::uint32_t s = 12345;
    for (float& v : f) {
      s = s * 1664525u + 1013904223u;
      v = ((float)(s >> 8) / 16777216.0f - 0.5f) * 2.0f;
    }
    bf16(f, &rb, &rr);
  }
  FlexData csb = FlexData::make_object();
  csb.as_object().insert_or_assign(genai::magi2::kRefineRows,
                                   FlexData::make_int(P));

  // THE PLAN.
  auto* cp = static_cast<genai::VideoConfigPlan*>(
      fam->query_extension(genai::kVideoConfigPlanExt));
  ASSERT_TRUE(cp != nullptr);
  genai::VideoPlanContext ctx;
  ctx.model_config = &mcfg;
  bool claimed = false;
  for (const auto& c : cp->config_resources(root.string(), ctx)) {
    if (c.key != rdir.string()) { continue; }
    FlexData x = c.extra;
    claimed = x.is_object() &&
              x.as_object().contains(model_memory::kClaimHeldBytes) &&
              (std::size_t)x.as_object()
                      .at(model_memory::kClaimHeldBytes)
                      .as_int(0) == rp.weights();
  }
  bool held_apart = false;
  for (const auto& hh : cp->config_holdings(root.string(), ctx)) {
    held_apart = held_apart || (hh.source == rdir.string() &&
                                hh.preload == rp.weights());
  }
  int ow = 0, oh = 0, of = 0;
  double ofps = 0.0;
  const bool oc = cp->output_clip(root.string(), &mcfg, 16 * w, 16 * h, 5,
                                  &ow, &oh, &of, &ofps);
  const int To = 2 * T - 1;
  const int frames_out = 4 * (To - 1) + 1 + 1;
  genai::magi2::RefineAsk ra = genai::magi2::refine_ask(&mcfg);
  const std::size_t rs =
      genai::magi2::refine_scratch_bytes(rp, ra, 5);
  const std::size_t ds = cp->config_denoise_scratch_bytes(
      root.string(), 16 * w, 16 * h, 5, ctx);
  std::printf("[magi2-base] refine plan: refiner claimed %s, held apart "
              "%s; output %dx%d x %d at %.1f fps (%s); denoise scratch "
              "%zu >= refine %zu\n", claimed ? "at its held" : "NOT",
              held_apart ? "yes" : "NO", ow, oh, of, ofps,
              oc ? "refined" : "NOT", ds, rs);
  EXPECT_TRUE(claimed && held_apart && oc && ow == 16 * W &&
              oh == 16 * H && of == frames_out && ofps == 25.0 && ds >= rs);

  // THE FAMILY.
  genai::VideoModelCreateArgs args;
  args.root = root.string();
  args.metal = mc;
  args.session = &sess;
  args.width = 16 * w;
  args.height = 16 * h;
  args.frames = 5;
  args.model_config = &mcfg;
  auto gen = fam->load(args);
  ASSERT_TRUE(gen != nullptr);
  if (gen == nullptr) { fs::remove_all(top, ec); return; }
  genai::VideoGenRequest req;
  req.cond = tb.data();
  req.cond_rows = L;
  req.cond_dim = p.cfg.text_c;
  req.cond_sideband = &csb;
  req.neg = rb.data();
  req.neg_rows = P + N;
  req.width = 16 * w;
  req.height = 16 * h;
  req.frames = 5;
  req.fps = 12.5;
  req.steps = steps;
  req.seed = seed;
  req.model_config = &mcfg;
  int last_done = 0, last_total = 0;
  req.progress = [&](int d, int n) {
    last_done = d;
    last_total = n;
    return true;
  };
  // Refused first: a 25 fps clip, and a refine without its rows.
  genai::VideoGenResult bad;
  req.fps = 25.0;
  const bool at25 = gen->generate(req, &bad);
  req.fps = 12.5;
  req.neg = nullptr;
  const bool bare = gen->generate(req, &bad);
  req.neg = rb.data();
  EXPECT_TRUE(!at25 && !bare);
  genai::VideoGenResult res;
  ASSERT_TRUE(gen->generate(req, &res));
  auto* hs = static_cast<genai::VideoHeldBySource*>(
      gen->query_extension(genai::kVideoHeldBySourceExt));
  const std::size_t rheld =
      hs != nullptr ? hs->held_bytes(rdir.string()) : 0;
  gen.reset();

  // THE TWO STAGES BY HAND.
  std::vector<float> vid, aud, ref;
  std::string err;
  {
    auto ws = genai::WeightSet::open(root.string(), nullptr);
    auto dit = genai::MetalMagi2Dit::load(ws, mc, p.cfg, &err);
    ASSERT_TRUE(dit != nullptr);
    if (dit == nullptr) { fs::remove_all(top, ec); return; }
    genai::magi2::base::Run r;
    r.T = T;
    r.h = h;
    r.w = w;
    r.audio_len = A;
    r.steps = steps;
    r.fps = 12.5;
    r.seed = seed;
    r.text = tr.data();
    r.text_len = L;
    ASSERT_TRUE(genai::magi2::base::run(*dit, r, &vid, &aud, &err));
  }
  {
    auto ws = genai::WeightSet::open(rdir.string(), nullptr);
    auto rf = genai::MetalMagi2Refiner::load(ws, mc, rp.cfg, &err);
    ASSERT_TRUE(rf != nullptr);
    if (rf == nullptr) { fs::remove_all(top, ec); return; }
    genai::magi2::RefineRequest q;
    q.T = T;
    q.h = h;
    q.w = w;
    q.latent = vid.data();
    q.H = H;
    q.W = W;
    q.steps = rsteps;
    q.seed = seed + 1;
    q.cond = rr.data();
    q.cond_rows = P;
    q.neg = rr.data() + (std::size_t)P * tc;
    q.neg_rows = N;
    ASSERT_TRUE(genai::magi2::run_refine(*rf, q, &ref, &err));
  }
  const bool same_v =
      res.video == ref &&
      res.video_shape == std::vector<int>{p.cfg.video_c, To, H, W};
  bool same_a = res.audio.size() == aud.size();
  for (int t = 0; same_a && t < A; ++t) {
    for (int ch = 0; ch < 64; ++ch) {
      if (res.audio[(std::size_t)ch * A + t] !=
          aud[(std::size_t)t * 64 + ch]) {
        same_a = false;
        break;
      }
    }
  }
  int sf = -1;
  double sfps = 0.0;
  if (res.sideband.is_object()) {
    auto so = res.sideband.as_object();
    if (so.contains("frames")) { sf = (int)so.at("frames").as_int(0); }
    if (so.contains("fps")) { sfps = so.at("fps").as_real(0.0); }
  }
  std::printf("[magi2-base] refined: video %s, soundtrack %s; %d frames at "
              "%.1f fps; progress %d of %d; refiner held %zu of %zu "
              "booked\n", same_v ? "IDENTICAL" : "DIFFERENT",
              same_a ? "the base's" : "DIFFERENT", sf, sfps, last_done,
              last_total, rheld, rp.weights());
  EXPECT_TRUE(same_v && same_a && sf == frames_out && sfps == 25.0 &&
              last_done == steps + rsteps && last_total == steps + rsteps &&
              rheld == rp.weights());
  fs::remove_all(top, ec);
}
