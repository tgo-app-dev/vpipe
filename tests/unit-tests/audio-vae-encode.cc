// `audio-vae-encode`: the stage that turns PCM into a reference
// soundtrack.
//
// Driven by a STUB family here rather than a model. What the stage owns
// is the accumulation, the rate contract and the drain, and all three
// are wrong in ways a model would hide:
//
//   * it must buffer EVERY beat and encode ONCE, at EOS. An audio VAE
//     is causal and compresses time, so per-beat encoding and
//     concatenation is a different tensor -- the stage exists partly to
//     make that impossible to ask for;
//   * a rate mismatch must REFUSE, not resample. Encoding 48 kHz
//     samples as 16 kHz gives a reference of the right length at the
//     wrong pitch, which nothing downstream can see;
//   * it must publish the ENCODER's shape, not one it predicted.

#include "minitest.h"

#include "common/beat-keys.h"

#include "apple-silicon/tensor-beat.h"
#include "common/beat-payload-intf.h"
#include "common/flex-data.h"
#include "generative-models/generative-model-manager.h"
#include "generative-models/minimax-h3/metal-minimax-h3-audio-vae.h"
#include "generative-models/vae-model-registry.h"
#include "generative-models/weight-set.h"
#include "interfaces/session-services-intf.h"
#include "pipeline/pipeline-runtime.h"
#include "pipeline/pipeline.h"
#include "pipeline/typed-stage.h"
#include "common/job.h"
#include "common/session.h"
#include "pipeline/resource-plan.h"
#include "pipeline/runtime-context.h"
#include "stages/audio-vae-encode-stage.h"
#include "stages/model-memory.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

using namespace vpipe;

namespace {

// A family whose encoder records what it was handed. It claims one
// distinctive root so it cannot shadow anything else in the process --
// the registry is a singleton and other tests register into it too.
struct Seen {
  int channels = 0, n_samples = 0, sample_rate = 0;
  int calls = 0;
  float first = 0.0f, last = 0.0f;
};
Seen g_seen;

class StubAudioEncoder : public genai::AudioVaeEncoder {
public:
  int sample_rate() const override { return 16000; }
  int channels() const override { return 2; }

  bool encode(const genai::AudioVaeEncodeRequest& req,
              std::vector<float>* out, std::vector<int>* shape,
              std::string* err) override
  {
    (void)err;
    ++g_seen.calls;
    g_seen.channels    = req.channels;
    g_seen.n_samples   = req.n_samples;
    g_seen.sample_rate = req.sample_rate;
    if (req.n_samples > 0) {
      g_seen.first = req.pcm[0];
      g_seen.last  = req.pcm[(std::size_t)req.channels * req.n_samples - 1];
    }
    // A shape that is NOT derivable from the request: the stage must
    // publish what it is told, not what it worked out.
    const int rows = req.n_samples / 640;
    *shape = {rows, 128};
    out->assign((std::size_t)rows * 128, 0.25f);
    return true;
  }
};

class StubAudioFamily : public genai::VaeModelFamily {
public:
  std::string_view tag() const noexcept override { return "ut-aenc"; }

  bool claims(const std::string& root, const std::string&,
              const std::string&) const override
  {
    return root == "/ut/aenc-model";
  }

  std::unique_ptr<genai::VaeDecoder>
  load_decoder(const genai::VaeModelCreateArgs&) override { return nullptr; }

  std::unique_ptr<genai::AudioVaeEncoder>
  load_audio_encoder(const genai::VaeModelCreateArgs&) override
  {
    return std::make_unique<StubAudioEncoder>();
  }
};

// Emits `n_beats` PCM beats and then closes, so the stage sees a real
// EOS rather than being stopped.
class PcmSource : public TypedStage<PcmSource> {
public:
  static constexpr const char* kTypeName = "ut-aenc-pcm-source";
  using TypedStage::TypedStage;

  int channels = 2, per_beat = 1600, n_beats = 3, rate = 16000;
  int emitted = 0;
  // When set, the SECOND beat claims this rate instead -- the
  // mid-stream change the stage must refuse rather than splice.
  int second_rate = 0;
  // Every beat marked as one of a series (beat::kBatch).
  bool batch = false;

  Job
  process(RuntimeContext& ctx) override
  {
    if (emitted >= n_beats) { ctx.signal_done(); co_return; }
    auto b = std::make_unique<TensorBeatPayload>();
    b->dtype = TensorBeat::DType::F32;
    b->shape = {(std::int64_t)channels, (std::int64_t)per_beat};
    b->resize_contiguous((std::size_t)channels * per_beat);
    float* p = b->as_f32();
    for (int c = 0; c < channels; ++c) {
      for (int i = 0; i < per_beat; ++i) {
        // A ramp that is unique per (beat, channel, sample), so an
        // append in the wrong order shows as the wrong endpoints.
        p[(std::size_t)c * per_beat + i] =
            (float)(emitted * 1000 + c * 100) + (float)i / per_beat;
      }
    }
    FlexData sb = FlexData::make_object();
    const int r =
        (emitted == 1 && second_rate > 0) ? second_rate : rate;
    sb.as_object().insert_or_assign("sample_rate",
                                    FlexData::make_int((std::int64_t)r));
    if (batch) {
      sb.as_object().insert_or_assign(beat::kBatch, FlexData::make_bool(true));
    }
    b->sideband = std::move(sb);
    ++emitted;
    co_await ctx.write(0, std::move(b));
  }

  const StageSpec&
  spec() const noexcept override
  {
    static const PortSpec op[] = {
      {.name = "pcm", .doc = "", .type = &typeid(TensorBeatPayload)}};
    static const StageSpec s = {.type_name = "ut-aenc-pcm-source", .doc = "",
                                .display_name = "", .oports = op};
    return s;
  }
};

class RowSink : public TypedStage<RowSink> {
public:
  static constexpr const char* kTypeName = "ut-aenc-row-sink";
  using TypedStage::TypedStage;

  int beats = 0, rows = 0, dim = 0, rate = 0;
  double seconds = 0.0, cut_from = 0.0;

  Job
  process(RuntimeContext& ctx) override
  {
    auto in = co_await ctx.read(0);
    if (!in) { ctx.signal_done(); co_return; }
    if (const auto* tb = dynamic_cast<const TensorBeatPayload*>(in.get())) {
      ++beats;
      if (tb->shape.size() == 2) {
        rows = (int)tb->shape[0];
        dim  = (int)tb->shape[1];
      }
      if (tb->sideband.is_object()) {
        FlexData sb = tb->sideband;
        auto o = sb.as_object();
        if (o.contains("sample_rate")) {
          rate = (int)o.at("sample_rate").as_int(0);
        }
        if (o.contains("seconds")) {
          seconds = o.at("seconds").as_real(0.0);
        }
        if (o.contains("cut_from_seconds")) {
          cut_from = o.at("cut_from_seconds").as_real(0.0);
        }
      }
    }
  }

  const StageSpec&
  spec() const noexcept override
  {
    static const PortSpec ip[] = {
      {.name = "latent", .doc = "", .type = &typeid(TensorBeatPayload)}};
    static const StageSpec s = {.type_name = "ut-aenc-row-sink", .doc = "",
                                .display_name = "", .iports = ip};
    return s;
  }
};

// Registered once; the registry is first-wins on tag and outlives every
// test, so a second registration would be silently ignored.
bool
register_stub_()
{
  static const bool once =
      genai::VaeModelRegistry::get().add(std::make_unique<StubAudioFamily>());
  return once;
}

struct Result {
  int beats = 0, rows = 0, dim = 0, rate = 0;
  double seconds = 0.0, cut_from = 0.0;
};

Result
run_(int n_beats, int per_beat, int src_rate, int second_rate,
     const char* hf_dir, bool batch = false, double max_seconds = 0.0)
{
  g_seen = Seen{};
  Session sess;
  auto pl = std::make_unique<Pipeline>("p", &sess);
  auto src_u = std::make_unique<PcmSource>(&sess, "src",
                                           std::vector<InEdge>{},
                                           FlexData::make_object());
  src_u->n_beats  = n_beats;
  src_u->per_beat = per_beat;
  src_u->rate     = src_rate;
  src_u->second_rate = second_rate;
  src_u->batch = batch;
  src_u->allocate_oports(1);
  auto* src = static_cast<PcmSource*>(pl->insert_stage(std::move(src_u)));

  auto cfg = FlexData::make_object();
  cfg.as_object().insert_or_assign("hf_dir", FlexData::make_string(hf_dir));
  if (max_seconds > 0.0) {
    cfg.as_object().insert_or_assign("max_seconds",
                                     FlexData::make_real(max_seconds));
  }
  auto enc_u = std::make_unique<AudioVaeEncodeStage>(
      &sess, "aenc", std::vector<InEdge>{{src, 0}}, cfg);
  auto* enc =
      static_cast<AudioVaeEncodeStage*>(pl->insert_stage(std::move(enc_u)));

  auto sink_u = std::make_unique<RowSink>(&sess, "sink",
                                          std::vector<InEdge>{{enc, 0}},
                                          FlexData::make_object());
  auto* sink = static_cast<RowSink*>(pl->insert_stage(std::move(sink_u)));

  PipelineRuntime rt(pl.get(), &sess);
  if (!rt.launch()) { return {}; }
  rt.wait_idle();
  rt.stop();
  return {sink->beats, sink->rows, sink->dim, sink->rate, sink->seconds,
          sink->cut_from};
}

}  // namespace

TEST(audio_vae_encode, stage_surface)
{
  Session sess;
  auto s = std::make_unique<AudioVaeEncodeStage>(
      &sess, "aenc", std::vector<InEdge>{}, FlexData::make_object());
  // Deferred validation: an incomplete config CONSTRUCTS, so a graph can
  // be edited before the model exists.
  EXPECT_TRUE(s->config_error().empty());
  const StageSpec& sp = s->spec();
  EXPECT_TRUE(sp.iports.size() == 2 && sp.oports.size() == 1);
  EXPECT_TRUE(std::string(sp.iports[0].name) == "audio");
  EXPECT_TRUE(std::string(sp.oports[0].name) == "latent");
  // The iport takes what audio-vae-decode and audio-to-pcm emit; the
  // oport is what generate-video's ref_audio_rows takes.
  EXPECT_TRUE(sp.iports[0].type != nullptr &&
              *sp.iports[0].type == typeid(TensorBeatPayload));
  EXPECT_TRUE(sp.oports[0].type != nullptr &&
              *sp.oports[0].type == typeid(TensorBeatPayload));
}

TEST(audio_vae_encode, accumulates_every_beat_and_encodes_once_at_eos)
{
  EXPECT_TRUE(register_stub_());
  const Result r = run_(/*n_beats=*/3, /*per_beat=*/1600, 16000, 0,
                        "/ut/aenc-model");
  // ONE encode, over ALL the samples -- not one per beat.
  EXPECT_TRUE(g_seen.calls == 1);
  EXPECT_TRUE(g_seen.n_samples == 3 * 1600);
  EXPECT_TRUE(g_seen.channels == 2);
  EXPECT_TRUE(g_seen.sample_rate == 16000);
  // The endpoints pin the ORDER: the first sample of beat 0 channel 0,
  // and the last of beat 2 channel 1. A per-channel append that
  // interleaved instead would still have the right count.
  EXPECT_TRUE(g_seen.first == 0.0f);
  EXPECT_TRUE(g_seen.last > 2100.0f && g_seen.last < 2101.0f);
  // ONE beat out, carrying the ENCODER's shape and the stream's rate.
  EXPECT_TRUE(r.beats == 1);
  EXPECT_TRUE(r.rows == (3 * 1600) / 640);
  EXPECT_TRUE(r.dim == 128);
  EXPECT_TRUE(r.rate == 16000);
  EXPECT_TRUE(r.seconds > 0.29 && r.seconds < 0.31);
}

// A BATCH (a training dataset's soundtracks): every beat is a whole
// soundtrack of its own, encoded and emitted as it arrives -- one encode
// and one latent per beat, each over that beat's samples alone.
TEST(audio_vae_encode, a_batch_encodes_each_beat_alone)
{
  EXPECT_TRUE(register_stub_());
  const Result r = run_(/*n_beats=*/3, /*per_beat=*/1600, 16000, 0,
                        "/ut/aenc-model", /*batch=*/true);
  EXPECT_TRUE(g_seen.calls == 3);
  EXPECT_TRUE(g_seen.n_samples == 1600);
  // The last encode was the last beat's alone: its first sample is beat
  // 2's, channel 0.
  EXPECT_TRUE(g_seen.first == 2000.0f);
  EXPECT_TRUE(r.beats == 3);
  EXPECT_TRUE(r.rows == 1600 / 640);
  EXPECT_TRUE(r.seconds > 0.099 && r.seconds < 0.101);
}

// A sound past max_seconds keeps its first max_seconds, wherever in a
// beat that falls -- one sent as a single beat too, which had left no
// latent at all -- and says what it was cut from.
TEST(audio_vae_encode, a_sound_past_max_seconds_is_cut_there)
{
  EXPECT_TRUE(register_stub_());
  const Result one = run_(1, 16000, 16000, 0, "/ut/aenc-model", false, 0.25);
  EXPECT_TRUE(g_seen.calls == 1 && g_seen.n_samples == 4000);
  // Channel 1's last sample kept is its 4000th of 16000.
  EXPECT_TRUE(std::fabs(g_seen.last - (100.0f + 3999.0f / 16000.0f)) < 1e-4f);
  EXPECT_TRUE(one.beats == 1 && one.rows == 4000 / 640);
  EXPECT_TRUE(std::fabs(one.seconds - 0.25) < 1e-6);
  EXPECT_TRUE(std::fabs(one.cut_from - 1.0) < 1e-6);
  // Mid-stream: the beat it falls in is cut, the ones after left out.
  const Result many = run_(4, 1600, 16000, 0, "/ut/aenc-model", false, 0.25);
  EXPECT_TRUE(g_seen.calls == 1 && g_seen.n_samples == 4000);
  EXPECT_TRUE(g_seen.last > 2100.0f && g_seen.last < 2100.6f);
  EXPECT_TRUE(std::fabs(many.cut_from - 0.4) < 1e-6);
  // Exactly as long as allowed: whole, and nothing said of a cut.
  const Result fits = run_(4, 1600, 16000, 0, "/ut/aenc-model", false, 0.4);
  EXPECT_TRUE(g_seen.n_samples == 6400 && fits.cut_from == 0.0);
  // One of a BATCH pairs with a clip: refused, not shortened.
  const Result series = run_(2, 8000, 16000, 0, "/ut/aenc-model", true, 0.25);
  EXPECT_TRUE(g_seen.calls == 0 && series.beats == 0);
}

TEST(audio_vae_encode, a_rate_the_encoder_does_not_want_is_refused)
{
  EXPECT_TRUE(register_stub_());
  // 48 kHz into a 16 kHz encoder. Resampling silently would give a
  // reference of the right length at the wrong pitch.
  const Result r = run_(2, 1600, 48000, 0, "/ut/aenc-model");
  EXPECT_TRUE(g_seen.calls == 0);
  EXPECT_TRUE(r.beats == 0);
}

TEST(audio_vae_encode, a_mid_stream_rate_change_drops_the_beat)
{
  EXPECT_TRUE(register_stub_());
  // Beat 1 claims a different rate. It is dropped; the rest still
  // encode, because a graph that hiccuped once should not lose the
  // whole reference.
  const Result r = run_(3, 1600, 16000, 22050, "/ut/aenc-model");
  EXPECT_TRUE(g_seen.calls == 1);
  EXPECT_TRUE(g_seen.n_samples == 2 * 1600);
  EXPECT_TRUE(r.beats == 1);
}

TEST(audio_vae_encode, no_family_means_inert_not_a_wrong_encoder)
{
  EXPECT_TRUE(register_stub_());
  // A root nothing claims. There is no built-in audio encoder to fall
  // back to, and falling back to one would encode at the wrong latent
  // geometry -- so the stage produces nothing.
  const Result r = run_(2, 1600, 16000, 0, "/ut/aenc-nobody-claims-this");
  EXPECT_TRUE(g_seen.calls == 0);
  EXPECT_TRUE(r.beats == 0);
}

// THE CLAIM NAMES THE AUDIO VAE. A family that generates a soundtrack
// ships two VAEs in two files, and its declare_resources() answers for
// the VIDEO decode -- which is what this stage delegated to, so it
// claimed LTX-2.5's video VAE and its audio VAE not at all, while its
// own declare_memory() named the audio one. Asked by role, as
// audio-vae-decode already does.
namespace {

std::string g_two_vae_root;

class TwoVaeFamily : public genai::VaeModelFamily {
public:
  std::string_view tag() const noexcept override { return "ut-aenc-two"; }

  bool claims(const std::string& root, const std::string&,
              const std::string&) const override
  {
    return !g_two_vae_root.empty() && root == g_two_vae_root;
  }

  std::vector<ResourceClaim>
  declare_resources(const std::string& root,
                    const std::string&) const override
  {
    return model_memory::weight_claims({vae_path(root, kRoleVideo)});
  }

  std::string vae_path(const std::string& root,
                       std::string_view role) const override
  {
    if (role == kRoleAudio) { return root + "/vae/audio-vae.safetensors"; }
    if (role == kRoleVideo) { return root + "/vae/video-vae.safetensors"; }
    return {};
  }

  std::unique_ptr<genai::VaeDecoder>
  load_decoder(const genai::VaeModelCreateArgs&) override { return nullptr; }
};

}  // namespace

TEST(audio_vae_encode, the_claim_names_the_audio_vae)
{
  static const bool once = genai::VaeModelRegistry::get().add(
      std::make_unique<TwoVaeFamily>());
  EXPECT_TRUE(once);
  // resolve_model_dir() keeps a path that does not exist as given, so
  // the family is asked about exactly this string.
  g_two_vae_root = "/ut/aenc-two-vae-model";

  Session sess;
  FlexData cfg = FlexData::make_object();
  cfg.as_object().insert_or_assign("hf_dir",
                                   FlexData::make_string(g_two_vae_root));
  AudioVaeEncodeStage stage(&sess, "aenc", std::vector<InEdge>{},
                            std::move(cfg));
  bool audio = false, video = false;
  for (const ResourceClaim& c : stage.declare_resources()) {
    if (c.key == g_two_vae_root + "/vae/audio-vae.safetensors") {
      audio = true;
    }
    if (c.key == g_two_vae_root + "/vae/video-vae.safetensors") {
      video = true;
    }
  }
  EXPECT_TRUE(audio);
  EXPECT_FALSE(video);
  g_two_vae_root.clear();
}

// MINIMAX-H3'S AUDIO VAE, BUILT IN, IS THE MANAGER'S. The stage encodes
// a guide's soundtrack through the same checkpoint audio-vae-decode and
// video-ref-encoder hold, so it must hold it through the session's
// weight sets -- a private set is a second copy the plan counts once,
// and nothing can drop, park or pool it. And it claims and declares the
// VAE wherever it would load it: `hf_dir` naming the model root and
// naming audio_vae/ itself alike (the second claimed nothing before).
// The latent it emits is the VAE's posterior mean, whitened,
// [2, channels, frames] -- the encoder's own rows transposed, compared
// bit for bit.
namespace {

class H3LatentSink : public TypedStage<H3LatentSink> {
public:
  static constexpr const char* kTypeName = "ut-aenc-h3-sink";
  using TypedStage::TypedStage;

  int beats = 0;
  std::vector<std::int64_t> shape;
  std::vector<float> data;

  Job
  process(RuntimeContext& ctx) override
  {
    auto in = co_await ctx.read(0);
    if (!in) { ctx.signal_done(); co_return; }
    if (const auto* tb = dynamic_cast<const TensorBeatPayload*>(in.get())) {
      ++beats;
      shape.assign(tb->shape.begin(), tb->shape.end());
      data.assign(tb->as_f32(), tb->as_f32() + tb->element_count());
    }
  }

  const StageSpec&
  spec() const noexcept override
  {
    static const PortSpec ip[] = {
      {.name = "latent", .doc = "", .type = &typeid(TensorBeatPayload)}};
    static const StageSpec s = {.type_name = "ut-aenc-h3-sink", .doc = "",
                                .display_name = "", .iports = ip};
    return s;
  }
};

class Tones : public TypedStage<Tones> {
public:
  static constexpr const char* kTypeName = "ut-aenc-h3-tones";
  using TypedStage::TypedStage;
  const std::vector<float>* pcm = nullptr;
  int n = 0, per_beat = 0, rate = 0, emitted = 0;
  Job
  process(RuntimeContext& ctx) override
  {
    if (emitted * per_beat >= n) { ctx.signal_done(); co_return; }
    auto b = std::make_unique<TensorBeatPayload>();
    b->dtype = TensorBeat::DType::F32;
    b->shape = {2, (std::int64_t)per_beat};
    b->resize_contiguous((std::size_t)2 * per_beat);
    for (int c = 0; c < 2; ++c) {
      std::memcpy(b->as_f32() + (std::size_t)c * per_beat,
                  pcm->data() + (std::size_t)c * n +
                      (std::size_t)emitted * per_beat,
                  (std::size_t)per_beat * sizeof(float));
    }
    FlexData sb = FlexData::make_object();
    sb.as_object().insert_or_assign(
        "sample_rate", FlexData::make_int((std::int64_t)rate));
    b->sideband = std::move(sb);
    ++emitted;
    co_await ctx.write(0, std::move(b));
  }
  const StageSpec&
  spec() const noexcept override
  {
    static const PortSpec op[] = {
      {.name = "pcm", .doc = "", .type = &typeid(TensorBeatPayload)}};
    static const StageSpec s = {.type_name = "ut-aenc-h3-tones",
                                .doc = "", .display_name = "",
                                .oports = op};
    return s;
  }
};

}  // namespace

TEST(audio_vae_encode, minimax_h3_encodes_through_the_manager)
{
  const char* root = std::getenv("VPIPE_MINIMAX_H3_TEST_MODEL_PATH");
  if (root == nullptr || *root == '\0') {
    std::printf("  SKIP: VPIPE_MINIMAX_H3_TEST_MODEL_PATH unset\n");
    return;
  }
  using genai::MetalMiniMaxH3AudioVae;
  const std::string vae = MetalMiniMaxH3AudioVae::resolve_vae_dir(root);
  MetalMiniMaxH3AudioVae::Config acfg;
  std::string err;
  ASSERT_TRUE(MetalMiniMaxH3AudioVae::config_from_json(vae, acfg, &err));
  if (!err.empty()) { std::printf("  config: %s\n", err.c_str()); }

  // The claim and the declaration, naming the root and audio_vae/.
  for (const std::string& hf : {std::string(root), vae}) {
    Session sess;
    FlexData cfg = FlexData::make_object();
    cfg.as_object().insert_or_assign("hf_dir", FlexData::make_string(hf));
    AudioVaeEncodeStage stage(&sess, "aenc", std::vector<InEdge>{},
                              std::move(cfg));
    int claimed = 0, held = 0;
    for (const ResourceClaim& c : stage.declare_resources()) {
      if (c.key == vae) { ++claimed; }
    }
    for (const StageHolding& h : stage.declare_memory().holdings) {
      if (h.source == vae && h.preload > 0) { ++held; }
    }
    std::printf("  hf_dir %s: claimed %d, declared %d\n", hf.c_str(),
                claimed, held);
    EXPECT_TRUE(claimed == 1);
    EXPECT_TRUE(held == 1);
  }

  // A stereo second of two tones, in beats, at the VAE's own rate.
  const int rate = acfg.sample_rate;
  const int per_beat = rate / 4, n_beats = 4;
  const int n = per_beat * n_beats;
  std::vector<float> pcm((std::size_t)2 * n);
  for (int c = 0; c < 2; ++c) {
    for (int i = 0; i < n; ++i) {
      pcm[(std::size_t)c * n + i] =
          0.3f * std::sin(6.2831853f * (c == 0 ? 220.0f : 330.0f) * i /
                          (float)rate);
    }
  }

  Session sess;
  auto pl = std::make_unique<Pipeline>("p", &sess);
  auto src_u = std::make_unique<Tones>(&sess, "src", std::vector<InEdge>{},
                                       FlexData::make_object());
  src_u->pcm = &pcm;
  src_u->n = n;
  src_u->per_beat = per_beat;
  src_u->rate = rate;
  src_u->allocate_oports(1);
  auto* src = static_cast<Tones*>(pl->insert_stage(std::move(src_u)));
  auto cfg = FlexData::make_object();
  cfg.as_object().insert_or_assign("hf_dir", FlexData::make_string(root));
  auto* enc = static_cast<AudioVaeEncodeStage*>(pl->insert_stage(
      std::make_unique<AudioVaeEncodeStage>(
          &sess, "aenc", std::vector<InEdge>{{src, 0}}, cfg)));
  auto* sink = static_cast<H3LatentSink*>(pl->insert_stage(
      std::make_unique<H3LatentSink>(&sess, "sink",
                                     std::vector<InEdge>{{enc, 0}},
                                     FlexData::make_object())));
  PipelineRuntime rt(pl.get(), &sess);
  ASSERT_TRUE(rt.launch());
  rt.wait_idle();
  rt.stop();
  auto* mgr = sess.services()->generative_model_manager();
  const bool managed = mgr != nullptr && mgr->holds_weights(vae);
  std::printf("  family '%s', %d beat(s), the VAE %s\n",
              enc->family().c_str(), sink->beats,
              managed ? "held through the session's weight sets"
                      : "NOT in the session's weight sets");
  EXPECT_TRUE(enc->family() == "minimax-h3");
  EXPECT_TRUE(managed);
  ASSERT_TRUE(sink->beats == 1 && sink->shape.size() == 3);
  if (sink->shape.size() != 3) { return; }

  // The reference: the encoder's rows, whitened and transposed here.
  auto* mc = sess.services()->metal_compute();
  auto ref = MetalMiniMaxH3AudioVae::load(genai::open_weight_set(vae, &sess),
                                          mc, acfg);
  ASSERT_TRUE(ref != nullptr);
  if (ref == nullptr) { return; }
  std::vector<float> rows;
  int frames = 0;
  ASSERT_TRUE(ref->encode(pcm.data(), 2, n, &rows, &frames, &err));
  const int AC = acfg.latent_channels;
  EXPECT_TRUE(sink->shape[0] == 2 && sink->shape[1] == AC &&
              sink->shape[2] == frames &&
              frames == ref->encoded_frames(n));
  int off = 0;
  for (int c = 0; c < 2 && sink->shape[2] == frames; ++c) {
    for (int i = 0; i < frames; ++i) {
      for (int k = 0; k < AC; ++k) {
        const float z = rows[((std::size_t)c * frames + i) * AC + k];
        const float want =
            (z - acfg.latents_mean[(std::size_t)k]) /
            acfg.latents_std[(std::size_t)k];
        if (sink->data[((std::size_t)c * AC + k) * frames + i] != want) {
          ++off;
        }
      }
    }
  }
  std::printf("  [2, %d, %d] latent, %d of %d values off the whitened "
              "encoder rows\n", AC, frames, off, 2 * AC * frames);
  EXPECT_TRUE(off == 0);
}
