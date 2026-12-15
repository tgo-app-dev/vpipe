// ACE-Music V1 Flash through generate-audio: the family, its model config
// (ace-music-model-config, constant or wired), and a short song end to end
// -- generate-audio -> audio-vae-decode -- against the library path (run_lm,
// the DiT's windows, AcePcmTimeline) sample for sample; a stop mid-song;
// what the plan books against the device's growth.
//
// Env (absolute paths):
//   VPIPE_ACE_MUSIC_TEST_MODEL_PATH  the repository root (config.json,
//                                    lm*/, dit/, decoder/)
// The model-free tests need nothing.

#include "minitest.h"

#include "apple-silicon/metal-compute/metal-compute.h"
#include "apple-silicon/tensor-beat.h"
#include "common/beat-keys.h"
#include "common/beat-payload-intf.h"
#include "common/flex-bag.h"
#include "common/flex-data.h"
#include "common/job.h"
#include "common/session.h"
#include "generative-models/ace-music/ace-music-lm-protocol.h"
#include "generative-models/ace-music/ace-music-params.h"
#include "generative-models/ace-music/metal-ace-music-decoder.h"
#include "generative-models/ace-music/metal-ace-music-dit.h"
#include "generative-models/ace-music/metal-ace-music-lm.h"
#include "generative-models/tokenizer.h"
#include "generative-models/weight-set.h"
#include "pipeline/pipeline-runtime.h"
#include "pipeline/pipeline.h"
#include "pipeline/runtime-context.h"
#include "pipeline/typed-stage.h"
#include "stages/ace-music-model-config-stage.h"
#include "stages/audio-vae-decode-stage.h"
#include "stages/generate-audio-stage.h"
#include "stages/model-detect.h"
#include "stages/model-config-source.h"
#include "stages/model-memory-host.h"
#include "stages/model-memory.h"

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
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

using namespace vpipe;
using namespace vpipe::genai;
using vpipe::metal_compute::MetalCompute;

namespace fs = std::filesystem;

namespace {

std::string
env_(const char* k)
{
  const char* v = std::getenv(k);
  return v != nullptr ? std::string(v) : std::string();
}

// A directory holding only ACE-Music's root config.json.
struct FakeRoot {
  fs::path dir;
  explicit FakeRoot(const char* tag)
  {
    dir = fs::temp_directory_path() /
          (std::string("vpipe-ace-stage-") + tag + "-" +
           std::to_string((long long)::getpid()));
    fs::create_directories(dir);
    std::ofstream(dir / "config.json")
        << "{\"model\": \"ace-music-v1-flash\", \"sample_rate\": 48000}\n";
  }
  ~FakeRoot()
  {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
};

FlexData
obj_(std::initializer_list<std::pair<const char*, FlexData>> kv)
{
  FlexData c = FlexData::make_object();
  for (const auto& [k, v] : kv) { c.as_object().insert_or_assign(k, v); }
  return c;
}

// The device's allocation sampled while it lives; peak() - base().
class DevicePeak {
public:
  explicit DevicePeak(MetalCompute* mc)
      : _mc(mc), _base(mc->memory_budget().allocated), _peak(_base)
  {
    _t = std::thread([this] {
      while (!_done.load()) {
        const std::size_t a = _mc->memory_budget().allocated;
        if (a > _peak.load()) { _peak.store(a); }
        std::this_thread::sleep_for(std::chrono::microseconds(500));
      }
    });
  }
  ~DevicePeak() { stop(); }
  std::size_t stop()
  {
    if (!_done.exchange(true)) {
      _t.join();
      const std::size_t a = _mc->memory_budget().allocated;
      if (a > _peak.load()) { _peak.store(a); }
    }
    return _peak.load() - _base;
  }

private:
  MetalCompute*            _mc;
  std::size_t              _base;
  std::atomic<std::size_t> _peak;
  std::atomic<bool>        _done{false};
  std::thread              _t;
};

// A prompt beat on oport 0 and, when set, a model config on oport 1 --
// NOT a constant output, so generate-audio configures (and loads) its
// model with the first beat.
class AceStageSource : public TypedStage<AceStageSource> {
public:
  static constexpr const char* kTypeName = "ut-ace-stage-source";
  using TypedStage::TypedStage;

  FlexData prompt, model_cfg;

  Job
  process(RuntimeContext& ctx) override
  {
    if (!prompt.is_null()) {
      co_await ctx.write(0, make_payload<FlexDataPayload>(prompt));
    }
    if (!model_cfg.is_null() && ctx.num_oports() > 1) {
      co_await ctx.write(1, make_payload<FlexDataPayload>(model_cfg));
    }
    ctx.signal_done();
  }

  const StageSpec&
  spec() const noexcept override
  {
    static const PortSpec op[] = {
      {.name = "prompt", .doc = "", .type = &typeid(FlexDataPayload)},
      {.name = "model_config", .doc = "",
       .type = &typeid(FlexDataPayload)}};
    static const StageSpec s = {.type_name = kTypeName, .doc = "",
                                .display_name = "", .oports = op};
    return s;
  }
};

// The latent beats generate-audio hands on: their windows.
class AceLatentTap : public TypedStage<AceLatentTap> {
public:
  static constexpr const char* kTypeName = "ut-ace-latent-tap";
  using TypedStage::TypedStage;

  struct Beat {
    int frames = 0;
    double lps = 0;
    bool windowed = false;
    int start = -1, end = -1, song = -1;
    bool final = false;
  };
  std::vector<Beat> beats;

  Job
  process(RuntimeContext& ctx) override
  {
    auto b = co_await ctx.read(0);
    if (!b) { ctx.signal_done(); co_return; }
    const auto* t = dynamic_cast<const TensorBeatPayload*>(b.get());
    if (t == nullptr || t->shape.size() != 3) { co_return; }
    Beat x;
    x.frames = (int)t->shape[2];
    if (t->sideband.is_object()) {
      FlexData sb = t->sideband;
      auto o = sb.as_object();
      if (o.contains(sideband::kLatentsPerSecond)) {
        x.lps = o.at(sideband::kLatentsPerSecond).as_real(0.0);
      }
      const std::string k(ace_music::kWindowKey);
      if (o.contains(k)) {
        FlexData w = o.at(k);
        auto wo = w.as_object();
        x.windowed = true;
        x.start = (int)wo.at("start").as_int(-1);
        x.end = (int)wo.at("end").as_int(-1);
        x.final = wo.at("final").as_bool(false);
        x.song = (int)wo.at("song").as_int(-1);
      }
    }
    beats.push_back(x);
  }

  const StageSpec&
  spec() const noexcept override
  {
    static const PortSpec ip[] = {
      {.name = "latent", .doc = "", .type = &typeid(TensorBeatPayload)}};
    static const StageSpec s = {.type_name = kTypeName, .doc = "",
                                .display_name = "", .iports = ip};
    return s;
  }
};

// The PCM audio-vae-decode hands on, joined: planar per channel.
class AceStagePcm : public TypedStage<AceStagePcm> {
public:
  static constexpr const char* kTypeName = "ut-ace-stage-pcm";
  using TypedStage::TypedStage;

  int beats = 0, rate = 0, channels = 0;
  std::vector<float> ch[2];

  Job
  process(RuntimeContext& ctx) override
  {
    auto b = co_await ctx.read(0);
    if (!b) { ctx.signal_done(); co_return; }
    const auto* t = dynamic_cast<const TensorBeatPayload*>(b.get());
    if (t == nullptr || t->shape.size() != 2 ||
        t->dtype != TensorBeat::DType::F32) {
      co_return;
    }
    ++beats;
    channels = (int)t->shape[0];
    const std::int64_t n = t->shape[1];
    for (int c = 0; c < 2 && c < channels; ++c) {
      const float* d = t->as_f32() + c * n;
      ch[c].insert(ch[c].end(), d, d + n);
    }
    if (t->sideband.is_object()) {
      FlexData sb = t->sideband;
      auto o = sb.as_object();
      if (o.contains("sample_rate")) {
        rate = (int)o.at("sample_rate").as_int(0);
      }
    }
  }

  const StageSpec&
  spec() const noexcept override
  {
    static const PortSpec ip[] = {
      {.name = "audio", .doc = "", .type = &typeid(TensorBeatPayload)}};
    static const StageSpec s = {.type_name = kTypeName, .doc = "",
                                .display_name = "", .iports = ip};
    return s;
  }
};

// The song the tests ask for: 10 s, the 4-bit language model, no score,
// one candidate a token (top-k 1) at every stage.
const char* kCaption =
    "Genre: acoustic pop. BPM: 96. Key: C major. Warm and intimate. "
    "Vocals: soft female lead. Arrangement: fingerpicked guitar and piano.";
const char* kLyrics =
    "[verse]\nMorning light filtering through the pine\n"
    "[chorus]\nSoftly the world begins to breathe";
constexpr double kSeconds = 10.0;
constexpr std::int64_t kSeed = 7;

FlexData
model_cfg_body_()
{
  // The graph bench (VPIPE_ACE_MUSIC_GRAPH_BENCH): the stage's own
  // sampling, the pack and drafter the environment names.
  if (!env_("VPIPE_ACE_MUSIC_GRAPH_BENCH").empty()) {
    const std::string lm = env_("VPIPE_ACE_MUSIC_GRAPH_LM");
    const std::string dr = env_("VPIPE_ACE_MUSIC_GRAPH_DRAFTER");
    const std::string ac = env_("VPIPE_ACE_MUSIC_GRAPH_ACCEPT");
    return obj_(
        {{"lm", FlexData::make_string(lm.empty() ? "lm-mlx-8bit" : lm)},
         {"drafter", FlexData::make_string(dr.empty() ? "auto" : dr)},
         {"draft_acceptance",
          FlexData::make_string(ac.empty() ? "rejection" : ac)},
         {"language", FlexData::make_string("en")}});
  }
  return obj_({{"lm", FlexData::make_string("lm-mlx-4bit")},
               {"score", FlexData::make_bool(false)},
               {"plan_top_k", FlexData::make_int(1)},
               {"score_top_k", FlexData::make_int(1)},
               {"music_top_k", FlexData::make_int(1)},
               {"language", FlexData::make_string("en")}});
}

FlexData
gen_cfg_(const std::string& mp, double seconds = kSeconds)
{
  return obj_({{"hf_dir", FlexData::make_string(mp)},
               {"style", FlexData::make_string(kCaption)},
               {"lyrics", FlexData::make_string(kLyrics)},
               {"max_seconds", FlexData::make_real(seconds)},
               {"seed", FlexData::make_int(kSeed)}});
}

// Pin the attention tuners: a near tie must not split two runs.
void
pin_tuners_()
{
  setenv("VPIPE_QWEN_GQA_AUTOTUNE", "0", 1);
  setenv("VPIPE_QWEN_PREFILL_AUTOTUNE", "0", 1);
}

struct GraphRun {
  bool launched = false;
  std::uint64_t songs = 0;
  std::vector<AceLatentTap::Beat> latents;
  int pcm_beats = 0, rate = 0, channels = 0;
  std::vector<float> ch[2];
  std::string vae_family;
  // Memory: what the claims book, what the device grew by.
  std::size_t lm_claim = 0, dit_claim = 0, dec_claim = 0;
  std::size_t drafter_claim = 0;
  std::size_t held_models = 0;
  GenerateAudioStage::SongBytes song;
  std::size_t grown = 0;
  double stop_s = -1;  // a stopped run: how long the stop took
  std::string lm_dir;
  bool swaps = false;
};

// generate-audio -> audio-vae-decode, with the model config either from
// ace-music-model-config (a constant) or from a test source (wired, not a
// constant: the prompt beat then carries the request too). `stop_after`
// > 0 pauses the run that long after the models load.
GraphRun
run_graph_(const std::string& mp, bool constant, double stop_after = 0,
           double seconds = kSeconds, double duration = 0,
           bool pieces = false)
{
  GraphRun r;
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return r; }
  Pipeline pl("ace-stage", &sess);
  std::vector<InEdge> gin;
  FlexData gcfg = gen_cfg_(mp, seconds);
  if (constant) {
    auto* mcs = pl.insert_stage(std::make_unique<AceMusicModelConfigStage>(
        &sess, "ace-cfg", std::vector<InEdge>{}, model_cfg_body_()));
    gin = {{nullptr, 0}, {mcs, 0}};
  } else {
    auto src_u = std::make_unique<AceStageSource>(
        &sess, "src", std::vector<InEdge>{}, FlexData::make_object());
    // The prompt beat names the request; the stage's config the rest.
    src_u->prompt = obj_({{"caption", FlexData::make_string(kCaption)},
                          {"lyrics", FlexData::make_string(kLyrics)},
                          {"seed", FlexData::make_int(kSeed)}});
    if (duration > 0) {
      src_u->prompt.as_object().insert_or_assign(
          "duration", FlexData::make_real(duration));
    }
    FlexData m = model_config::make_config(ace_music::Params::kFamily);
    {
      FlexData body = model_cfg_body_();
      auto bo = body.as_object();
      for (const char* k : ace_music::Params::keys()) {
        if (bo.contains(k)) { m.as_object().insert_or_assign(k, bo.at(k)); }
      }
    }
    src_u->model_cfg = m;
    src_u->allocate_oports(2);
    auto* src = pl.insert_stage(std::move(src_u));
    gin = {{src, 0}, {src, 1}};
  }
  auto* gen = static_cast<GenerateAudioStage*>(pl.insert_stage(
      std::make_unique<GenerateAudioStage>(&sess, "gen", gin,
                                           std::move(gcfg))));
  auto* tap = static_cast<AceLatentTap*>(pl.insert_stage(
      std::make_unique<AceLatentTap>(&sess, "tap",
                                     std::vector<InEdge>{{gen, 0}},
                                     FlexData::make_object())));
  auto* dec = static_cast<AudioVaeDecodeStage*>(pl.insert_stage(
      std::make_unique<AudioVaeDecodeStage>(
          &sess, "dec", std::vector<InEdge>{{gen, 0}},
          obj_({{"hf_dir", FlexData::make_string(mp)},
                {"stream_pieces", FlexData::make_bool(pieces)}}))));
  auto* pcm = static_cast<AceStagePcm*>(pl.insert_stage(
      std::make_unique<AceStagePcm>(&sess, "pcm",
                                    std::vector<InEdge>{{dec, 0}},
                                    FlexData::make_object())));
  DevicePeak peak(mc);
  PipelineRuntime rt(&pl, &sess);
  r.launched = rt.launch();
  if (r.launched) {
    if (stop_after > 0) {
      // Wait for the models, then let the song start and stop it.
      for (int i = 0; i < 1200 && gen->ace_held_bytes() == 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
      }
      std::this_thread::sleep_for(
          std::chrono::milliseconds((int)(stop_after * 1000)));
      const auto t0 = std::chrono::steady_clock::now();
      rt.pause();
      const bool idle = rt.wait_idle(60000);
      r.stop_s = idle ? std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - t0)
                            .count()
                      : 1e9;
    } else {
      rt.wait_idle();
    }
  }
  // The claims, as the plan read them (the config applied).
  for (const ResourceClaim& c : gen->declare_resources()) {
    if (c.kind != model_memory::kWeightsKind) { continue; }
    const auto h = (std::size_t)bag::integer(
        c.extra, model_memory::kClaimHeldBytes, 0);
    if (c.key.find("/dit") != std::string::npos) {
      r.dit_claim = h;
    } else if (c.key.find("/drafter") != std::string::npos) {
      r.drafter_claim = h;   // DSpark's: apart from the LM's
    } else {
      r.lm_claim = h;
    }
  }
  for (const ResourceClaim& c : dec->declare_resources()) {
    if (c.kind == model_memory::kWeightsKind) {
      r.dec_claim = (std::size_t)bag::integer(
          c.extra, model_memory::kClaimHeldBytes, 0);
    }
  }
  r.held_models = gen->ace_held_bytes();
  r.song = gen->planned_song_bytes();
  r.lm_dir = gen->ace_lm_dir();
  r.swaps = gen->ace_swaps();
  rt.stop();
  r.grown = peak.stop();
  r.songs = gen->songs_emitted();
  r.latents = tap->beats;
  r.pcm_beats = pcm->beats;
  r.rate = pcm->rate;
  r.channels = pcm->channels;
  r.ch[0] = std::move(pcm->ch[0]);
  r.ch[1] = std::move(pcm->ch[1]);
  r.vae_family = dec->family();
  return r;
}

// The library path: run_lm with the same request, the windows rendered
// between its music tokens as the stage does, each decoded and joined by
// AcePcmTimeline as the decoder family does.
struct LibRun {
  bool ok = false;
  int windows = 0, codes = 0;
  std::vector<float> ch[2];
  std::string err;
};

LibRun
run_library_(const std::string& mp, double seconds = kSeconds,
             double duration = 0)
{
  namespace ace = ace_music;
  LibRun out;
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return out; }
  const std::string lmd = (fs::path(mp) / "lm-mlx-4bit").string();
  const std::string dd = MetalAceMusicDit::dit_dir(mp);
  ace::MetalAceMusicLm::Config lc;
  auto lm = ace::MetalAceMusicLm::load(open_weight_set(lmd, &sess), mc,
                                       &sess, lc, &out.err);
  auto ltok = Tokenizer::from_huggingface_json(lmd + "/tokenizer.json",
                                               &sess);
  auto dtok = Tokenizer::from_huggingface_json(
      dd + "/tokenizer/tokenizer.json", &sess);
  MetalAceMusicDit::Config dc;
  if (!lm || !ltok || !dtok ||
      !MetalAceMusicDit::config_from_dir(dd, &dc, &out.err)) {
    return out;
  }
  auto dit = MetalAceMusicDit::load(open_weight_set(dd, &sess), mc, dc,
                                    MetalAceMusicDit::kAll, &out.err);
  MetalAceMusicDecoder::Config vc;
  const std::string vd = MetalAceMusicDecoder::decoder_dir(mp);
  if (!dit || !MetalAceMusicDecoder::config_from_dir(vd, &vc, &out.err)) {
    return out;
  }
  auto dec = MetalAceMusicDecoder::load(open_weight_set(vd, &sess), mc, vc,
                                        &out.err);
  if (!dec) { return out; }

  ace::Params p;
  if (!ace::Params::from_flex(model_cfg_body_(), &p, &out.err)) {
    return out;
  }
  ace::LmRequest r;
  r.caption = kCaption;
  r.lyrics = kLyrics;
  r.seed = kSeed;
  r.max_duration = seconds;
  r.duration = duration;
  r.sampling = p.sampling;
  r.abc = false;
  if (!ace::validate_request(&r, &out.err)) { return out; }

  ace::LmResult res;
  ace::DitTimeline tl(p.redo, p.fixed_window);
  MetalAceMusicDit::Text tp, tly;
  std::vector<float> song, noise;
  bool cond = false, failed = false;
  AcePcmTimeline ptl;
  const std::int64_t spl = vc.samples_per_latent;
  auto put = [&](const std::vector<float>& piece) {
    const std::size_t n = piece.size() / 2;
    for (int c = 0; c < 2; ++c) {
      out.ch[c].insert(out.ch[c].end(), piece.begin() + (std::ptrdiff_t)(c * n),
                       piece.begin() + (std::ptrdiff_t)((c + 1) * n));
    }
  };
  auto decode_window = [&](const ace::DitWindow& w,
                           const std::vector<float>& lat) {
    const int frames = w.end - w.start;
    const std::vector<float> cm = MetalAceMusicDit::channel_major(lat,
                                                                  frames);
    const std::int64_t pcm_start = ptl.committed - (std::int64_t)w.start * spl;
    std::vector<float> piece, o;
    if (!dec->decode(cm.data(), frames, pcm_start, &piece, {}, &out.err)) {
      return false;
    }
    AcePcmTimeline::Window tw;
    tw.start = w.start;
    tw.end = w.end;
    tw.final = w.final;
    std::int64_t begin = 0;
    if (!ptl.accept(tw, piece.data(), (std::int64_t)(piece.size() / 2),
                    pcm_start, 0, &begin, &o, &out.err)) {
      return false;
    }
    put(o);
    if (w.final) {
      std::vector<float> tail;
      ptl.finish(&begin, &tail);
      put(tail);
    }
    return true;
  };
  bool final_seen = false;
  auto render = [&](const std::int32_t* codes, int available, bool closed) {
    ace::DitWindow w;
    while (tl.next_window(available, closed, &w)) {
      if (!cond) {
        // The config's language, as the stage takes it ("zxx" for words
        // the lyrics do not have).
        const std::string lang =
            ace::song_language(p.language, res.language, res.lyrics,
                               nullptr);
        const auto pi = ace::tokenize(
            *dtok, ace::caption_prompt(res.caption, res.metas),
            dc.prompt_max_ids);
        const auto li = ace::tokenize(
            *dtok, ace::lyric_prompt(lang, res.lyrics), dc.lyric_max_ids);
        if (!dit->encode_text(0, pi, &tp, &out.err) ||
            !dit->encode_text(1, li, &tly, &out.err) ||
            !dit->noise((std::uint64_t)kSeed, ace::DitTimeline::kWindow,
                        &noise, &out.err)) {
          failed = true;
          return false;
        }
        cond = true;
      }
      std::vector<float> lat;
      if (!dit->generate_window(tp, tly, codes, w, song, noise, &lat,
                                &out.err)) {
        failed = true;
        return false;
      }
      song.resize((std::size_t)w.start * 128);
      song.insert(song.end(), lat.begin(), lat.end());
      tl.accept(w);
      ++out.windows;
      if (w.final) { final_seen = true; }
      if (!decode_window(w, lat)) {
        failed = true;
        return false;
      }
    }
    return true;
  };
  const auto on_music = [&](const std::vector<std::int32_t>& codes) {
    return render(codes.data(), (int)codes.size(), false);
  };
  if (!ace::run_lm(*lm, *ltok, r, &res, &out.err, {}, on_music) || failed) {
    return out;
  }
  out.codes = (int)res.music_codes.size();
  if (!render(res.music_codes.data(), out.codes, true)) { return out; }
  if (!final_seen) {
    std::int64_t b = 0;
    std::vector<float> tail;
    ptl.finish(&b, &tail);
    put(tail);
  }
  out.ok = true;
  return out;
}

}  // namespace

// ---- no model -----------------------------------------------------------

// The family from the root config.json's "model"; nothing else claims it.
TEST(ace_music_stage, the_family_is_detected)
{
  Session sess;
  FakeRoot root("detect");
  GenerateAudioStage st(&sess, "ga", {},
                        obj_({{"hf_dir", FlexData::make_string(
                                             root.dir.string())}}));
  EXPECT_TRUE(st.family() == GenerateAudioStage::Family::kAce);
  EXPECT_TRUE(st.config_error().empty());
  // Two iports now: the prompt and the model config.
  EXPECT_TRUE(st.spec().iports.size() == 2 && st.spec().oports.size() == 2);
  // model-detect reads the root's config.json the same way: text in,
  // audio out, labelled.
  {
    const DetectedModel d = detect_model_dir(root.dir.string(), "");
    std::printf("[ace-stage] detected '%s' by %s: %s %s, %zu in / %zu out\n",
                d.model_type.c_str(), d.detected_by.c_str(),
                d.family.c_str(), d.version.c_str(), d.inputs.size(),
                d.outputs.size());
    EXPECT_TRUE(d.model_type == "ace-music" &&
                d.detected_by == "ace-music-config");
    EXPECT_TRUE(d.family == "ACE-Music" && d.version == "V1 Flash");
    EXPECT_TRUE(d.inputs == std::vector<std::string>{"text"} &&
                d.outputs == std::vector<std::string>{"audio"});
  }
  // Another model string is not ACE-Music.
  {
    std::ofstream(root.dir / "config.json") << "{\"model\": \"other\"}\n";
    EXPECT_TRUE(detect_model_dir(root.dir.string(), "").model_type !=
                "ace-music");
    GenerateAudioStage o(&sess, "gb", {},
                         obj_({{"hf_dir", FlexData::make_string(
                                              root.dir.string())}}));
    EXPECT_TRUE(o.family() != GenerateAudioStage::Family::kAce);
  }
  const std::string mp = env_("VPIPE_ACE_MUSIC_TEST_MODEL_PATH");
  if (!mp.empty()) {
    GenerateAudioStage r(&sess, "gc", {},
                         obj_({{"hf_dir", FlexData::make_string(mp)}}));
    std::printf("[ace-stage] the repository: family %s, LM folder '%s'\n",
                r.family() == GenerateAudioStage::Family::kAce ? "ACE"
                                                               : "other",
                r.ace_lm_dir().c_str());
    EXPECT_TRUE(r.family() == GenerateAudioStage::Family::kAce);
    EXPECT_TRUE(!r.ace_lm_dir().empty());
    // By the catalogue's record, and unnamed by its config.json.
    const DetectedModel c =
        detect_model_dir(mp, "ACE-Music/ACE-Music-V1-Flash");
    const DetectedModel u = detect_model_dir(mp, "");
    std::printf("[ace-stage] the repository detected '%s' by %s, unnamed "
                "'%s' by %s\n", c.model_type.c_str(), c.detected_by.c_str(),
                u.model_type.c_str(), u.detected_by.c_str());
    EXPECT_TRUE(c.model_type == "ace-music" && u.model_type == "ace-music");
  }
}

// ace-music-model-config's keys, what it emits, and how generate-audio
// takes a model config: a constant applied for the plan and kept across
// the reset after it; another family's ignored; a bad one an error.
TEST(ace_music_stage, the_config_stage_checks_its_keys)
{
  Session sess;
  auto make_mc =
      [&](std::initializer_list<std::pair<const char*, FlexData>> kv) {
        AceMusicModelConfigStage st(&sess, "c", std::vector<InEdge>{},
                                    obj_(kv));
        return st.config_error();
      };
  EXPECT_TRUE(make_mc({}).empty());
  EXPECT_TRUE(make_mc({{"lm", FlexData::make_string("lm-mlx-8bit")},
                       {"loop_depth", FlexData::make_int(3)},
                       {"score", FlexData::make_bool(false)},
                       {"music_top_p", FlexData::make_real(0.5)},
                       {"steps", FlexData::make_int(8)},
                       {"redo", FlexData::make_int(32)},
                       {"fixed_window", FlexData::make_bool(true)},
                       {"streaming", FlexData::make_bool(false)},
                       {"language", FlexData::make_string("en")}})
                  .empty());
  EXPECT_TRUE(!make_mc({{"lm", FlexData::make_string("lm-gguf")}}).empty());
  EXPECT_TRUE(!make_mc({{"loop_depth", FlexData::make_int(4)}}).empty());
  EXPECT_TRUE(!make_mc({{"redo", FlexData::make_int(20)}}).empty());
  EXPECT_TRUE(!make_mc({{"steps", FlexData::make_int(0)}}).empty());
  EXPECT_TRUE(!make_mc({{"plan_temperature", FlexData::make_real(3.0)}})
                   .empty());
  EXPECT_TRUE(!make_mc({{"music_top_k", FlexData::make_int(0)}}).empty());
  // Only what is set, under its family.
  {
    AceMusicModelConfigStage st(&sess, "c", std::vector<InEdge>{},
                                obj_({{"steps", FlexData::make_int(8)}}));
    const FlexData b = st.resolved_config();
    EXPECT_TRUE(model_config::family_of(b) == "ace-music" &&
                b.as_object().contains("steps") &&
                !b.as_object().contains("lm") &&
                !b.as_object().contains("redo") &&
                !b.as_object().contains("music_top_k"));
    EXPECT_TRUE(st.constant_output(0).has_value());
  }

  FakeRoot root("cfg");
  GenerateAudioStage st(&sess, "ga", {},
                        obj_({{"hf_dir", FlexData::make_string(
                                             root.dir.string())}}));
  // Another family's: not applied.
  {
    FlexData beat = model_config::make_config("depth-pro2");
    beat.as_object().insert_or_assign("steps", FlexData::make_int(3));
    st.apply_constant(GenerateAudioStage::kModelCfgPort, beat);
    st.reset_run_state();
    EXPECT_TRUE(st.ace_params().steps == 0 && st.ace_params().redo == 16);
  }
  // Its own: applied at once (the plan reads it) and kept by the reset.
  {
    AceMusicModelConfigStage src(
        &sess, "c", std::vector<InEdge>{},
        obj_({{"steps", FlexData::make_int(8)},
              {"redo", FlexData::make_int(32)},
              {"streaming", FlexData::make_bool(false)},
              {"music_top_k", FlexData::make_int(1)}}));
    st.apply_constant(GenerateAudioStage::kModelCfgPort,
                      src.resolved_config());
    EXPECT_TRUE(st.ace_params().steps == 8 && st.ace_params().redo == 32);
    st.reset_run_state();
    EXPECT_TRUE(st.ace_params().steps == 8 &&
                st.ace_params().redo == 32 &&
                !st.ace_params().streaming &&
                st.ace_params().sampling.music.top_k == 1);
    // A launch without it: "no opinion" again.
    st.reset_run_state();
    EXPECT_TRUE(st.ace_params().steps == 0 && st.ace_params().streaming);
  }
  // A config on a non-ACE generator: read, not applied.
  {
    FakeRoot other("other");
    std::ofstream(other.dir / "config.json") << "{\"model\": \"x\"}\n";
    GenerateAudioStage o(&sess, "gx", {},
                         obj_({{"hf_dir", FlexData::make_string(
                                              other.dir.string())}}));
    o.apply_constant(GenerateAudioStage::kModelCfgPort,
                     model_config::make_config("ace-music"));
    o.reset_run_state();
    EXPECT_TRUE(o.ace_params().steps == 0);
  }
}

// ---- the model ----------------------------------------------------------

// Greedy songs, three ways. A 10 s song with the model config a
// constant (ace-music-model-config) and the request from the stage's
// config -- one window. A 40 s song with the model config wired from a
// source that is not a constant (the model loads with its first beat) and
// the request on a prompt beat -- streamed windows that overlap. A song of
// exactly two windows (768 frames): its last is rendered before the song
// is known to end there, so an empty final window hands out the rest.
// Each stage run's PCM against the library path's, sample for sample; the
// window beats as the decoder's timeline reads them; what the plan books
// against the device's growth.
TEST(ace_music_stage, a_song_through_the_stages_is_the_librarys)
{
  const std::string mp = env_("VPIPE_ACE_MUSIC_TEST_MODEL_PATH");
  if (mp.empty()) { return; }
  pin_tuners_();

  auto library = [&](double seconds, double duration) {
    const auto t0 = std::chrono::steady_clock::now();
    LibRun lib = run_library_(mp, seconds, duration);
    std::printf("[ace-stage] library (max %.2f s, duration %.2f s): %s, %d "
                "codes, %d window(s), %zu samples a channel, %.1f s%s%s\n",
                seconds, duration, lib.ok ? "ok" : "FAILED", lib.codes,
                lib.windows, lib.ch[0].size(),
                std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - t0)
                    .count(),
                lib.err.empty() ? "" : " -- ", lib.err.c_str());
    return lib;
  };
  // `pieces`: the decoder told stream_pieces (a beat a window that made
  // PCM stable), else one beat a song.
  auto check = [&](const GraphRun& g, const LibRun& lib, const char* arm,
                   bool pieces = false) {
    std::size_t diff = 0;
    const bool same_len = g.ch[0].size() == lib.ch[0].size() &&
                          g.ch[1].size() == lib.ch[1].size();
    if (same_len) {
      for (int c = 0; c < 2; ++c) {
        for (std::size_t i = 0; i < g.ch[c].size(); ++i) {
          if (std::memcmp(&g.ch[c][i], &lib.ch[c][i], 4) != 0) { ++diff; }
        }
      }
    }
    double peak = 0;
    for (float v : g.ch[0]) { peak = std::max(peak, (double)std::fabs(v)); }
    std::printf("[ace-stage] %s: launched %d, %llu song(s), %zu latent "
                "beat(s), VAE '%s', %d PCM beat(s) of %d ch @ %d Hz, %zu "
                "samples a channel (library %zu), %zu differ, peak %.3f\n",
                arm, (int)g.launched, (unsigned long long)g.songs,
                g.latents.size(), g.vae_family.c_str(), g.pcm_beats,
                g.channels, g.rate, g.ch[0].size(), lib.ch[0].size(), diff,
                peak);
    for (const auto& b : g.latents) {
      std::printf("[ace-stage]   window [%d, %d) final %d song %d, %d "
                  "frames at %.1f a second\n", b.start, b.end, (int)b.final,
                  b.song, b.frames, b.lps);
    }
    EXPECT_TRUE(g.launched && g.songs == 1);
    EXPECT_TRUE(g.vae_family == "ace-music");
    EXPECT_TRUE(g.channels == 2 && g.rate == 48000);
    // Engagement: windowed beats, each its frames, the last final, as
    // many as the library rendered (an empty final one more).
    EXPECT_TRUE(!g.latents.empty());
    int next = 0, empty = 0;
    for (std::size_t i = 0; i < g.latents.size(); ++i) {
      const auto& b = g.latents[i];
      EXPECT_TRUE(b.windowed && b.lps == 25.0 && b.song == 0 &&
                  b.frames == b.end - b.start && b.start <= next);
      EXPECT_TRUE(b.final == (i + 1 == g.latents.size()));
      if (b.frames == 0) { ++empty; }
      next = b.end;
    }
    EXPECT_TRUE((int)g.latents.size() - empty == lib.windows);
    EXPECT_TRUE(next == lib.codes);
    EXPECT_TRUE(g.ch[0].size() == (std::size_t)lib.codes * 1920);
    EXPECT_TRUE(pieces ? g.pcm_beats > 1 : g.pcm_beats == 1);
    EXPECT_TRUE(peak > 0.01);
    EXPECT_TRUE(same_len && diff == 0);
    return empty;
  };

  // ---- 10 s, the model config a constant ----
  {
    const LibRun lib = library(kSeconds, 0);
    ASSERT_TRUE(lib.ok && lib.codes == 250 && lib.windows == 1);
    if (!lib.ok) { return; }
    const GraphRun con = run_graph_(mp, true);
    (void)check(con, lib, "10 s, constant config");
    // What the plan booked, against what the run grew the device by.
    const std::size_t booked =
        con.lm_claim + con.dit_claim + con.dec_claim + con.drafter_claim +
        con.song.held +
        con.song.flow + con.song.decode + con.song.pcm;
    std::printf("[ace-stage] plan: LM '%s' %.1f MB, DiT %.1f MB, decoder "
                "%.1f MB; run %.1f, DiT working set %.1f, decode %.1f, PCM "
                "%.1f MB; booked %.1f MB, the device grew %.1f MB; models "
                "held %.1f MB (claimed %.1f); drafter %.1f MB; halves %s\n",
                fs::path(con.lm_dir).filename().c_str(),
                con.lm_claim / 1048576.0, con.dit_claim / 1048576.0,
                con.dec_claim / 1048576.0, con.song.held / 1048576.0,
                con.song.flow / 1048576.0, con.song.decode / 1048576.0,
                con.song.pcm / 1048576.0, booked / 1048576.0,
                con.grown / 1048576.0, con.held_models / 1048576.0,
                (con.lm_claim + con.dit_claim) / 1048576.0,
                con.drafter_claim / 1048576.0,
                con.swaps ? "in turn" : "both held");
    EXPECT_TRUE(fs::path(con.lm_dir).filename() == "lm-mlx-4bit");
    EXPECT_TRUE(con.lm_claim > 0 && con.dit_claim > 0 &&
                con.dec_claim > 0);
    EXPECT_TRUE(con.held_models == con.lm_claim + con.dit_claim);
    EXPECT_TRUE(con.grown > 0 && booked >= con.grown);
  }
  // ---- 40 s, the model config wired, the request on a prompt beat ----
  {
    const LibRun lib = library(60.0, 40.0);
    ASSERT_TRUE(lib.ok && lib.codes == 1000 && lib.windows == 3);
    if (lib.ok) {
      const GraphRun g = run_graph_(mp, false, 0, 60.0, 40.0);
      (void)check(g, lib, "40 s, wired config + prompt beat");
      const std::size_t booked = g.lm_claim + g.dit_claim + g.dec_claim +
                                 g.song.held + g.song.flow + g.song.decode +
                                 g.song.pcm;
      std::printf("[ace-stage] 40 s: booked %.1f MB, the device grew %.1f "
                  "MB\n", booked / 1048576.0, g.grown / 1048576.0);
      EXPECT_TRUE(g.grown > 0 && booked >= g.grown);
    }
  }
  // ---- two windows exactly: the empty final window, the song's PCM a
  // beat a window (stream_pieces) and one beat ----
  {
    const LibRun lib = library(60.0, 30.72);
    ASSERT_TRUE(lib.ok && lib.codes == 768 && lib.windows == 2);
    if (lib.ok) {
      const GraphRun p = run_graph_(mp, false, 0, 60.0, 30.72, true);
      EXPECT_TRUE(check(p, lib, "768 frames, wired, pieces", true) == 1);
      const GraphRun g = run_graph_(mp, false, 0, 60.0, 30.72);
      EXPECT_TRUE(check(g, lib, "768 frames, wired, one beat") == 1);
    }
  }
}

// A stop while the language model plans: the run ends promptly, nothing
// decoded, no song counted.
TEST(ace_music_stage, a_stopped_song_ends_cleanly)
{
  const std::string mp = env_("VPIPE_ACE_MUSIC_TEST_MODEL_PATH");
  if (mp.empty()) { return; }
  pin_tuners_();
  const GraphRun g = run_graph_(mp, true, 1.0, 60.0);
  std::printf("[ace-stage] stopped: launched %d, stop took %.2f s, %llu "
              "song(s), %zu latent beat(s), %d PCM beat(s)\n",
              (int)g.launched, g.stop_s, (unsigned long long)g.songs,
              g.latents.size(), g.pcm_beats);
  EXPECT_TRUE(g.launched && g.stop_s >= 0 && g.stop_s < 10.0);
  EXPECT_TRUE(g.songs == 0);
}

// The whole graph's wall time (VPIPE_ACE_MUSIC_GRAPH_BENCH=<seconds>; the
// pack, drafter and acceptance from VPIPE_ACE_MUSIC_GRAPH_LM / _DRAFTER /
// _ACCEPT): a song of that length through generate-audio and
// audio-vae-decode, from launch to the last PCM beat.
TEST(ace_music_stage, graph_bench)
{
  const std::string mp = env_("VPIPE_ACE_MUSIC_TEST_MODEL_PATH");
  const std::string secs = env_("VPIPE_ACE_MUSIC_GRAPH_BENCH");
  if (mp.empty() || secs.empty()) { return; }
  pin_tuners_();
  const double d = std::atof(secs.c_str());
  const auto t0 = std::chrono::steady_clock::now();
  const GraphRun g = run_graph_(mp, false, 0, d, d);
  const double wall = std::chrono::duration<double>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
  std::printf("[ace-stage] graph bench: %s drafter %s %s, %.0f s asked, "
              "%llu song(s), %zu samples a channel (%.1f s), wall %.1f s\n",
              env_("VPIPE_ACE_MUSIC_GRAPH_LM").c_str(),
              env_("VPIPE_ACE_MUSIC_GRAPH_DRAFTER").c_str(),
              env_("VPIPE_ACE_MUSIC_GRAPH_ACCEPT").c_str(), d,
              (unsigned long long)g.songs, g.ch[0].size(),
              g.ch[0].size() / 48000.0, wall);
  EXPECT_TRUE(g.launched && g.songs == 1);
}
