#include "generative-models/shared/accel-settings.h"
#include "stages/audio-vae-encode-stage.h"
#include "generative-models/generative-model-manager.h"
#include "generative-models/minimax-h3/metal-minimax-h3-audio-vae.h"
#include "generative-models/weight-set.h"

#include "apple-silicon/tensor-beat.h"
#include "common/beat-keys.h"
#include "common/beat-payload-intf.h"
#include "common/flex-data.h"
#include "common/perf-scope.h"
#include "common/vpipe-format.h"
#include "interfaces/session-context-intf.h"
#include "interfaces/session-services-intf.h"
#include "stages/model-registry.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace vpipe {

namespace {

// The model iport, appended after the primary `audio` input.
[[maybe_unused]] constexpr unsigned kModelPort = 1;

// What THIS stage implements, which is not everything the parser takes.
// resolve_unload_policy_() below is a two-way decision -- destroy or
// keep, else resolve from the box -- so "park" would land in its `auto`
// branch and quietly mean something else. Offering it here would
// advertise a behaviour that does not happen; see the doc on the key.
// The legacy "always" / "never" stay accepted and show as unlisted.
constexpr SpecExtra kUnloadChoices[] = {
  {spec_key::kChoices, "auto,destroy,keep"},
};
constexpr ConfigKey kAttrs[] = {
  {.key = "hf_dir", .type = ConfigType::String, .required = false,
   .doc = "model dir carrying an audio VAE. OPTIONAL: a model-select source "
          "on the model iport overrides it",
   .suggest_db = kModelRegistryDb},
  {.key = "sample_rate", .type = ConfigType::Int, .required = false,
   .doc = "FALLBACK sample rate, used only for a beat whose sideband names "
          "none. A producer that stamps its rate (audio-to-pcm does) makes "
          "this unnecessary"},
  {.key = "max_seconds", .type = ConfigType::Real, .required = false,
   .doc = "keep the first this many seconds and cut the rest, with a "
          "warning; the latent's sideband then names `cut_from_seconds`, "
          "what arrived. A reference soundtrack is a clip, not a live feed, "
          "and an unbounded buffer on an open microphone fails as an OOM "
          "rather than a message. A soundtrack of a batch is never cut: a "
          "longer one stops the series",
   .def_str = "30"},
  {.key = "unload_when_idle", .type = ConfigType::String, .required = false,
   .doc = "drop the VAE weights after the encode. \"auto\" (default) decides "
          "from physical RAM vs the pipeline's weight bytes; \"destroy\" / "
          "\"keep\" force it (legacy spellings: \"always\" / \"never\"). "
          "\"park\" is NOT implemented here and resolves as \"auto\": "
          "parking is the manager's to do and needs this stage's borrow "
          "to end first -- only diffusion-conditioner does that today",
   .def_str = "auto", .extra = kUnloadChoices},
  {.key = "i8_gemm", .type = ConfigType::Bool, .required = false,
   .doc = "accelerated mode (LOSSY): dynamic-int8 GEMMs for the codec's big "
          "matmuls. OFF BY DEFAULT AND FOR A QUALITY REASON, not because it "
          "is unimplemented: a codec is the last thing between a latent and "
          "the pixels a person looks at, so an approximation in it has "
          "nowhere to be absorbed -- where the same trade inside a DiT is "
          "followed by dozens of blocks and a decode. It is settable so the "
          "trade can be MEASURED. Only a REGISTERED family reads it; the "
          "built-in codecs ignore it. Env VPIPE_I8_GEMM overrides",
   .def_bool = false},
};
const PortSpec kIports[] = {
  {.name = "audio",
   .doc = "f32 PCM, rank-1 [N] mono or rank-2 [channels, N] PLANAR, in "
          "[-1, 1]; sideband.sample_rate names the rate. EVERY beat is "
          "accumulated and the encode runs ONCE at EOS -- except a BATCH "
          "beat (sideband batch: true, a training dataset's soundtracks), "
          "which is a whole soundtrack encoded and emitted alone",
   .type = &typeid(TensorBeatPayload),
   // BOTH spellings, because the tree has both and either can drive
   // this: `audio-to-pcm` tags its output "pcm-samples" and
   // `audio-vae-decode` tags its own "audio-pcm". Tags are OR-matched,
   // and a mismatch is a REFUSED EDGE at launch, not a warning.
   .tags = "pcm-samples, audio-pcm", .clock_group = 0},
  {.name = "model",
   .doc = "OPTIONAL shared model reference from a model-select source; "
          "overrides the hf_dir config",
   .type = &typeid(FlexDataPayload), .clock_group = 0},
};
const PortSpec kOports[] = {
  {.name = "latent",
   .doc = "the encoded soundtrack as an f32 TensorBeat in the ENCODER's own "
          "latent shape -- [rows, dim] for a family feeding generate-video's "
          "ref_audio_rows; MiniMax-H3's (built in) [2, 32, frames], "
          "whitened, as generate-video's audio_latent oport writes it and "
          "its guide_audio_latent port takes it. ONE beat per run, at "
          "drain",
   .type = &typeid(TensorBeatPayload),
   .tags = "latent", .clock_group = 0},
};
// With MiniMax-H3's part keys (stages/minimax-h3-parts.h).
constexpr auto kAllAttrs = minimax_h3_parts::with_part_keys(kAttrs);

const StageSpec kSpec = {
  .type_name = "audio-vae-encode",
  .doc       = "Encodes PCM into a latent soundtrack -- the reference an "
               "omni generator conditions on. The audio counterpart of "
               "vae-encode, and the upstream of generate-video's "
               "ref_audio_rows. Accumulates every beat and encodes once at "
               "EOS: an audio VAE is causal and compresses time, so chunks "
               "encoded separately do not concatenate.",
  .display_name = "Audio VAE Encode",
  .category  = StageCategory::Generative,
  .iports    = kIports,
  .oports    = kOports,
  .attrs     = kAllAttrs,
};

#ifdef VPIPE_BUILD_APPLE_SILICON
// MiniMax-H3's own audio VAE, BUILT IN: a soundtrack encoded into the
// DiT's rows as generate-video lays its own -- the posterior mean,
// whitened, [2, channels, frames] as its `audio_latent` oport writes it
// -- which is what its `guide_audio_latent` port takes. Every other
// family is a plugin's; this one ships with the model it serves.
class H3AudioEncoder final : public genai::AudioVaeEncoder {
public:
  // Through the MANAGER, as audio-vae-decode loads the same VAE: the dir
  // overload builds a private set no other holder can share, and the
  // plan counts this checkpoint once whoever holds it.
  static std::unique_ptr<H3AudioEncoder>
  load(const std::string& dir, metal_compute::MetalCompute* mc,
       const SessionContextIntf* session, std::string* err)
  {
    auto e = std::unique_ptr<H3AudioEncoder>(new H3AudioEncoder());
    if (!genai::MetalMiniMaxH3AudioVae::config_from_json(dir, e->_cfg,
                                                         err)) {
      return nullptr;
    }
    // The whitening IS the DiT's latent space. Without it an encode
    // still runs and lands at the wrong per-channel scale and offset, so
    // refuse, as audio-vae-decode does.
    const int AC = e->_cfg.latent_channels;
    if ((int)e->_cfg.latents_mean.size() != AC ||
        (int)e->_cfg.latents_std.size() != AC) {
      if (err != nullptr) {
        *err = "its config has " +
               std::to_string(e->_cfg.latents_mean.size()) + "/" +
               std::to_string(e->_cfg.latents_std.size()) +
               " latents_mean/std for " + std::to_string(AC) +
               " latent channels";
      }
      return nullptr;
    }
    e->_vae = genai::MetalMiniMaxH3AudioVae::load(
        genai::open_weight_set(dir, session), mc, e->_cfg);
    if (!e->_vae) {
      if (err != nullptr) { *err = "the audio VAE did not load"; }
      return nullptr;
    }
    e->_bytes = model_memory::dir_weights_bytes(dir);
    return e;
  }
  int sample_rate() const override { return _cfg.sample_rate; }
  int channels() const override { return 2; }
  std::uint64_t resident_bytes() const override { return _bytes; }
  // What one encode of `samples` holds on the device beyond the weights.
  std::size_t
  encode_bytes(int samples) const
  {
    return genai::MetalMiniMaxH3AudioVae::encode_scratch_bytes(_cfg, samples,
                                                               2);
  }
  bool
  encode(const genai::AudioVaeEncodeRequest& req, std::vector<float>* out,
         std::vector<int>* shape, std::string* err) override
  {
    if (req.pcm == nullptr || req.n_samples <= 0 || req.channels <= 0) {
      if (err != nullptr) { *err = "no samples"; }
      return false;
    }
    // Stereo, planar: a mono soundtrack is heard in both ears.
    const std::size_t n = (std::size_t)req.n_samples;
    std::vector<float> pcm(2 * n);
    for (int c = 0; c < 2; ++c) {
      const int from = std::min(c, req.channels - 1);
      std::memcpy(pcm.data() + (std::size_t)c * n,
                  req.pcm + (std::size_t)from * n, n * sizeof(float));
    }
    std::vector<float> rows;
    int frames = 0;
    if (!_vae->encode(pcm.data(), 2, req.n_samples, &rows, &frames, err) ||
        frames <= 0) {
      return false;
    }
    // [2 * frames, AC] rows, whitened, transposed to [2, AC, frames].
    const int AC = _cfg.latent_channels;
    out->assign((std::size_t)2 * AC * frames, 0.0f);
    for (int c = 0; c < 2; ++c) {
      for (int i = 0; i < frames; ++i) {
        const float* row = rows.data() + ((std::size_t)c * frames + i) * AC;
        for (int k = 0; k < AC; ++k) {
          const float mu = _cfg.latents_mean[(std::size_t)k];
          const float sd = _cfg.latents_std[(std::size_t)k];
          (*out)[((std::size_t)c * AC + k) * frames + i] =
              sd != 0.0f ? (row[k] - mu) / sd : (row[k] - mu);
        }
      }
    }
    *shape = {2, AC, frames};
    return true;
  }

private:
  H3AudioEncoder() = default;
  genai::MetalMiniMaxH3AudioVae::Config         _cfg;
  std::unique_ptr<genai::MetalMiniMaxH3AudioVae> _vae;
  std::uint64_t                                  _bytes = 0;
};

// MiniMax-H3's audio VAE under `root` -- the directory (or Comfy-Org
// single file) its config reads from -- or "" where the checkpoint keeps
// none. The ONE test for the built-in encoder: the claim, the
// declaration and the load all ask it, so the stage books exactly what
// it loads, `hf_dir` naming the root, a partition or audio_vae/ itself.
std::string
h3_audio_vae_(const std::string& root)
{
  const std::string h3 =
      genai::MetalMiniMaxH3AudioVae::resolve_vae_dir(root);
  genai::MetalMiniMaxH3AudioVae::Config probe;
  if (h3.empty() ||
      !genai::MetalMiniMaxH3AudioVae::config_from_json(h3, probe,
                                                        nullptr)) {
    return {};
  }
  return h3;
}
#endif

}  // namespace

AudioVaeEncodeStage::AudioVaeEncodeStage(const SessionContextIntf* s,
                                         std::string               id,
                                         std::vector<InEdge>       iports,
                                         FlexData                  config)
  : TypedStage<AudioVaeEncodeStage>(s, std::move(id), std::move(iports),
                                    std::move(config))
{
  _hf_dir   = attr_str("hf_dir");
  _h3_parts = {attr_str(minimax_h3_parts::kTextEncoderDir),
               attr_str(minimax_h3_parts::kVideoVaeDir),
               attr_str(minimax_h3_parts::kAudioVaeDir)};
  // THE ACCELERATION BAG, built once and handed to a registered family
  // whole. Written whether the tier is on or off, and with the SETTLED
  // value, so no family repeats this stage's reading or reaches a
  // different answer than the log line did. The built-in codecs never
  // see it: they are compiled with this stage and take their kernels
  // from their own configs.
  _accel = FlexData::make_object();
  genai::accel::set_flag(&_accel, genai::accel::kI8Gemm,
                         attr_bool("i8_gemm"));
  _cfg_rate = (int)attr_int("sample_rate");
  {
    const double m = attr_real("max_seconds");
    if (m > 0.0) { _max_seconds = m; }
  }
#ifdef VPIPE_BUILD_APPLE_SILICON
  {
    bool bad = false;
    _unload_cfg = model_memory::parse_unload_policy(
        attr_str("unload_when_idle"), &bad);
    if (bad) {
      session()->warn(fmt(
          "AudioVaeEncodeStage('{}'): unload_when_idle '{}' is not "
          "auto|always|never; using auto", this->id(),
          attr_str("unload_when_idle")));
    }
  }
#endif
  allocate_oports(spec().oports.size());
}

AudioVaeEncodeStage::~AudioVaeEncodeStage() = default;

const StageSpec&
AudioVaeEncodeStage::spec() const noexcept
{
  return kSpec;
}

bool
AudioVaeEncodeStage::accumulate_(const TensorBeatPayload& tb)
{
  if (tb.dtype != TensorBeat::DType::F32) {
    session()->warn(fmt(
        "AudioVaeEncodeStage('{}'): PCM must be f32; dropping a beat",
        this->id()));
    return false;
  }
  int ch = 1, n = 0;
  if (tb.shape.size() == 1) {
    n = (int)tb.shape[0];
  } else if (tb.shape.size() == 2) {
    ch = (int)tb.shape[0];
    n  = (int)tb.shape[1];
  } else {
    session()->warn(fmt(
        "AudioVaeEncodeStage('{}'): expected rank-1 [N] or rank-2 "
        "[channels, N] PCM; dropping a beat of rank {}", this->id(),
        tb.shape.size()));
    return false;
  }
  if (ch <= 0 || n <= 0) { return false; }

  // The rate comes from the beat. A producer that stamps none falls back
  // to the config; a stream that CHANGES rate mid-way is refused rather
  // than spliced -- the result would be the right length and the wrong
  // pitch across the join, which no downstream check would catch.
  int rate = _cfg_rate;
  if (tb.sideband.is_object()) {
    FlexData sb = tb.sideband;              // as_object() returns a VIEW
    auto o = sb.as_object();
    if (o.contains("sample_rate")) {
      rate = (int)o.at("sample_rate").as_int(rate);
    }
  }
  if (_rate == 0) {
    _rate = rate;
    _pcm.assign((std::size_t)ch, {});
  } else if (rate != 0 && rate != _rate) {
    session()->warn(fmt(
        "AudioVaeEncodeStage('{}'): the stream changed from {} Hz to {} Hz "
        "mid-clip; dropping the beat rather than splicing two rates",
        this->id(), _rate, rate));
    return false;
  }
  if ((int)_pcm.size() != ch) {
    session()->warn(fmt(
        "AudioVaeEncodeStage('{}'): the stream changed from {} channels to "
        "{}; dropping the beat", this->id(), (int)_pcm.size(), ch));
    return false;
  }

  // CUT at max_seconds, wherever in a beat it falls: the producer's chunk
  // size is nothing a caller asked for, and a beat dropped whole for
  // passing the limit left a sound sent as ONE beat with no latent at all.
  _offered += n;
  int take = n;
  if (_rate > 0 && !_pcm.empty()) {
    const std::int64_t room =
        (std::int64_t)std::floor(_max_seconds * _rate + 1e-6) -
        (std::int64_t)_pcm[0].size();
    if ((std::int64_t)n > room) {
      take = (int)std::max<std::int64_t>(0, room);
      if (!_overflowed) {
        _overflowed = true;
        session()->warn(fmt(
            "AudioVaeEncodeStage('{}'): the sound is longer than max_seconds "
            "({:.1f} s); {}. Raise max_seconds, or bound the source",
            this->id(), _max_seconds,
            _batch ? "one of a batch is not cut" : "cut there"));
      }
      if (_batch || take == 0) { return false; }
    }
  }

  const auto host = tb.materialize_contiguous();
  const float* p = reinterpret_cast<const float*>(host.data());
  for (int c = 0; c < ch; ++c) {
    _pcm[(std::size_t)c].insert(_pcm[(std::size_t)c].end(),
                                p + (std::size_t)c * n,
                                p + (std::size_t)c * n + take);
  }
  return true;
}

void
AudioVaeEncodeStage::apply_constant(unsigned iport, const FlexData& beat)
{
  // Pre-launch twin of the runtime latch in process(): the same
  // beat and the same parse, early enough that declare_resources()
  // sees the model. Bookkeeping only -- nothing loads here; the
  // pipeline is not assembled yet (see Stage::apply_constant).
  if (iport != kModelPort) { return; }
  apply_model_select_beat(beat, _hf_dir);
}

#ifdef VPIPE_BUILD_APPLE_SILICON

void
AudioVaeEncodeStage::reset_run_state()
{
  _model_latched = false;
  _pcm.clear();
  _rate = 0;
  _overflowed = false;
  _offered = 0;
  _batch = false;
}

StageMemory
AudioVaeEncodeStage::declare_memory() const
{
  StageMemory m;
  if (_hf_dir.empty()) { return m; }
  const std::string root = resolve_model_dir(session(), _hf_dir);
  // Through the audio VAE's OWN resolver, not the root. declare_resources
  // hands the family (root, root) and lets it answer; that works because
  // a family sizes itself, but a byte figure derived from `root` would
  // be the whole repository. When the component cannot be located,
  // nothing is the honest answer.
  std::string vae = genai::MetalMiniMaxH3AudioVae::resolve_vae_dir(root);
  // A registered family knows where its own audio VAE sits, which on a
  // single-file pack is the only way this is answerable at all.
  if (genai::VaeModelFamily* f = genai::VaeModelRegistry::get().claim_for(
          session(), root, vae,
          resolve_model(session(), _hf_dir).model_type)) {
    const std::string a =
        f->vae_path(root, genai::VaeModelFamily::kRoleAudio);
    if (!a.empty()) { vae = a; }
    if (vae.empty() || vae == root) { return m; }
  } else {
    // MiniMax-H3's, built in: where ensure_loaded_ loads it, `hf_dir`
    // naming audio_vae/ itself included.
    vae = h3_audio_vae_(
        minimax_h3_parts::audio_vae_root(session(), _h3_parts, root));
    if (vae.empty()) { return m; }
  }
  // No streaming form; a VAE holds what it weighs.
  //
  // NEITHER `releases` NOR `reclaimable`, whatever the config says, and
  // the config is what makes that worth stating: this stage parses
  // `unload_when_idle` but has no unload path -- it never drops the
  // encoder. A declaration is a promise peers size against, so claiming
  // a release this stage does not perform would leave them short by the
  // encoder's whole size. Give it an unload path and these come back.
  m.hold(vae, model_memory::dir_weights_bytes(vae));
  return m;
}

std::vector<ResourceClaim>
AudioVaeEncodeStage::declare_resources() const
{
  if (_hf_dir.empty()) { return {}; }
  const std::string root = resolve_model_dir(session(), _hf_dir);
  if (genai::VaeModelFamily* f = genai::VaeModelRegistry::get().claim_for(
          session(), root, root,
          resolve_model(session(), _hf_dir).model_type)) {
    // The AUDIO one, asked for by role, as audio-vae-decode does and as
    // declare_memory() above already names it. The family's
    // declare_resources() answers for the VIDEO decode, so delegating
    // to it claimed LTX-2.5's video VAE for this stage and its audio VAE
    // not at all.
    const std::string a =
        f->vae_path(root, genai::VaeModelFamily::kRoleAudio);
    if (!a.empty()) { return model_memory::weight_claims({a}); }
    // No separate audio file: the family's single answer is the one
    // VAE a checkpoint with one codec for both uses.
    return f->declare_resources(root, root);
  }
  // MiniMax-H3's, built in -- where ensure_loaded_ would load it -- and
  // its encode's working set: no beat has said how long until one comes,
  // so a placeholder, revised to the longest soundtrack before it runs.
  const std::string h3 = h3_audio_vae_(
      minimax_h3_parts::audio_vae_root(session(), _h3_parts, root));
  if (!h3.empty()) {
    std::vector<ResourceClaim> v = model_memory::weight_claims({h3});
    for (auto& c : model_memory::scratch_claims(
             encode_label_(), model_memory::kUnknownArena,
             model_memory::kPhaseCondition)) {
      v.push_back(std::move(c));
    }
    return v;
  }
  return {};
}

void
AudioVaeEncodeStage::ensure_loaded_()
{
  if (_load_attempted) { return; }
  _load_attempted = true;
  if (_hf_dir.empty()) {
    session()->error(fmt(
        "AudioVaeEncodeStage('{}'): no model -- set config.hf_dir or wire a "
        "model-select source to the model iport; inert", this->id()));
    return;
  }
  auto* mc = session() ? session()->services()->metal_compute() : nullptr;
  if (mc == nullptr) {
    session()->error(fmt(
        "AudioVaeEncodeStage('{}'): no metal-compute backend on this "
        "session; the stage is inert", this->id()));
    return;
  }
  const std::string root = resolve_model_dir(session(), _hf_dir);
  const std::string model_type = resolve_model(session(), _hf_dir).model_type;
  if (!_family_probed) {
    _family_probed = true;
    // `root` for BOTH arguments: there is no built-in audio encoder to
    // share a resolver with, and every family this stage can reach keeps
    // its own layout. A family that wants the diffusers spelling
    // resolves it from `root` itself.
    _vae_family = genai::VaeModelRegistry::get().claim_for(
        session(), root, root, model_type);
  }
  if (_vae_family == nullptr) {
    // MiniMax-H3's, built in (H3AudioEncoder): its audio VAE where the
    // checkpoint keeps one -- or where `audio_vae_dir` names it, a key
    // that holds none refused by name (minimax-h3-parts.h).
    if (const std::string bad = minimax_h3_parts::problem(
            session(), _h3_parts, root, minimax_h3_parts::kAudioVae);
        !bad.empty()) {
      session()->error(fmt("AudioVaeEncodeStage('{}'): {}; inert",
                           this->id(), bad));
      return;
    }
    if (const std::string n = minimax_h3_parts::passed_over(_h3_parts, root);
        !n.empty()) {
      session()->log_debug(fmt("AudioVaeEncodeStage('{}'): {}", this->id(),
                               n));
    }
    const std::string h3 = h3_audio_vae_(
        minimax_h3_parts::audio_vae_root(session(), _h3_parts, root));
    if (!h3.empty()) {
      std::string err;
      auto e = H3AudioEncoder::load(h3, mc, session(), &err);
      if (!e) {
        session()->error(fmt(
            "AudioVaeEncodeStage('{}'): MiniMax-H3's audio VAE in '{}' did "
            "not load ({}); inert", this->id(), h3, err));
        return;
      }
      _family = "minimax-h3";
      _plugin_enc = std::move(e);
      session()->info(fmt(
          "AudioVaeEncodeStage('{}'): MiniMax-H3's audio VAE (built in) -- "
          "wants {} Hz stereo, emits [2, channels, frames] whitened",
          this->id(), _plugin_enc->sample_rate()));
      return;
    }
    session()->error(fmt(
        "AudioVaeEncodeStage('{}'): no registered VAE family claims '{}', "
        "and it is not MiniMax-H3, the one encoder built in; inert",
        this->id(), root));
    return;
  }
  _family = std::string(_vae_family->tag());
  genai::VaeModelCreateArgs args;
  args.root       = root;
  args.vae_dir    = root;
  args.model_type = model_type;
  args.metal      = mc;
  args.session    = session();
  try {
    _plugin_enc = _vae_family->load_audio_encoder(args);
  } catch (const std::exception& e) {
    session()->warn(fmt(
        "AudioVaeEncodeStage('{}'): VAE family '{}' threw loading '{}': {}; "
        "inert", this->id(), _family, root, e.what()));
    return;
  } catch (...) {
    session()->warn(fmt(
        "AudioVaeEncodeStage('{}'): VAE family '{}' threw a non-standard "
        "exception loading '{}'; inert", this->id(), _family, root));
    return;
  }
  if (!_plugin_enc) {
    session()->error(fmt(
        "AudioVaeEncodeStage('{}'): family '{}' has no audio ENCODER (it may "
        "decode only); inert", this->id(), _family));
    return;
  }
  if (!_unload_idle) {
    switch (_unload_cfg) {
      case model_memory::UnloadPolicy::kAlways: _unload_idle = true;  break;
      case model_memory::UnloadPolicy::kNever:  _unload_idle = false; break;
      default:
        _unload_idle = model_memory::bounded(session(), {root},
                                             model_memory::kHeadroom);
        break;
    }
  }
  session()->info(fmt(
      "AudioVaeEncodeStage('{}'): audio VAE family '{}' loaded -- wants {} Hz "
      "x {} channel(s), {:.1f} MB", this->id(), _family,
      _plugin_enc->sample_rate(), _plugin_enc->channels(),
      (double)_plugin_enc->resident_bytes() / (1024.0 * 1024.0)));
}

Job
AudioVaeEncodeStage::initialize(RuntimeContext& ctx)
{
  const bool model_from_iport =
      ctx.num_iports() > kModelPort && ctx.iport_connected(kModelPort);
  if (!model_from_iport) { ensure_loaded_(); }
  co_return;
}

Job
AudioVaeEncodeStage::process(RuntimeContext& ctx)
{
  if (!_model_latched && ctx.num_iports() > kModelPort &&
      ctx.iport_connected(kModelPort)) {
    auto mb = co_await ctx.read(kModelPort);
    _model_latched = true;
    if (const auto* mfd =
            mb ? dynamic_cast<const FlexDataPayload*>(mb.get()) : nullptr) {
      if (apply_model_select_beat(mfd->data, _hf_dir)) { ensure_loaded_(); }
    }
  }

  auto in = co_await ctx.read(0);
  if (in) {
    const auto* tb = dynamic_cast<const TensorBeatPayload*>(in.get());
    // A BATCH beat (beat::kBatch on its sideband: a training dataset's
    // soundtracks) is one WHOLE soundtrack of its own, encoded and
    // emitted now, the encoder held until the stream ends.
    bool batch = false;
    if (tb != nullptr && tb->sideband.is_object()) {
      FlexData sb = tb->sideband;
      auto o = sb.as_object();
      batch = o.contains(beat::kBatch) && o.at(beat::kBatch).as_bool(false);
    }
    if (batch) {
      _batch = true;
      _pcm.clear();
      _rate = 0;
      _overflowed = false;
      _offered = 0;
      if (accumulate_(*tb)) {
        auto out = encode_gathered_();
        _pcm.clear();
        _rate = 0;
        if (out != nullptr) {
          // The beat's place in its series, for the consumer pairing
          // soundtracks with clips by order.
          out->sideband.as_object().insert_or_assign(
              beat::kBatch, FlexData::make_bool(true));
          co_await ctx.write(0, std::move(out));
          co_return;
        }
      }
      // The series promised a soundtrack here: a missing one would pair
      // every later one with the wrong clip.
      session()->error(fmt("AudioVaeEncodeStage('{}'): a soundtrack of a "
                           "batch did not encode; stopping the series",
                           this->id()));
      ctx.signal_done();
      co_return;
    }
    // Still streaming: buffer and wait. The encode needs the WHOLE clip
    // (see the header), so nothing is emitted per beat.
    if (tb != nullptr) {
      accumulate_(*tb);
    } else {
      session()->warn(fmt(
          "AudioVaeEncodeStage('{}'): expected a PCM TensorBeat, got {}; "
          "skipping", this->id(), in->describe()));
    }
    co_return;
  }

  // ---- EOS: encode what was gathered, then close -------------------------
  if (_batch) {
    // A BATCH emitted each soundtrack as it came; the encoder goes with
    // the stream, and its working set with it.
    if (_plugin_enc) { _plugin_enc->release_idle(); }
    if (auto* mgr = session()->services()->generative_model_manager()) {
      mgr->revise_scratch(encode_label_(), 0);
      _enc_booked = 0;
    }
    ctx.signal_done();
    co_return;
  }
  auto out = encode_gathered_();
  if (out != nullptr) { co_await ctx.write(0, std::move(out)); }
  // The reference is ONE beat and the stream is over; closing here is
  // what lets a downstream generate-video see EOS on the port rather
  // than waiting for a second reference that never comes.
  ctx.signal_done();
}

std::unique_ptr<TensorBeatPayload>
AudioVaeEncodeStage::encode_gathered_()
{
  const int ch = (int)_pcm.size();
  const int n  = ch > 0 ? (int)_pcm[0].size() : 0;
  if (ch == 0 || n == 0) {
    session()->warn(fmt(
        "AudioVaeEncodeStage('{}'): the stream ended with no PCM; no "
        "reference emitted", this->id()));
    return nullptr;
  }
  ensure_loaded_();
  if (!_plugin_enc) { return nullptr; }
  const int want_rate = _plugin_enc->sample_rate();
  if (_rate <= 0) {
    session()->warn(fmt(
        "AudioVaeEncodeStage('{}'): no beat named a sample rate and none is "
        "configured; refusing to guess. Set config.sample_rate, or use a "
        "producer that stamps it", this->id()));
    return nullptr;
  }
  if (want_rate > 0 && _rate != want_rate) {
    // REFUSED, not resampled. This stage owns no resampler, and encoding
    // 48 kHz samples as though they were 16 kHz produces a reference of
    // the right length at the wrong pitch -- which nothing downstream can
    // see.
    session()->error(fmt(
        "AudioVaeEncodeStage('{}'): the '{}' encoder wants {} Hz and the "
        "stream is {} Hz. Set audio-to-pcm's output_sample_rate to {}; this "
        "stage does not resample, because a silent rate mismatch is a "
        "reference of the right length at the wrong pitch", this->id(),
        _family, want_rate, _rate, want_rate));
    return nullptr;
  }

  // Flatten to the planar block the family takes.
  std::vector<float> flat((std::size_t)ch * n);
  for (int c = 0; c < ch; ++c) {
    std::memcpy(flat.data() + (std::size_t)c * n, _pcm[(std::size_t)c].data(),
                (std::size_t)n * sizeof(float));
  }
  genai::AudioVaeEncodeRequest req;
  req.accel = &_accel;
  // ALWAYS INSTALLED, even though nothing is named yet: a
  // family that had to guard every lookup would eventually
  // forget one, and calling an empty std::function throws.
  req.input =
      [](std::string_view, genai::NamedTensor*) { return false; };

  req.pcm         = flat.data();
  req.channels    = ch;
  req.n_samples   = n;
  req.sample_rate = _rate;

  // The built-in encoder's working set at this soundtrack's length,
  // booked before it runs (the longest so far: a batch's windows run one
  // after another in the same arena).
  if (const auto* h = dynamic_cast<const H3AudioEncoder*>(_plugin_enc.get())) {
    const std::size_t b = h->encode_bytes(n);
    if (b > _enc_booked) {
      _enc_booked = b;
      if (auto* mgr = session()->services()->generative_model_manager()) {
        mgr->revise_scratch(encode_label_(), b);
      }
    }
  }
  std::vector<float> lat;
  std::vector<int> shape;
  std::string err;
  bool ok = false;
  {
    PerfAuxScope _perf(session(), kPerfLaneLLM, kGvidLlmVae, kPerfLlmVaeBegin,
                       (std::uint64_t)n);
    try {
      ok = _plugin_enc->encode(req, &lat, &shape, &err);
    } catch (const std::exception& e) {
      session()->warn(fmt(
          "AudioVaeEncodeStage('{}'): family '{}' threw encoding: {}",
          this->id(), _family, e.what()));
      return nullptr;
    } catch (...) {
      session()->warn(fmt(
          "AudioVaeEncodeStage('{}'): family '{}' threw a non-standard "
          "exception encoding", this->id(), _family));
      return nullptr;
    }
  }
  if (!ok || lat.empty() || shape.empty()) {
    session()->warn(fmt(
        "AudioVaeEncodeStage('{}'): the {} encoder produced nothing ({})",
        this->id(), _family, err.empty() ? "no reason given" : err));
    return nullptr;
  }
  std::size_t want = 1;
  for (int d : shape) { want *= (std::size_t)std::max(0, d); }
  if (want != lat.size()) {
    session()->warn(fmt(
        "AudioVaeEncodeStage('{}'): the {} encoder returned {} values for a "
        "shape holding {}", this->id(), _family, lat.size(), want));
    return nullptr;
  }

  auto out = std::make_unique<TensorBeatPayload>();
  out->dtype = TensorBeat::DType::F32;
  out->shape.assign(shape.begin(), shape.end());
  out->resize_contiguous(lat.size());
  std::memcpy(out->as_f32(), lat.data(), lat.size() * sizeof(float));
  {
    FlexData sb = FlexData::make_object();
    sb.as_object().insert_or_assign(
        "sample_rate", FlexData::make_int((std::int64_t)_rate));
    sb.as_object().insert_or_assign(
        "seconds", FlexData::make_real((double)n / _rate));
    if (_offered > n && _overflowed) {
      sb.as_object().insert_or_assign(
          "cut_from_seconds", FlexData::make_real((double)_offered / _rate));
    }
    out->sideband = std::move(sb);
  }
  ++_latents;
  std::string dims;
  for (std::size_t i = 0; i < shape.size(); ++i) {
    dims += (i ? ", " : "") + std::to_string(shape[i]);
  }
  const auto line = fmt(
      "AudioVaeEncodeStage('{}'): {} encoded a {:.2f} s reference ({} x {} "
      "samples at {} Hz) -> latent [{}]", this->id(), _family,
      (double)n / _rate, ch, n, _rate, dims);
  // A batch is a dataset: a line per soundtrack is noise.
  if (_batch) {
    session()->log_debug(line);
  } else {
    session()->info(line);
  }
  if (_unload_idle && !_batch) { _plugin_enc->release_idle(); }
  return out;
}

#else   // !VPIPE_BUILD_APPLE_SILICON

void AudioVaeEncodeStage::reset_run_state() { _pcm.clear(); _rate = 0; }

std::vector<ResourceClaim>
AudioVaeEncodeStage::declare_resources() const { return {}; }

Job
AudioVaeEncodeStage::initialize(RuntimeContext& ctx)
{
  (void)ctx;
  if (session()) {
    session()->error(fmt(
        "AudioVaeEncodeStage('{}'): built without VPIPE_BUILD_APPLE_SILICON; "
        "the metal VAE is unavailable, the stage is inert", this->id()));
  }
  co_return;
}

Job
AudioVaeEncodeStage::process(RuntimeContext& ctx)
{
  auto in = co_await ctx.read(0);
  (void)in;
  ctx.signal_done();
  co_return;
}

#endif  // VPIPE_BUILD_APPLE_SILICON

VPIPE_REGISTER_STAGE(AudioVaeEncodeStage)
VPIPE_REGISTER_SPEC(AudioVaeEncodeStage, kSpec)

}  // namespace vpipe
