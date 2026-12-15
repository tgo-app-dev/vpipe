// ACE-Music V1 Flash's audio decoder as a VaeModelFamily, so
// `audio-vae-decode` decodes an ACE latent through its registry path --
// no ACE branch in the stage.
//
// The decoder lives in the repository's own `decoder/` beside the DiT and
// the language model, so `root` here is the whole repository (or the
// decoder directory itself) and every question below names the one
// directory this decoder owns.
//
// The latent is a TensorBeat f32 [1, 128, frames] (or [128, frames]) at
// 25 frames a second, sideband latents_per_second = 25; the PCM comes
// back planar [2, frames * 1920] at 48 kHz.
//
// A STREAMED song (generate-audio's windows) arrives as several beats,
// each with the sideband object ace_music::kWindowKey {start, end, final,
// song}: the decoder keeps the song's AcePcmTimeline between them, each
// window decoded as it arrives -- the reference's Timeline.accept, then
// its finish at the final window. By default the song's PCM is handed
// back WHOLE at its final window (one beat a song; the windows before
// hand back nothing); with AudioStreamState::set_pieces(true) each
// window hands back the PCM it made stable, for a live player. Either
// way the PCM joined is the song's, sample for sample.

#include "generative-models/vae-model-registry.h"

#include "common/flex-data.h"
#include "common/vpipe-format.h"
#include "generative-models/ace-music/ace-music-params.h"
#include "generative-models/ace-music/metal-ace-music-decoder.h"
#include "generative-models/llama3/metal-llama-weights.h"
#include "generative-models/vae-host-ext.h"
#include "generative-models/weight-set.h"
#include "interfaces/session-context-intf.h"
#include "stages/model-memory-host.h"
#include "stages/model-memory.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace vpipe::genai {

namespace {

constexpr double kLatentsPerSecond = 25.0;

class AceAudioDecoder final : public AudioVaeDecoder,
                              public VaeWorkingBytes,
                              public AudioStreamState {
public:
  explicit AceAudioDecoder(std::unique_ptr<MetalAceMusicDecoder> d)
      : _d(std::move(d)) {}

  int sample_rate() const override { return _d->config().sample_rate; }

  bool decode(const AudioVaeDecodeRequest& req, std::vector<float>* pcm,
              std::vector<int>* shape, std::string* err) override
  {
    Win w;
    if (!window_(req.sideband, &w, err)) { return false; }
    // The song's end with no window left to decode (its last window was
    // rendered before the song was known to end there): what the
    // timeline holds back is the rest of the song.
    if (w.present && w.final && w.end == w.start) {
      std::vector<float> tail;
      const bool ours = _open && w.song == _song;
      if (ours) {
        std::int64_t b = 0;
        _tl.finish(&b, &tail);
      }
      _open = false;
      if (!ours) { _held.clear(); }
      hand_back_(std::move(tail), true, pcm, shape);
      return true;
    }
    int frames = 0;
    if (!frames_(req.shape, &frames) || req.latent == nullptr) {
      if (err != nullptr) {
        *err = "the ACE-Music decoder wants a [1, " +
               std::to_string(_d->config().latent_channels) +
               ", frames] latent";
      }
      return false;
    }
    if (req.latents_per_second > 0.0 &&
        std::abs(req.latents_per_second - kLatentsPerSecond) > 1e-3) {
      if (err != nullptr) {
        *err = fmt("a latent at {} a second is not ACE-Music's ({})",
                   req.latents_per_second, kLatentsPerSecond)();
      }
      return false;
    }
    if (!w.present) {
      _open = false;
      _held.clear();
      if (!_d->decode(req.latent, frames, 0, pcm, req.progress, err)) {
        return false;
      }
      *shape = {2, (int)(pcm->size() / 2)};
      return true;
    }
    if (w.end - w.start != frames) {
      if (err != nullptr) {
        *err = fmt("a window [{}, {}) carried {} latent frames", w.start,
                   w.end, frames)();
      }
      return false;
    }
    // A new song (another id, or the last one ended) starts a new
    // timeline. NOT a window at start 0: a song's second window starts
    // there too (the first is kContext frames, the second carries it as
    // its context), and its timeline holds the first's pending samples.
    if (!_open || w.song != _song) {
      _tl = AcePcmTimeline{};
      _song = w.song;
      _open = true;
      _held.clear();   // a song left unfinished (stopped) is dropped
    }
    const std::int64_t spl = 1920;
    const std::int64_t pcm_start = _tl.committed - (std::int64_t)w.start * spl;
    if (pcm_start < 0 || pcm_start > (std::int64_t)frames * spl) {
      _open = false;
      _held.clear();
      if (err != nullptr) {
        *err = fmt("window [{}, {}) does not follow what is committed "
                   "({} samples)", w.start, w.end, _tl.committed)();
      }
      return false;
    }
    std::vector<float> piece;
    if (!_d->decode(req.latent, frames, pcm_start, &piece, req.progress,
                    err)) {
      _open = false;
      _held.clear();
      return false;
    }
    AcePcmTimeline::Window tw;
    tw.start = w.start;
    tw.end = w.end;
    tw.final = w.final;
    std::int64_t begin = 0;
    std::vector<float> out;
    if (!_tl.accept(tw, piece.data(), (std::int64_t)(piece.size() / 2),
                    pcm_start, 0, &begin, &out, err)) {
      _open = false;
      _held.clear();
      return false;
    }
    piece = std::vector<float>();
    if (w.final) {
      std::int64_t b2 = 0;
      std::vector<float> tail;
      _tl.finish(&b2, &tail);
      const std::size_t a = out.size() / 2, t = tail.size() / 2;
      std::vector<float> all((a + t) * 2);
      for (int c = 0; c < 2; ++c) {
        std::copy(out.begin() + (std::ptrdiff_t)(c * a),
                  out.begin() + (std::ptrdiff_t)((c + 1) * a),
                  all.begin() + (std::ptrdiff_t)(c * (a + t)));
        std::copy(tail.begin() + (std::ptrdiff_t)(c * t),
                  tail.begin() + (std::ptrdiff_t)((c + 1) * t),
                  all.begin() + (std::ptrdiff_t)(c * (a + t) + a));
      }
      out = std::move(all);
      _open = false;
    }
    hand_back_(std::move(out), w.final, pcm, shape);
    return true;
  }

  bool stream_open() const override { return _open; }

  void set_pieces(bool pieces) override { _pieces = pieces; }

  void release_idle() override { _d->release_scratch(); }

  std::uint64_t resident_bytes() const override
  {
    return _d->resident_bytes();
  }

  void* query_extension(std::string_view id) noexcept override
  {
    if (id == kVaeWorkingBytesExt) {
      return static_cast<VaeWorkingBytes*>(this);
    }
    if (id == kAudioStreamStateExt) {
      return static_cast<AudioStreamState*>(this);
    }
    return nullptr;
  }

  std::size_t working_bytes(const std::vector<int>& shape) const override
  {
    int frames = 0;
    if (!frames_(shape, &frames)) { return 0; }
    return MetalAceMusicDecoder::decode_scratch_bytes(_d->config(),
                                                      frames);
  }

  MetalAceMusicDecoder* model() { return _d.get(); }

private:
  // A window's stable PCM (planar stereo) out: itself, piecewise; else
  // kept until the song's final window, which hands back every window's
  // joined -- copied piece by piece into one buffer, each freed as it is
  // copied, so the song's PCM is held twice at most.
  void hand_back_(std::vector<float> out, bool final,
                  std::vector<float>* pcm, std::vector<int>* shape)
  {
    if (_pieces) {
      _held.clear();
      *pcm = std::move(out);
      *shape = {2, (int)(pcm->size() / 2)};
      return;
    }
    if (!out.empty()) { _held.push_back(std::move(out)); }
    pcm->clear();
    if (!final) {
      *shape = {2, 0};
      return;
    }
    std::size_t n = 0;
    for (const auto& h : _held) { n += h.size() / 2; }
    pcm->resize(n * 2);
    std::size_t at = 0;
    for (auto& h : _held) {
      const std::size_t a = h.size() / 2;
      for (int c = 0; c < 2; ++c) {
        std::copy(h.begin() + (std::ptrdiff_t)(c * a),
                  h.begin() + (std::ptrdiff_t)((c + 1) * a),
                  pcm->begin() + (std::ptrdiff_t)(c * n + at));
      }
      at += a;
      h = std::vector<float>();
    }
    _held.clear();
    *shape = {2, (int)n};
  }

  struct Win {
    bool present = false;
    int start = 0, end = 0;
    bool final = false;
    std::int64_t song = 0;
  };
  // The beat's window, when it carries one.
  static bool window_(const FlexData* sb, Win* w, std::string* err)
  {
    if (sb == nullptr || !sb->is_object()) { return true; }
    const FlexData::ConstObjectView o = sb->as_object();
    const std::string key(ace_music::kWindowKey);
    if (!o.contains(key)) { return true; }
    const FlexData& v = o.at(key);
    if (!v.is_object()) {
      if (err != nullptr) { *err = key + " is not an object"; }
      return false;
    }
    const FlexData::ConstObjectView wo = v.as_object();
    if (!wo.contains("start") || !wo.contains("end")) {
      if (err != nullptr) { *err = key + " lacks start / end"; }
      return false;
    }
    w->present = true;
    w->start = (int)wo.at("start").as_int();
    w->end = (int)wo.at("end").as_int();
    w->final = wo.contains("final") && wo.at("final").as_bool(false);
    w->song = wo.contains("song") ? wo.at("song").as_int() : 0;
    if (w->start < 0 || w->end < w->start ||
        (w->end == w->start && !w->final)) {
      if (err != nullptr) {
        *err = fmt("{} [{}, {}) is empty", key, w->start, w->end)();
      }
      return false;
    }
    return true;
  }

  bool frames_(const std::vector<int>& s, int* frames) const
  {
    const int Z = _d->config().latent_channels;
    if (s.size() == 3 && s[0] == 1 && s[1] == Z) {
      *frames = s[2];
    } else if (s.size() == 2 && s[0] == Z) {
      *frames = s[1];
    } else {
      return false;
    }
    return *frames > 0;
  }

  std::unique_ptr<MetalAceMusicDecoder> _d;
  AcePcmTimeline _tl;
  std::int64_t _song = 0;
  bool _open = false;
  bool _pieces = false;                  // set_pieces(): a beat a window
  std::vector<std::vector<float>> _held; // the song's windows, per song
};

class AceMusicVaeFamily final : public VaeModelFamily {
public:
  std::string_view tag() const noexcept override { return "ace-music"; }

  bool claims(const std::string& root, const std::string& /*vae_dir*/,
              const std::string& /*model_type*/) const override
  {
    return !MetalAceMusicDecoder::decoder_dir(root).empty();
  }

  std::string vae_path(const std::string& root,
                       std::string_view role) const override
  {
    return role == kRoleAudio ? MetalAceMusicDecoder::decoder_dir(root)
                              : std::string();
  }

  std::vector<ResourceClaim>
  declare_resources(const std::string& root,
                    const std::string& /*vae_dir*/) const override
  {
    const std::string dir = MetalAceMusicDecoder::decoder_dir(root);
    if (dir.empty()) { return {}; }
    std::vector<ResourceClaim> out = model_memory::weight_claims({dir});
    model_memory::claims_at_holdings(&out,
                                     declare_holdings(root, kRoleAudio));
    return out;
  }

  // What the decoder holds of its 724 MB of F32 tensors: every weight in
  // f16, the transposed convs as their phase convs.
  std::vector<StageHolding>
  declare_holdings(const std::string& root,
                   std::string_view role) const override
  {
    if (role != kRoleAudio) { return {}; }
    const std::string dir = MetalAceMusicDecoder::decoder_dir(root);
    if (dir.empty()) { return {}; }
    MetalAceMusicDecoder::Config c;
    const auto w = MetalLlamaWeights::open_model(dir);
    if (!w.has_value() ||
        !MetalAceMusicDecoder::config_from_dir(dir, &c, nullptr)) {
      return {};
    }
    StageHolding h;
    h.source = dir;
    h.preload = MetalAceMusicDecoder::held_bytes(*w, c);
    return {h};
  }

  std::vector<std::string> idle_peers(const std::string& root)
      const override
  {
    // What a generating stage holds beside the decode: the DiT and the
    // language model.
    std::vector<std::string> v;
    for (const char* sub : {"dit", "lm", "lm-mlx-8bit", "lm-mlx-4bit",
                            "drafter"}) {
      const auto p = std::filesystem::path(root) / sub;
      if (std::filesystem::is_directory(p)) { v.push_back(p.string()); }
    }
    return v;
  }

  std::unique_ptr<VaeDecoder>
  load_decoder(const VaeModelCreateArgs& /*args*/) override
  {
    return nullptr;                 // an audio decoder: no pictures
  }

  std::unique_ptr<AudioVaeDecoder>
  load_audio_decoder(const VaeModelCreateArgs& args) override
  {
    const std::string dir = MetalAceMusicDecoder::decoder_dir(args.root);
    MetalAceMusicDecoder::Config cfg;
    std::string err;
    if (dir.empty() ||
        !MetalAceMusicDecoder::config_from_dir(dir, &cfg, &err)) {
      if (args.session != nullptr) {
        args.session->warn(fmt("ace-music decoder: {}",
                               err.empty() ? "no decoder/ here" : err));
      }
      return nullptr;
    }
    auto d = MetalAceMusicDecoder::load(open_weight_set(dir, args.session),
                                        args.metal, cfg, &err);
    if (!d) {
      if (args.session != nullptr) {
        args.session->warn(fmt("ace-music decoder: could not load '{}': "
                               "{}", dir, err));
      }
      return nullptr;
    }
    return std::make_unique<AceAudioDecoder>(std::move(d));
  }
};

[[maybe_unused]] const bool kRegistered =
    VaeModelRegistry::get().add(std::make_unique<AceMusicVaeFamily>());

}  // namespace

}  // namespace vpipe::genai
