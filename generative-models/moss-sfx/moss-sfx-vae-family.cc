// MOSS-SoundEffect's DAC as a VaeModelFamily, so audio-vae-decode
// decodes generate-audio's latents with no stage branch of its own.
// The claim is the pipeline, not every checkpoint whose VAE is a DAC.

#include "generative-models/vae-model-registry.h"

#include "common/beat-keys.h"
#include "common/flex-data.h"
#include "common/fs-scan.h"
#include "common/perf-flops.h"
#include "common/vpipe-format.h"
#include "generative-models/moss-sfx/metal-moss-sfx-vae.h"
#include "generative-models/shared/accel-settings.h"
#include "generative-models/weight-set.h"
#include "interfaces/session-context-intf.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>

namespace vpipe::genai {

namespace {

bool
pipeline_root_(const std::filesystem::path& root)
{
  std::ifstream in(root / "model_index.json");
  if (!in) { return false; }
  try {
    const FlexData fd = FlexData::from_json(in);
    if (!fd.is_object()) { return false; }
    auto o = fd.as_object();
    return o.contains("_class_name") && o.at("_class_name").is_string() &&
           o.at("_class_name").as_string() == "MossSoundEffectPipeline";
  } catch (const std::exception&) {
    return false;
  }
}

// The DAC's checkpoint FILE, given the repo root or its vae/ directory:
// the release's vae_128d_48k.pth, else the folder's only .pth. A file,
// so the weight set opens it as a single-file checkpoint (a torch zip)
// and the shared directory reader needs no torch-only rule.
std::string
vae_dir_(const std::string& root)
{
  namespace fs = std::filesystem;
  const fs::path p(root);
  fs::path dir;
  if (pipeline_root_(p)) {
    dir = p / "vae";
  } else if (p.filename() == "vae" && pipeline_root_(p.parent_path())) {
    dir = p;
  } else {
    return {};
  }
  std::error_code ec;
  if (fs::is_regular_file(dir / "vae_128d_48k.pth", ec)) {
    return (dir / "vae_128d_48k.pth").string();
  }
  std::string only;
  int n = 0;
  for (const auto& de : fs::directory_iterator(dir, ec)) {
    if (!de.is_regular_file(ec) || is_appledouble(de.path())) { continue; }
    if (de.path().extension() == ".pth") {
      ++n;
      only = de.path().string();
    }
  }
  return n == 1 ? only : std::string();
}

class MossSfxAudioDecoder final : public AudioVaeDecoder {
public:
  MossSfxAudioDecoder(std::unique_ptr<MetalMossSfxVae> d,
                      const SessionContextIntf* session)
      : _d(std::move(d)), _session(session) {}

  int sample_rate() const override { return MetalMossSfxVae::kSampleRate; }

  bool decode(const AudioVaeDecodeRequest& req, std::vector<float>* pcm,
              std::vector<int>* shape, std::string* err) override
  {
    if (!_i8_said && accel::flag(req.accel, accel::kI8Gemm)) {
      _i8_said = true;
      if (_session != nullptr) {
        _session->info(fmt(
            "moss-soundeffect VAE: i8_gemm has no effect here -- the "
            "DAC decoder has no int8 route; its GEMMs run on the matrix "
            "cores where there are any, and the steel tiles otherwise"));
      }
    }
    const int Z = MetalMossSfxVae::kLatentDim;
    const std::vector<int>& s = req.shape;
    int frames = 0;
    if (s.size() == 3 && s[0] == 1 && s[1] == Z) {
      frames = s[2];
    } else if (s.size() == 2 && s[0] == Z) {
      frames = s[1];
    }
    if (req.latent == nullptr || frames <= 0) {
      if (err != nullptr) {
        *err = "MOSS-SoundEffect VAE wants a [1, 128, frames] latent";
      }
      return false;
    }
    int keep = 0;
    if (req.sideband != nullptr && req.sideband->is_object()) {
      auto o = req.sideband->as_object();
      if (o.contains(sideband::kPcmSamples)) {
        keep = (int)o.at(sideband::kPcmSamples).as_int(0);
      }
    }
    const bool meter = perf_flops::available();
    const auto g0 =
        meter ? perf_flops::totals(perf_flops::kGpu).flops : 0;
    const auto t0 = std::chrono::steady_clock::now();
    const std::uint64_t f0 = _d->gpu_flops().flushed();
    if (!_d->decode(req.latent, frames, keep, pcm, req.progress, err)) {
      return false;
    }
    const double sec = std::chrono::duration<double>(
                           std::chrono::steady_clock::now() - t0)
                           .count();
    const double tf = (double)(_d->gpu_flops().flushed() - f0) * 1e-12;
    const double mg =
        meter ? (double)(perf_flops::totals(perf_flops::kGpu).flops -
                         g0) * 1e-12
              : 0.0;
    if (_session != nullptr) {
      _session->info(fmt(
          "moss-soundeffect VAE: {} latent frames -> {} samples in "
          "{:.2f} s: {:.3f} TFLOP counted, {:.1f} TFLOP/s; the meter "
          "credited {:.3f} TFLOP to the GPU",
          frames, (int)pcm->size(), sec, tf,
          sec > 0.0 ? tf / sec : 0.0, mg));
    }
    *shape = {1, (int)pcm->size()};
    return true;
  }

  std::uint64_t resident_bytes() const override
  {
    return _d->resident_bytes();
  }

private:
  std::unique_ptr<MetalMossSfxVae> _d;
  const SessionContextIntf*        _session = nullptr;
  bool                             _i8_said = false;
};

class MossSfxVaeFamily final : public VaeModelFamily {
public:
  std::string_view tag() const noexcept override
  {
    return "moss-soundeffect";
  }

  bool claims(const std::string& root, const std::string& /*vae_dir*/,
              const std::string& model_type) const override
  {
    if (model_type == "moss-soundeffect") { return true; }
    return !vae_dir_(root).empty();
  }

  std::string vae_path(const std::string& root,
                       std::string_view role) const override
  {
    return role == kRoleAudio ? vae_dir_(root) : std::string();
  }

  std::vector<std::string> idle_peers(const std::string& /*root*/)
      const override
  {
    return {};
  }

  std::unique_ptr<VaeDecoder>
  load_decoder(const VaeModelCreateArgs& /*args*/) override
  {
    return nullptr;
  }

  std::unique_ptr<AudioVaeDecoder>
  load_audio_decoder(const VaeModelCreateArgs& args) override
  {
    const std::string dir = vae_dir_(args.root);
    std::string err;
    if (dir.empty()) { return nullptr; }
    auto d = MetalMossSfxVae::load(open_weight_set(dir, args.session),
                                   args.metal, &err);
    if (!d) {
      if (args.session != nullptr) {
        args.session->warn(fmt("moss-soundeffect VAE: could not load "
                               "'{}': {}", dir, err));
      }
      return nullptr;
    }
    return std::make_unique<MossSfxAudioDecoder>(std::move(d),
                                                args.session);
  }
};

[[maybe_unused]] const bool kRegistered =
    VaeModelRegistry::get().add(std::make_unique<MossSfxVaeFamily>());

}  // namespace

}  // namespace vpipe::genai
