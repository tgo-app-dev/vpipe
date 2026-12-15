// ace-music-params.h -- ACE-Music V1 Flash's own parameters as a
// `generate-audio` stage reads them off its model_config iport (the
// `ace-music-model-config` source), and the contract between that stage
// and the "ace-music" audio VAE family: the window sideband a streamed
// song's latent beats carry.
//
// Plain C++ (no GPU types), so a stage header can hold the struct.

#ifndef VPIPE_GENERATIVE_MODELS_ACE_MUSIC_ACE_MUSIC_PARAMS_H
#define VPIPE_GENERATIVE_MODELS_ACE_MUSIC_ACE_MUSIC_PARAMS_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace vpipe {
class FlexData;
}

namespace vpipe::genai::ace_music {

// One stage's sampler (lm_transformers.pick's inputs).
struct LmSampling {
  double temperature = 1.0;
  int top_k = 30;
  double top_p = 0.9;
  double penalty = 1.0;
  int window = 0;
};

// options.SAMPLING_DEFAULTS.
struct LmSamplingSet {
  LmSampling plan{1.0, 30, 0.9, 1.0, 0};
  LmSampling abc{0.7, 30, 0.9, 1.005, 100};
  LmSampling music{1.0, 100, 0.95, 1.2, 50};
};

// The language model's precision folders, in the repository root.
inline constexpr const char* kLmFolders[] = {"lm", "lm-mlx-8bit",
                                             "lm-mlx-4bit"};

struct Params {
  static constexpr const char* kFamily = "ace-music";
  // The model config's keys (each written only when set).
  static const std::vector<const char*>& keys();

  std::string lm;            // a kLmFolders entry; empty = the box's
  int depth = 0;             // core visits 1-3; 0 = the checkpoint's
  int score = -1;            // score planning: -1 unset, 0 off, 1 on
  LmSamplingSet sampling;    // the reference's, with the keys set
  int steps = 0;             // DiT ab3 steps (1-100); 0 = 15
  int redo = 16;             // regenerated context rows: 12, 16, 32
  bool fixed_window = false; // every window 768 rows
  bool streaming = true;     // windows as the tokens come; else whole
  std::string language;      // the DiT's vocal language; empty = plan's
  // The DSpark drafter (drafter/ in the checkpoint): -1 auto (loaded, the
  // drafts a round measured -- 0 when drafting does not pay), 0 off, 1 on
  // (loaded, at least one draft a round while the stage's cap allows).
  int drafter = -1;
  // A sampled round's acceptance: false the standard rejection test (the
  // output follows the target's distribution), true exact match (the
  // plain decode's tokens from the same seed). Greedy is plain under both.
  bool draft_exact = false;

  // Null reads as the defaults. false with `err` on a bad key.
  static bool from_flex(const FlexData& fd, Params* out, std::string* err);
};

// The LM folder a load takes under `root`: `asked` when installed, else
// the box's default (8-bit from 32 GB of RAM, else 4-bit -- the
// reference's own default), else whichever is installed in kLmFolders'
// order. Empty when none is; `note` (optional) says why another was
// taken than the one asked.
std::string choose_lm_folder(const std::string& root,
                             const std::string& asked, std::size_t ram,
                             std::string* note = nullptr);

// ---- the streamed song (generate-audio -> audio-vae-decode) ----
// Each latent beat of an ACE song carries this sideband object:
// {start, end: latent rows of the song, final: the song ends here, song:
// an id one song's beats share}. A beat without it is a whole song.
inline constexpr std::string_view kWindowKey = "ace_music_window";
// Latent frames (and music tokens) a second.
inline constexpr double kLatentsPerSecond = 25.0;

}  // namespace vpipe::genai::ace_music

#endif
