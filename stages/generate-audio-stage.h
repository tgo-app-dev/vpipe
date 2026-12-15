#ifndef VPIPE_STAGES_GENERATE_AUDIO_STAGE_H
#define VPIPE_STAGES_GENERATE_AUDIO_STAGE_H

#include "common/flex-data.h"
#include "common/job.h"
#include "generative-models/ace-music/ace-music-params.h"
#include "pipeline/runtime-context.h"
#include "pipeline/typed-stage.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace vpipe::genai {
class MetalAceMusicDit;
namespace ace_music {
class MetalAceMusicDrafter;
class MetalAceMusicLm;
}
class MetalMusic3Ar;
class MetalMusic3Dit;
class MetalMossSfxDit;
class MetalQwenModel;
class MetalYue2Model;
class Tokenizer;
}

namespace vpipe {

// Generate audio from text: a song from a style prompt and lyrics.
//
// The audio counterpart of generate-image / generate-video, for models
// whose whole job is a soundtrack. It emits a LATENT, like they do, and
// `audio-vae-decode` turns it into PCM -- so the VAE is chosen there,
// independently of the generator (YuE2 ships two decoders for one
// latent space).
//
// The model is picked from the checkpoint. Four families:
//
// ACE-Music V1 Flash (ACE-Music/ACE-Music-V1-Flash, root config.json
// "model": "ace-music-v1-flash"): a caption (`style`, required) and
// lyrics. Its looped language model writes a plan (bpm, key, metre,
// duration, language), an ABC score (unless asked not to) and one music
// token per 25 Hz frame; its DiT renders [1, 128, frames] latents at 25 a
// second in WINDOWS while the tokens come (or the whole song at once), and
// each window goes out as soon as it is rendered, its sideband carrying
// ace_music::kWindowKey {start, end, final, song}: audio-vae-decode with
// the same hf_dir (its decoder/) joins the windows' PCM as the reference's
// timeline does. Its own parameters (LM precision, loop depth, samplers,
// DiT steps, streaming) come from an `ace-music-model-config` source on
// iport1 `model_config`.
//
// MiniMax-Music3 (MiniMaxAI/MiniMax-Music3, model_type "minimax_music3",
// its diffusers layout): a caption (`style`) and lyrics, both required.
// Per 25 Hz frame a Qwen3-8B LM and a depth decoder pick the frame's eight
// RVQ codes under guidance; a 2.4B DiT then solves 128-wide latents from
// their hidden states in 8 s windows (generative-models/minimax-music3/
// music3-protocol.h). It emits the song's stitched latent, [1, 128,
// latents] at 44100 / 512 a second, for audio-vae-decode with the same
// hf_dir (its vocoder/); no score.
//
// MOSS-SoundEffect v2 (OpenMOSS-Team/MOSS-SoundEffect-v2.0) is named by
// model_index.json `_class_name` MossSoundEffectPipeline; there is no
// root config.json. A caption (`style`, or caption / description / tags;
// a string prompt is the caption) goes through the repo's Qwen3-1.7B.
// A flow-matching audio DiT then denoises a full 30 s latent, [1, 128,
// 1500] at 50 Hz, and audio-vae-decode with the same hf_dir crops the
// 48 kHz waveform to the requested length (`max_seconds`, default 10,
// at most 30). cfg_scale < 0 keeps 4; ode_steps 0 keeps 100 Euler steps.
// On a box that cannot hold the text encoder and the DiT together they
// take turns (VPIPE_MOSS_SFX_SWAP pins that).
//
// YuE2 (m-a-p/YuE2-3B, model_type "yue2") writes a song in three passes
// over one checkpoint:
//
//   1. PLAN    an ABC score (melody, and chords for cot=full), unless the
//              request supplies one or cot=off. Emitted on `score`.
//   2. SONG    one semantic codec token per 25 Hz frame until the model
//              ends the song (or max_seconds). The model decides the
//              length; nothing here asks for one.
//   3. LATENTS 32 midpoint flow-matching steps over a second weight set,
//              to [1, 64, frames] VAE latents at 25 per second.
//
//   iport0  `prompt` FlexData: a string (the LYRICS), or an object with
//           any of "style" (alias "tags"), "lyrics", "abc", "cot",
//           "seed", "cfg_scale"; absent keys fall back to this stage's
//           config. One song per beat. UNWIRED, the stage writes ONE song
//           from its config and ends. ACE-Music reads "style" (aliases
//           "caption", "description", "tags"), "lyrics", "language",
//           "duration", "max_duration", "instrumental", "score" (an ABC
//           string to follow, or true / false: write one or not), "abc"
//           (as "score"), "bpm", "keyscale", "timesignature", "seed".
//   iport1  `model_config` OPTIONAL FlexData: a model's own parameters
//           (ace-music-model-config). Load-time: a constant source is
//           applied before the plan; a wired one's first beat before the
//           load. Another family's is ignored, with a warning.
//
//   oport0  `audio_latent` TensorBeat f32 [1, 64, frames], sideband
//           latents_per_second = 25. Wire to audio-vae-decode with a
//           YuE2-Vae checkpoint.
//   oport1  `score` FlexData string: the ABC score the song followed --
//           planned, or the one supplied. Not written for cot=off.
//
// Sampling is the protocol's own per phase (ABC and SONG differ), with
// the common knobs exposed. A sampled song is reproducible for a seed,
// but it is not the reference implementation's song for that seed: the
// flow matching's noise is torch-identical, the token draws are not.
class GenerateAudioStage final : public TypedStage<GenerateAudioStage> {
public:
  static constexpr const char* kTypeName = "generate-audio";

  GenerateAudioStage(const SessionContextIntf* session, std::string id,
                     std::vector<InEdge> iports, FlexData config);
  ~GenerateAudioStage() override;

  Job initialize(RuntimeContext& ctx) override;
  Job process(RuntimeContext& ctx) override;
  void reset_run_state() override;
  void apply_constant(unsigned iport, const FlexData& beat) override;

  static constexpr unsigned kModelCfgPort = 1;

  std::vector<ResourceClaim> declare_resources() const override;
  StageMemory declare_memory() const override;

  const StageSpec& spec() const noexcept override;

  // What one song costs beside the weights, as the claims book it:
  //   held       the AR pool and the NAR row scratch -- never given back,
  //              so booked for the whole run (MiniMax-Music3: its AR
  //              half's, in the condition phase when the halves take
  //              turns)
  //   transient  the flow matching's chunk K/V (denoise)
  //   flow       MiniMax-Music3's flow-matching window, kept by its DiT
  //              (denoise when the halves take turns)
  //   handoff    MiniMax-Music3's hidden states, from the AR half to the
  //              flow matching (condition .. denoise)
  //   decode     the downstream VAE decode's arena (decode-audio)
  //   pcm        the PCM that decode hands on (decode-audio)
  // The generator books the last two, as generate-video does for its
  // soundtrack: it is the stage that knows how long the song can be.
  struct SongBytes {
    std::size_t held = 0, transient = 0, flow = 0, handoff = 0, decode = 0,
                pcm = 0;
  };

  // Test-only.
  std::uint64_t songs_emitted() const noexcept { return _songs; }
  // MOSS-SoundEffect: Euler steps the running sample has finished (0
  // before the first; tests stop a run mid-sample by it).
  int moss_steps_done() const noexcept { return _sfx_steps.load(); }
  bool moss_swaps_for_test() const { return moss_swaps(); }
  const std::string& last_score() const noexcept { return _last_score; }
  // The plan's figures, and what the model holds beside its weights now.
  SongBytes planned_song_bytes() const { return song_bytes_(-1, -1, false); }
  std::size_t held_scratch_bytes() const;
  // The claims' labels: one per stage instance, since two claims sharing
  // a label are counted once.
  std::string scratch_label_() const;

  // Which generator hf_dir names. MOSS-SoundEffect is read from
  // model_index.json; the others from config.json.
  enum class Family { kNone, kYue2, kMusic3, kAce, kMossSfx };
  Family family() const;

  // ACE-Music: the parameters the model config gave (the defaults
  // without one), the LM folder a load takes, and whether the language
  // model and the DiT take turns (a box too small for both at once:
  // then the song is rendered whole after the language model is let go).
  // VPIPE_ACE_MUSIC_SWAP=0|1 pins the last.
  const genai::ace_music::Params& ace_params() const noexcept
  {
    return _ace;
  }
  std::string ace_lm_dir() const;
  bool ace_swaps() const;
  // Test-only: what the loaded models hold, and their scratch now.
  std::size_t ace_held_bytes() const;
  std::size_t ace_scratch_bytes() const;

  // MiniMax-Music3 on a box too small for both halves at once -- the AR
  // half (language_model/ + rvq_depth_decoder/) and the flow half
  // (condition_encoder/ + transformer/): each is loaded for its part of a
  // song and its bytes given back before the other loads, and the plan
  // books them in their own phases (condition, denoise). Decided from
  // this stage's own figures against the box's TOTAL RAM -- the four
  // parts as they will be held, a song's working set and kHeadroom --
  // so every pass of the plan, and initialize(), answer alike whatever
  // else is in the graph. VPIPE_MUSIC3_SWAP=0|1 pins it.
  bool music3_swaps() const;
  // The DiT's int8 tier as the box will run it (-1 none): i8_gemm and
  // i8_gemm_tier, where the matrix cores take them.
  int music3_dit_tier() const;

private:
  // Config. Defaults live in kSpec.attrs.
  std::string _hf_dir;
  std::string _style, _lyrics, _abc, _cot;
  std::int64_t _seed{};
  double _cfg_scale{};
  int _ode_steps{};
  double _max_seconds{};
  double _abc_temperature{}, _abc_top_p{};
  int _abc_top_k{};
  double _abc_penalty{};
  double _song_temperature{}, _song_top_p{};
  int _song_top_k{};
  double _song_penalty{};
  int _lm_quant_bits = 8;   // lm_quant: 8 = the AR stack w8 in memory
  // The flow matching's acceleration tiers, settled in the ctor.
  bool _i8_gemm{};
  bool _autotune = true;       // kernel tuners measure (kAutotune)
  int _i8_tier = 0;         // i8_gemm_tier: accurate, fast, token, plain
  bool _ane_ffn{};
  double _ane_rows{};
  int _ane_layers{};
  bool _sage_attn{};
  bool _sage_pv8{};
  int _sage_dense_layers{};
  bool _sol_attn{};
  double _sol_tau{};
  int _sol_dense_layers{};
  int _sol_key_block{};
  int _sol_local_radius{};
  bool _sol_exact = false;   // sol_threshold "exact"
  // The plan books the ANE module under this label and grants it here.
  std::string ane_claim_label_() const;

  std::unique_ptr<genai::MetalYue2Model> _model;
  std::unique_ptr<genai::Tokenizer> _tok;
  // MiniMax-Music3: its two halves and the tokenizer's added tokens.
  std::unique_ptr<genai::MetalMusic3Ar> _m3_ar;
  std::unique_ptr<genai::MetalMusic3Dit> _m3_dit;
  std::vector<std::pair<std::string, std::int32_t>> _m3_added;
  double _flow_cfg{};
  // The directories a Music3 root's generator half reads (the vocoder is
  // audio-vae-decode's).
  std::vector<std::string> music3_dirs_() const;
  void initialize_music3_(const std::string& root);
  // Each half loaded (false with the reason logged) and let go: the model
  // dropped, its checkpoints' bytes given back, the release reported and
  // the freed memory settled before the next load.
  bool load_music3_ar_();
  bool load_music3_flow_();
  void release_music3_ar_();
  void release_music3_flow_();
  void release_music3_dirs_(int first, int last);
  std::string _m3_root;
  bool _m3_swap = false;     // music3_swaps(), latched at initialize()

  // MOSS-SoundEffect: the Qwen3 text encoder and the audio DiT. The VAE
  // is audio-vae-decode's. On a tight box they take turns.
  std::unique_ptr<genai::MetalQwenModel> _sfx_lm;
  std::unique_ptr<genai::MetalMossSfxDit> _sfx_dit;
  std::string _sfx_root, _sfx_text_dir, _sfx_dit_dir;
  // family()'s answer for _family_dir (read_family_ reads the files).
  Family read_family_() const;
  mutable std::mutex _family_mu;
  mutable std::string _family_dir;
  mutable Family _family = Family::kNone;
  bool _sfx_swap = false;
  std::atomic<int> _sfx_steps{0};
  bool moss_swaps() const;
  int moss_dit_tier() const;
  void initialize_moss_(const std::string& root);
  std::size_t moss_text_run_bytes_() const;
  bool load_moss_text_();
  bool load_moss_dit_();
  void release_moss_text_();
  void release_moss_dit_();
  std::vector<ResourceClaim> declare_moss_resources_() const;
  Job process_moss_(RuntimeContext& ctx, const FlexData& prompt,
                    bool wired);

  // ACE-Music: its parameters (the model config's), the latched config
  // beats, its two models and the DiT's tokenizer.
  genai::ace_music::Params _ace;
  FlexData _model_cfg;         // the config the parameters came from
  FlexData _model_cfg_launch;  // a constant source's, restored at reset
  bool _cfg_constant = false;
  bool _cfg_taken = false;
  bool _cfg_warned = false;
  std::string _p_err, _p_note;
  std::unique_ptr<genai::ace_music::MetalAceMusicLm> _ace_lm;
  std::unique_ptr<genai::MetalAceMusicDit> _ace_dit;
  std::unique_ptr<genai::Tokenizer> _ace_dit_tok;
  std::unique_ptr<genai::Tokenizer> _ace_lm_tok;
  // The DSpark drafter (drafter/, unless the config says off): loaded
  // beside the language model, let go with it.
  std::unique_ptr<genai::ace_music::MetalAceMusicDrafter> _ace_drafter;
  std::string _ace_root, _ace_lm_dir;
  bool _ace_swap = false;     // ace_swaps(), latched at the load
  bool _ace_tried = false;    // the load ran (or failed) this launch
  std::int64_t _ace_song = 0; // the window sideband's song id
  void take_model_config_(const FlexData& beat);
  Job drain_model_config_(RuntimeContext& ctx);
  void initialize_ace_();
  bool load_ace_lm_();
  bool load_ace_dit_();
  void release_ace_lm_();
  void release_ace_dit_();
  std::string ace_dit_dir_() const;
  // ACE-Music's DiT config as this box runs it (steps aside): its
  // backbone's int8 tier and Sage settled against the GPU.

 public:
  struct AceDitTiers {
    int i8_tier = -1;
    bool autotune = true, sage_attn = false, sage_pv8 = false;
  };

 private:
  AceDitTiers ace_dit_tiers_() const;
  std::size_t ace_dit_held_(const std::string& dd) const;
  std::string ace_drafter_dir_() const;   // "" off or absent
  bool load_ace_drafter_();
  std::vector<ResourceClaim> declare_ace_resources_() const;
  Job process_ace_(RuntimeContext& ctx, const FlexData& prompt,
                   bool wired);
  bool _one_shot_done = false;
  std::uint64_t _songs = 0;
  std::string _last_score;
  // A wired prompt can ask for guidance per song (cfg_scale, cot) where
  // the config did not; the claims are revised up when one does.
  bool _prompt_wired = false;
  SongBytes _booked;   // what the claims say now

  // One song's costs. prefix / frames < 0 take the plan's bounds (the
  // score budget plus style and lyrics; max_seconds or the protocol's
  // 9000 tokens); `guided` adds to what the config already asks for.
  SongBytes song_bytes_(int prefix, int frames, bool guided) const;
  // The longest song the plan books: max_seconds or the protocol's cap.
  int plan_frames_() const;
  // Raise the claims to cover `b` -- never lower them: the pool keeps
  // what it grew to, and a later song may be longer.
  void revise_song_bytes_(const SongBytes& b);
};

}  // namespace vpipe

#endif
