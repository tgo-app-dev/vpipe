#ifndef VPIPE_STAGES_AUDIO_VIDEO_VIDU_S3_GENERATE_STAGE_H
#define VPIPE_STAGES_AUDIO_VIDEO_VIDU_S3_GENERATE_STAGE_H

#include "common/flex-data.h"
#include "common/job.h"
#include "generative-models/shared/sol-attention.h"
#include "generative-models/tensor-parallel.h"
#include "generative-models/vidu-s3/metal-vidu-s3-backbone.h"
#include "generative-models/vidu-s3/vidu-s3-media.h"
#include "pipeline/memory-plan.h"
#include "pipeline/resource-plan.h"
#include "pipeline/runtime-context.h"
#include "pipeline/typed-stage.h"
#include "stages/latent-preview.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace vpipe {

// VIDU S3 PRO (GensPI/Vidu-S3, generative-models/vidu-s3/; read from the
// release's engine as data): a talking AVATAR from one picture and its
// soundtrack, or an EDIT of a video by an instruction -- either at 24 fps,
// the backbone's frames at the preset's area, refined 2x.
//
// One stage, as the release's offline CLI is one program: the prompt
// encoded by T5Gemma, the picture or the source clip encoded by Wan2.2's
// video VAE, Avatar's soundtrack by the release's DAC and wav2vec2; the
// low-resolution chunks made by the 29-block MoE backbone (its experts
// streamed where the box cannot hold them); then windows refined by the
// 24-block dense refiner and decoded by the LightVAE decoder. The models
// take turns -- text, sound and pictures in the condition phase, the
// backbone in the denoise, the refiner in the decode -- each let go when
// its turn ends.
//
//   iport0  prompt  optional FlexDataPayload: a string (the prompt, or a
//                   prompt timeline's JSON), or an object whose keys
//                   override the config's for one generation (`prompt`
//                   or `text`, `image`, `audio`, `video`, `duration`,
//                   `resolution`, `reference_images`,
//                   `reference_timeline`, `seed`). Wired, each beat is a
//                   generation; unwired, the config makes one.
//   oport0  frames  planar u8 [3, H, W] a beat at 24 fps (fps_num 24 /
//                   fps_den 1, frame / frames), H x W twice the backbone
//                   grid's pixels, every frame carrying the release's
//                   'AI-generated' mark -- its text, size, opacity and
//                   corner the `watermark_*` keys, `watermark` false
//                   none (the licence forbids removing it except as the
//                   licensor or the law permits; the stage warns).
//   oport1  audio   Avatar's soundtrack as the release muxes it: f32
//                   [2, frames x 2000] at 48 kHz (one frame of silence
//                   ahead), one beat a clip. Editing writes none.
//   oport2  preview optional live preview while the backbone denoises:
//                   planar U8 [F, 3, H, W], the clip so far (its chunks
//                   committed and the current one's clean estimate) at
//                   the backbone's size, decoded by the TAE `preview_vae`
//                   names -- madebyollin's taew2_2: the backbone's latent
//                   is Wan2.2's, whitened. Push-style (DropOldest, one
//                   consumer); unwired or unnamed, nothing is decoded.
//
// Across hosts (`tensor_parallel`): this stage is one RANK of the
// backbone and the refiner split by heads, every rank running the same
// clip -- conditioning, the VAE and the mark whole -- its exchanges on one
// channel a clip from a transport a plugin registered.
//
// Memory: every model is claimed in its phase at what it holds, the
// backbone at its trunk and two expert slots (its floor), the experts it
// keeps decided at its load from what the plan leaves in the denoise. The
// geometry is the configured picture's or clip's (probed at the launch;
// a square at the preset's side when the prompt port carries the files),
// revised at each generation before anything is allocated for it.
class ViduS3GenerateStage final : public TypedStage<ViduS3GenerateStage> {
public:
  static constexpr const char* kTypeName = "vidu-s3-generate";

  ViduS3GenerateStage(const SessionContextIntf* session, std::string id,
                      std::vector<InEdge> iports, FlexData config);
  ~ViduS3GenerateStage() override;

  Job initialize(RuntimeContext& ctx) override;
  Job process(RuntimeContext& ctx) override;
  void reset_run_state() override;
  std::vector<ResourceClaim> declare_resources() const override;
  StageMemory declare_memory() const override;
  const StageSpec& spec() const noexcept override;

  // Where each part lives, off `hf_dir` and the component keys: the
  // task's folder (model_index.json), its backbone and refiner, the
  // shared components. False + *err where one is missing.
  struct Paths {
    std::string root, task_dir, task;          // task: avatar | editing
    std::string variant;                       // pro | mini
    std::string backbone, refiner;
    std::string text_encoder;                  // T5Gemma's dir
    std::string video_vae;                     // Wan2.2_VAE.pth
    std::string lightvae;                      // lightvae/decoder...
    std::string audio_vae, wav2vec;            // Avatar's
  };
  bool paths(Paths* out, std::string* err = nullptr) const;

  // What one generation is: the config's, with a prompt beat's keys over
  // it.
  struct Request {
    std::string prompt;          // a text, or a timeline's JSON
    FlexData prompt_value;       // the same as a value, when it is one
    std::string image, audio, video;
    std::vector<std::string> reference_images;
    FlexData reference_timeline;
    double duration = 0.0;       // 0: Editing's whole source
    std::string resolution;
    std::uint64_t seed = 0;
    bool seed_given = false;
  };

  // The geometry a generation runs at: the backbone grid (latent cells),
  // its pixels, the frames out, the chunks. Test-visible.
  struct Shape {
    int h = 0, w = 0;            // latent grid
    int frames = 0;              // the clip's frames (expected)
    int inference = 0;           // Editing's source frames encoded
    int chunks = 0;
    int caption_tokens = 0;
    int ref_tokens = 0;
    int src_w = 0, src_h = 0;     // Editing's source frames
    double duration = 0.0;
  };

  // Test-only.
  int generations() const noexcept { return _generations; }
  // The experts the last backbone kept beyond its floor (the room the
  // plan left it, less the streaming headroom).
  std::uint64_t retained_bytes() const noexcept { return _retained; }
  // The last generation's exchanges (a rank's; 0 unsplit).
  long tp_exchanges() const noexcept { return _tp_exchanges; }
  std::uint64_t booked_bytes(const char* phase) const;

  // TEST SEAMS, process-wide (no test may run two at once): a caption's
  // rows [tokens, text_dim] made here in place of T5Gemma's (gated, so
  // not on every box), the backbone's and refiner's layer subsets (empty:
  // every block), and a call as each phase starts ("condition",
  // "denoise", "decode") and as the generation ends ("end").
  struct TestHooks {
    std::function<bool(const std::string& text, std::vector<float>* rows,
                       int* tokens)>
        caption;
    std::vector<int> backbone_layers, refiner_layers;
    std::function<void(const char* phase)> phase;
  };
  static TestHooks& test_hooks();

private:
  struct Models;

  Request request_(const FlexData* beat) const;
  // The plan's shape: the configured files probed, else the preset's
  // square; captions at kPlanCaption tokens.
  Shape plan_shape_(const Paths& p) const;
  std::string label_(const char* what) const;
  // The phases' scratch at a shape (condition / denoise / decode).
  std::uint64_t condition_bytes_(const Paths& p, const Shape& s) const;
  std::uint64_t denoise_bytes_(const Paths& p, const Shape& s) const;
  std::uint64_t decode_bytes_(const Paths& p, const Shape& s) const;
  void revise_(const Paths& p, const Shape& s);
  // The live preview's claims at a shape (none unless `preview_vae` is
  // named): the TAE and its decode of the backbone's whole clip so far,
  // and the host latents a render is handed -- revised per request as
  // the phases' scratch is.
  std::vector<ResourceClaim> preview_claims_(const Paths& p,
                                             const Shape& s) const;
  // One generation: false with the reason, or false with an empty
  // reason when stopped.
  struct Out;
  bool generate_(RuntimeContext& ctx, const Paths& p, const Request& rq,
                 std::uint64_t seed, Out* out, std::string* err);
  void drop_(const std::string& dir);
  // The M5's paths as this box runs them: T5Gemma's int8 tier
  // (relayvsr::effective_i8_tier; -1 none) and SageAttention's (0 none,
  // 1 the QK, 2 the P*V too) -- both need the matrix cores.
  bool matrix_cores_() const;
  int i8_tier_() const;
  int sage_() const;
  // The Sol-Attn keys into a backbone's options.
  void set_sol_(genai::MetalViduS3Backbone::Options* o) const;
  // A RANK (`tensor_parallel`): its share at the backbone's heads, cut
  // alike for the backbone and the refiner. An inactive share where the
  // key is unset; false, with `err`, where it does not fit.
  bool tp_share_(const Paths& p, genai::TpShare* out,
                 std::string* err) const;
  // The refiner's cut of a share (inactive where it does not fit).
  static genai::vidu_s3::TpCut refiner_cut_(const Paths& p,
                                            const genai::TpShare& share);
  // One clip's channel to the other ranks, from the transport the key
  // names. Null, with `err`, where it cannot be opened.
  std::shared_ptr<genai::TpChannel> open_tp_channel_(
      const genai::TpShare& share, std::string* err) const;

  std::string _hf_dir, _task, _variant;
  std::string _text_encoder, _video_vae, _wav2vec;
  Request _cfg;
  int _seed_sequence = 0;
  int _i8_asked = -1;     // the tier i8_gemm asks (-1 off)
  int _sage_asked = 0;    // 1 sage_attn, 2 with sage_pv8
  genai::sol::Config _sol;                // the sol_* keys
  int _sol_dense_steps = 0;
  bool _sol_route_commits = false;
  std::vector<float> _sol_tau_steps;
  genai::sol::Config _rsol;               // the refine_sol_* keys
  bool _rsol_exact_reference = true;
  bool _autotune = true;
  FlexData _tp_cfg;        // `tensor_parallel`, as given
  long _tp_exchanges = 0;
  bool _wm_on = true;                       // `watermark`
  genai::vidu_s3::WatermarkOptions _wm;     // the `watermark_*` keys
  std::uint64_t _generation = 0;
  int _generations = 0;
  std::uint64_t _retained = 0;
  double _drop_s = 0.0;   // a run's seconds in drop_ (the frees settling)
  bool _done = false;
  // The live preview: its keys, and the TAE that renders it (made at the
  // first generation that asks, let go after each).
  LatentPreviewSpec _preview_spec;
  int _preview_limit = 0;          // previews a clip at most (0: no cap)
  std::string _preview_pace;       // "step" | "playback"
  std::unique_ptr<LatentPreviewer> _preview;
  std::unique_ptr<Models> _m;
};

}  // namespace vpipe

#endif  // VPIPE_STAGES_AUDIO_VIDEO_VIDU_S3_GENERATE_STAGE_H
