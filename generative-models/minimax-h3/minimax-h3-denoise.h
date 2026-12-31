#ifndef GENERATIVE_MODELS_MINIMAX_H3_MINIMAX_H3_DENOISE_H
#define GENERATIVE_MODELS_MINIMAX_H3_MINIMAX_H3_DENOISE_H

#include "common/flex-data.h"
#include "generative-models/minimax-h3/metal-minimax-h3-transformer.h"
#include "generative-models/minimax-h3/minimax-h3-layout.h"

#include <functional>
#include <string>
#include <vector>

namespace vpipe {
namespace genai {

// The MiniMax-H3 denoise loop: one packed sequence, two modalities, two
// sigma schedules stepped in lockstep.
//
// Four things about this loop are unlike the other diffusion drivers
// here, and all four come straight from the model's structure:
//
//   * ONE forward per step. The checkpoint is guidance-distilled, so
//     there is no unconditional pass and no CFG -- a negative prompt has
//     nothing to guide away from, and adding a second forward would
//     double the cost of a 33B model for nothing.
//   * TWO schedules. Video runs at shift 12.0 and audio at 3.0, over the
//     same step count, so step i of one always pairs with step i of the
//     other. They are stepped on their own slices of one sequence.
//   * The CONDITION rows are never stepped. They lead their modality's
//     buffer, carry their own timestep in the AdaLN table, and are read
//     by every other row through attention -- but only the generated
//     rows are ever written, so they survive the whole loop unchanged.
//     Video has always had them (a keyframe anchor); `ref2va` adds them
//     on the AUDIO side too, one block per reference soundtrack.
//   * The state is float32 while the transformer is bf16. The loop runs
//     20+ times over a latent that starts as unit noise, and the
//     reference steps in float32 for exactly that reason; the bf16 round
//     trip happens per forward, not per accumulation.
//
// How the loop takes a step. Every one is ONE forward a step, which is
// the only kind worth having on a 33B model.
enum class StepUpdate : int {
  // What the loop does with nothing asked: an adapter's sampling
  // contract's update where one is live (Pika H3 Flex: re-noising), a
  // refine's plain Euler, else Euler.
  kAuto = 0,
  kEuler,
  // x0 = x + sigma v at each sigma, then put at the next one with FRESH
  // noise -- diffusers' `stochastic_sampling`, and the update a DMD-style
  // few-step student takes (the sampler spec's `dmd`).
  kRenoise,
  // ComfyUI's `res_multistep`: second order in log-sigma off the previous
  // step's x0 (MiniMaxH3Scheduler::step_res).
  kResMultistep,
  // Euler in its VELOCITY form, x + (sigma - sigma_next) v on the grid's
  // float sigmas (MiniMaxH3Scheduler::step_velocity): what MiniMax-H3-
  // Image's heads were distilled with. Not a sampler-spec method.
  kVelocity,
  // ComfyUI's `er_sde` (VP ER-SDE-Solver-3, genai::ErSdeStepper): up to
  // third order off the last steps' x0, then fresh noise; each modality
  // on its own sigmas. One forward a step.
  kErSde,
};

// "euler" / "renoise" / "res_multistep" / "velocity" / "er_sde";
// "auto" for kAuto.
const char* step_update_name(StepUpdate u);

// A `diffusion-sampler-select` spec, read for THIS model. H3 cannot run
// the shared FlowSampler -- its velocity points the other way, its
// timesteps run 1 - sigma, and it steps two schedules in lockstep over
// rows that are never all stepped -- so the spec's method is mapped onto
// the updates its own scheduler has: `euler`, `dmd` (the same update as
// kRenoise; `lcm`, `dmd_student` and `turbo` name it too) and
// `res_multistep`.
struct SamplerChoice {
  StepUpdate    update = StepUpdate::kAuto;
  // The spec's re-noise seed; 0 names none, and the clip's seed runs.
  std::uint64_t seed   = 0;
  // The method as the spec spelled it.
  std::string   method;
  // What the spec carries that this model does not read (a `dmd`
  // conditioning_sigma: H3 runs its own grid). Empty when nothing.
  std::string   note;
};

// False -- with the reason in `why` and `out->update` left kAuto -- for
// a method H3 does not run (heun, dpmpp_2m and dpmpp_sde take two
// forwards a step; unipc; a name this tree does not know) or a beat that
// is not a spec. The caller WARNS and the default runs: spec-keys.h's
// rule for a value a reader does not run. eta and s_noise are
// dpmpp_sde's and are not read.
bool sampler_choice_from_spec(const FlexData& spec, SamplerChoice* out,
                              std::string* why = nullptr);

// A DIAL ON A TIME CURVE (minimax-h3-dials.h): for steps [0, steps) the
// loop runs the DiT a second time on the step's input with `shift` on
// the prompt (Step::text_shift) and blends the two velocities per latent
// frame, v = v0 + M (v_dial - v0) -- `video` M for each GENERATED video
// latent frame (its rows, gh x gw of them, in the generated tail's
// order), `audio` M for each audio latent (both stereo rows). From step
// `steps` on, the branch is off. Two or more live on one step add their
// differences from the one undialled velocity. A branch whose M is 0
// everywhere costs nothing; one alone with M 1 everywhere runs ITS
// forward in place of the undialled one.
struct DialBranch {
  std::string label;
  // bf16 [hidden] (MetalMiniMaxH3Transformer::text_shift_buffer);
  // borrowed for the call.
  const metal_compute::SharedBuffer* shift = nullptr;
  int steps = 0;
  std::vector<float> video;   // one a generated latent frame
  std::vector<float> audio;   // one an audio latent; empty: no audio rows
};

// Blend a dialled branch's velocity into `out`, `rows` rows of `width`
// over `frames` equal groups of rows (`m` one weight a group): as
// torch.lerp(base, dialled, m) where `base` is null (out holds the base),
// else out += m (dialled - base) -- the several-branch form. Audio's
// stereo rows run their latents twice over: `cycle` repeats the groups
// that many times (1 for video).
void blend_dial_velocity(float* out, const float* base,
                         const std::uint16_t* dialled_bf16, std::size_t rows,
                         std::size_t width, const std::vector<float>& m,
                         int cycle);

// Whether two or more of `branches` run on one step: every branch is
// live from step 0, so whether two have a weight that is not 0. The loop
// then keeps the undialled velocity beside the step's (the several-
// branch blend reads it); one branch blends in place.
bool dial_branches_share_a_step(const std::vector<DialBranch>& branches);

// What one denoise() holds on the HOST beside the forward, f32 over the
// GENERATED rows it steps -- for a caller judging a clip against
// physical RAM (generate-video hands it to its preflight as pageable
// memory). The velocity read back each step; ONE more state for the
// update's own -- a re-noising step's fresh noise or a res_multistep
// step's previous x0, never both -- counted whatever the update, so on
// an Euler run it is a bound by that state; MotionCache's residual when
// `motion_cache`; a preview's clean estimate (video only) when
// `preview`; the undialled velocity where `dials` share a step
// (dial_branches_share_a_step). Not the caller's `video` / `audio`
// buffers, which it owns.
std::size_t
denoise_host_bytes(const minimax_h3::PackedLayout& L,
                   const MetalMiniMaxH3Transformer::Config& cfg,
                   bool motion_cache, bool preview,
                   const std::vector<DialBranch>* dials = nullptr,
                   StepUpdate update = StepUpdate::kAuto);

// What a denoise did, for a caller that wants to report or assert it.
// `forwards` is the transformer calls that RAN; `reused` the steps
// MotionCache answered from its residual instead. They sum to `steps`.
// `motion_cache` says the cache was ARMED for the clip, which is what
// tells "asked, and nothing was close enough to reuse" from "asked, and
// the geometry turned it off".
struct DenoiseReport {
  int  steps        = 0;
  int  forwards     = 0;
  int  reused       = 0;
  // The extra forwards dial branches ran (DialBranch), beside `forwards`.
  int  dial_forwards = 0;
  bool motion_cache = false;
  // The steps re-noised (an adapter's sampling contract, or asked for)
  // rather than stepped by Euler.
  bool renoise      = false;
  // The update that RAN (never kAuto), and the two schedules it ran
  // over, terminal 0 included.
  StepUpdate update = StepUpdate::kEuler;
  std::vector<float> video_sigmas;
  std::vector<float> audio_sigmas;
  // Wall seconds spent inside the steps' forwards (the DiT's, dial
  // branches' included; a reused step's prediction too), against the
  // whole loop's: a stage's TFLOP/s reads the DiT's count over these.
  double forward_seconds = 0.0;
  double seconds         = 0.0;
};

// CONDITIONING ROWS LET GO part way: from step `step` on the forwards run
// `layout` -- the one before it less the conditioning video rows `drop`
// names (runs of that layout's `video_indices` order), everything else the
// same: the prompt, the soundtrack's rows, the generated rows, and every
// row's rotary position. How a picture pinned at a frame holds the clip
// while its layout is settled and then leaves it free (generate-video's
// `pin_steps`): the rows are cut out of the sequence, not merely given
// another timestep, so the steps after are exactly the request without
// them.
struct LayoutChange {
  int step = 0;
  const minimax_h3::PackedLayout* layout = nullptr;   // borrowed
  std::vector<minimax_h3::RowRun> drop;
};

// `n_rows` rows of `row_bytes` at `rows` with `drop`'s runs (rising, apart)
// cut out in place, the rows after each moved up. Returns the rows left.
std::size_t drop_rows(void* rows, std::size_t row_bytes, std::size_t n_rows,
                      const std::vector<minimax_h3::RowRun>& drop);

// PICTURES PINNED, each a guide of one latent frame after the request's
// own, let go: from `first` -- the layout holding them all -- a change at
// each step some of `pins` end, its layout packed by `pack` with the own
// guides and the pins still held. `layouts` keeps what the changes borrow.
// False when one does not pack.
struct PinHold {
  int frame = 0;
  int steps = 0;   // the denoise's first so many; 0: all of them
};
using PackGuides = std::function<bool(const std::vector<minimax_h3::Guide>&,
                                      minimax_h3::PackedLayout*)>;
bool plan_pin_releases(const std::vector<PinHold>& pins,
                       const std::vector<minimax_h3::Guide>& own_guides,
                       int rows_per_frame,
                       const minimax_h3::PackedLayout& first,
                       const PackGuides& pack,
                       std::vector<minimax_h3::PackedLayout>* layouts,
                       std::vector<LayoutChange>* changes);

struct DenoiseRequest {
  MetalMiniMaxH3Transformer*      dit    = nullptr;
  const minimax_h3::PackedLayout* layout = nullptr;
  // ...and what it becomes (LayoutChange), by rising step. `video` keeps
  // the first layout's rows throughout; the rows let go are only left out
  // of what is uploaded. Not seen by anything that reads `layout` after
  // the run but `dwd_features`, whose rows are the LAST layout's.
  std::vector<LayoutChange> layout_changes;
  // Text conditioning [num_text_rows, text_dim] bf16 -- the Qwen3-VL
  // layer-50 tap, unchanged across steps.
  const metal_compute::SharedBuffer* text = nullptr;
  // A ControlNet's condition (Step::control): the DiT's attach_control
  // embedding of the condition rows, bf16 [video rows, hidden] in the
  // layout's `video_indices` order, the same every step (and every
  // forward of a step: a guided pair's, a dial branch's). Null: none.
  // Its rows are the layout's: where `layout_changes` drops some, theirs
  // are cut out of the buffer in place, so it is the run's to spend.
  const metal_compute::SharedBuffer* control = nullptr;
  float control_scale = 1.0f;
  // Further controls, each at its own strength (Step::more_controls).
  std::vector<const metal_compute::SharedBuffer*> more_controls;
  std::vector<float> more_control_scales;

  // Caller-owned f32 state, updated IN PLACE.
  //
  // `video` is [num_condition_rows + num_video_rows, video_patch_elems]
  // in the layout's `video_indices` order -- conditioning rows FIRST,
  // which is what makes "step only the tail" a contiguous slice.
  float* video = nullptr;
  // [num_audio_rows, audio_channels].
  float* audio = nullptr;

  // The GENERATED video's latent grid, patches not pixels. Only VDN's
  // hybrid attention reads it -- its window is over whole frames and its
  // short conv is a (t, h, w) stencil, neither of which can be recovered
  // from a row count -- and left at zero the hybrid stays off. So a
  // driver that forgets it does not get a wrong answer, it gets the
  // unhybridised model; which is the failure worth having, and the
  // reason the transformer's own switch is the same field.
  int    video_grid_h = 0;
  int    video_grid_w = 0;

  // Denoising steps -- one transformer FORWARD each, which is what
  // diffusers' `num_inference_steps` and ComfyUI's `steps` count: N steps
  // run N forwards over the N + 1 sigmas of linspace(1, 0, N + 1), the
  // last of them the terminal zero.
  //
  // MiniMax's own reference scheduler counts differently -- its
  // `num_inference_steps` is the number of GRID POINTS, terminal zero
  // included, so it runs one forward fewer than it says -- and
  // MiniMaxH3Scheduler::set_timesteps keeps that signature so it can be
  // checked against the reference directly. The loop asks it for
  // num_steps + 1 points. Matching the tools people come from matters
  // more than matching one reference's argument: a step count copied from
  // a ComfyUI workflow, or a Turbo adapter's "4-step" / "8-step" name,
  // means forwards, and read the other way it lands one short -- off the
  // grid a few-step distillation was trained on.
  int    num_steps   = 32;
  // An explicit RAW sigma grid (1 -> 0, unshifted), overriding
  // `num_steps`. Each modality pushes it through its own shift, as with
  // the linspace grid.
  //
  // Left empty, a live FLOW-MAP adapter on the DiT supplies its own --
  // the grid it was distilled on is a property of its weights, the way
  // upstream's loader configures the pipeline from the file -- and
  // `num_steps` is ignored. So does an adapter's SAMPLING CONTRACT
  // (its grid shifted in double, and its update: re-noising, see
  // `seed`). An explicit grid here still wins, stepped by Euler.
  std::vector<float> sigma_grid;
  // The VIDEO's sigmas AS RUN, terminal 0 included -- what ComfyUI hands
  // its sampler as SIGMAS -- overriding `num_steps`, `sigma_grid`, a
  // flow-map adapter's grid and a sampling contract's (stepped by Euler
  // unless `update` says otherwise). The AUDIO runs ComfyUI's mapping of
  // each: back to the shared base grid through `video_shift`, out
  // through `audio_shift` (MiniMaxH3Scheduler::set_sigmas_mapped).
  // Strictly decreasing from at most 1 to exactly 0. A refine's
  // `refine_sigmas` take its place: they are the same thing for a
  // refine, the video's sigmas as run.
  std::vector<double> video_sigmas;
  // The VIDEO TOKEN ATTENTION MAP (GenerationParams::video_attention):
  // expanded here at the clip's latent frame count (generated rows /
  // the grid) and handed to every forward. Needs video_grid_h / _w; a
  // map that does not fit the clip fails the denoise, naming why.
  minimax_h3::VideoAttention video_attention;
  // The PINNED PICTURES (the last of the conditioning video rows, in this
  // order -- plan_pin_releases' rule), read only where the map's pins
  // follow their chunk (VideoAttention::pins_follow): each a copy of its
  // latent frame in the map, for as long as it is held.
  std::vector<PinHold> pins;
  // The AUDIO's sigmas AS RUN, terminal 0 included, in place of the
  // mapping above or the grid `audio_shift` makes -- installed verbatim
  // (MiniMaxH3Scheduler::set_sigmas_as_run). As many points as the
  // video's schedule, or the request is refused: step i of one pairs with
  // step i of the other. Not read on a refine, whose audio is held.
  std::vector<double> audio_sigmas;
  // How a step is taken (StepUpdate). Named, it overrides a sampling
  // contract's update. A flow-map adapter's step IS its jump to the next
  // sigma, so under a live one anything but Euler is refused.
  StepUpdate update = StepUpdate::kAuto;
  // Step i through the DiT's per-step output head i
  // (MetalMiniMaxH3Transformer::set_step_heads; MiniMax-H3-Image), in
  // place of its own head. Needs a head for every step.
  bool step_heads = false;
  // Or step i through head step_head_of[i] (-1 the DiT's own), when not
  // empty -- a grid that is not the heads' own, mapped onto them. One
  // entry a step; it overrides `step_heads`.
  std::vector<int> step_head_of;
  // A REFINE -- Open-H3-Regenerate-2K's: the video's sigmas AS RUN (no
  // shift, overriding `num_steps` and `sigma_grid`), stepped by the
  // reference's plain Euler (MiniMaxH3Scheduler::step_plain), and the
  // AUDIO HELD CLEAN: every audio row rides at `condition_audio_timestep`
  // and none is stepped -- the release conditions its refine on a fixed
  // encoded silence. The caller puts the re-noised state in `video`
  // itself, (1 - sigma[0]) x + sigma[0] noise. Under a live flow-map
  // adapter (Open-H3-Regenerate-2K-IC: the tail of HyperFlow's grid)
  // step i jumps to sigma[i + 1]: the generated rows carry
  // (1 - sigma[i], 1 - sigma[i + 1]), every held row r = t. A one-stage
  // sampling contract is refused, unless `refine_contract`.
  std::vector<double> refine_sigmas;
  // A SECOND PASS of a clip under a one-stage contract (Pika H3 Flex,
  // AnyFlow 2.0): kGrid, `refine_sigmas` are the last levels of its own
  // grid, stepped as it says (re-noised, or Euler); kReplaced, they are
  // the caller's in its place, Euler unless `update` names another -- as
  // `video_sigmas` replace a contract on a whole denoise.
  enum class RefineContract { kRefused, kGrid, kReplaced };
  RefineContract refine_contract = RefineContract::kRefused;
  // A refine whose SOUNDTRACK IS STEPPED rather than held: a TWO-STAGE
  // adapter's second stage (DWD UltraFrame; SamplingContract::split).
  // The audio runs `refine_sigmas` mapped to the audio's shift
  // (MiniMaxH3Scheduler::set_sigmas_mapped, as ComfyUI carries it), and
  // the caller puts the draft's soundtrack in `audio` re-noised to the
  // first of them, (1 - s_a0) a + s_a0 noise (a scheduler at the audio's
  // shift, set_sigmas_mapped, gives s_a0). The adapter's contract is
  // allowed here (it is its own second stage), its grid not read: the
  // caller names the sigmas.
  bool refine_audio = false;
  // The SOUNDTRACK GIVEN rather than made: every audio row rides clean at
  // `condition_audio_timestep`, none is stepped, and the picture is made
  // to it -- `audio`'s generated rows are the sound's own latents (the
  // DiT's whitened rows) and come back as they went in. A refine holds
  // its audio so whatever this says, unless `refine_audio`.
  bool hold_audio = false;
  // A per-latent-frame DENOISE STRENGTH on a refine -- ComfyUI's
  // noise_mask along time, as ComfyUI-H3-FaceRefine's H3PerFrameDenoise
  // applies it (its video mask kept out of the timesteps, the held part
  // re-noised to the step's sigma): one value 0..1 a generated latent
  // frame. Before each forward, frame f's rows become
  //   m x + (1 - m) ((1 - sigma) clean + sigma noise),
  // and the velocity predicted from them is blended as its clean estimate
  // is, x0' = m x0 + (1 - m) clean -- so a frame at 0 comes back clean and
  // one at 1 is refined fully. `refine_clean` / `refine_noise` are the
  // generated rows' clean latent and the noise the caller re-noised them
  // with, [num_video_rows, video_patch_elems] each, borrowed for the call.
  // Empty: none. Euler only (a refine's plain step or the velocity form);
  // refused beside a flow map, a re-noising update, res_multistep or a
  // layout change.
  std::vector<float> frame_strength;
  const float* refine_clean = nullptr;
  const float* refine_noise = nullptr;
  // The seed of the FRESH NOISE a re-noising sampler draws each step
  // (MetalMiniMaxH3Transformer::SamplingContract): the video's
  // generated rows, then the audio's, every step but the last. Its own
  // stream, so the initial noise a caller drew from the same seed is not
  // repeated. Unused by the Euler samplers.
  std::uint64_t seed = 0;
  // Leading steps whose attention runs DENSE with Sol-Attn on (see
  // Step::dense_attention). 0 routes every step.
  int sol_dense_steps = 0;
  // This request's place in the SCHEDULE it continues: the index of its
  // first step there, and the schedule's length (0: this request's own
  // num_steps). A two-stage contract's second stage (DWD UltraFrame's
  // refine) is the steps after its draft's, so every knob keyed by a step
  // -- sol_dense_steps, sol_tau_steps, vdn_range_steps, Sage's
  // pv8_from_step and its default, the first quarter of the steps --
  // reads the two stages as one schedule. A one-step refine counted from
  // 0 ran Sage's int8 P*V nowhere, and `sol_dense_steps: 1` left its one
  // step dense where it meant the draft's first.
  int schedule_step0 = 0;
  int schedule_steps = 0;
  // Sol-Attn's tau STEP BY STEP (Step::sol_routing): entry i for step i,
  // the last for every step past the list; the threshold form stays the
  // DiT's. Empty: the DiT's own tau every step. A step sol_dense_steps
  // leaves dense stays dense.
  std::vector<float> sol_tau_steps;
  // VDN's REACH step by step (Step::vdn_radius): entry i for step i, the
  // last for every step past the list, -1 the checkpoint's. Empty: the
  // DiT's own (set_vdn_radius) every step. Without a linear branch,
  // nothing.
  std::vector<int> vdn_range_steps;
  // The acceleration bag (shared/accel-settings.h), for the tiers the
  // SAMPLING LOOP implements rather than the transformer -- MotionCache
  // (shared/motion-cache.h), which decides per step whether to run the
  // forward at all. Borrowed; null reads as every default, i.e. off.
  const FlexData* accel = nullptr;
  // DWD (MetalMiniMaxH3Transformer::dwd_slot): when set, the LAST
  // step's forward also returns the video rows' features for the pixel
  // head (Step::dwd_features), moved here -- [conditioning + generated
  // video rows, hidden] bf16, the generated ones from
  // `layout->num_condition_video_rows` -- the last of `layout_changes`'
  // where any took place. That step always runs its
  // forward.
  metal_compute::SharedBuffer* dwd_features = nullptr;
  // Filled when set.
  DenoiseReport* report = nullptr;
  double video_shift = 12.0;
  double audio_shift = 3.0;
  // The timestep the pinned keyframe rows are conditioned on. They are
  // real encoded frames, so 1.0 -- CLEAN in this model's convention,
  // where t = 1 - sigma and t = 1 means no noise. Exposed because it is
  // the reference's `condition_video_timestep` rather than a constant,
  // and a checkpoint trained with noise-augmented anchors would want it
  // lower.
  float condition_timestep = 1.0f;
  // The level a `ref2va` REFERENCE soundtrack sits at. Unused by
  // `t2va` / `fl2va`, which carry no reference audio rows at all: those
  // layouts report `num_condition_audio_rows == 0` and the whole audio
  // buffer is generated.
  float condition_audio_timestep = 1.0f;

  // Per-step progress. Return false to stop early; the state keeps
  // whatever steps have run.
  std::function<bool(int step, int total)> progress;
  // The same in FORWARDS, after every one and after a reused step: a
  // step counts one, plus one for each dial branch it ran. Equal to
  // `progress` without dial branches. Return false to stop early.
  std::function<bool(int done, int total)> forward_progress;

  // Dials on time curves (DialBranch), blended in the first steps. The
  // constant dials are the DiT's own (set_dials), on every forward.
  std::vector<DialBranch> dial_branches;

  // A LATENT PREVIEW. After step `step` (1-based, of `total`) for which
  // `preview_due` says yes, `preview` gets the model's clean estimate
  // x0 = x + sigma * v of the GENERATED video rows --
  // [num_video_rows, video_patch_elems] f32, in packed order, the tail
  // `video` holds past its conditioning rows. Borrowed for the call.
  //
  // x0 rather than the state: the state is mostly noise for the first
  // half of the schedule, and x0 is what the model currently believes
  // the clip is. Asking first means a step nobody previews builds
  // nothing; both empty is no previews.
  std::function<bool(int step, int total)> preview_due;
  std::function<void(int step, int total, const float* x0)> preview;

  // Adopt a caller's per-generation choices. Here rather than at each
  // call site so a field added to GenerationParams reaches the loop
  // without every driver having to be found and updated -- which is the
  // failure mode a knob silently keeping its default looks like.
  void
  set_params(const MetalMiniMaxH3Transformer::GenerationParams& p)
  {
    video_shift = p.video_shift;
    audio_shift = p.audio_shift;
    condition_timestep = (float)p.condition_timestep;
    condition_audio_timestep = (float)p.condition_audio_timestep;
    video_sigmas = p.sigmas;
    audio_sigmas = p.audio_sigmas;
    video_attention = p.video_attention;
  }
};

// MotionCache's view of this loop's packed state (shared/motion-cache.h):
// the offsets that pick its subsampled grids out of the GENERATED tails.
//
// Video is [C][T][H'][W'] over every `subsample`-th latent ROW and
// COLUMN -- not patch; that is what the reference's [..., ::f, ::f]
// keeps -- mapped through the packing: row t * gh * gw + cell, element
// (c * patch_h + y) * patch_w + x. Audio is every `subsample`-th latent
// step of each stereo channel, all lanes; its rows are channel-major in
// time. False, with the reason, when the geometry has no such view.
struct MotionCacheGathers {
  std::vector<std::uint32_t> video;
  std::vector<std::uint32_t> audio;
  int channels = 0;
  int frames   = 0;
  int plane    = 0;   // H' * W'
};
bool motion_cache_gathers(const MetalMiniMaxH3Transformer::Config& cfg,
                          int grid_h, int grid_w, int video_rows,
                          int audio_rows, int subsample,
                          MotionCacheGathers* out, std::string* why);

// Run the loop. False on failure, with a reason in `err`. On success the
// request's `video` / `audio` hold the denoised latents, still in packed
// row order -- unpatchifying them into a latent grid is the caller's job
// (it owns the geometry the layout was built from).
bool denoise(const DenoiseRequest& req, std::string* err = nullptr);

}  // namespace genai
}  // namespace vpipe

#endif
