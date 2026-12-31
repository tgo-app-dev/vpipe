#ifndef VPIPE_STAGES_GENERATE_VIDEO_STAGE_H
#define VPIPE_STAGES_GENERATE_VIDEO_STAGE_H

#include "common/job.h"
#include "pipeline/runtime-context.h"
#include "pipeline/typed-stage.h"
#include "stages/minimax-h3-parts.h"
#include "stages/generation-input.h"
#include "stages/lora-slots.h"

// The video denoisers (MetalWanTransformer, MetalMiniMaxH3Transformer) are
// from-scratch metal-compute modules on the VPIPE_BUILD_APPLE_SILICON axis.
// On non-Apple builds the stage is an inert stub.
#ifdef VPIPE_BUILD_APPLE_SILICON
#include "generative-models/krea2/flow-sampler.h"
#include "generative-models/shared/sage-attention.h"
#include "generative-models/shared/sol-attention.h"
#include "generative-models/shared/metal-spark-attention.h"
#include "generative-models/shared/spark-attention.h"
#include "generative-models/minimax-h3/metal-minimax-h3-transformer.h"
#include "generative-models/minimax-h3/metal-minimax-h3-video-vae.h"
#include "generative-models/minimax-h3/minimax-h3-text-encoder.h"
#include "generative-models/minimax-h3/minimax-h3-denoise.h"
#include "generative-models/minimax-h3/minimax-h3-layout.h"
#include "generative-models/minimax-h3/minimax-h3-image.h"
#include "generative-models/minimax-h3/p-h3-image.h"
#include "generative-models/video-model-registry.h"
#include "generative-models/wan/metal-wan-transformer.h"
#include "stages/latent-preview.h"
#include "stages/model-memory.h"
#include "stages/model-registry.h"
#endif

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace vpipe {

struct TensorBeat;
namespace genai {
struct VideoPlanContext;
}  // namespace genai

// Video DiT denoiser: text (and optionally keyframe or reference latents)
// -> a latent VIDEO, plus a latent SOUNDTRACK from the families that
// generate one. The video counterpart of `generate-image`, and
// deliberately its mirror -- same conditioning input from a
// `diffusion-conditioner`, same optional sampler / scheduler / model
// sources, same "emit a latent and let vae-decode make pixels" split.
//
// Two things make it its own stage rather than a mode of generate-image.
//
// The first is the TIME AXIS: everything it touches is 4-D. The latent is
// [z, T, H/r, W/r] over a family-specific temporal rule, the DiT
// patchifies over (frame, row, column) with a 3-axis RoPE, and the emitted
// beat is 4-D where every image stage emits 3-D.
//
// The second is that a video model can be too large to hold at once. Wan
// 2.2's A14B is TWO 14B experts -- a high-noise one and a low-noise one --
// switched partway down the sigma schedule at `boundary_ratio`, each with
// its own guidance scale. At bf16 one expert is ~28 GB, so they cannot
// both be resident: this stage holds exactly one and swaps at the
// boundary. That swap is a load from disk, so it happens at most ONCE per
// generation (the schedule is monotonically decreasing, so the boundary is
// crossed once), and it is why the two guidance scales are separate config
// keys rather than one. MiniMax-H3 answers the same pressure differently
// -- one 33B stack whose blocks STREAM -- which is why the residency
// policy is per family rather than one rule here.
//
// FAMILIES. The stage is family-generic the way `generate-image` is: one
// stage, a `_family` tag read from the DiT's `_class_name`, and the UNION
// of what its families need on the ports and in the config. A key or a
// port that does not apply to the resident family is inert, not an
// error -- a graph should not have to be rewired to change checkpoints.
//
//   wan          Wan 2.1/2.2. TWO 14B experts on 2.2's A14B, switched at
//                `boundary_ratio`; CFG against a negative prompt.
//   minimax-h3   MiniMax-H3, both partitions. ONE 33B stack emitting
//                video AND audio from a single packed sequence.
//                Guidance-DISTILLED, so it has no negative pass at all,
//                and its two sigma schedules (video shift 12, audio
//                shift 3) advance in lockstep. FL2VA conditions on
//                keyframe anchors (iport5/6); REF2VA conditions on a
//                list of references encoded by a `video-ref-encoder`
//                (iport7/8). The two ship byte-identical DiT configs
//                and are told apart by the packaging, so a Ref2VA
//                checkpoint with no references wired is REFUSED rather
//                than run -- it would generate video conditioned on
//                nothing.
//
//   iport0  TensorBeatPayload conditioning from a diffusion-conditioner:
//           bf16 [text_seq, enc_hidden] -- umT5-XXL 4096 for wan, the
//           Qwen3-VL-32B layer-50 tap at 5120 for minimax-h3.
//   iport1  OPTIONAL negative conditioning (the conditioner's oport1) for
//           classifier-free guidance. Wan is NOT distilled -- without a
//           negative there is nothing to guide away from, so guidance is
//           forced to 1 and the second forward per step is skipped.
//           IGNORED by minimax-h3, which is guidance-distilled: there is
//           no unconditional pass to blend with, and running one would
//           double the cost of a 33B model for nothing.
//   iport2  OPTIONAL FlexDataPayload model reference (model-select);
//           overrides hf_dir.
//   iport3  OPTIONAL sampler spec (diffusion-sampler-select). Default is
//           UniPC multistep, which is what every Wan checkpoint ships.
//   iport4  OPTIONAL scheduler spec (scheduler-select). Default is the
//           checkpoint's flow schedule (shift 3.0).
//   iport5  OPTIONAL image-to-video conditioning latent from a vae-encode
//           stage. For wan: f32 [16, T, H/8, W/8], the VAE encoding of the
//           conditioning image followed by F-1 blank frames. For
//           minimax-h3: f32 [24, 1, H/16, W/16], the FIRST-frame keyframe
//           anchor. Present => image-to-video; absent => text-to-video.
//   iport6  OPTIONAL LAST-frame keyframe anchor, same format as iport5 and
//           from a second vae-encode over the closing image (minimax-h3;
//           IGNORED by wan, whose i2v latent is one clip-shaped tensor).
//           Wiring it turns first-frame i2v into the FL2VA partition this
//           checkpoint is named for -- generation interpolates between the
//           two stills. Only meaningful alongside iport5: a last frame with
//           no first frame is not a mode the model was trained for, so it
//           warns and is dropped rather than silently becoming an L2V.
//   iport7  OPTIONAL reference VIDEO rows from a `video-ref-encoder`
//           (minimax-h3 REF2VA): f32 [rows, 96], the image and video
//           references' latents already packed into DiT rows and
//           concatenated in reference order. Ragged by nature -- every
//           reference is encoded at a resolution of its own -- so rows
//           are the only shape they share. Wiring it is what makes this
//           stage a Ref2VA denoiser.
//   iport8  OPTIONAL reference AUDIO rows from the same encoder: f32
//           [rows, 32], channel-major within a reference. They ride at a
//           clean timestep and are never denoised.
//   iport10 OPTIONAL second-modality conditioning: LTX-2.5's 2048-wide
//           AUDIO context, beside the 4096-wide video one on iport0.
//           Unwired, such a family generates video only and says so.
//           Ignored by wan and minimax-h3.
//
//   iport9  OPTIONAL model-specific parameters from the resident family's
//           config source -- `wan2-model-config` (guidance, expert
//           boundary) or `minimax-h3-model-config` (sigma shifts,
//           condition timesteps, audio duration). One FlexData object
//           tagged `model-config`, passed to the family's own
//           GenerationParams::from_flex UNREAD, so this stage carries
//           none of the knobs and a family can add one without touching
//           it. Unwired, every family runs its documented defaults.
//
// WHY THE KNOBS LEFT THIS STAGE'S CONFIG. Serving several families from
// one stage made its config the UNION of what they need, where each key
// was inert on the family that was not resident -- and inert SILENTLY, so
// a `video_shift` set on a Wan graph did nothing and said nothing. Which
// keys apply is now a wiring decision: what is connected is what applies,
// the graph shows which family it was built for, and a mismatch is a
// warning instead of a no-op. What stays here is what every video model
// answers to -- geometry, length, steps, seed, residency.
//
// The GEOMETRY those rows belong to -- how many latent frames and cells
// each reference encoded to, and the per-row modality tags of the
// presentation -- rides on the CONDITIONING beat's sideband, not on a
// port of its own: it is one request, and pairing a conditioning with
// another request's layout packs cleanly and then fails 50 layers deep.
//
//   oport0  TensorBeatPayload f32 [z, T, H/r, W/r] latent video (whitened,
//           the boundary vae-decode reads), sideband {fps, frames}.
//           z/r are the family's VAE geometry: 16 and 8 for wan, 24 and
//           16 for minimax-h3.
//   oport1  TensorBeatPayload f32 [stereo, latent_channels, audio_latents]
//           latent AUDIO (2 x 32 x N for minimax-h3), sideband
//           {latents_per_second} -- what `audio-vae-decode` reads. Never
//           written by a family that does not generate audio, so a graph
//           that leaves it unconnected is not doing anything wrong.
//   oport2  OPTIONAL live PREVIEW of the clip being denoised: planar U8
//           RGB [F, 3, H, W] (the `rgb-clip` shape), one beat per rendered
//           step, sideband {frames, fps, fps_num, fps_den, step, steps,
//           preview}. The model's clean estimate at that step, decoded by
//           a tiny autoencoder named on the family's config source
//           (`preview_vae`, with `preview_every` / `preview_max_edge` /
//           `preview_frames`) -- so a `preview` stage wired here plays the
//           clip forming. PUSH-STYLE like rtsp-capture's: DropOldest,
//           written from a thread of this stage's, so a preview nobody
//           reads is dropped and never holds the generation up; that
//           policy takes ONE consumer. Unwired, or with no preview VAE,
//           nothing is loaded and nothing is decoded. Rendered by
//           minimax-h3 today; the other families leave it silent.
//
// Config (FlexData object):
//   hf_dir           (string, OPTIONAL) -- the Wan model root
//   height / width   (int)  -- VIDEO pixels; both must be multiples of 16
//   frames           (int)  -- video frames. ROUNDED UP to the nearest
//                              count the resident family's VAE can chunk:
//                              4k+1 for wan (81, 121, ...), 17n+5 for
//                              minimax-h3 (22, 39, 56, ...). The two rules
//                              share almost no legal counts, so any
//                              positive number is accepted and adjusted
//                              rather than rejected -- otherwise a graph
//                              could not change families without being
//                              re-authored. The adjustment is logged.
//   fps              (real) -- stamped on the latent for the decoder
//   steps            (int)  -- denoising steps
//   seed             (int)  -- initial-noise RNG seed of the first clip
//   seed_sequence    (string) -- increment|randomize|keep: the seed of
//                              each later clip of the run
//   unload_when_idle (string) -- auto|always|never
//
// Everything family-specific lives on iport9 instead; see the config
// stages named above.
class GenerateVideoStage final : public TypedStage<GenerateVideoStage> {
public:
  static constexpr const char* kTypeName = "generate-video";

  GenerateVideoStage(const SessionContextIntf* session,
                     std::string               id,
                     std::vector<InEdge>       iports,
                     FlexData                  config);
  ~GenerateVideoStage() override;

  Job initialize(RuntimeContext& ctx) override;

  // One 14B expert at bf16 is ~28 GB and this stage holds one at a time,
  // so what it declares is ONE expert -- declaring both would size the box
  // against a peak that never happens and push every peer into streaming.
  std::vector<ResourceClaim> declare_resources() const override;
  // The DiT is claimed for the DENOISE phase when this stage will
  // certainly drop it after each clip. Same two conditions the
  // conditioner's encoder claim satisfies (see
  // model_memory::weight_claims_in_phase): the release has to be certain
  // from CONFIG, and the decision to release must not itself consult a
  // phased figure.
  //
  // It matters more here than anywhere: a 63 GB DiT counted as
  // persistent appears in the conditioning and both decode columns as
  // well as its own, and those are the phases a constrained box is
  // usually tightest in.
  std::vector<ResourceClaim> decide_resources() const override;

  // The topological plan's view of this stage. Same facts as the claims
  // above, minus the phase: what the DiT weighs, what it weighs
  // streaming, whether it lets go, and how big the latents on its two
  // oports are. Who consumes those is the runtime's business.
  StageMemory declare_memory() const override;

  // A DWD adapter's file among the live adapters the model config names
  // (pi-H3: its pixel head decodes the clip, in vae-decode, which then
  // loads no VAE), or empty. Plan-time, off the latched model config:
  // what vae-decode's plan asks of the stage that feeds it.
  std::string planned_dwd_head() const;

  // The scratch label its clip's decode is booked under: "vae-decode", or
  // its own where this stage REFINES an init latent -- a graph whose draft
  // is decoded too has two decodes, and one's revision must not set the
  // other's. By the wiring alone, so the decoder may ask at any time.
  std::string decode_arena_label() const;
  // What a registered family's plan extension (video-host-ext.h) is told
  // beside the root: the latched model config, this stage's acceleration
  // bag and whether the box's GPU has matrix cores.
  // `fam` / `root`: a registered family's, so a RANK's plan carries its
  // share (plugin_tp_share_); null / empty, none.
  genai::VideoPlanContext video_plan_context_(
      genai::VideoModelFamily* fam = nullptr,
      const std::string& root = {}) const;
  // A registered family as one RANK of a DiT split across hosts
  // (`tensor_parallel`; video-host-ext.h's VideoTensorParallel): its share
  // of the family's widths. False, with `err`, where the family does not
  // split or the share does not fit -- or, `transport`, where no
  // transport is registered under the bag's name.
  bool plugin_tp_share_(genai::VideoModelFamily* fam,
                        const std::string& root, bool transport,
                        genai::TpShare* out, std::string* err) const;
  // ...the share the plan context points at (video_plan_context_).
  mutable genai::TpShare _plan_tp;
  // The registered family's share since it loaded; inactive, not a rank.
  genai::TpShare _plugin_tp;

  // Latch a `model-select` constant before the planning phase, so
  // the claim above is made against the model this graph will
  // actually run rather than against an empty hf_dir.
  void apply_constant(unsigned iport, const FlexData& beat) override;
  void reset_run_state() override;
  Job process(RuntimeContext& ctx) override;

  const StageSpec& spec() const noexcept override;

  // How many keyframe anchors a MiniMax-H3 request takes: 0 for
  // text-to-video, 1 for a first frame, 2 for first AND last. Sets
  // `*ignored` when a keyframe was wired and had to be dropped.
  //
  // `have_references` is a property of the REQUEST rather than of the
  // checkpoint, and it has to be: Ref2VA-like runs the reference layout
  // on FL2VA weights, so a partition that takes keyframes can also be
  // handed references, and the two layouts stay mutually exclusive.
  //
  // Public and static for the reason VideoRefEncoderStage::
  // media_from_beat is: this is the part of the port contract that
  // fails SILENTLY when it is wrong -- a request with references takes
  // no anchors at all, so a wired keyframe is read and goes nowhere --
  // and that deserves a test which needs neither a 33B model nor a
  // runtime.
  static int h3_anchor_count(bool have_references, bool have_keyframe,
                             int ref_frames, bool* ignored);

  // Which end of the clip each of those anchors pins, in packed order
  // (anchor k is conditioning frame k of the keyframe latent): none,
  // {first}, {first, last}, or {last} when `last_only` -- a LAST frame
  // with no first, the `l2va` request both references take (diffusers'
  // `last_image` alone, vllm-omni's keyframe signature (-1,)). A lone
  // last frame is ONE anchor whatever its latent's frame count.
  enum class H3AnchorEnd { kFirst, kLast };

  // Whether a request's keyframe anchors and guide are packed BESIDE
  // its references (`keyframes_with_references`): asked for, a request
  // packed by the reference builder -- a prompt-only Ref2VA one too,
  // whose layout is then the keyframe one row for row -- and not
  // MiniMax-H3-Image, which makes one picture with no clip to pin
  // anything in. One rule for process(), which keeps or drops a guide,
  // and run_h3_, which packs anchors and guide: they never disagree.
  static bool h3_keyframes_beside_references(bool asked,
                                             bool have_references,
                                             bool h3_image);

  // `pin_frames` / `pin_steps` as written: whole numbers apart by commas
  // or spaces (brackets passed over). False, `*bad` the word that is not
  // one. Public and static for the tests, as the rest here.
  static bool parse_int_list(const std::string& text, std::vector<int>* out,
                             std::string* bad);
  static std::vector<H3AnchorEnd> h3_anchor_ends(bool have_references,
                                                 int ref_frames,
                                                 bool last_only,
                                                 bool* ignored);

  // How many `ref2va` reference rows a row beat carries: its row count,
  // or -1 when a NON-EMPTY beat is not `want_elems` wide. `*data` points
  // at the rows when there are any, else null. A missing or non-matrix
  // beat carries 0.
  //
  // An EMPTY beat is 0 whatever its width. It is how video-ref-encoder
  // says a modality is absent, and with no rows there is nothing a wrong
  // width could misread; the row COUNT is still checked against the
  // layout. Public and static for the same reason as the one above: it
  // is what refused every request of stills, and a test of it needs
  // neither a model nor a runtime.
  static int h3_reference_rows(const class TensorBeatPayload* t,
                               int want_elems, const float** data);

  // Which layout a MiniMax-H3 request is packed with, from what its
  // conditioning SAID about references and which partition is resident.
  //
  // `said` is whether the sideband carried a `references` ARRAY at all,
  // and it is the whole point: an ABSENT list on the Ref2VA partition is
  // what a mis-wired graph delivers, and is refused, while an explicitly
  // EMPTY one is Ref2VA's prompt-only form and runs. On FL2VA an empty
  // list is just t2va / fl2va, keyframes and all.
  //
  // Public and static for the same reason as the two above: the
  // difference between "nobody asked" and "asked for none" is one bool,
  // it fails silently in either direction (a refused request, or a 33B
  // denoise conditioned on nothing), and a test of it needs neither a
  // model nor a runtime.
  enum class H3Route {
    kRefuse,      // Ref2VA weights, and nothing said which request
    kKeyframe,    // [text | keyframe conditions | audio | video]
    kReference,   // [text | reference blocks | audio | video]
  };
  static H3Route h3_reference_route(bool said, int num_references,
                                    const std::string& partition);

  // MiniMax-H3's two memory questions, asked as its DiT loads. The first
  // is whether its blocks stream for want of room: the denoise phase,
  // against the irreversible cushion. `bounded` keys on it. The second is
  // whether the box is tight enough that the DiT goes after each clip:
  // the launch's peak, against the revisable cushion.
  //
  // Each names this stage's checkpoint and NO PEER'S. The text encoder
  // and the VAEs count only through the manager: the declaration of the
  // stage that holds one, in the phase it gave, or a set held open. A
  // graph handed its conditioning has no conditioning stage, so nothing
  // declares the encoder. Named here anyway, its size on disk was added
  // to the box. MEASURED by a host, the second rank of a split on a 64 GB
  // Max: 63.6 GB of footprint, so the rank's blocks streamed for want of
  // room, it kept none of them, and its DiT went after every clip.
  //
  // Public and static for the reason the ones above are: the mistake
  // reads a box with room as tight, silently, and a test of it needs
  // neither a model nor a runtime.
  static model_memory::StreamPlan h3_stream_plan(
      const SessionContextIntf* session, const std::string& dit_dir,
      std::size_t dit_retires);
  static bool h3_box_bounded(const SessionContextIntf* session);

  // Test-only accessors.
  const std::string& hf_dir()          const noexcept { return _hf_dir; }
  std::uint64_t      latents_emitted() const noexcept { return _emitted; }
  int                latent_frames()   const noexcept;
  // The RESOLVED Sol-Attn config, after the key-block validation. Test-
  // only, and the reason it exists: whether a rejected block size falls
  // back or is silently kept is not visible from config_error(), because
  // a perf knob spelled wrong warns rather than failing the stage.
  const genai::sol::Config& sol_config() const noexcept { return _sol; }
  // The bag itself, which is what a plugin family gets. A test seam like
  // sol_config() beside it, and the one that can check the two agree.
  const FlexData& accel_settings() const noexcept { return _accel; }
  // The model_config beat as the stage holds it now.
  const FlexData& model_config() const noexcept { return _model_cfg; }
  // MiniMax-H3's packed sequence as the launch plan books it
  // (h3_plan_seq_).
  int planned_h3_rows() const { return h3_plan_seq_(); }
  // ...of which the generated video's, and its rows a latent frame.
  int planned_h3_video_rows(int* tpf = nullptr) const {
    int v = 0;
    (void)h3_plan_seq_(nullptr, &v, tpf);
    return v;
  }
  // ...and the prompt's rows within it.
  int planned_h3_text_rows() const
  {
    int t = 0;
    (void)h3_plan_seq_(&t);
    return t;
  }

private:
  // Which DiT family the resident checkpoint is, from its `_class_name`
  // (see resolve_config_). "wan" keeps the historical behaviour, so a
  // config that predates the split still means what it did.
  std::string   _family = "wan";
  std::string   _hf_dir;
  // MiniMax-H3's video and audio VAEs from folders of their own
  // (stages/minimax-h3-parts.h), where its plan sizes the decode and a
  // refine encodes its silence. Unset: the model root's.
  minimax_h3_parts::Parts _h3_parts;
  // MiniMax-H3 only: a DiT checkpoint in place of the one under _hf_dir
  // (the text encoder and the VAEs still come from there). See h3_dit_.
  std::string   _dit_dir;
  std::string   _curve_dit;      // `curve_dit` (Config::curve_from)
  std::string h3_dit_(const std::string& root,
                      const std::string& partition) const;
  // DWD's plan at a clip's planned geometry (`head` the adapter file):
  // the head's working set with the planar-U8 clip behind it -- the
  // decode arena in place of a VAE's -- and the features the last
  // forward hands over (the payload in place of the latent). False where
  // the head or the model cannot be read.
  bool h3_dwd_plan_bytes_(const std::string& root, const std::string& head,
                          int w, int h, int frames, std::size_t* arena,
                          std::size_t* features) const;
  // The VDN-H3 release root the DiT was BUILT with, or empty for the
  // stock attention. Latched from the model_config beat like a LoRA
  // path -- see the `linear_branch` key on `minimax-h3-model-config`,
  // which is where it is configured. Not a key on this stage: it is a
  // fact about one family and nothing else here reads it.
  std::string   _vdn_dir;
  // The ControlNet the DiT was built with (h3_control_key_; empty: none)
  // and its file, latched with the model config as `_vdn_dir` is.
  std::string   _ctl_key;
  std::string   _ctl_file;
  // Condition beats wired with no ControlNet named / a layout the
  // ControlNet was not trained with, each said once a run.
  bool _ctl_ignored_said = false;
  // An inpaint condition encoded with another recipe than the attached
  // release was trained on, said once a run.
  bool _ctl_recipe_said = false;
  // ...and the control laid beside a request's other conditions.
  bool _ctl_beside_said = false;
  // How many controls the plan books: `controlnet_scales`' length, else 1.
  int h3_control_count_() const;

  // The branch the CONFIG asks for, straight out of the beat.
  //
  // Apart from `_vdn_dir` because they answer different questions at
  // different times: this one serves declare_resources(), which is
  // const and runs before any driver, so it reads the folded constant
  // rather than a value the runtime latch has not set yet.
  std::string vdn_dir_() const;
  // The MiniMax-H3 ANE feed-forward tier: the plan's key for its module,
  // the bytes it books for the planned clip, and carrying the granted tier
  // onto _h3_cfg. See apply_h3_ane_().
  std::string ane_claim_label_() const;
  std::size_t h3_ane_bytes_() const;
  // MiniMax-H3's packed sequence at the planned geometry (a 512-row
  // prompt, the two conditioning frames -- none for a refine, and a
  // refine in context's 768P draft), and the forward's activations
  // there -- the denoise phase's scratch in both ledgers. `text`: the
  // prompt's rows within it (the 512, and a presentation's tokens --
  // an edit's picture, an in-context refine's draft).
  // `tpf`: the generated video's rows a latent frame (its latent grid).
  int h3_plan_seq_(int* text = nullptr, int* video = nullptr,
                   int* tpf = nullptr) const;
  std::size_t h3_forward_scratch_bytes_(const std::string& dit) const;
  // The runtime adapters the model config names, resolved as the load
  // resolves them -- read off the pre-launch constant, so the plan books
  // their factors and their scratch before anything loads.
  std::vector<std::string> h3_plan_lora_files_() const;
  // The ControlNet the model config names (`controlnet`), resolved to
  // its file as the attach resolves it; empty when none is named or the
  // name holds none. And how many of its blocks a run uses: the places
  // named, or -1 (all the file holds).
  std::string h3_control_file_() const;
  int h3_control_blocks_() const;
  // The ControlNet as the config asks for it now (`controlnet`, its
  // places and audio rule): latched at the DiT's load like `_vdn_dir`.
  std::string h3_control_key_() const;
  // A live adapter on the model config states a TWO-STAGE contract
  // (SamplingContract::split; DWD UltraFrame): this stage is its draft
  // without an init latent, its refine with one.
  bool h3_plan_two_stage_() const;
  // The init_audio_latent port is wired (a second pass's soundtrack).
  bool refines_audio_() const;
  // This refine is the clip's SECOND PASS, its keyframes, pins and
  // references its own: a two-stage adapter's, or any handed its
  // draft's soundtrack.
  bool h3_second_pass_() const;
  // The model config's DIALS (minimax-h3-dials.h) for one clip: the
  // constant rows set on the DiT (set_dials), the rows on a time curve
  // as `branches` over `lt` video latent frames and `alat` audio
  // latents, their shifts held in `bufs`. `no_curves`, when set, is why
  // this clip cannot run a curve (a still, TaoMate's streaming). False,
  // with the reason warned, for a row that cannot run.
  bool h3_dials_(int lt, int alat, const char* no_curves,
                 std::vector<metal_compute::SharedBuffer>* bufs,
                 std::vector<genai::DialBranch>* branches);
  // The graph refines a clip (init_latent wired): no soundtrack leaves
  // the stage, and the silence it holds is encoded at the denoise.
  bool refines_() const;
  void apply_h3_ane_();
  int           _height = 480;
  int           _width  = 832;
  int           _frames = 81;
  double        _fps    = 16.0;
  int           _steps  = 40;
  // LOSSY dynamic-int8 block GEMMs (opt-in; minimax-h3 only)
  bool        _i8_gemm{};
  bool        _autotune = true;      // kernel tuners measure (kAutotune)
  int         _i8_tier{};            // i8_gemm_tier: 0 accurate, 1 fast,
                                     // 2 token, 3 token_plain
  // Sol-Attn, family-agnostic beside _i8_gemm; see the config docs.
  genai::sol::Config _sol{};
  genai::spark::Config _spark{};
  int _spark_dense_steps = -1;
  // Leading denoising steps Sol leaves dense (minimax-h3's loop only).
  int _sol_dense_steps = 0;
  // `sol_tau_steps`: Sol-Attn's tau per denoising step; empty = sol_tau.
  std::vector<float> _sol_tau_steps;
  // VDN's softmax window, in chunks either side (`vdn_range`; -1: the
  // checkpoint's).
  int _vdn_range = -1;
  // `vdn_range_steps`: the reach per denoising step; empty = vdn_range.
  std::vector<int> _vdn_range_steps;
  // SageAttention, family-agnostic beside _sol and _i8_gemm. Carried to
  // plugin families too (VideoModelCreateArgs::sage), because the
  // families out of tree run the same flash kernel.
  genai::sage::Config _sage{};
  // THE SAME THREE, as the open bag a plugin family reads -- one object,
  // owned here and pointed at by both VideoGenRequest and
  // VideoModelCreateArgs, so a family that decides at load and one that
  // decides per forward cannot see different answers.
  //
  // It is the bag that is authoritative: the typed members above are
  // read back out of it after it is filled. See
  // generative-models/shared/accel-settings.h for why the boundary is a
  // bag and not fields.
  FlexData _accel{};
  // THE SEED. `_seed_base` is what the graph configured; `_seed` is what
  // THIS clip uses, settled at the top of each generation by
  // `seed_sequence` (stages/generation-input.h), so every family below
  // reads `_seed` and none has to know which clip of the run it is.
  SeedSequence  _seed_seq  = SeedSequence::kIncrement;
  std::uint64_t _seed_base = 0;
  std::uint64_t _seed      = 0;
  // Generations started this run, the one in progress included.
  std::uint64_t _generation = 0;
  std::uint64_t _emitted = 0;

  bool _model_latched     = false;

  // THE GENERATION INPUTS (stages/generation-input.h): one beat and the
  // end of its stream serves every clip of the run, a stream that keeps
  // sending is consumed a beat per clip, and the run ends when a
  // consumed stream does. Each is HELD between clips, which is what lets
  // a single first-frame picture serve every prompt. The negative
  // (iport1) is not an input of its own: the conditioner emits it just
  // before the positive it belongs to, and only for prompts that have
  // one, so it is read with each fresh conditioning and held with it.
  GenerationInput _cond_in, _sampler_in, _scheduler_in, _cfg_in;
  GenerationInput _ref0_in, _ref1_in, _ref_video_in, _ref_audio_in,
                  _audio_cond_in, _init_in, _guide_in, _guide_audio_in,
                  _init_audio_in, _control_in, _inpaint_in, _controls_in,
                  _pins_in, _soundtrack_in, _refs_in, _strength_in;
  std::unique_ptr<BeatPayloadIntf> _cond_beat, _neg_beat;
  std::unique_ptr<BeatPayloadIntf> _ref0_beat, _ref1_beat, _ref_video_beat,
                                   _ref_audio_beat, _audio_cond_beat,
                                   _init_beat, _guide_beat,
                                   _guide_audio_beat, _init_audio_beat,
                                   _control_beat, _inpaint_beat,
                                   _controls_beat, _pins_beat,
                                   _soundtrack_beat, _refs_beat,
                                   _strength_beat;
  // FURTHER CONTROLS (iport 17's list): this clip's, copied out of the
  // list's items, and the ones run_h3_ lays beside the first.
  std::vector<TensorBeatPayload> _ctl_more_items;
  std::vector<const TensorBeatPayload*> _ctl_more_now;
  // Each control's PLACE among all of them -- iport 15's 0 when a beat
  // came there, the list's items after it, an empty item keeping its
  // place -- the index of its strength in `controlnet_scales`.
  int _ctl_first_index = 0;
  std::vector<int> _ctl_more_index;

  // The last model-config beat, held UNPARSED. Which family's parser
  // reads it is not known until the checkpoint resolves, and a config
  // beat can arrive before the model does.
  FlexData _model_cfg;
  // The model config a REGISTERED family is handed (family_cfg_): the
  // above with its `dit_dir` -- or this stage's own, where it names none
  // -- resolved through the models DB. Rebuilt at each call.
  mutable FlexData _fam_cfg;
  const FlexData* family_cfg_() const;
  // `tensor_parallel` as configured (null: not split).
  FlexData _tp_cfg;
  // The same beat as delivered BEFORE launch (apply_constant), held until
  // reset_run_state() puts it back: the runtime resets a stage after it
  // has delivered its constants.
  FlexData _model_cfg_launch;
  // The runtime LoRA SLOTS for the MiniMax-H3 DiT, off the model_config
  // beat, in the order the DiT binds them. Eight (`lora` .. `lora8`,
  // stages/lora-slots.h), so a few-step Turbo distillation and style or
  // identity adapters can ride together -- see kMaxLoraSlots in the
  // transformer. The PATH is load-time; the STRENGTH is not, and each
  // slot's moves on its own.
  struct H3LoraSlot {
    std::string path;
    double      scale = 1.0;
    // "auto" | "flat" | "per_head"; empty is auto. LOAD-time like the
    // path -- the rows are permuted once at bind, not per forward -- and
    // per SLOT because the row order is a property of the FILE.
    std::string qkv;
  };
  std::vector<H3LoraSlot> _h3_lora;
  // Config slot -> the DiT's adapter slot, as the load PACKED them (-1:
  // not loaded). The load drops an empty or unresolvable slot rather than
  // leaving a hole, so `lora2` named alone is the DiT's slot 0 -- and a
  // live strength has to go through this, or it lands on an empty slot.
  std::array<int, lora_slots::kSlots> _h3_lora_model_slot;
  // The DiT slot holding a TaoMate-H3 adapter (recognised from its
  // tensors at load), or -1. With `taomate` auto/on in the model config
  // the clip is made by that method rather than the ordinary denoise.
  int _h3_taomate_slot = -1;

#ifdef VPIPE_BUILD_APPLE_SILICON
  genai::FlowSamplerSpec   _sampler_spec;
  genai::FlowSchedulerSpec _scheduler_spec;
  // The sampler port read for MINIMAX-H3, which cannot run the shared
  // FlowSampler and maps the spec's method onto its own scheduler's
  // steps (genai::sampler_choice_from_spec). kAuto with nothing wired.
  genai::SamplerChoice _h3_sampler;
  // Said once a run: the update was dropped for a flow-map adapter, the
  // config's sigmas replace the stage's `steps`.
  bool _h3_sampler_flow_said = false;
  bool _h3_sigmas_steps_said = false;
  // The scheduler port's spec, read for MINIMAX-H3 when one arrived this
  // run (`_h3_sched_given`): its TYPE over this model's steps at the
  // schedule shift (h3_sched_sigmas_). Said once a run.
  genai::FlowSchedulerSpec _h3_sched;
  bool _h3_sched_given = false;
  bool _h3_sched_said = false;
  // DWD (a live pi-H3 DWD adapter): the last step's features and where
  // their pixel head is, for the beat vae-decode decodes in place of a
  // latent.
  metal_compute::SharedBuffer _h3_dwd_feats;
  std::string _h3_dwd_file;
  int _h3_dwd_grid[3] = {0, 0, 0};
  int _h3_dwd_row0 = 0;
  // Said once a run: MiniMax-H3-Image runs a grid not the release's.
  bool _h3i_custom_said = false;
  // Said once a run: the model config's `audio_sigmas` are not read here
  // (a refine, a picture model).
  bool _h3_audio_sigmas_said = false;
  // The step count a MiniMax-H3 clip runs: its model config's `sigmas`
  // set it when they are given (one forward a sigma but the last), else
  // `steps`. Reads `_model_cfg`, so the plan and the run agree. On
  // MiniMax-H3-Image the release's 6, or -- a scheduler wired and
  // `steps` said -- the larger, which bounds what the port can ask.
  int h3_steps_() const;
  // The model config's `audio_sigmas`, read where they run -- not on a
  // refine (its audio is held) nor on the picture models (no audio
  // kept): their step count, else 0. With `steps` unsaid it is the count
  // the video's own grid is made at (h3_steps_, h3_sched_steps_, Flash).
  int h3_audio_steps_() const;
  bool h3_steps_said_() const;
  // HyperFlow H3 Flash with `steps` unsaid: its default 6 grid.
  bool h3_flash_default_() const;
  // A scheduler port's grid on MiniMax-H3: its `sigmas` as run when it
  // gives them; else the spec's type (anything but `simple`, which is the
  // model's own grid) over h3_sched_steps_() at h3_schedule_shift_(),
  // ComfyUI's way (genai::FlowSchedulerSpec, the linear shift). Empty
  // when neither was given.
  std::vector<double> h3_sched_sigmas_() const;
  int h3_sched_steps_() const;
  double h3_schedule_shift_() const;

  // The resident family's per-generation parameters, as ITS model layer
  // defines them. Both are held for the same reason the two DiTs are:
  // the families share no knobs, and one struct wide enough for both
  // would describe neither.
  genai::MetalWanTransformer::GenerationParams _wan_params;
  genai::MetalMiniMaxH3Transformer::GenerationParams _h3_params;
  // P-H3-Image (generative-models/minimax-h3/p-h3-image.h): an H3 IMAGE
  // model -- one latent frame, two discarded audio latents, the
  // manifest's grid unshifted, no soundtrack out. Set by resolve_config_
  // from the root's manifest.
  bool _ph3 = false;
  genai::ph3::Manifest _ph3_manifest;
  // MiniMax-H3-Image (generative-models/minimax-h3/minimax-h3-image.h):
  // its manifest, and the size the picture is RETURNED at (the request's,
  // or the default) where the canvas it is generated on (_height /
  // _width) may be larger.
  bool _h3i = false;
  genai::h3i::Manifest _h3i_manifest;
  int _h3i_out_h = 0, _h3i_out_w = 0;
  // The smallest area generated (minimax-h3-model-config
  // `min_generation_area`), 0 the model's default.
  std::int64_t _h3i_min_area = 0;
  // The canvas from the size returned and `min_generation_area`, into
  // _height / _width.
  void h3i_canvas_();
  // Whether the graph named a canvas (`width` / `height`): P-H3-Image
  // defaults text-to-image to 2912x2912 and an edit to its picture's.
  bool _size_set = false;
  // Re-parse `_model_cfg` into the family that is now resident, and
  // reconcile it with what the checkpoint itself says. Called whenever
  // either input changes -- a new config beat, or a model that just
  // resolved -- because a beat can arrive on either side first.
  void apply_model_config_();

  // Exactly one expert is resident. `_expert` is which one (0 = high
  // noise / `transformer`, 1 = low noise / `transformer_2`, -1 = none).
  std::unique_ptr<genai::MetalWanTransformer> _dit;
  int _expert = -1;
  genai::MetalWanTransformer::Config _cfg;

  // MiniMax-H3's single stack. Held beside the Wan expert rather than
  // behind a virtual base, matching how generate-image carries its five
  // DiTs: the two have different forward signatures (one packed
  // sequence with per-row timesteps against a 4-D latent) and an
  // interface wide enough for both would describe neither.
  // Shared, so it may be handed to the manager's WARM HOLD as the stage
  // ends (keep_loaded) and taken back by the next graph's.
  std::shared_ptr<genai::MetalMiniMaxH3Transformer> _h3_dit;
  // `keep_loaded`: seconds the DiT stays built after this stage lets it
  // go (a clip's end, the graph's), where the box has room for it --
  // GenerativeModelManager::keep_model_warm. The key names what built it;
  // `_h3_may_keep` whether this build may be kept at all (the box not
  // tight -- its blocks not streamed for want of room -- and no VDN
  // branch, TaoMate or H3-Image heads riding on it).
  double      _keep_loaded = 0.0;
  // `keyframes_with_references`: anchors and a guide beside references.
  bool        _kf_with_refs = false;
  // A DiT trained on every mode in one checkpoint (EverWorld-Omni;
  // the model config's `all_modes_trained`, else its file's name):
  // references are its own task and keyframes beside them its trained
  // Compose2VA layout. h3_kf_with_refs_() is `keyframes_with_references`
  // as said, else this.
  bool h3_all_modes_() const;
  bool h3_kf_with_refs_() const;
  bool _all_modes_said = false;
  // `pin_frames` / `pin_steps`: one a picture of iport 18's list.
  std::vector<int> _pin_frames, _pin_steps;
  // `dwd_output`: the pixel head's features or the latent on oport0 (auto:
  // the features, but a two-stage adapter's draft its latent).
  enum class DwdOut { kAuto, kLatent, kPixels };
  DwdOut      _dwd_out = DwdOut::kAuto;
  std::string _h3_warm_key;
  bool        _h3_may_keep = false;
  // Kept warm now, if there was room: the DiT then is the manager's.
  bool keep_h3_warm_();
  // The DiT and its adapters let go after a denoise finished or stopped --
  // kept warm where the box has room, their phase claims'
  // release reported; the preview's TAE with them.
  void release_h3_denoiser_(LatentPreviewer::Scope* scope);
  // The same for a plugin family's generator.
  void release_plugin_gen_(LatentPreviewer::Scope* scope);
  // What a RANK holds (`tensor_parallel`; 0 when not split), as the
  // transformer books it (tp_held_bytes): at the int8 tier this stage
  // loads with, the bake's tables for four rows a step of the most steps
  // the clip can run (its adapters' grids and contracts included). With
  // `hold_w4`, a w4 pack's shares in the int8 layout (Config::
  // i8_hold_w4), else as their pack -- the load asks both to weigh the
  // layout's growth on this rank's share. Every block kept; `floor`, the
  // rank streaming at the least (tp_held_bytes).
  std::size_t h3_tp_held_bytes_(const std::string& dit,
                                bool hold_w4 = false,
                                std::size_t* floor = nullptr) const;
  // A rank's share against `c`'s widths -- inactive when not split --
  // for its adapters' cut (lora_footprint).
  genai::TpShare h3_tp_share_(
      const genai::MetalMiniMaxH3Transformer::Config& c) const;
  // The directory the hold is filed under: the one this stage declares to
  // the planner, so the next launch claiming it keeps the hold.
  const std::string& h3_warm_dir_() const
  {
    return _dit_dir_declared_.empty() ? _h3_dit_dir_ : _dit_dir_declared_;
  }
  genai::MetalMiniMaxH3Transformer::Config _h3_cfg;

  // A family contributed by a PLUGIN, from genai::VideoModelRegistry.
  // Consulted BEFORE the two built-in families, the way
  // LoadedLanguageModel consults ModelExecRegistry before its built-in
  // arch dispatch -- so an out-of-tree checkpoint resolves to its own
  // family and the built-in path is not touched. Null on every graph
  // that runs a built-in checkpoint, which is the common case.
  //
  // `_plugin_family` is process-wide and borrowed (the registry owns it
  // and outlives every stage); `_plugin_gen` is THIS stage's resident
  // checkpoint. A family owns its whole denoise loop, so there is
  // nothing here that mirrors _wan_params / _h3_params: the model-config
  // beat goes down unread in the request. See video-model-registry.h.
  genai::VideoModelFamily*              _plugin_family = nullptr;
  std::unique_ptr<genai::VideoGenerator> _plugin_gen;
  // Corrects this stage's plan holding from _plugin_gen->resident_bytes(),
  // after load and after every clip; `when` is for the log line. The
  // floor it fixed at load (0 until then), and the preload it last
  // revised the plan to, so a clip that moved nothing does not replan.
  void correct_plugin_holding_(const char* when);
  std::size_t _plugin_load_floor_ = 0;
  // ...and per source, for a generator that answers each one
  // (genai::VideoHeldBySource): its load floor and last revised preload.
  std::map<std::string, std::size_t> _plugin_source_floor_;
  std::map<std::string, std::size_t> _plugin_source_revised_;
  // The int8 layout's growth a PRELOADED H3 holds beside its files when
  // its w4 projections' layout is held (Config::i8_hold_w4); 0 when it
  // converts per projection or streams. Set at load, read by
  // declare_memory().
  std::size_t _h3_i8_hold_growth_ = 0;
  // A RANK's (`tensor_parallel`) growth when it holds them: its share's
  // (h3_tp_held_bytes_ with the layout and without), beside the share.
  // Apart from the unsplit figure, so neither reads the other's at a
  // later launch's plan. Set at load, read by declare_resources() and
  // declare_memory().
  std::size_t _h3_tp_hold_growth_ = 0;
  // The STREAMED H3 DiT's holding as residency grows it, corrected in
  // both ledgers after every clip (correct_h3_holding_): the set sees only
  // the cached trunk, and the promoted blocks are the model's own buffers.
  std::string _h3_dit_dir_;
  std::size_t _h3_load_floor_ = 0;
  std::size_t _h3_revised_ = 0;
  void correct_h3_holding_();
  std::size_t _plugin_revised_    = 0;
  // The plugin branch of process(), mirroring run_h3_: builds the
  // request from the beats already read and publishes what came back.
  // False means the family warned and produced nothing.
  bool run_plugin_family_(RuntimeContext& ctx,
                          const void* cond, int cond_rows, int cond_dim,
                          const FlexData* cond_sideband,
                          const void* neg, int neg_rows,
                          const class TensorBeatPayload* ref,
                          const class TensorBeatPayload* ref_last,
                          const class TensorBeatPayload* ref_video_rows,
                          const class TensorBeatPayload* ref_audio_rows,
                          const class TensorBeatPayload* audio_cond,
                          genai::VideoGenResult* out,
                          const class TensorListPayload* refs = nullptr);
  // What the models DB said about `_hf_dir`. Held because the DIRECTORY
  // cannot always answer which model a reference meant -- see
  // ResolvedModel.
  ResolvedModel _resolved;
  bool _have_cfg    = false;
  bool _two_experts = false;
  // Said ONCE: a keyframe anchor wired alongside references. A
  // continuous graph makes one clip per beat, and the wiring cannot
  // change between them, so repeating it per request would bury every
  // other line.
  bool _kf_on_ref2va_said = false;
  // Said ONCE, for the same reason: references running on the FL2VA
  // partition (upstream's Ref2VA-like mode), and a non-image reference
  // inside one.
  bool _ref2va_like_said = false;
  bool _ref2va_like_media_said = false;
  // Said ONCE: a prompt-only Ref2VA request (an explicitly empty list).
  bool _ref2va_prompt_only_said = false;
  // Said-once guard for the memory-gate arithmetic (allowance, supply,
  // margin). A denoise consults the gate on every block, and the figures
  // are a property of the box rather than of the forward.
  bool _swap_room_said = false;
  std::string _root;

  // Load expert `which`, dropping whichever is resident first. The drop
  // has to happen BEFORE the load, not after: 2 x 28 GB does not fit on
  // any machine this runs on, so an overlap is not a peak, it is an OOM.
  bool ensure_expert_(int which);
  // Adopt `aligned` as the frame count, reporting the change when there
  // is one. The family's own rule computes the value (MetalWanVae::
  // align_num_frames / minimax_h3::align_num_frames); this only records
  // it, so the two callers cannot differ on how it is announced.
  // Geometry as the family will actually produce it -- config rounded up
  // to the model's latent constraints. The arena estimate must use these
  // or it describes a clip nobody will make; see the definition.
  bool planned_geometry_(const std::string& root, int* out_w, int* out_h,
                         int* out_frames) const;
  void align_frames_(int aligned);
  // Round the frame size up to the resident family's tiling grid.
  void align_size_(int gh, int gw);
  void resolve_config_();

  // Stamp the generating model onto an output beat's sideband, video
  // and audio alike. The chain generate-video -> vae-decode ->
  // rgb-to-video -> save-video (and its audio twin) carries it through
  // to the container, so a saved clip records what produced it. Merges
  // into any sideband already there.
  void tag_model_(TensorBeat& tb) const;

  // "fl2va" / "ref2va" / empty. The two partitions are one architecture
  // and two TASKS, and nothing in the weights distinguishes them, so
  // this is read from the packaging -- see
  // MetalMiniMaxH3Transformer::partition_of.
  std::string _h3_partition;
  // A PRUNED DiT's released timestep MLP: `root`'s own DiT for the
  // partition, when it carries one (Config::time_mlp_dir); "" else.
  std::string h3_time_mlp_dir_(
      const std::string& root, const std::string& partition,
      const genai::MetalMiniMaxH3Transformer::Config& dit) const;

  // The per-row modality tags a KEYFRAME presentation's conditioning
  // carries (diffusion-conditioner showed Qwen3-VL the keyframes, whose
  // vision rows MiniMax-H3 tags video), read per beat; empty for a
  // prompt alone, which is text throughout.
  std::vector<int> _h3_cond_tags;

  // The `ref2va` conditioning that arrives beside the prompt embeds,
  // from a `video-ref-encoder`. It is one request split over three
  // beats: the geometry and the per-row modality tags ride on the
  // conditioning's sideband, the latent rows on their own ports (they
  // are megabytes, and every reference is encoded at a resolution of
  // its own, so rows are the only shape they share).
  struct H3References {
    // The sideband carried a `references` ARRAY -- which an empty one
    // does too. That is Ref2VA's prompt-only form, and it is what tells
    // a video-ref-encoder that was asked for no references apart from a
    // conditioning that never came from one.
    bool said = false;
    std::vector<genai::minimax_h3::Reference> refs;
    // Borrowed from the beats, which outlive the forward.
    const float* video_rows   = nullptr;
    int          n_video_rows = 0;
    const float* audio_rows   = nullptr;
    int          n_audio_rows = 0;
    // MiniMax-H3's per-row modality tag for the conditioning rows: text
    // is 1, but a vision block's rows are tagged 0 (video). The DiT
    // reads this, so it cannot be assumed uniform the way a text-only
    // prompt's can.
    std::vector<int> text_tags;
    // Per reference, the posterior's draws off the request's generator
    // (cond_sideband::kPosteriorDraws), 0 where none was said.
    std::vector<std::int64_t> posterior_draws;
    // CODEC PRUNING (cond_sideband::kRowKeep / kTextRowKeep): per
    // reference a byte per DiT video row of its geometry, and a byte per
    // row of `text_tags`; empty, every row. The rows were cut upstream;
    // the layout is built full and cut the same way.
    std::vector<std::vector<std::uint8_t>> row_keep;
    std::vector<std::uint8_t>              text_keep;
    bool pruned() const {
      if (!text_keep.empty()) { return true; }
      for (const auto& k : row_keep) {
        if (!k.empty()) { return true; }
      }
      return false;
    }
  };
  // The minimax-h3 branch of process(): builds the packed layout, runs
  // genai::denoise, and unpatchifies both modalities back to latents.
  // Returns false when it warned and produced nothing.
  // `cond` is the conditioning tensor's raw bf16 rows. Kept as plain
  // types so this header does not have to see the beat payloads.
  // `cond` is the conditioning tensor's raw bf16 rows. `ref` is the
  // OPTIONAL keyframe anchor latent from vae-encode, already whitened,
  // as f32 [z, ref_frames, lh, lw] -- one latent frame per anchor, so
  // 1 = first only and 2 = first AND last.
  // Whether this forward's scratch fits, parking LRU weights if not.
  // False => refuse the forward; see the note on its definition for why
  // refusing beats proceeding on a 16 GB box.
  // The idle-unload decision, made after the load so it can use the
  // streaming verdict. See the note on its definition.
  void resolve_unload_policy_h3_(bool tight);
  // A RANK of a split DiT (`tensor_parallel`): the channel for ONE
  // generation, from the transport the config names (tensor-parallel.h:
  // opened as a clip's denoise starts, let go when it ends). Null, with
  // `err`, when there is no such transport or it refuses (or throws).
  std::shared_ptr<genai::TpChannel> open_tp_channel_(std::string* err);
  // ...for `share` (a registered family's rank).
  std::shared_ptr<genai::TpChannel>
  open_tp_channel_(const genai::TpShare& share, std::string* err);
  // `L` and the PATCH grid are here because the VDN branch's scratch is
  // sized by the video geometry rather than by the packed sequence, and
  // it is the half of the forward's memory that used to go unplanned.
  bool preflight_h3_scratch_(int seq, int text_rows,
                             const genai::minimax_h3::PackedLayout& L,
                             int grid_h,
                             int grid_w,
                             std::size_t pageable = 0,
                             bool control = false);
  // `r2v` is the `ref2va` request when there is one; null is the
  // `t2va` / `fl2va` path, where `ref` carries the keyframe anchors
  // instead. The two are mutually exclusive by construction -- they are
  // different checkpoints.
  // Read a `ref2va` plan off the conditioning beat's sideband and pair
  // it with the two reference-row beats. Leaves `out->said` false (and
  // returns true) when the conditioning carries no `references` at all
  // -- that is a `t2va` / `fl2va` request, not a malformed one. An
  // EMPTY array sets `said` with no refs: the prompt-only form. False
  // only on a plan that IS present and does not add up, after warning.
  bool parse_h3_references_(const FlexData& sideband,
                            const class TensorBeatPayload* video_rows,
                            const class TensorBeatPayload* audio_rows,
                            H3References* out) const;

  // A REFINE request (iport11, Open-H3-Regenerate-2K): the clip to put
  // back to `sigmas[0]` and denoise again, [z, T, lh, lw] whitened, the
  // frame count its latents stand for, the soundtrack it is conditioned
  // on (encoded silence, held clean) and the sigmas as run.
  struct H3Refine {
    const float* latent = nullptr;
    int lt = 0, lh = 0, lw = 0;
    int frames = 0;                  // aligned pixel frames (17n + 5)
    std::vector<float>  audio_rows;  // [2 * alat, 32], DiT space
    std::vector<double> sigmas;
    // A SECOND PASS -- a two-stage adapter's second stage (DWD
    // UltraFrame), or any refine handed its draft's soundtrack: the keyframe
    // anchors are kept, and `audio_rows` is the draft's soundtrack,
    // re-noised to the audio's first sigma and STEPPED (else the silence
    // the refine is held at).
    bool two_stage = false;
    bool audio_stepped = false;
    // Under a one-stage adapter's contract (Pika H3 Flex, AnyFlow 2.0):
    // whether `sigmas` are its grid's last or the caller's.
    genai::DenoiseRequest::RefineContract contract =
        genai::DenoiseRequest::RefineContract::kRefused;
    // Its place in the two stages' one schedule
    // (DenoiseRequest::schedule_step0 / schedule_steps): the draft's
    // steps before it, and both stages'. 0: a refine of its own.
    int step0 = 0;
    int schedule_steps = 0;
    // A per-frame DENOISE STRENGTH (iport 21), one a latent frame of the
    // refine's (DenoiseRequest::frame_strength); empty: none.
    std::vector<float> frame_strength;
  };
  // A GUIDE (iport12 / iport13): latent frames and their soundtrack,
  // pinned from pixel frame `frame` of the clip (minimax_h3::Guide).
  // Borrowed from the beats. `video` f32 [z, frames, lh, lw]; `audio`
  // f32 [2, channels, audio_stride] of which the first `audio_latents`
  // are read -- the beat cut where the generated soundtrack ends.
  struct H3Guide {
    int frame = 0;
    const float* video = nullptr;
    int frames = 0;
    const float* audio = nullptr;
    int audio_latents = 0;
    int audio_stride  = 0;
  };
  // A PIN (iport 18): one picture's latent frame, f32 [z, lh, lw],
  // pinned at pixel frame `frame` of the clip for the first `steps`
  // steps (0: all of them). Borrowed from the beat's list.
  struct H3Pin {
    int frame = 0;
    int steps = 0;
    const float* video = nullptr;
  };
  // This clip's pins and soundtrack, read by process() for run_h3_.
  std::vector<H3Pin> _h3_pins_now;
  std::vector<TensorBeatPayload> _h3_pin_items;
  std::vector<float> _h3_soundtrack;   // DiT rows; empty: generated
  bool _silent_said = false;           // `audio: silent` said once
  bool _pins_ignored_said = false;
  bool _soundtrack_ignored_said = false;
  bool _pins_absent_said = false;       // wired, its source brought none
  bool _soundtrack_absent_said = false;
  // Read the pins' list against this clip's latent grid, `pin_frames`
  // and `pin_steps`. False, having said why, when a pin does not fit: a
  // clip asked to pass through a picture is not made without it.
  bool parse_h3_pins_(const BeatPayloadIntf* list, int lh, int lw,
                      int frames);
  // The soundtrack latent [2, channels, m] as this clip's `alat` rows:
  // cut to it, and a shorter one carried on with an encoded silence.
  bool h3_soundtrack_rows_(const class TensorBeatPayload* t, int alat,
                           int frames);
  // Read the guide beats against this clip: `frame` resolved (negative
  // from the end), the latent's geometry checked, the audio cut to the
  // soundtrack. False when there is no usable guide, after warning for
  // one that is malformed.
  bool parse_h3_guide_(const class TensorBeatPayload* video,
                       const class TensorBeatPayload* audio,
                       H3Guide* out);
  // `ref_last_only`: `ref` holds a LAST-frame anchor alone (l2va).
  bool run_h3_(const void* cond, int text_rows, const float* ref,
               int ref_frames, bool ref_last_only, const H3References* r2v,
               std::vector<float>* video_out, std::vector<int>* video_shape,
               std::vector<float>* audio_out, std::vector<int>* audio_shape,
               const H3Refine* refine = nullptr,
               const H3Guide* guide = nullptr,
               const class TensorBeatPayload* control = nullptr,
               const class TensorBeatPayload* inpaint = nullptr);
  // A ControlNet's condition rows for this clip ([lt, lh, lw] latent
  // grid): f32 [n, cols], n the clip's video rows, in `*rows`. A clip of
  // other length repeats its last latent frame or is cut. False, having
  // said why, when the beats do not fit the clip.
  bool h3_control_rows_(const class TensorBeatPayload* control,
                        const class TensorBeatPayload* inpaint, int lt,
                        int lh, int lw, std::vector<float>* rows,
                        int* cols);
  bool _guide_ignored_said = false;
  // A keyframe wired on MiniMax-H3-Image (one picture), said once.
  bool _h3i_kf_said = false;
  // The soundtrack a refine is conditioned on: `frames` frames of
  // silence at `fps` through the checkpoint's audio VAE (its posterior
  // mean), whitened into DiT rows -- what the release's encode_silence
  // makes. Cached per length; the VAE is loaded for it and let go.
  bool h3_silence_rows_(int frames, double fps, std::vector<float>* rows,
                        int* alat);
  bool _refine_ref2va_said = false, _refine_audio_said = false;
  bool _refine_in_context_said = false;
  bool _refine_two_stage_audio_said = false;
  std::vector<float> _h3_silence;
  int    _h3_silence_frames = 0;
  double _h3_silence_fps    = 0.0;
  int    _h3_silence_alat   = 0;

  // TaoMate-H3's streaming method (generative-models/minimax-h3/
  // minimax-h3-taomate.h): the base model's soundtrack, then the
  // adapter's video in chunks against a clean-K/V cache, in whole
  // 5-second requests. The same outputs as run_h3_.
  bool run_h3_taomate_(const void* cond, int text_rows, int slot,
                       std::vector<float>* video_out,
                       std::vector<int>* video_shape,
                       std::vector<float>* audio_out,
                       std::vector<int>* audio_shape);
  // The slot to run TaoMate with this beat, from the config's `taomate`
  // key and the slot found at load; -1 for the ordinary denoise.
  int taomate_slot_() const;

  // The live-preview renderer (oport2). Built on the first model_config
  // latch and kept, so its TAE survives from clip to clip; its keys are
  // read from the same beat as the family's own.
  std::unique_ptr<LatentPreviewer> _preview;
  // Said once: a plugin family handed back a preview_x0 of the wrong
  // shape. Per clip it would bury everything else.
  bool _preview_shape_said = false;
  // The TAE the folded model_config names, for the plan: its weights and
  // its decode scratch, booked like every other model this stage holds.
  std::vector<ResourceClaim> preview_claims_(int w, int h,
                                             int frames) const;

  model_memory::UnloadPolicy _unload_cfg = model_memory::UnloadPolicy::kAuto;
  // What decide_resources() named in its phase claim. Mutable because
  // that method is const by the Stage contract and this is a note to
  // self, not state the plan reads back.
  mutable std::string _dit_dir_declared_;
  // The adapter files decide_resources() phased with it.
  mutable std::vector<std::string> _lora_files_declared_;
  // ...and the ControlNet's file.
  mutable std::string _ctl_file_declared_;
  bool _unload_idle     = false;
  bool _unload_resolved = false;
#endif
};

}  // namespace vpipe

#endif
