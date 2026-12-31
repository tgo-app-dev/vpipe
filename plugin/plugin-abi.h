#ifndef VPIPE_PLUGIN_ABI_H
#define VPIPE_PLUGIN_ABI_H

// The vpipe plugin ABI: the stable, C-linkage contract every plugin
// .dylib must satisfy. A plugin is a C++ shared library that links the
// host libvpipe (so it observes the same registry singletons + RTTI) and
// exports the `extern "C"` entry points below. All the rich registration
// happens in C++ via VpipePluginContext (plugin-context.h); this header
// is deliberately C-clean so the version/discovery handshake never
// depends on C++ ABI details.
//
// See docs/PLUGINS.md, "Versioning", for the author-facing rules.
//
// ---- the version ----------------------------------------------------------
//
// ONE INTEGER, plus FEATURE FLAGS for what is added in between.
//
//   * The integer (VPIPE_PLUGIN_ABI_VERSION) changes for any change that an
//     already-built plugin could observe: a field in a struct the plugin
//     allocates, reads or is handed; a virtual in an interface it
//     implements or calls; the signature of an exported function; the
//     meaning of a contracted kernel. What that covers is the STABLE
//     SURFACE -- the installed SDK headers, exported with VPIPE_API --
//     and the layout and symbol snapshots under abi/ are what enforce
//     it: a change to the surface fails the build until the snapshot
//     is regenerated, which is where the number is decided. It no
//     longer rests on someone remembering; it did not, repeatedly.
//
//   * A FEATURE is an addition that breaks nothing already built: a new
//     function, a new registry, a new interface a plugin may opt into, a
//     new command or kernel in a contract. It is a string ("name/rev"),
//     listed by the host (vpipe::host_features()) and queried by a plugin
//     (VpipePluginContext::has_feature). A plugin that cannot run without
//     one names it in VpipePluginInfo::required_features, and a host without it
//     refuses the plugin at load, by name, instead of letting it fail on
//     a missing symbol later.
//
//   * THE SUPPORT WINDOW is the last TWO versions: a host at N loads
//     plugins built for N and N-1 (VPIPE_PLUGIN_ABI_OLDEST). Keeping N-1
//     working is the host's job -- the old layouts and entry points stay,
//     or are translated -- so a version change is rare, batched, and
//     never casual. Eight is the first version under this scheme, so
//     there is no seven to keep: its OLDEST is eight.
//
// The version is read from the FILE before the plugin is loaded (the
// `vpipe_plugin_abi` data symbol, see VPIPE_PLUGIN_DEFINE), so a plugin
// outside the window is refused without running any of its code -- and
// with a message that names both versions, not a missing-symbol error.
// Anything a plugin registers while it loads (a TypedStage registers its
// factory from a static initialiser) is held back until the handshake
// passes, and withdrawn if it does not.

#include <stddef.h>
#include <stdint.h>

// The ABI this SDK builds plugins for, and the oldest one a host built
// from it still loads.
#define VPIPE_PLUGIN_ABI_VERSION 8u
#define VPIPE_PLUGIN_ABI_OLDEST  8u

// Layout version of VpipePluginInfo, so the struct grows additively.
//   1  name, version, vendor, license, description
//   2  + required_features
#define VPIPE_PLUGIN_INFO_SCHEMA 2u

// ---- features -------------------------------------------------------------
//
// The features ABI 8 ships with. A later host may add more; it never
// withdraws one while the ABI that introduced it is inside its window.
//   stage-commands   docs/STAGE-COMMANDS.md
//   kernel-contract  apple-silicon/metal-compute/kernel-contract.h
//   named-outputs    generative-models/gen-input.h's input/output seams
//   family-profiles  VpipePluginContext::register_family_profile
//   accel-bag        generative-models/shared/accel-settings.h
#define VPIPE_FEATURE_STAGE_COMMANDS  "stage-commands/1"
#define VPIPE_FEATURE_KERNEL_CONTRACT "kernel-contract/1"
#define VPIPE_FEATURE_NAMED_OUTPUTS   "named-outputs/1"
#define VPIPE_FEATURE_FAMILY_PROFILES "family-profiles/1"
#define VPIPE_FEATURE_ACCEL_BAG       "accel-bag/1"

// Added since, inside ABI 8:
//   kernel-contract/2  the contract's revision-2 entries (the f16
//                      libraries' GEMM / attention / norm kernels and
//                      the accumulate GEMM twin); revision 1 is kept
//   content-screen     generative-models/content-screen.h: a family's
//                      content screen, run by diffusion-conditioner
//   video-turn         generative-models/video-turn.h: a vision-language
//                      model a stage drives -- frames, a timed video turn
//   perf-flops         common/perf-flops.h: the achieved-FLOP/s meter a
//                      family credits (generative-models/shared/
//                      dit-flops.h does it on the GPU's clock). WEAKLY
//                      imported: a plugin using it still loads on a
//                      host without it -- never list it as required
//   ane-adapters       generative-models/shared/ane-tier.h: the ANE tier
//                      stages up to ane::kMaxAdapters (8) adapters a
//                      projection, lora0 .. lora7; a host without it
//                      takes lora0 and lora1 and refuses the rest
//   kernel-tuning      interfaces/session-services-intf.h: the session's
//                      KernelTuningCache, the answers kernel tuners
//                      measured kept for the session, found by service
//                      id -- null on a host without it, so never list
//                      it as required (the toolkit's tuners ask for it)
//   model-sources      stages/model-source.h installed, WEAK imports in
//                      a plugin (model_sources_available()): the names
//                      and labels of the sources model-fetch reads from,
//                      a mirror's renames and absences -- a family's rows
//                      added by register_mirror_repos
//   tensor-parallel    generative-models/tensor-parallel.h installed,
//                      WEAK imports in a plugin (tp_transports_available()):
//                      register_tp_transport, a plugin's transport carrying
//                      a split DiT's partial sums between ranks (generate-
//                      video's `tensor_parallel`)
//   tensor-parallel-decode  vae-decode's `tensor_parallel`: a MiniMax H3
//                      clip's decode split between the same ranks, each
//                      its share of the units, the parts exchanged
//                      through the same transport (a channel of its own,
//                      tp_extra::kChannel) and added on rank 0; and a
//                      rank's band floor, tp_extra::kMinBandRows
//   tensor-parallel-flux3  generate-image's `tensor_parallel`: FLUX.3's
//                      DiT split between ranks through the same transport,
//                      one partial a block
//   tensor-parallel-qwen-image-21  the same for Qwen-Image-2.1's DiT, two
//                      partials a block, its int8 tiers within a share
//   tensor-parallel-flux3/2, tensor-parallel-qwen-image-21/2  a rank of
//                      either reads `min_band_rows` (tp_extra::
//                      kMinBandRows): given, its blocks' rows are cut
//                      into bands, each band's partials exchanged under
//                      the next band's work; unsaid, /1's whole blocks. A
//                      host states the floor alike to every rank, and
//                      only to a peer listing /2
//   tensor-parallel-krea2  generate-image's `tensor_parallel` for Krea-2's
//                      DiT: two partials a block, a share whole kv groups,
//                      its int8 tiers within a share, and `min_band_rows`
//                      read from the start (banded as the /2s above)
//   tensor-parallel-moss-image  generate-image's `tensor_parallel` for
//                      MOSS-Image's DiT: two partials a main block, its
//                      int8 tiers within a share, its text blocks whole;
//                      `min_band_rows` read from this first version
//   tensor-parallel-z-image  generate-image's `tensor_parallel` for
//                      Z-Image's DiT: every block (the refiners' too) a
//                      rank's share, two partials a block, each completed
//                      before its sandwich post-norm; banded where the
//                      share carries `min_band_rows`, from the first
//   tensor-parallel-fibo2  the same for Fibo 2.0's DiT (its block is
//                      Z-Image's), an injection block's cross-attention
//                      cut by the same heads: a third partial there
//   tensor-parallel-prompt-bands  a MiniMax H3 rank reads `prompt_bands`
//                      (tp_extra::kPromptBands): given, a prompt longer
//                      than its band is banded -- its blocks and its text
//                      refiner, each band's partials exchanged; unsaid,
//                      such a prompt runs every block whole. A host
//                      states it alike to every rank, and only to a peer
//                      listing this
#define VPIPE_FEATURE_KERNEL_CONTRACT_2 "kernel-contract/2"
#define VPIPE_FEATURE_CONTENT_SCREEN    "content-screen/1"
#define VPIPE_FEATURE_VIDEO_TURN        "video-turn/1"
#define VPIPE_FEATURE_PERF_FLOPS        "perf-flops/1"
// CommandStream::on_completion_timed / open_buffer (weak imports outside
// libvpipe): a command buffer's GPU times and which buffer is open -- the
// FLOP/s meter's per-buffer credits (generative-models/shared/dit-flops.h).
#define VPIPE_FEATURE_COMMAND_STREAM_BUFFERS "command-stream-buffers/1"
#define VPIPE_FEATURE_ANE_ADAPTERS      "ane-adapters/1"
#define VPIPE_FEATURE_KERNEL_TUNING     "kernel-tuning/1"
#define VPIPE_FEATURE_MODEL_SOURCES     "model-sources/1"
#define VPIPE_FEATURE_TENSOR_PARALLEL   "tensor-parallel/1"
#define VPIPE_FEATURE_TENSOR_PARALLEL_DECODE "tensor-parallel-decode/1"
#define VPIPE_FEATURE_TENSOR_PARALLEL_FLUX3 "tensor-parallel-flux3/1"
#define VPIPE_FEATURE_TENSOR_PARALLEL_QI21 "tensor-parallel-qwen-image-21/1"
#define VPIPE_FEATURE_TENSOR_PARALLEL_FLUX3_2 "tensor-parallel-flux3/2"
#define VPIPE_FEATURE_TENSOR_PARALLEL_QI21_2 \
  "tensor-parallel-qwen-image-21/2"
#define VPIPE_FEATURE_TENSOR_PARALLEL_KREA2 "tensor-parallel-krea2/1"
#define VPIPE_FEATURE_TENSOR_PARALLEL_MOSS_IMAGE \
  "tensor-parallel-moss-image/1"
// A MiniMax H3 rank takes the ANE tier (generate-video's ane_ffn /
// ane_qkv / ane_int8 beside tensor_parallel): its modules its share's.
#define VPIPE_FEATURE_TENSOR_PARALLEL_ANE "tensor-parallel-ane/1"
#define VPIPE_FEATURE_TENSOR_PARALLEL_Z_IMAGE "tensor-parallel-z-image/1"
#define VPIPE_FEATURE_TENSOR_PARALLEL_FIBO2 "tensor-parallel-fibo2/1"
#define VPIPE_FEATURE_TENSOR_PARALLEL_PROMPT_BANDS \
  "tensor-parallel-prompt-bands/1"
// A MiniMax H3 rank binds TaoMate-H3's adapter as a plain LoRA (the
// clip's `taomate: off`) at its share's widths; its streaming is still
// refused on a rank, a clip at a time.
#define VPIPE_FEATURE_TENSOR_PARALLEL_TAOMATE_LORA \
  "tensor-parallel-taomate-lora/1"
// A MiniMax H3 rank binds pi-H3's adapters -- their whole-tensor
// overwrites cut to the share as the weights they replace -- over a
// pruned DiT in bf16, or in ComfyUI's int8 ConvRot on the int8 Per Token
// tier (its codes cut on the rotation's group edges). A peer listing
// only this may refuse that int8 file off the Per Token tiers; one
// listing tensor-parallel-dwd-ultraframe/1 cuts it on any tier.
#define VPIPE_FEATURE_TENSOR_PARALLEL_PI_H3 "tensor-parallel-pi-h3/1"
// train-lora's `tensor_parallel`: a MiniMax H3 LoRA trained split across
// hosts -- each a rank of the DiT, rank 0 handing the others its encoded
// dataset and settings, the adapter saved whole by rank 0.
#define VPIPE_FEATURE_TENSOR_PARALLEL_TRAIN "tensor-parallel-train/1"
// train-lora's `data_parallel`: a LoRA of any family trained with each
// step's samples shared between hosts, each holding the whole model, the
// gradients summed every step.
#define VPIPE_FEATURE_DATA_PARALLEL_TRAIN "data-parallel-train/1"
// train-lora's `tensor_parallel` for the picture models: Qwen-Image-2.1's
// trainer on a rank (its share's projections, three partial sums a
// block) and MiniMax-H3-Image's DiT (the H3 trainer, its step heads whole
// on each rank).
#define VPIPE_FEATURE_TENSOR_PARALLEL_TRAIN_IMAGES \
  "tensor-parallel-train-images/1"
// generative-models/far-memory.h: another machine's memory lent through a
// plugin's transport -- a Mixture of Experts' expert cache's far tier
// (text-chat's `far_memory`).
#define VPIPE_FEATURE_FAR_MEMORY "far-memory/1"
// generate-video's `tensor_parallel` for MAGI-2-preview's preview DiT,
// as an earlier build cut it: a share's feed-forward rows EXPERTS of each
// MoE head's. RETIRED: no host lists it now (a rank cuts by MoE head,
// below), so a host asking it finds no peer to split with -- and a share
// cut one way is refused by name by a rank of the other.
#define VPIPE_FEATURE_TENSOR_PARALLEL_MAGI2 "tensor-parallel-magi2/1"
// generate-video's `tensor_parallel` for MAGI-2-preview's preview DiT and
// MAGI-2's (the base model's): a share's heads its query heads, its
// feed-forward MoE HEADS (n_ffn the DiT's MoE heads), each held with
// every one of its experts -- its rows of split_linear, its router and
// its columns of merge_linear -- the shared, modality and mm MLPs cut at
// the same fraction; two partial sums a layer. A host states a rank only
// to a peer listing this.
#define VPIPE_FEATURE_TENSOR_PARALLEL_MAGI2_MOE_HEADS \
  "tensor-parallel-magi2-moe-heads/1"
// ...a rank of a MODEL-QUANTIZE PACK of it (an 8- or 4-bit compressed
// copy): its projections widened and cut to the share, its experts its
// MoE heads' parts. A pack's rank is stated only to a peer listing this.
#define VPIPE_FEATURE_TENSOR_PARALLEL_MAGI2_PACKS \
  "tensor-parallel-magi2-packs/1"
// A MAGI-2 rank reads `checkpoint_id` (tp_extra::kCheckpointId): given,
// each generation's first exchange is its checkpoint's identity, and
// ranks of different checkpoints fail by name. A host states it alike to
// every rank, and only to a peer listing this.
#define VPIPE_FEATURE_TENSOR_PARALLEL_CHECKPOINT_ID \
  "tensor-parallel-checkpoint-id/1"
// generate-video's `tensor_parallel` over HyperFlow H3 Flash's DiT: its
// low-rank projections' pairs cut to the share as an adapter's factors
// are (q|k|v's and fc1's ups by rows, the out projection's and fc2's
// downs by columns), on its own two-time embedding or pi-H3's stock
// curve. A Flash rank is stated only to a peer listing this.
#define VPIPE_FEATURE_TENSOR_PARALLEL_FLASH "tensor-parallel-flash/1"
// vidu-s3-generate's `tensor_parallel`: Vidu S3's backbone (Pro's MoE in
// whole quarters of its heads, the release's own ranks; Mini's at any
// head) and its refiner split by heads, every partial sum exchanged
// before its gated residual, one channel a clip carrying both models'
// exchanges in turn. A host states a rank only to a peer listing this.
#define VPIPE_FEATURE_TENSOR_PARALLEL_VIDU_S3 "tensor-parallel-vidu-s3/1"
// generate-image's `tensor_parallel` over Ideogram 4.6's DiT: every
// block cut by heads and feed-forward rows, each sandwich-normed
// sublayer's partial completed by the others' sum before its post-norm
// (two exchanges a block, banded under `min_band_rows`); the modulation
// and the model-level linears whole on every rank, a runtime LoRA's
// factors cut as the weights. A host states a rank only to a peer
// listing this.
#define VPIPE_FEATURE_TENSOR_PARALLEL_IDEOGRAM46 \
  "tensor-parallel-ideogram46/1"
// A schedule AS RUN where a graph gives one: scheduler-select's `sigmas`
// (the flow models' grid, any type), minimax-h3-model-config's
// `audio_sigmas` beside its `sigmas` -- each a list falling from at most
// 1 to exactly 0, one without the 0 refused (generative-models/
// sigmas-as-run.h). An older libvpipe ignores both keys, so a host
// splitting a MiniMax H3 clip states either -- `audio_sigmas`, or a
// scheduler-select `sigmas` on its scheduler port -- to its ranks only
// where every peer lists this: a rank without it would run another grid
// beside the others' (another count puts the exchanges out of step; the
// same count, other timesteps, failing nowhere).
#define VPIPE_FEATURE_SIGMAS_AS_RUN "sigmas-as-run/1"
// MiniMax-H3's parts from folders of their own: `text_encoder_dir`,
// `video_vae_dir` and `audio_vae_dir` on every stage that reads one of
// them from the model root (diffusion-conditioner, video-ref-encoder,
// vae-encode, vae-decode, audio-vae-encode, audio-vae-decode,
// generate-video). Unset, the root's, as ever. An older libvpipe does
// not read the keys and takes every part from the root, so an
// application that keeps the parts apart names them only where this is
// listed.
#define VPIPE_FEATURE_MINIMAX_H3_PARTS "minimax-h3-parts/1"
// Depth Anything 3's single-picture models in depth-estimate: DA3MONO and
// DA3METRIC (the DPT head; oport 5 `sky`, their sky set to far, no
// confidence), and a GIVEN focal length (`f_px`, or EXIF) as a picture's
// camera on every DA3 model -- K = [f, 0, W/2; 0, f, H/2] at the identity
// on the cameras port, an any-view model with a camera encoder conditioned
// on it, DA3METRIC's depth in metres. An older libvpipe refuses the mono /
// metric checkpoints at load and ignores f_px on Depth Anything 3 (its
// cameras the model's estimate), so an application relies on either only
// where this is listed.
#define VPIPE_FEATURE_DEPTH_ANYTHING3_PICTURE \
  "depth-anything3-picture/1"
// MAGI-2's base model on a DiT GIVEN APART: the model config's `dit_dir`
// (magi2-model-config's, or generate-video's own folded into it) -- a
// .safetensors file or a folder of shards, a models-DB key too -- read in
// place of the root's shards, the root's audio_latent_stats and parts
// kept; claimed, planned, split (tensor-parallel-magi2-moe-heads/1) and
// identified (tensor-parallel-checkpoint-id/1) off the given weights. An
// older libvpipe ignores the key and reads the root's DiT -- or, on a
// frame, finds none -- so an application names a DiT apart only where
// this is listed.
#define VPIPE_FEATURE_MAGI2_DIT_DIR "magi2-dit-dir/1"
// MAGI-2 DiTs as ComfyUI and ModelOpt save them: every name under
// `model.diffusion_model.` (single files and shards), int8_tensorwise
// WITHOUT ConvRot (plain W8A8: a row's scale) beside the ConvRot,
// convrot_w4a4, asym_w4a8_int8 and ComfyUI nvfp4 forms read before, and
// NVFP4 in ModelOpt's spelling (no record, the low nibble first, block
// scales row by row, scale_2 an expert or one) -- trunk projections and
// expert stacks alike. Any other form refused at load by name. An older
// libvpipe refuses these files, so an application offers them only where
// this is listed.
#define VPIPE_FEATURE_MAGI2_COMFY_FORMS "magi2-comfy-forms/1"
// MAGI-2's FRAME: a root holding sand-ai/MAGI-2's README, LICENSE,
// NOTICE, model.safetensors.index.json and audio_latent_stats.safetensors
// and no shards (the catalogue's sand-ai/MAGI-2-frame) reads as the base
// model's root when its DiT is given apart (magi2-dit-dir/1), and is
// refused at load by name when it is not.
#define VPIPE_FEATURE_MAGI2_FRAME "magi2-frame/1"
// MAGI-2's base model with its PARTS GIVEN APART: where each part is when
// it is not beside the checkpoint -- magi2-model-config's
// text_encoder_dir, turbo_vae_dir, ear_vae, wan_vae, refiner_dir (the
// family reads refiner_dir there), magi2-references' wan_vae / ear_vae,
// the conditioner's text_encoder_dir (Qwen3.5-27B), vae-decode's
// video_vae_dir (the turbo decoder), vae-encode's video_vae_dir (the
// Wan2.2 VAE) and audio-vae-decode's audio_vae_dir (the EAR VAE). A part
// named is read from there and never searched for; a path holding none
// is refused by name, never answered from a copy beside the checkpoint.
// An older libvpipe ignores the keys (the magi2-model-config and
// magi2-references ones fail its config as unknown) and searches beside
// the checkpoint only, so an application names parts apart only where
// this is listed.
#define VPIPE_FEATURE_MAGI2_PARTS "magi2-parts/1"
// MiniMax-H3 reads a pruned DiT whose AdaLN curve is ANY width up to 32
// (EverWorld-Omni's 12; Comfy-Org's 8), and its model config takes
// `all_modes_trained` (auto | on | off): a DiT trained for every mode, on
// which keyframes beside references (Compose2VA) default on. An older
// libvpipe refuses a pruned file not 8 wide and ignores the key -- so on
// a split clip a host asks it of every peer, or says
// `keyframes_with_references` outright: a rank defaulting it off packs a
// shorter sequence than one defaulting it on.
#define VPIPE_FEATURE_MINIMAX_H3_EVERWORLD_OMNI "minimax-h3-everworld-omni/1"
// MiniMax-H3's video VAE reads Comfy-Org's int8 ConvRot file (the
// decoder's transformer projections int8 per row, widened per GEMM). An
// older libvpipe refuses it.
#define VPIPE_FEATURE_MINIMAX_H3_INT8_VIDEO_VAE "minimax-h3-int8-video-vae/1"
// MiniMax-H3 Ref2VA with CodecOPSD's codec-pruned references: the
// conditioning beat carries `row_keep` (per reference) and
// `text_row_keep` (gen-input.h cond_sideband), and generate-video packs
// the full layout with the dropped rows left out. An older libvpipe
// ignores both keys and packs every row -- on a split clip every peer
// must list this, or the ranks pack sequences of different lengths.
#define VPIPE_FEATURE_MINIMAX_H3_CODEC_PRUNING "minimax-h3-codec-pruning/1"
// A split MiniMax H3 clip whose share says `codec_pruning: true`
// (tp_extra::kCodecPruning): every rank's first exchange is its pruned
// references' keep masks, and ranks that cut different rows refuse the
// clip. A host states the key only where every peer lists this.
#define VPIPE_FEATURE_TENSOR_PARALLEL_CODEC_PRUNING \
  "tensor-parallel-codec-pruning/1"
// MiniMax-H3's keyframes and guide beside references: generate-video's
// `keyframes_with_references` packs its first / last keyframe anchors and
// its guide after the reference blocks of a request with references. An
// older libvpipe does not read the key and drops them, so an application
// asks for both only where this is listed.
#define VPIPE_FEATURE_MINIMAX_H3_KEYFRAMES_WITH_REFERENCES \
  "minimax-h3-keyframes-with-references/1"
// A MiniMax H3 rank runs DWD UltraFrame, each of its graph's two
// generate-video stages a rank of one share: the adapter's overwrites in
// the pruned DiT's own names cut to the share -- blocks 46-49's int8
// ConvRot held as their share of the codes on the int8 Per Token tiers,
// as bf16 elsewhere -- and ComfyUI's int8 ConvRot base cut on ANY tier
// (its codes widened per GEMM off the Per Token tiers and under the
// ANE's). A host asks a peer for it before handing it such a rank.
#define VPIPE_FEATURE_TENSOR_PARALLEL_DWD_ULTRAFRAME \
  "tensor-parallel-dwd-ultraframe/1"
// MiniMax-H3's ControlNet beside a request's other conditions: a
// `control_latent` / `inpaint_condition` read with keyframes,
// references (FL2VA's or Ref2VA's) or a guide (a continuation through a tail) -- the condition
// covering the whole clip made, the other conditions' rows given their
// frames' control and no hint. An older libvpipe runs such a request
// WITHOUT the condition (said in its log), so an application wires a
// control beside them only where this is listed.
#define VPIPE_FEATURE_MINIMAX_H3_CONTROL_BESIDE_CONDITIONS \
  "minimax-h3-control-beside-conditions/1"
// MiniMax-H3's generate-video takes SEVERAL control clips at once --
// iport 17 `control_latents`, a list beside iport 15's, each at its own
// strength (`controlnet_scales` on the model config) -- each run through
// the ControlNet's blocks in a stream of its own, their hints summed, as
// ComfyUI chains its ControlNets (a depth and a pose). An older libvpipe
// has no iport 17: an application wires one control only without this.
#define VPIPE_FEATURE_MINIMAX_H3_SEVERAL_CONTROLS \
  "minimax-h3-several-controls/1"
// A two-stage MiniMax-H3 adapter's draft (DWD UltraFrame) enlarged in
// PIXEL space: generate-video's `dwd_output` ("pixels": the draft as the
// pixel head's frames), relayvsr-upscale's and kandinsky-image-sr's
// `defer_load` (loaded at the first frame, booked in the condition
// phase), and the model config's `refine_start_sigma` taken by the
// adapter's second stage. An older libvpipe reads none of the three --
// its draft's latent comes out as always, which the released VAE decodes
// with colour fringes -- so an application wires this only where listed.
#define VPIPE_FEATURE_MINIMAX_H3_PIXEL_UPSCALE \
  "minimax-h3-pixel-upscale/1"
// MiniMax-H3's generate-video holds PICTURES PINNED at frames of the clip
// (iport 18 `pin_latents`, `pin_frames`), each for the whole denoise or
// its first steps (`pin_steps`), beside references, keyframes, a guide or
// a control; and a SOUNDTRACK GIVEN (iport 19 `soundtrack_latent`), its
// rows held clean while the picture is made to it. An older libvpipe has
// neither port, so an application wires them only where this is listed.
#define VPIPE_FEATURE_MINIMAX_H3_PINS "minimax-h3-pins/1"
// A MiniMax-H3 refine on ANY adapters (or none) is a SECOND PASS of the
// clip when generate-video's `init_audio_latent` (iport 14) is wired: the
// draft's soundtrack re-noised, denoised again and written, the keyframes,
// pins and references kept -- as a ComfyUI graph's second sampler. An
// older libvpipe reads that port under a two-stage adapter alone: the
// refine holds a silence, drops the keyframes and writes no soundtrack,
// so an application lays such a second pass only where this is listed.
#define VPIPE_FEATURE_MINIMAX_H3_SECOND_PASS "minimax-h3-second-pass/1"
// ...under an adapter or a DiT whose step grid is its own: Pika H3 Flex
// and AnyFlow 2.0 (a one-stage sampling contract), HyperFlow H3 Flash at
// any step count. The second pass runs the LAST `steps` of that grid, as
// the grid is stepped, or the `sigmas` given in its place. An older
// libvpipe fails such a clip after its draft (Pika, AnyFlow) or as it
// loads (Flash, `steps` not 4, 6 or 8).
#define VPIPE_FEATURE_MINIMAX_H3_SECOND_PASS_GRID \
  "minimax-h3-second-pass-grid/1"
// MiniMax-H3's model config takes a VIDEO TOKEN ATTENTION MAP
// (`video_attention_chunks` + `video_attention_guide`, or
// `video_attention_map` + `video_attention_chunk_frames`): which
// generated latent frames attend which, the prompt, soundtrack and every
// conditioning row dense. An older libvpipe ignores the keys and attends
// densely, so an application asks for a map only where this is listed --
// on a split clip only where every peer lists it: a rank without it runs
// its heads dense beside one running them masked, with no error.
#define VPIPE_FEATURE_MINIMAX_H3_VIDEO_ATTENTION \
  "minimax-h3-video-attention/1"
// MiniMax-H3's generate-video takes Spark-Attn (`spark_attn`, `spark_topk`,
// `spark_dense_layers`, `spark_dense_steps`, `spark_min_tokens`,
// `spark_mode`), Sol-Attn's alternative. An older libvpipe ignores the
// keys and runs dense, so an application asks for Spark only where this is
// listed -- on a split clip only where every peer lists it: a rank without
// it runs its heads dense beside a rank running them sparse, with no
// error.
#define VPIPE_FEATURE_MINIMAX_H3_SPARK_ATTN "minimax-h3-spark-attn/1"
// A MiniMax H3 rank (generate-video's `tensor_parallel`) runs Spark-Attn on
// its share's heads, whole and banded, Sage on its exact half: each head
// reblocks and routes as the unsplit model's same head does. A host asks
// every peer for it before a split clip with `spark_attn`.
#define VPIPE_FEATURE_TENSOR_PARALLEL_SPARK_ATTN \
  "tensor-parallel-spark-attn/1"
// A MiniMax H3 rank runs the video token attention map on its share's
// heads -- alone, with Sol or Spark composed, Sage beside, pins following
// their chunk -- whole and banded. A host asks every peer for it before a
// split clip with a map.
#define VPIPE_FEATURE_TENSOR_PARALLEL_VIDEO_ATTENTION \
  "tensor-parallel-video-attention/1"
// The host carries meshes: TensorBeat's DType::U32 (5) and vpipe.mesh/1
// beats (a TensorListPayload; stages/mesh/mesh-format.h) through
// generate-mesh, save-mesh and load-mesh. An older host refuses a U32
// tensor, so a plugin emits one only where this is listed.
#define VPIPE_FEATURE_MESH "mesh/1"
// The host has the shot-detect stage (stages/vision/shot-detect-stage.h):
// a clip's shots and their camera moves, no model. A plugin that carries
// its own copy registers it only where this is not listed.
#define VPIPE_FEATURE_SHOT_DETECT "shot-detect/1"
// The host has the face-track and face-stitch stages (a face followed
// through a clip from its pose records or the OS's face detector,
// cropped for a refine -- each crop prompting SAM 3 for its mask -- and
// put back through those masks), generate-video's `frame_strength`
// (iport 21: a refine's strength a frame) and a soundtrack given (iport
// 19) on a refine that holds its audio, in place of its silence.
#define VPIPE_FEATURE_FACE_REFINE "face-refine/1"
// The host's multi-chat stage serves a host's chat turns as text-chat
// does: memory_limit_mb / expert_cache_mb / far_memory / wire_weights /
// mtp_model / vision_model; per request stream_speed,
// stream_answer_only, disable_thinking and reasoning_effort; the `save`
// and `restore` commands; its holdings counted in other launches' plans
// while its graph runs.
#define VPIPE_FEATURE_MULTI_CHAT_HOST "multi-chat-host/1"

#ifdef __cplusplus
namespace vpipe { class VpipePluginContext; }
extern "C" {
#endif

// Static metadata a plugin advertises. All strings are BORROWED and must
// outlive the process (string literals / static storage). `vendor` and
// `license` matter for commercial add-ons -- the loader logs them.
typedef struct VpipePluginInfo {
  uint32_t    schema_version;   // == VPIPE_PLUGIN_INFO_SCHEMA
  const char* name;             // stable plugin id, e.g. "acme-codecs"
  const char* version;          // the plugin's own version, e.g. "1.2.0"
  const char* vendor;           // e.g. "Acme Inc."
  const char* license;          // e.g. "Commercial", "Apache-2.0"
  const char* description;      // one-line summary
  // schema 2: the features this plugin cannot run without, as a
  // null-terminated array of VPIPE_FEATURE_* strings; null = none.
  const char* const* required_features;
} VpipePluginInfo;

// The host resolves these by name (unmangled) from the plugin dylib. The
// typedefs describe the pointer types the loader casts dlsym results to;
// the plugin DEFINES them (via VPIPE_PLUGIN_DEFINE below).
//
//   const uint32_t         vpipe_plugin_abi;          (data: read from the
//                                                      file before loading)
//   uint32_t               vpipe_plugin_abi_version(void);
//   const VpipePluginInfo* vpipe_plugin_info(void);
//   void                   vpipe_plugin_register(VpipePluginContext*);
typedef uint32_t (*vpipe_plugin_abi_version_fn)(void);
typedef const VpipePluginInfo* (*vpipe_plugin_info_fn)(void);
#ifdef __cplusplus
typedef void (*vpipe_plugin_register_fn)(vpipe::VpipePluginContext*);
#else
typedef void (*vpipe_plugin_register_fn)(void*);
#endif

#ifdef __cplusplus
}  // extern "C"
#endif

// Convenience for the (C++) plugin author: emit the exported symbols.
// `INFO_PTR` is a pointer to a static VpipePluginInfo; `REGFN` is a
// `void(vpipe::VpipePluginContext*)`. Place at file scope:
//
//   static const char* const kRequires[] = {
//       VPIPE_FEATURE_KERNEL_CONTRACT, nullptr };
//   static const VpipePluginInfo kInfo = {
//       VPIPE_PLUGIN_INFO_SCHEMA, "acme-codecs", "1.0.0",
//       "Acme Inc.", "Commercial", "Acme audio codecs", kRequires };
//   static void acme_register(vpipe::VpipePluginContext* c) { ... }
//   VPIPE_PLUGIN_DEFINE(&kInfo, acme_register)
#ifdef __cplusplus
#define VPIPE_PLUGIN_DEFINE(INFO_PTR, REGFN)                             \
  extern "C" __attribute__((visibility("default"), used))               \
  const uint32_t vpipe_plugin_abi = VPIPE_PLUGIN_ABI_VERSION;            \
  extern "C" __attribute__((visibility("default")))                     \
  uint32_t vpipe_plugin_abi_version(void)                                \
  {                                                                      \
    return VPIPE_PLUGIN_ABI_VERSION;                                     \
  }                                                                      \
  extern "C" __attribute__((visibility("default")))                     \
  const ::VpipePluginInfo* vpipe_plugin_info(void)                       \
  {                                                                      \
    return (INFO_PTR);                                                   \
  }                                                                      \
  extern "C" __attribute__((visibility("default")))                     \
  void vpipe_plugin_register(::vpipe::VpipePluginContext* c)             \
  {                                                                      \
    (REGFN)(c);                                                          \
  }
#endif

#endif
