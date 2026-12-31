#include "stages/minimax-h3-model-config-stage.h"

#include "pipeline/spec-extra.h"
#include "stages/latent-preview.h"
#include "stages/model-registry.h"

#include "common/beat-payload-intf.h"
#include "common/flex-data.h"
#include "common/vpipe-format.h"
#include "interfaces/session-context-intf.h"
#include "stages/model-config-source.h"
#include "generative-models/minimax-h3/minimax-h3-dials.h"
#include "generative-models/minimax-h3/minimax-h3-scheduler.h"

#include <cstdlib>
#include <string>
#include <utility>

namespace vpipe {

namespace {

constexpr SpecExtra kPinsChoices[] = {
  {spec_key::kChoices, "all,chunk"},
};
constexpr SpecExtra kAllModesChoices[] = {
  {spec_key::kChoices, "auto,on,off"},
};

const ConfigKey kAttrs[] = {
  {.key = "video_shift", .type = ConfigType::Real, .required = false,
   .doc = "sigma shift for the VIDEO schedule. 12.0 is the released "
          "checkpoint's; it is not interchangeable with the audio one",
   .def_real = 12.0},
  {.key = "audio_shift", .type = ConfigType::Real, .required = false,
   .doc = "sigma shift for the AUDIO schedule, stepped in lockstep with the "
          "video one over the same step count", .def_real = 3.0},
  {.key = "condition_timestep", .type = ConfigType::Real, .required = false,
   .doc = "the level the pinned conditioning rows are held at, in this "
          "model's t = 1 - sigma convention. **0.999, not 1.0**: the "
          "released checkpoint was trained with its anchors very slightly "
          "noised, so conditioning at exactly clean is OFF-DISTRIBUTION. "
          "The reference implementations agree on the number -- ComfyUI's "
          "`VISUAL_COND_TIMESTEP = 0.999` and diffusers' "
          "`keyframe_noise_aug` -- and both also mix the rows themselves "
          "`0.999*z + 0.001*noise` to match. Raising it to 1.0 is the "
          "kind of error that looks harmless and shows up as structure "
          "the model never learned to remove",
   .def_real = 0.999},
  {.key = "condition_audio_timestep", .type = ConfigType::Real,
   .required = false,
   .doc = "the same, for a Ref2VA reference SOUNDTRACK's rows. Separate "
          "because a reference's frames and its audio are encoded by "
          "different VAEs and enter as different rows", .def_real = 1.0},
  {.key = "audio_seconds", .type = ConfigType::Real, .required = false,
   .doc = "soundtrack duration; 0 derives it from the video's frames / fps, "
          "which is what keeps the two modalities the same length by "
          "construction", .def_real = 0.0},
  {.key = "min_generation_area", .type = ConfigType::Int, .required = false,
   .doc = "MiniMax-H3-Image only: the smallest area, in pixels, a picture "
          "is GENERATED at. A smaller width x height is generated on a "
          "canvas of its aspect scaled up to this area and resized back "
          "(Lanczos) after decoding, as the release does; 1024 generates "
          "at the requested size. 1024 to 16777216; 0 (default) is the "
          "release's 4194304 (2048 x 2048). Other models ignore it",
   .def_int = 0},
  {.key = "refine_start_sigma", .type = ConfigType::Real, .required = false,
   .doc = "a REFINE only (generate-video's init_latent wired -- "
          "Open-H3-Regenerate-2K): the noise level the clip is put back "
          "to, in (0, 1]. Default (-1): the release's own grid for the "
          "step count -- 3 steps run 0.909375, 0.857, 0.667; 2 run 0.7, "
          "0.494. Lower keeps more of the input; the steps after it follow "
          "`refine_shift`. Under a TWO-STAGE adapter (DWD UltraFrame) it "
          "replaces the level its second stage starts from (0.7198 in "
          "'fast', what it was trained at): lower keeps more of the "
          "enlarged draft, its slips too. Not used under a flow-map "
          "adapter, whose own grid's "
          "last `steps` the refine runs",
   .def_real = -1.0},
  {.key = "refine_shift", .type = ConfigType::Real, .required = false,
   .doc = "a REFINE only: the shift its steps follow from "
          "`refine_start_sigma`, s x / (1 + (s - 1) x) over evenly spaced "
          "unshifted sigmas. 6 is the release's", .def_real = 6.0},
  {.key = "sigmas", .type = ConfigType::String, .required = false,
   .doc = "the VIDEO's sigmas AS RUN, in place of the grid `steps` and "
          "the shifts make -- comma-separated, terminal 0 included, "
          "strictly falling from at most 1: \"1, 0.9844, 0.9627, 0.9304, "
          "0.878, 0.7579, 0.5527, 0.2369, 0\". A ComfyUI SIGMAS list pastes "
          "as it is (brackets allowed): ComfyUI's are the video's too. One "
          "forward per sigma but the last, so the list sets the step count "
          "and generate-video's `steps` is not used. The audio's sigmas "
          "follow as ComfyUI's DiT maps them: each taken back to the "
          "shared unshifted grid through `video_shift`, then out through "
          "`audio_shift`. Wins over an adapter's own grid (a flow map, a "
          "sampling contract); on a refine they are its sigmas, the first "
          "the level the clip is re-noised to. How each step is taken is "
          "the sampler port's (diffusion-sampler-select), Euler by "
          "default. A distillation was fitted to the grid it was trained "
          "on, so a few-step adapter on another grid is off its training. "
          "Empty (default): the model's own grid",
   .def_str = ""},
  {.key = "audio_sigmas", .type = ConfigType::String, .required = false,
   .doc = "the AUDIO's sigmas AS RUN, written as `sigmas` is, in place "
          "of their mapping from the video's (or, with no `sigmas`, of "
          "the grid `audio_shift` makes): installed as written, no "
          "shift. As many as the video's schedule has points -- alone, "
          "they set the step count as `sigmas` do, unless the video's "
          "grid is fixed (an adapter's contract, HyperFlow Flash's "
          "grids, a scheduler port's `steps`) -- else the clip is "
          "refused, naming what fixed the video's. Not read on a refine "
          "(its audio is held) or by the picture models, which keep no "
          "audio: said once. Empty (default): the audio follows the video",
   .def_str = ""},
  {.key = "schedule_shift", .type = ConfigType::Real, .required = false,
   .doc = "the shift a SCHEDULER port's grid is computed at "
          "(scheduler-select: normal, sgm_uniform, beta, linear_quadratic, "
          "karras or exponential; ComfyUI's model shift, the linear form "
          "s x / (1 + (s - 1) x)). Unset: the model's own -- `video_shift` "
          "on the video models, 3 on MiniMax-H3-Image (its release grid "
          "passes 0.75 at mid-schedule, shift 3's), 1 on P-H3-Image. The "
          "scheduler stage's own shift is not read here",
   .def_real = 0.0},
  {.key = "two_stage_mode", .type = ConfigType::String, .required = false,
   .doc = "a TWO-STAGE adapter's mode (DWD UltraFrame): how many steps "
          "its draft runs at the low size and where the refine of the "
          "upscaled draft starts. `fast` (default) 2 + 1 steps, `cinema` "
          "3 + 1, `draft` 1 + 1 -- the release's three. The same mode in "
          "both stages' configs: the draft's generate-video (no "
          "init_latent) runs the first part of the grid, the refine's "
          "(init_latent wired) the rest. Unset: the adapter's own (fast). "
          "Other adapters ignore it",
   .def_str = ""},
  {.key = "linear_branch", .type = ConfigType::String, .required = false,
   .doc = "OPTIONAL VDN-H3 release root -- the directory holding its "
          "config.json and linear_branch/. Given one, every main block's "
          "attention becomes the hybrid: a chunk-windowed softmax over "
          "the frames near the query plus a bidirectional delta rule "
          "carrying everything the window cannot see. The two PARTITION "
          "the keys, so this is not an approximation layered on full "
          "attention -- it is a different attention, and the weights "
          "here were trained for it. A SECOND checkpoint, not a "
          "replacement: the DiT stays whatever the model source names, "
          "because the branch shares that DiT's own q/k/v projections. "
          "LOAD-TIME, like `lora` below and for the same reason -- it "
          "changes what the blocks are, not how strongly something is "
          "applied -- so naming a different one under a built DiT is "
          "refused rather than half-taken",
   .suggest_db = kModelRegistryDb,
   // A MODEL PICKER and not the filesystem browser, for the reason the
   // LoRA field below is one, and typed for the same reason again: VDN
   // is catalogued as a supplement of minimax-h3-fl2va, so an untyped
   // field would offer plain models only and show nothing at all. The
   // type is what keeps a LoRA out of this field and the branch out of
   // the LoRA field -- they are not interchangeable, and the failure
   // when they are swapped is a model that loads and renders.
   .suggest_db_type = "minimax-h3-vdn"},
  {.key = "controlnet", .type = ConfigType::String, .required = false,
   .doc = "OPTIONAL a ControlNet (alibaba-pai's MiniMax-H3-Fun-Controlnet-"
          "Union: one .safetensors, or a registered model / directory "
          "holding it) for TEXT-TO-VIDEO on the FL2VA DiT: a branch of "
          "control blocks beside the main stack, each a main block's "
          "arithmetic over a stream fed the control latent "
          "(generate-video's `control_latent`, a vae-encode of the "
          "control video: Canny, depth, HED, MLSD, pose, scribble, "
          "layout or grey) and, on the union checkpoints, the inpaint "
          "condition (`inpaint_condition`: vae-encode's latent of the "
          "source clip under its `mask` -- the visibility map and the "
          "masked clip's latent). Its hint is added after the main block "
          "it feeds. A SECOND checkpoint beside the DiT, held whole, or "
          "read a block at a time on a box too small for the DiT's "
          "stack; LOAD-TIME, like `linear_branch`. Not on "
          "a pruned or HyperFlow Flash DiT, a split one, VDN or "
          "TaoMate-H3. Union 2.0 and the first release both load; the "
          "first's inpaint condition wants vae-encode's `masked_pixels: "
          "pre_norm`",
   .suggest_db = kModelRegistryDb,
   .suggest_db_type = "minimax-h3-controlnet",
   .is_path = true, .path_filter = "weights"},
  {.key = "controlnet_scale", .type = ConfigType::Real, .required = false,
   .doc = "the ControlNet's strength (the release's control_context_scale)"
          ": every hint is scaled by it before it is added. 1 (default) "
          "the strongest control, the release's; under 1 weaker; 0 the "
          "branch off. LIVE: a beat may change it without a reload",
   .def_real = 1.0},
  {.key = "controlnet_scales", .type = ConfigType::String,
   .required = false,
   .doc = "SEVERAL controls' strengths (generate-video's `control_latents` "
          "beside `control_latent`), comma-separated, one a control in "
          "order -- iport 15's first: \"0.3, 0.7\". Their contributions "
          "SUM: keep the total near 1. A control past the list takes the "
          "last; empty: `controlnet_scale` for each"},
  {.key = "controlnet_places", .type = ConfigType::String,
   .required = false,
   .doc = "OPTIONAL the main blocks the ControlNet's blocks feed, comma "
          "separated and rising (\"0,5,10\"); its FIRST blocks run, one "
          "a place, since each reads the one before. Unset: every block "
          "the file holds, spread over the 50 main blocks from 0 -- "
          "Union 2.0's ten at every fifth, the first release's five at "
          "every tenth",
   .def_str = ""},
  {.key = "all_modes_trained", .type = ConfigType::String,
   .required = false,
   .doc = "whether the DiT was trained on every H3 mode in ONE checkpoint "
          "-- EverWorld-Omni (T2VA, I2VA, FL2VA, Ref2VA and Compose2VA). "
          "On: references on it are its own task, not FL2VA's zero-shot "
          "Ref2VA-like mode, and keyframes / a guide BESIDE references "
          "(Compose2VA) its trained layout -- generate-video's "
          "`keyframes_with_references` defaults on. 'auto' (default): on "
          "for a DiT file named everworld_omni*",
   .def_str = "auto", .extra = kAllModesChoices},
  {.key = "audio", .type = ConfigType::String, .required = false,
   .doc = "the clip's soundtrack: 'generate' (default) makes it with the "
          "picture; 'silent' holds the generated audio rows at zero, "
          "clean, never stepped -- the video alone, as CodecOPSD's "
          "Ref2VA student was trained and runs",
   .def_str = "generate"},
  {.key = "controlnet_audio", .type = ConfigType::Bool, .required = false,
   .doc = "whether the ControlNet's hints reach the soundtrack's rows. "
          "Off (default), as the release trains and runs it: the "
          "soundtrack is the main stack's alone",
   .def_bool = false},
  {.key = "lora", .type = ConfigType::String, .required = false,
   .doc = "a LoRA applied AT RUNTIME -- every adapted projection computes "
          "W x + scale * B (A x) rather than having the delta folded into "
          "the weights. A registered model (the key a `model-fetch` of a "
          "Turbo adapter writes), a directory holding one .safetensors, "
          "or a direct path to one. Preferred over lora-fuse for a "
          "few-step adapter: the MiniMax-H3 Turbo update is 2-4e-4 "
          "relative to the weights where bf16's step is ~4e-3, so merging "
          "rounds most of it away (46-78% of the delta survives) and a "
          "4-bit base is coarser again. Costs ~1.5% of the projections' "
          "FLOPs. LOAD-time: it is read before the DiT is built, and a "
          "beat that changes it afterwards is reported and ignored",
   .suggest_db = kModelRegistryDb,
   // Without this the picker shows NOTHING: a field with no type falls
   // back to plain models only, and every LoRA is catalogued as a
   // `supplement` (it attaches to a parent rather than standing alone).
   // Naming the type is also what keeps a Krea-2 or Wan adapter out of
   // an H3 field.
   .suggest_db_type = "minimax-h3-lora",
   // AND a file browser: a LoRA is as often a download sitting in
   // the sandbox (Civitai) as a catalogued model, and the editor
   // offers both pickers when a field carries both hints.
   .is_path = true, .path_filter = "weights"},
  {.key = "lora_qkv_layout", .type = ConfigType::String, .required = false,
   .doc = "which row order a FUSED attn.qkv_proj adapter is in. The two "
          "publishers group that projection's rows differently -- "
          "Comfy-Org's repack flat [all q | all k | all v], every "
          "MiniMaxAI release per head -- and this tree re-orders neither, "
          "so an adapter built for the other one lands on the wrong "
          "channels in every block. `auto` (the default) reads FLAT, "
          "which every published H3 adapter is, and permutes the rows on "
          "a per-head DiT so one adapter serves both checkpoints. "
          "`per_head` is the escape hatch for an adapter actually trained "
          "on MiniMaxAI's weights. Only the fused projection is affected",
   .def_str = "auto"},
  {.key = "lora_scale", .type = ConfigType::Real, .required = false,
   .doc = "adapter strength, per FORWARD. Live: a trigger-driven config "
          "can sweep it across beats without a reload, and 0 skips the "
          "adapter's two GEMMs so off is exactly off. 1.0 is as trained "
          "and is what the Turbo adapter is tuned for; nudge up for "
          "blurry ghosting, down for over-sharp grain", .def_real = 1.0},
  {.key = "lora2", .type = ConfigType::String, .required = false,
   .doc = "a SECOND runtime LoRA, applied alongside the first: every "
          "adapted projection computes W x + s1 B1 (A1 x) + s2 B2 (A2 x). "
          "The pairing this exists for is a few-step Turbo distillation "
          "in `lora` -- a correction to the whole model, belonging at the "
          "strength it was trained at -- and a style or identity adapter "
          "here, which is the one actually being dialled. Nothing "
          "distinguishes the slots though: either may hold either, and "
          "the strengths move independently. Same accepted forms as "
          "`lora`. Costs one more pair of skinny GEMMs, ~1.5% of a "
          "projection at rank 64; the base weight is still read once. "
          "LOAD-time like `lora`",
   .suggest_db = kModelRegistryDb,
   .suggest_db_type = "minimax-h3-lora",
   // AND a file browser: a LoRA is as often a download sitting in
   // the sandbox (Civitai) as a catalogued model, and the editor
   // offers both pickers when a field carries both hints.
   .is_path = true, .path_filter = "weights"},
  {.key = "lora2_qkv_layout", .type = ConfigType::String, .required = false,
   .doc = "the row order of `lora2`'s FUSED attn.qkv_proj, exactly as "
          "`lora_qkv_layout` is for `lora`. Per slot because the order is "
          "a property of the FILE: two adapters from different "
          "publishers need different answers",
   .def_str = "auto"},
  {.key = "taomate", .type = ConfigType::String, .required = false,
   .doc = "TaoMate-H3's STREAMING method, for its 3-step adapter "
          "(TaoLiveAIGC/TaoMate-H3 in `lora`). That adapter is not a "
          "few-step LoRA for the ordinary denoise: it was distilled for a "
          "method in which the BASE model makes the soundtrack (an "
          "audio-only pass) and the adapter makes the video in four "
          "chunks per 5 seconds, three steps each, every chunk attending "
          "to a cache of the clean chunks before it. `auto` (the default) "
          "runs that method whenever an adapter slot holds the TaoMate "
          "adapter, recognised from its tensors; `on` runs it with the "
          "adapter in `lora` whatever its spelling; `off` runs the "
          "ordinary denoise with it, which is not what it was trained "
          "for. Text-to-audio-video only, in whole 5-second requests; "
          "`steps` and the shifts do not apply. The clean-K/V cache is "
          "~19 GB at 864x480 and ~48 GB at 1376x768 -- on disk by "
          "default, see `taomate_kv`",
   .def_str = "auto"},
  {.key = "taomate_kv", .type = ConfigType::String, .required = false,
   .doc = "where TaoMate-H3's clean-K/V cache lives. `auto` (the "
          "default) keeps it ON DISK -- one file per committed chunk, each "
          "block's keys and values read back a block ahead of the "
          "attention that needs them, through two slots of a few hundred "
          "MB -- in 8 bits when `i8_gemm` is on, else in bf16. `bf16` and "
          "`int8` choose the width on disk: int8 is affine groups of 64 "
          "(about half the bytes to write and read; the attention sees "
          "keys and values to 8 bits), bf16 is exactly the numbers of "
          "`memory`. `memory` holds the whole cache in RAM, upstream's "
          "way: no disk traffic, but ~17 GB at 832x480, which a 24 GB "
          "Mac pages every forward",
   .def_str = "auto"},
  {.key = "lora2_scale", .type = ConfigType::Real, .required = false,
   .doc = "`lora2`'s strength, per FORWARD and independent of "
          "`lora_scale` -- which is the point of a second slot: the "
          "distillation stays where it was trained while this one is "
          "swept. 0 skips its two GEMMs", .def_real = 1.0},
  // Slots 3..8, which read exactly as `lora2` does.
  lora_slots::path_key(2, "minimax-h3-lora"),
  lora_slots::qkv_layout_key(2), lora_slots::scale_key(2),
  lora_slots::path_key(3, "minimax-h3-lora"),
  lora_slots::qkv_layout_key(3), lora_slots::scale_key(3),
  lora_slots::path_key(4, "minimax-h3-lora"),
  lora_slots::qkv_layout_key(4), lora_slots::scale_key(4),
  lora_slots::path_key(5, "minimax-h3-lora"),
  lora_slots::qkv_layout_key(5), lora_slots::scale_key(5),
  lora_slots::path_key(6, "minimax-h3-lora"),
  lora_slots::qkv_layout_key(6), lora_slots::scale_key(6),
  lora_slots::path_key(7, "minimax-h3-lora"),
  lora_slots::qkv_layout_key(7), lora_slots::scale_key(7),
  {.key = "dials", .type = ConfigType::Any, .required = false,
   .doc = "DIALS: training-free steering directions (ComfyUI-Dials / "
          "ComfyUI-MAINodes; MATLOWAI/H3-Dials publishes a set). A dial "
          "is ONE vector added to every prompt row -- after the token "
          "refiner (`token_refiner.dials_shift` files) or into "
          "condition_proj's bias (`condition_proj.diff_b`) -- and its "
          "strength is a signed slider: negative toward the dial's A "
          "side, positive toward its B side. An array of rows, the Dial "
          "Rack's JSON (its `rack` string pastes as it is): "
          "{\"dial\": file, \"strength\": s, \"on\": true, \"solo\": "
          "false, \"time\": {...}}. A row without `time` applies on every "
          "step. A row with a TIME CURVE follows it over the clip: "
          "{\"type\": \"keys\", \"points\": [[t, m], ...], \"unit\": "
          "\"normalized\" | \"seconds\", \"interp\": \"linear\" | "
          "\"step\", \"smooth\": 0..1, \"steps\": k (2), \"audio\": "
          "\"follow\" | \"protect\"} -- for the first k steps the DiT "
          "runs again with the dial and the two predictions are blended "
          "per latent frame by the curve's value there; `protect` keeps "
          "the soundtrack the undialled one. Each distinct curve costs "
          "one more forward a step for its k steps. Curves are for the "
          "video models (not MiniMax-H3-Image or P-H3-Image, which make "
          "one frame) and the post seam. A file is a path, a name under "
          "`dial_dir`, or a registered model. Per clip: a new beat's "
          "rows apply from the next clip",
   .def_str = ""},
  {.key = "dial_dir", .type = ConfigType::String, .required = false,
   .doc = "where `dials` rows' relative names are read from -- the "
          "folder a rack's names are relative to (ComfyUI's models/loras: "
          "the H3-Dials repository's root holds the same `dials/` "
          "folder). A directory or a registered model. Empty (default): "
          "names are paths or registry keys",
   .def_str = "", .is_path = true, .path_kind = "dir"},
  // THE VIDEO TOKEN ATTENTION MAP (minimax-h3-video-attention.h), in
  // LATENT frames: emitted as one `video_attention` object.
  {.key = "video_attention_chunks", .type = ConfigType::Int,
   .required = false,
   .doc = "the VIDEO TOKEN ATTENTION MAP, simply: cut the generated clip "
          "into this many near-equal runs of latent frames (chunks), each "
          "attending only itself among the generated frames -- the prompt, "
          "the soundtrack, keyframes, guides and references stay attended "
          "by every frame and attend every frame. With "
          "`video_attention_guide`, each pair of neighbouring chunks shares "
          "that many latent frames both ways, a one-pass stand-in for "
          "generating the chunks one after another, each continuing from "
          "the last one's tail. Faster on long clips (fewer video pairs "
          "attended). 0 (default): every frame attends every frame. Not "
          "with `video_attention_map`, nor beside VDN or a streaming "
          "(TaoMate) DiT; sol_attn, spark_attn and sage_attn run under it",
   .def_int = 0},
  {.key = "video_attention_guide", .type = ConfigType::Int,
   .required = false,
   .doc = "with `video_attention_chunks`: how many latent frames at the end "
          "of each chunk the next chunk attends, and which attend it back "
          "(both ways: attended one way only, the next chunk cut to a new "
          "shot a few frames in, in every test). About 6 matches a 22-frame "
          "continuation guide; at most the shortest chunk. 0: the chunks "
          "share nothing (each a shot of its own)",
   .def_int = 0},
  {.key = "video_attention_map", .type = ConfigType::String,
   .required = false,
   .doc = "the VIDEO TOKEN ATTENTION MAP in full: a square 0/1 matrix over "
          "N temporal chunks of the generated clip, as JSON rows -- "
          "\"[[1,1,0],[1,1,1],[0,1,1]]\" -- row i the chunks chunk i's "
          "frames attend. Any pattern: a chunk may attend chunks far from it "
          "(keyframe groups as a reference to the scene) besides its "
          "neighbours; the diagonal must be 1. Chunk lengths are "
          "`video_attention_chunk_frames`, else N near-equal runs of the "
          "clip's latent frames. Every row that is not generated video stays "
          "dense both ways. Not with `video_attention_chunks`",
   .def_str = ""},
  {.key = "video_attention_chunk_frames", .type = ConfigType::String,
   .required = false,
   .doc = "with `video_attention_map`: each chunk's length in LATENT frames, "
          "a JSON array or comma list (\"29,6,30,6,36\"), adding up to the "
          "clip's latent frames (a clip of T frames has 1 + (T - 1) / 4 at "
          "most; the log names the count). Empty: N near-equal runs",
   .def_str = ""},
  {.key = "video_attention_pins", .type = ConfigType::String,
   .required = false,
   .doc = "with a video token attention map: how generate-video's PINNED "
          "PICTURES (pin_latents) take part in it. `all` (default): as every "
          "conditioning row, attended by every generated frame and "
          "attending every one -- so each chunk sees every pin, and chunks "
          "before a pin copy it. `chunk`: a pin FOLLOWS ITS FRAME's chunk -- "
          "the frames that may attend its latent frame attend it, and it "
          "attends what that frame attends, as the chunk holding it would "
          "see it generated on its own",
   .def_str = "", .extra = kPinsChoices},
  // The live-preview keys every family's config source shares; see
  // stages/latent-preview.h. For H3 the TAE is madebyollin's `taeh3`
  // (temporal, 4x in time) or Kijai's 2D one (a frame per latent frame).
  {.key = latent_preview::kVaeKey, .type = ConfigType::String,
   .required = false, .doc = latent_preview::kVaeDoc,
   .suggest_db = kModelRegistryDb,
   // Typed like the LoRA fields, and for their reason: a TAE is catalogued
   // as a supplement, so an untyped picker offers nothing -- and the type
   // keeps a TAE for another model's latent space out of this field.
   .suggest_db_type = "minimax-h3-tae"},
  {.key = latent_preview::kEveryKey, .type = ConfigType::Int,
   .required = false, .doc = latent_preview::kEveryDoc, .def_int = 1},
  {.key = latent_preview::kMaxEdgeKey, .type = ConfigType::Int,
   .required = false, .doc = latent_preview::kMaxEdgeDoc, .def_int = 512},
  {.key = latent_preview::kFramesKey, .type = ConfigType::Int,
   .required = false, .doc = latent_preview::kFramesDoc, .def_int = 0},
};
const PortSpec kIports[] = {
  {.name = "trigger",
   .doc = "OPTIONAL beat that gates re-emitting the config (a chrono tick, a "
          "prompt source, a feedback loop). Any payload -- receipt is the "
          "signal. Unwired, the stage emits once for the run",
   .type = nullptr, .clock_group = 0},
};
const PortSpec kOports[] = {
  {.name = "model_config",
   .doc = "MiniMax-H3 generation parameters as one FlexData object "
          "{model_family: minimax-h3, video_shift, audio_shift, "
          "condition_timestep, condition_audio_timestep, audio_seconds, "
          "refine_start_sigma, refine_shift, +sigmas (an array of reals), "
          "+lora .. +lora8 and their scales, +dials (the rows) and "
          "+dial_dir, +taomate, +preview_vae and its three knobs}, for a "
          "generate-video model_config iport",
   .type = &typeid(FlexDataPayload),
   .tags = "model-config", .clock_group = 0},
};
const StageSpec kSpec = {
  .type_name = "minimax-h3-model-config",
  .doc       = "Source: the MiniMax-H3-specific generation parameters (the "
               "two sigma shifts its video and audio schedules run at, the "
               "level its pinned condition rows sit at, and the soundtrack "
               "duration) as one FlexData beat for generate-video to latch. "
               "H3 is guidance-distilled, so there is deliberately no "
               "guidance scale here. One beat then done; with a trigger "
               "iport, one beat per inbound beat.",
  .display_name = "MiniMax-H3 Model Config",
  .category  = StageCategory::ModelSpecificConfig,
  .iports    = kIports,
  .oports    = kOports,
  .attrs     = kAttrs,
};

}  // namespace

MiniMaxH3ModelConfigStage::MiniMaxH3ModelConfigStage(
    const SessionContextIntf* s,
    std::string               id,
    std::vector<InEdge>       iports,
    FlexData                  config)
  : ModelConfigSourceStage<MiniMaxH3ModelConfigStage>(s, std::move(id),
                                                      std::move(iports),
                                                      std::move(config))
{
  _video_shift   = attr_real("video_shift");
  _audio_shift   = attr_real("audio_shift");
  _cond_timestep = attr_real("condition_timestep");
  _cond_audio_timestep = attr_real("condition_audio_timestep");
  _audio_seconds = attr_real("audio_seconds");
  _min_generation_area = attr_int("min_generation_area");
  _refine_start  = attr_real("refine_start_sigma");
  _refine_shift  = attr_real("refine_shift");
  _schedule_shift = attr_real("schedule_shift");
  _linear_branch = attr_str("linear_branch");
  _controlnet = attr_str("controlnet");
  _controlnet_scale = attr_real("controlnet_scale");
  {
    const std::string t = attr_str("controlnet_scales");
    std::string cur;
    _controlnet_scales.clear();
    for (char ch : t + ",") {
      if (ch == ',' || ch == ' ' || ch == '[' || ch == ']') {
        if (!cur.empty()) {
          char* end = nullptr;
          const double v = std::strtod(cur.c_str(), &end);
          if (end == cur.c_str() || *end != '\0' || v < 0.0 || v > 4.0) {
            fail_config(fmt("MiniMaxH3ModelConfigStage('{}'): "
                            "controlnet_scales: '{}' is no strength in "
                            "0..4", this->id(), cur));
          }
          _controlnet_scales.push_back(v);
          cur.clear();
        }
      } else {
        cur.push_back(ch);
      }
    }
  }
  _controlnet_audio = attr_bool("controlnet_audio");
  _all_modes = attr_str("all_modes_trained");
  _audio_mode = attr_str("audio");
  if (_audio_mode != "generate" && _audio_mode != "silent") {
    fail_config(fmt("MiniMaxH3ModelConfigStage('{}'): audio is '{}', not "
                    "generate or silent", this->id(), _audio_mode));
  }
  if (!_all_modes.empty() && _all_modes != "auto" && _all_modes != "on" &&
      _all_modes != "off") {
    fail_config(fmt("MiniMaxH3ModelConfigStage('{}'): all_modes_trained is "
                    "'{}', not auto, on or off", this->id(), _all_modes));
  }
  {
    // Parsed here so a bad list fails the config, not the load.
    const std::string t = attr_str("controlnet_places");
    std::size_t i = 0;
    std::string why;
    while (i < t.size() && why.empty()) {
      while (i < t.size() && (t[i] == ' ' || t[i] == ',')) { ++i; }
      if (i >= t.size()) { break; }
      std::size_t j = i;
      while (j < t.size() && t[j] >= '0' && t[j] <= '9') { ++j; }
      if (j == i || j - i > 4) {
        why = "not a list of block numbers";
        break;
      }
      const int v = std::atoi(t.substr(i, j - i).c_str());
      if (!_controlnet_places.empty() && v <= _controlnet_places.back()) {
        why = "the blocks must rise";
        break;
      }
      _controlnet_places.push_back(v);
      i = j;
      if (i < t.size() && t[i] != ',' && t[i] != ' ') {
        why = "not a list of block numbers";
      }
    }
    if (!why.empty()) {
      fail_config(fmt(
          "MiniMaxH3ModelConfigStage('{}'): controlnet_places: {} (got "
          "\"{}\")", this->id(), why, t));
    }
  }
  _two_stage_mode = attr_str("two_stage_mode");
  // The modes MetalMiniMaxH3Transformer::ultraframe_grid knows.
  if (!_two_stage_mode.empty() && _two_stage_mode != "fast" &&
      _two_stage_mode != "cinema" && _two_stage_mode != "draft") {
    fail_config(fmt(
        "MiniMaxH3ModelConfigStage('{}'): two_stage_mode must be fast, "
        "cinema or draft (got '{}')", this->id(), _two_stage_mode));
  }
  {
    // The video token attention map, checked here as it will be read.
    FlexData va = FlexData::make_object();
    auto vo = va.as_object();
    if (attr_int("video_attention_chunks") != 0) {
      vo.insert_or_assign("chunks", FlexData::make_int(
                                        attr_int("video_attention_chunks")));
    }
    if (attr_int("video_attention_guide") != 0) {
      vo.insert_or_assign("guide", FlexData::make_int(
                                       attr_int("video_attention_guide")));
    }
    if (!attr_str("video_attention_pins").empty()) {
      vo.insert_or_assign("pins", FlexData::make_string(
                                      attr_str("video_attention_pins")));
    }
    std::string why;
    auto json = [&](const char* key, std::string_view what) -> bool {
      std::string t = attr_str(key);
      if (t.empty()) { return true; }
      // A comma list reads as a JSON array.
      if (what == "list" && t.find('[') == std::string::npos) {
        t = "[" + t + "]";
      }
      try {
        vo.insert_or_assign(what == "list" ? "chunk_frames" : "map",
                            FlexData::from_json(t));
      } catch (const std::exception& e) {
        why = fmt("{} is not JSON: {}", key, e.what())();
        return false;
      }
      return true;
    };
    if (!json("video_attention_map", "map") ||
        !json("video_attention_chunk_frames", "list") ||
        !genai::minimax_h3::VideoAttention::from_flex(
            va, &_video_attention, &why)) {
      fail_config(fmt("MiniMaxH3ModelConfigStage('{}'): {}", this->id(),
                      why));
    }
  }
  {
    const std::string t = attr_str("sigmas");
    std::string why;
    if (!t.empty() &&
        !genai::MiniMaxH3Scheduler::parse_sigmas(t, &_sigmas, &why)) {
      fail_config(fmt(
          "MiniMaxH3ModelConfigStage('{}'): sigmas: {} (got \"{}\")",
          this->id(), why, t));
    }
    const std::string a = attr_str("audio_sigmas");
    if (!a.empty() &&
        !genai::MiniMaxH3Scheduler::parse_sigmas(a, &_audio_sigmas, &why)) {
      fail_config(fmt(
          "MiniMaxH3ModelConfigStage('{}'): audio_sigmas: {} (got \"{}\")",
          this->id(), why, a));
    }
    // Step i of one schedule pairs with step i of the other.
    if (!_sigmas.empty() && !_audio_sigmas.empty() &&
        _sigmas.size() != _audio_sigmas.size()) {
      fail_config(fmt(
          "MiniMaxH3ModelConfigStage('{}'): audio_sigmas has {} points and "
          "sigmas {}: give both as many", this->id(), _audio_sigmas.size(),
          _sigmas.size()));
    }
  }
  for (int i = 0; i < lora_slots::kSlots; ++i) {
    LoraSlot& sl = _lora[(std::size_t)i];
    sl.path  = attr_str(lora_slots::kPath[i]);
    sl.scale = attr_real(lora_slots::kScale[i]);
    sl.qkv   = attr_str(lora_slots::kQkvLayout[i]);
  }
  _dial_dir = attr_str("dial_dir");
  // `this->`: the constructor's own `config` was moved into the base.
  if (this->config().is_object() &&
      this->config().as_object().contains("dials")) {
    const FlexData v = this->config().as_object().at("dials");
    std::string why;
    if (!genai::minimax_h3::parse_dial_rows(v, &_dials, &why)) {
      fail_config(fmt("MiniMaxH3ModelConfigStage('{}'): {}", this->id(),
                      why));
    }
  }
  _taomate       = attr_str("taomate");
  if (_taomate.empty()) { _taomate = "auto"; }
  if (_taomate != "auto" && _taomate != "on" && _taomate != "off") {
    fail_config(fmt(
        "MiniMaxH3ModelConfigStage('{}'): taomate must be auto, on or off "
        "(got '{}')", this->id(), _taomate));
  }
  _taomate_kv    = attr_str("taomate_kv");
  if (_taomate_kv.empty()) { _taomate_kv = "auto"; }
  if (_taomate_kv != "auto" && _taomate_kv != "bf16" &&
      _taomate_kv != "int8" && _taomate_kv != "memory") {
    fail_config(fmt(
        "MiniMaxH3ModelConfigStage('{}'): taomate_kv must be auto, bf16, "
        "int8 or memory (got '{}')", this->id(), _taomate_kv));
  }
  _preview.vae        = attr_str(latent_preview::kVaeKey);
  _preview.every      = (int)attr_int(latent_preview::kEveryKey);
  _preview.max_edge   = (int)attr_int(latent_preview::kMaxEdgeKey);
  _preview.max_frames = (int)attr_int(latent_preview::kFramesKey);
  if (_preview.every < 0 || _preview.max_edge < 0 ||
      _preview.max_frames < 0) {
    fail_config(fmt(
        "MiniMaxH3ModelConfigStage('{}'): preview_every, preview_max_edge "
        "and preview_frames must be >= 0 (got {} / {} / {})", this->id(),
        _preview.every, _preview.max_edge, _preview.max_frames));
  }
  // Deferred validation: the ctor never throws, so a nonsense number is
  // reported and the runtime skips the stage at launch. A non-positive
  // shift collapses the schedule to a single sigma, which generates
  // noise at full cost rather than failing.
  if (_schedule_shift < 0.0) {
    fail_config(fmt(
        "MiniMaxH3ModelConfigStage('{}'): schedule_shift must be > 0, or 0 "
        "for the model's own (got {:.3f})", this->id(), _schedule_shift));
  }
  if (!(_video_shift > 0.0) || !(_audio_shift > 0.0)) {
    fail_config(fmt(
        "MiniMaxH3ModelConfigStage('{}'): the sigma shifts must be > 0 (got "
        "{:.3f} / {:.3f})", this->id(), _video_shift, _audio_shift));
  }
  auto bad_t = [](double v) { return v < 0.0 || v > 1.0; };
  if (bad_t(_cond_timestep) || bad_t(_cond_audio_timestep)) {
    fail_config(fmt(
        "MiniMaxH3ModelConfigStage('{}'): the condition timesteps are levels "
        "in t = 1 - sigma and must be in [0, 1] (got {:.3f} / {:.3f})",
        this->id(), _cond_timestep, _cond_audio_timestep));
  }
  if (_min_generation_area != 0 &&
      (_min_generation_area < 1024 ||
       _min_generation_area > 4096LL * 4096LL)) {
    fail_config(fmt(
        "MiniMaxH3ModelConfigStage('{}'): min_generation_area must be in "
        "[1024, 16777216], or 0 for the model's own (got {})", this->id(),
        _min_generation_area));
  }
  if (_audio_seconds < 0.0) {
    fail_config(fmt(
        "MiniMaxH3ModelConfigStage('{}'): audio_seconds must be >= 0; 0 "
        "derives it from the video (got {:.3f})", this->id(),
        _audio_seconds));
  }
  if (_refine_start > 1.0 || _refine_start == 0.0 ||
      !(_refine_shift > 0.0)) {
    fail_config(fmt(
        "MiniMaxH3ModelConfigStage('{}'): refine_start_sigma must be in "
        "(0, 1] (or negative for the release's grid) and refine_shift > 0 "
        "(got {:.4f} / {:.3f})", this->id(), _refine_start, _refine_shift));
  }
  allocate_oports(spec().oports.size());
}

const StageSpec&
MiniMaxH3ModelConfigStage::spec() const noexcept
{
  return kSpec;
}

FlexData
MiniMaxH3ModelConfigStage::resolved_config() const
{
  FlexData fd = model_config::make_config("minimax-h3");
  auto o = fd.as_object();
  o.insert_or_assign("video_shift", FlexData::make_real(_video_shift));
  o.insert_or_assign("audio_shift", FlexData::make_real(_audio_shift));
  o.insert_or_assign("condition_timestep",
                     FlexData::make_real(_cond_timestep));
  o.insert_or_assign("condition_audio_timestep",
                     FlexData::make_real(_cond_audio_timestep));
  o.insert_or_assign("audio_seconds", FlexData::make_real(_audio_seconds));
  o.insert_or_assign("refine_start_sigma",
                     FlexData::make_real(_refine_start));
  o.insert_or_assign("refine_shift", FlexData::make_real(_refine_shift));
  // Emitted only when SET: absent is the model's own.
  if (_min_generation_area > 0) {
    o.insert_or_assign("min_generation_area",
                       FlexData::make_int(_min_generation_area));
  }
  // Emitted only when SET: absent is the adapter's own mode.
  if (!_two_stage_mode.empty()) {
    o.insert_or_assign("two_stage_mode",
                       FlexData::make_string(_two_stage_mode));
  }
  // Emitted only when SET: absent is the model's own shift.
  if (_schedule_shift > 0.0) {
    o.insert_or_assign("schedule_shift",
                       FlexData::make_real(_schedule_shift));
  }
  // Emitted only when SET: absent is dense attention.
  if (_video_attention.active()) {
    o.insert_or_assign("video_attention", _video_attention.to_flex());
  }
  // Emitted only when SET: absent is the model's own grid.
  if (!_sigmas.empty()) {
    FlexData sg = FlexData::make_array();
    auto a = sg.as_array();
    for (double v : _sigmas) { a.push_back(FlexData::make_real(v)); }
    o.insert_or_assign("sigmas", std::move(sg));
  }
  if (!_audio_sigmas.empty()) {
    FlexData sg = FlexData::make_array();
    auto a = sg.as_array();
    for (double v : _audio_sigmas) { a.push_back(FlexData::make_real(v)); }
    o.insert_or_assign("audio_sigmas", std::move(sg));
  }
  // Emitted only when SET, for the reason the LoRA keys are: an empty
  // string would read as "the graph asked for no branch", which is
  // indistinguishable at the consumer from "the graph said nothing",
  // and the consumer's default is already no branch.
  if (!_linear_branch.empty()) {
    o.insert_or_assign("linear_branch",
                       FlexData::make_string(_linear_branch));
  }
  // Emitted only when said (`auto` / `generate` leave the consumer's
  // default).
  if (_audio_mode == "silent") {
    o.insert_or_assign("audio", FlexData::make_string("silent"));
  }
  if (_all_modes == "on" || _all_modes == "off") {
    o.insert_or_assign("all_modes_trained",
                       FlexData::make_bool(_all_modes == "on"));
  }
  // Emitted only when SET, as the branch's key is; its three companions
  // ride with it.
  if (!_controlnet.empty()) {
    o.insert_or_assign("controlnet", FlexData::make_string(_controlnet));
    o.insert_or_assign("controlnet_scale",
                       FlexData::make_real(_controlnet_scale));
    if (!_controlnet_scales.empty()) {
      FlexData sc = FlexData::make_array();
      auto a = sc.as_array();
      for (double v : _controlnet_scales) {
        a.push_back(FlexData::make_real(v));
      }
      o.insert_or_assign("controlnet_scales", std::move(sc));
    }
    o.insert_or_assign("controlnet_audio",
                       FlexData::make_bool(_controlnet_audio));
    if (!_controlnet_places.empty()) {
      FlexData pl = FlexData::make_array();
      auto a = pl.as_array();
      for (int v : _controlnet_places) { a.push_back(FlexData::make_int(v)); }
      o.insert_or_assign("controlnet_places", std::move(pl));
    }
  }
  // Emitted only when SET. An empty `lora` key would read as "the graph
  // asked for no adapter", which is indistinguishable from "the graph
  // said nothing" at the consumer -- and the consumer's default is
  // already no adapter.
  //
  // Each slot is independent of the others: `lora2` with no `lora` is a
  // graph with one style adapter and no distillation, which is a
  // perfectly ordinary request and not a hole to be filled.
  for (int i = 0; i < lora_slots::kSlots; ++i) {
    const LoraSlot& sl = _lora[(std::size_t)i];
    if (sl.path.empty()) { continue; }
    o.insert_or_assign(lora_slots::kPath[i], FlexData::make_string(sl.path));
    o.insert_or_assign(lora_slots::kScale[i], FlexData::make_real(sl.scale));
    if (!sl.qkv.empty()) {
      o.insert_or_assign(lora_slots::kQkvLayout[i],
                         FlexData::make_string(sl.qkv));
    }
  }
  // Emitted only when SET, as the LoRA keys are. Every row goes, off
  // and soloed ones included: which apply is the consumer's rule.
  if (!_dials.empty()) {
    o.insert_or_assign("dials",
                       genai::minimax_h3::dial_rows_to_flex(_dials));
  }
  if (!_dial_dir.empty()) {
    o.insert_or_assign("dial_dir", FlexData::make_string(_dial_dir));
  }
  // Emitted only off its default, which the consumer applies anyway.
  if (_taomate != "auto") {
    o.insert_or_assign("taomate", FlexData::make_string(_taomate));
  }
  if (_taomate_kv != "auto") {
    o.insert_or_assign("taomate_kv", FlexData::make_string(_taomate_kv));
  }
  // Emitted only when a preview VAE is named, like the LoRA keys.
  _preview.emit(fd);
  return fd;
}

void
MiniMaxH3ModelConfigStage::report_config(const FlexData& fd) const
{
  (void)fd;
  // Every named slot, by its key and strength.
  std::string adapters;
  for (int i = 0; i < lora_slots::kSlots; ++i) {
    const LoraSlot& sl = _lora[(std::size_t)i];
    if (sl.path.empty()) { continue; }
    adapters += fmt("{} {} at {:.2f}", adapters.empty() ? ", runtime" : ",",
                    lora_slots::kPath[i], sl.scale)();
  }
  std::string grid;
  if (!_sigmas.empty()) {
    for (double v : _sigmas) {
      grid += fmt("{}{:.4g}", grid.empty() ? "" : ", ", v)();
    }
    grid = fmt(", the video's {} steps on sigmas [{}]", _sigmas.size() - 1,
               grid)();
  }
  if (!_audio_sigmas.empty()) {
    std::string ag;
    for (double v : _audio_sigmas) {
      ag += fmt("{}{:.4g}", ag.empty() ? "" : ", ", v)();
    }
    grid += fmt(", the audio's {} steps on sigmas [{}]",
                _audio_sigmas.size() - 1, ag)();
  }
  session()->info(fmt(
      "MiniMaxH3ModelConfigStage('{}'): shifts {:.1f}/{:.1f}{}, condition "
      "t {:.3f}/{:.3f}, audio {}{}{}", this->id(), _video_shift,
      _audio_shift, grid,
      _cond_timestep, _cond_audio_timestep,
      _audio_seconds > 0.0 ? fmt("{:.3f} s", _audio_seconds)()
                           : std::string("as long as the video"),
      adapters + (_dials.empty()
                      ? std::string()
                      : fmt(", {} dial row(s)", _dials.size())()),
      _preview.enabled()
          ? fmt(", previews every {} step(s)", _preview.every)()
          : std::string()));
}

VPIPE_REGISTER_STAGE(MiniMaxH3ModelConfigStage)
VPIPE_REGISTER_SPEC(MiniMaxH3ModelConfigStage, kSpec)

}  // namespace vpipe
