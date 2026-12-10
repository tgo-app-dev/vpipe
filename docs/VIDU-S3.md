# Talking avatars and video edits with Vidu S3

**Vidu S3** (ShengShu, [GensPI/Vidu-S3](https://huggingface.co/GensPI/Vidu-S3))
has two video models, each in two variants, and vpipe runs all four:

- **Avatar** turns one picture of a character and a soundtrack into a
  clip of that character speaking. Its lips follow the sound, its body
  moves, and a prompt (or a timeline of prompts) directs what it does.
  Reference pictures can be brought in at set times.
- **Editing** changes a video according to an instruction, optionally
  with one or two reference pictures of what to bring in: clothes, props or
  surroundings. The edit follows the source's motion.

**Pro** is the larger variant: a mixture-of-experts backbone in W4A8.
**Mini** is a dense backbone in W8A8: under a third of Pro's size on
disk, and held whole, so nothing is read from disk while it runs. Both
variants of a task share the same refiner, video VAE, audio encoders and
text encoder. Only the backbone differs.

Both write 24 fps. Both run on-device through vpipe's **metal-compute**
backend, in one stage, **`vidu-s3-generate`**. No Python is involved; the
checkpoints are read as data.

The release itself is built for a stream: Vidu's Studio and API drive both
models live, a chunk at a time. vpipe runs them **offline**, as the
release's command-line validator does: a whole clip in, a whole clip out.

## The licence: read it first

Vidu S3 is **not open source**. Its weights are under the *Vidu S3
Community Model License Agreement* (the repository's `LICENSE`). Among its
terms:

- **Territory.** The licence does not cover use in the **European Union,
  the United Kingdom, the United States or the Republic of Korea**, unless
  the licensor authorises it in writing.
- **Revenue.** Commercial use is allowed. Past USD 1,000,000 of annual
  revenue from products built on Vidu S3, you must tell the licensor and
  get its written authorisation before continuing.
- **Attribution.** Anything that redistributes the model must carry the
  notice "This product is based on Vidu S3." A commercial product must show
  "Vidu S3" in its interface. "Powered by Vidu S3" is encouraged.
- **The watermark.** Outputs carry an `AI-generated` mark. The licence
  (V.1.j) forbids removing, obscuring or altering it, except as the
  licensor or applicable law permits. By default vpipe draws it as the
  release does. The stage's `watermark` keys can change the mark or turn
  it off; doing either is your call, and the licence question is yours to
  settle. With the mark off the stage warns at every launch. With it on,
  a clip the mark does not fit is refused, not emitted unmarked.
- **No training on outputs.** Outputs may not be used to train any model
  other than Vidu S3 and its derivatives.

The text encoder, Google's **T5Gemma**, is under the **Gemma terms**, and
its repository is gated. The other components have their own licences:
Wan2.2's VAE and the LightVAE decoder are Apache-2.0, the DAC audio encoder
is MIT, and wav2vec2 is Apache-2.0. See the repository's
`THIRD_PARTY_NOTICES.md`.

## What you need

| | |
|---|---|
| **Machine** | Apple Silicon Mac. A **64 GB** Mac runs every variant; less is untested. See "Memory" below. |
| **Disk** | Avatar Pro **~107 GB**: its backbone (89 GB, W4A8), refiner (17 GB, int8), LightVAE (0.3 GB) and audio VAE (0.5 GB). Editing Pro **~91 GB**: backbone 82 GB, refiner 8.5 GB, LightVAE. Avatar Mini **~44 GB**: backbone 26 GB (W8A8) plus the same refiner, LightVAE and audio VAE. Editing Mini **~27 GB**: backbone 18 GB plus the same refiner and LightVAE. Plus Wan2.2's VAE (2.8 GB), wav2vec2-base (0.4 GB, Avatar only) and **T5Gemma 9B-9B**'s encoder (18.5 GB in bf16: the four shards that hold it, out of the repository's 40.7 GB; the decoder's are not fetched). |
| **Account** | A Hugging Face account that has **accepted T5Gemma's terms** ([google/t5gemma-9b-9b-prefixlm-it](https://huggingface.co/google/t5gemma-9b-9b-prefixlm-it)), and its token in `$HF_TOKEN`. Vidu S3's own repository is not gated. |

## The pipelines

| File | What it does |
|---|---|
| `docs/pipelines/prepare-vidu-s3-avatar-pro.vpipeline` | Fetches Avatar Pro and its shared components. |
| `docs/pipelines/prepare-vidu-s3-editing-pro.vpipeline` | Fetches Editing Pro and its shared components. |
| `docs/pipelines/prepare-vidu-s3-avatar-mini.vpipeline` | Fetches Avatar Mini and its shared components. |
| `docs/pipelines/prepare-vidu-s3-editing-mini.vpipeline` | Fetches Editing Mini and its shared components. |
| `docs/pipelines/vidu-s3-avatar.vpipeline` | `portrait.png` + `speech.wav` -> `vidu-s3-avatar.mp4`, with sound (Pro). |
| `docs/pipelines/vidu-s3-editing.vpipeline` | `source.mp4` + `reference.png` + an instruction -> `vidu-s3-editing.mp4`, with the source's sound (Pro). |
| `docs/pipelines/vidu-s3-avatar-mini.vpipeline`, `vidu-s3-editing-mini.vpipeline` | The same two graphs on Mini. |

## Step 1: get the model

```sh
export HF_TOKEN=...        # an account that accepted T5Gemma's terms
vpipe docs/pipelines/prepare-vidu-s3-avatar-pro.vpipeline
```

For Mini, run `prepare-vidu-s3-avatar-mini.vpipeline` (or
`-editing-mini`) instead.

Each record fetches only its own task and variant: its backbone, the
refiner the task's two variants share, and the LightVAE (plus the audio VAE
for Avatar). It registers the **task folder** (`avatar-pro/`,
`avatar-mini/`, `editing-pro/` or `editing-mini/`) under
`GensPI/Vidu-S3-<task>-<variant>`; the stage finds the shared folders from
there. Fetching both variants of a task into one place downloads the
refiner once. The three components from other repositories are fetched by their
own records: Wan2.2's VAE (the `Wan2.2_VAE.pth` file alone, not the 5B
video model beside it), wav2vec2-base and T5Gemma.

If you already have the repository, point `hf_dir` at its root and set
`task` (and `variant`: `pro` or `mini`, Pro by default), or at a task
folder. A task folder says its own variant; asking a Mini folder for
`pro` is refused.

## Step 2: make a clip

**Avatar.** Edit `vidu-s3-avatar.vpipeline`'s stage config:

| Key | Meaning |
|---|---|
| `image` | The picture that speaks. Any aspect; the clip keeps it. |
| `audio` | Its soundtrack, at least `duration` long. Any file FFmpeg reads, at its own rate; it is resampled to 48 kHz as the release does. |
| `duration` | Seconds, a multiple of 0.5. The clip has `24 x duration + 1` frames. |
| `prompt` | What the character does: a text, or a timeline as JSON, `[{"start": 0, "end": 2, "prompt": "..."}, {"start": 2, "end": 5, "prompt": "..."}]`. |
| `reference_timeline` | Optional pictures that take effect over time: a JSON file's path, or the array itself, `[{"start": 0.5, "images": ["hat.png"]}]`. Up to three pictures an entry. A file's relative paths are from its folder. |
| `resolution` | The backbone's area preset: `384`, `512`, `768` (a side), `360p` (480), `480p` (640), `540p` (720), `720p` (960), `1080p` (1440). The clip comes out at **twice** that, at the picture's aspect. A 512 square picture at `512` gives 1024 x 1024. |
| `seed` | The noise's seed. |

The stage has two outputs. The **frames** (planar u8 `[3, H, W]` at
24 fps, marked) go to `rgb-to-video`. The **soundtrack** goes straight to
`save-video`. The model writes no sound: the soundtrack is your audio, cut
to the clip and delayed by one frame, exactly as the release muxes it.

**Editing.** In `vidu-s3-editing.vpipeline`, set `video` (the source,
read at 24 fps the way the release reads it), `prompt` (the instruction),
and `reference_images` (up to two pictures; with none, the source's first
frame stands in, as in the release). `duration` cuts the source; by default
the whole source is edited. The graph muxes the source's own sound back in.

**More than one clip.** Wire the stage's `prompt` input. Each beat makes a
clip. A beat is a prompt (a string, or `{"text": ...}`), or an object
carrying any of the config's keys for that one clip, e.g.
`{"prompt": "...", "video": "take2.mp4", "seed": 7}`.
`seed_sequence` says how the seed moves from clip to clip.

## Memory

The stage runs the models **in turns**, so they never all sit in memory at
once:

1. **Condition**: T5Gemma encodes the prompt; for Avatar, the DAC encoder
   and wav2vec2 encode the soundtrack; Wan2.2's encoder encodes the
   pictures (and, for Editing, the source). Each encoder is released when
   it is done.
2. **Denoise**: the backbone writes every chunk of the clip at the
   preset's size, 8 steps a chunk.
3. **Decode**: the refiner doubles each window in 4 steps, and the
   LightVAE decodes it to frames as it goes.

**Pro.** The backbone is the large one: 29 blocks at width 4096, 28 of
them mixtures of 256 experts (8 picked per token). Its **trunk**
(everything but the experts) is held: 8.8 GB for Avatar, 5.5 GB for
Editing. Each MoE block's experts are **2.44 GB**.
vpipe holds as many of those as the box has room for after the rest of the
denoise. It **streams** the others from disk through two slots, reading the
next block while the GPU works on the current one. The least the backbone
can run in is its trunk plus that slot pair: **13.7 GB** for Avatar and
**10.3 GB** for Editing. Every block kept in memory beyond that is a block
not read from disk each step.

**Mini.** 24 dense blocks at width 4096, W8A8. Nothing streams: the whole
backbone is held, **16.6 GB** for Avatar and **11.5 GB** for Editing. On
disk it is larger (26 GB and 18 GB): its AdaLN projections, stored in
bfloat16, are folded at load into small per-step tables, as Pro's are.
Mini does not need a smaller box: Mini Avatar holds more than Pro
Avatar's floor, and Mini Editing about as much as Pro Editing's. What it
saves is disk traffic. Pro reads every streamed expert block at every
step, while Mini reads nothing during a run. Its working set is a little
under Pro's.

The working set grows with the preset, which squares the area. What the
stage books, beside the weights:

| Model | Denoise at 384 | Denoise at 768 | Decode at 768 | Condition at 768 |
|---|---|---|---|---|
| Avatar Pro | 7.3 GB | 27.4 GB | 21.1 GB | 8.5 GB |
| Avatar Mini | 5.7 GB | 22.0 GB | 21.1 GB | 8.5 GB |
| Editing Pro | 3.8 GB | 13.5 GB | 20.1 GB | 3.6 GB |
| Editing Mini | 2.8 GB | 10.6 GB | 20.1 GB | 3.6 GB |

The decode and condition phases run the same models for both variants, so
they book the same.

**On a 24 GB Mac.** These runs are on the M5 Ultra with the plan sized as
for a 24 GB box (`VPIPE_RAM_LIMIT_MB=24576`). That limit does not shrink
the box's own file cache, so a real 24 GB Mac may be slower. All are
Avatar, 10 s, `i8_gemm_tier: token` with Sage:

- **384**: Mini makes the clip in 59 s, peaking at 21.0 GB. Pro takes
  712 s, against 81 s with no limit: only a few of its expert blocks fit
  beside the rest, so it reads the others from disk at every step.
- **512**: both variants plan about 26 GB, over the box. The ceiling is
  the decode phase (the refiner at that size), which is the same for
  both. The stage warns and runs anyway. Mini peaked at 26.0 GB there, so
  a real 24 GB Mac would page.

So on 24 GB, Avatar is a 384 model, and Mini is the variant to run.

The denoise figure holds the history the backbone keeps per block (its keys
and values over earlier chunks). Those bookings were checked against the
GPU's own peak allocation, phase by phase, on full runs of both tasks at
384 (see "Accuracy").

## How it works

The release's pipeline is restated in C++ and Metal, component by
component:

- **Backbone.** In the W4A8 checkpoints, every projection is an int8
  weight, factored as a 3-bit magnitude times an 8-bit scale per 16 values.
  The activations are int8, per row, after a smoothing division. vpipe
  multiplies those codes as stored (`quant/vidu_w4a8.metal`; on an M5,
  `quant/vidu_w4a8_nax.metal`): int8 x int8
  products summed in 32 bits, folded once per segment, rounded once. The
  experts' second projection is stored as four rank slices; they are summed
  in f32 inside the GEMM, where the release adds per-rank bf16 partials.
  The router keeps the release's tie rule.
- **Mini's backbone.** Every block dense, its projections groupwise int8
  W8A8, multiplied as stored by the refiner's int8 GEMM. Mini Avatar
  differs from Pro Avatar in a few places, each followed as the release
  writes it: its rotary frequencies, the order of its attention keys,
  its reference pictures attending as one sequence, and its denoising
  loop, which runs in bfloat16 (Pro's runs in float32).
- **Refiner.** Groupwise int8 W8A8, its latent upscaler in f32. Both
  variants of a task use the same one.
- **Video VAE.** Wan2.2's causal encoder (`Wan2.2_VAE.pth`) and the
  LightVAE decoder, both streamed a frame (then four) at a time, as the
  release runs them.
- **Audio** (Avatar). The DAC encoder and wav2vec2-base run on the CPU in
  f32 (Accelerate), the way the release windows them.
- **Text.** T5Gemma's encoder: bidirectional Gemma-2 layers, no logit
  softcap (the release runs it through SDPA, which drops it). Only the
  prompt's token rows of the embedding table are read.
- **Media.** Picture resizes are Pillow's, the source's frame mapping is
  ffmpeg's `fps=24:round=up`, and the audio resample and caption JSON
  follow the release. Each was checked bit for bit against the library
  the release calls.
- **The mark.** By default `AI-generated` is drawn as the release's ffmpeg
  `drawtext` draws it: white at 15%, size `max(18, width / 32)`, 10 px in
  from the bottom right, with a 10% black shadow one pixel down and right.
  The font is CoreText's Helvetica. See "The watermark's keys" below.

## The watermark's keys

Every key defaults to the release's mark, so a graph that sets none of
them draws exactly what the release draws.

| Key | Default | What it does |
|---|---|---|
| `watermark` | `true` | Draw the mark. `false` sends the frames out unmarked, and the stage warns at each launch (see the licence above). |
| `watermark_text` | `AI-generated` | The text, one line of UTF-8. |
| `watermark_size` | `0` | The font size in pixels of the output frame, up to 4096. `0` is the release's `max(18, width / 32)`. |
| `watermark_opacity` | `0.15` | The text's opacity, over 0 and at most 1. Its black shadow is drawn at two thirds of it (the release's 0.10). |
| `watermark_position` | `bottom_right` | The corner: `bottom_right`, `bottom_left`, `top_right` or `top_left`. |
| `watermark_margin` | `10` | Pixels from the frame's edges to the text's box. At 0 or 1 the shadow is cut at the edge. |

The keys are checked when the graph loads. A mark too large for the clip is
refused once the clip's size is known, before the backbone runs.

## A live preview

`vidu-s3-generate`'s third port, `preview`, shows the clip as the
backbone makes it. After each rendered Euler step it carries the clip so
far -- the chunks committed, then the current chunk's clean estimate
`x - t v` -- decoded by a tiny autoencoder at the backbone's size (half
the clip's, before the refiner), as planar U8 RGB `[F, 3, H, W]` at the
clip's 24 fps (the frames so far, not slowed to the whole clip's length). The
backbone's latent is Wan2.2's, whitened by its statistics, so
madebyollin's `taew2_2` (catalogued, `madebyollin/taew2_2`) reads it, as
it reads MAGI-2's.

| Key | Default | What it does |
|---|---|---|
| `preview_vae` | unset | The tiny autoencoder that decodes it. Unset, nothing is booked or decoded; set with the port unwired, it is booked (a plan cannot see a port's consumers) but nothing is decoded. |
| `preview_every` | `1` | Render after every Nth forward; the last always. |
| `preview_max_edge` | `512` | Shrink the preview by the smallest whole factor that fits this edge (0: never). |
| `preview_frames` | `0` | Decode only the clip's first N frames (0: all). |
| `preview_limit` | `0` | At most this many previews a clip, the last included, spread evenly over the backbone's forwards: cut into N equal spans, one a span, so none before forward ceil(forwards / N) (0: no cap). |
| `preview_pace` | `step` | `playback`: besides, none sooner than the one before takes to play once at 24 fps (the frames it plays: `preview_frames` at most). The last forward's preview is always rendered. |

The port is push-style (DropOldest, depth 2): a preview nobody reads is
dropped, never waited for. The TAE is loaded at the first generation that
asks and let go as each denoise ends; its decode and the clip's latents
on the host are booked in the denoise phase, at each request's shape. The
refiner is not previewed.

**What it costs.** Each render decodes the WHOLE clip so far, so over a
long clip the work grows with the square of its length, and the TAE runs
on the GPU beside the backbone. On an M5 Max, Editing Mini of a 10 s
source at 1920 x 1056 (122 forwards over 61 chunks): the backbone took
95.3 s unwired and 118.5 s with a preview every step (99 rendered, the
rest dropped as later ones came), and the run's peak footprint rose from
21.0 to 25.1 GB. A 2 s clip costs next to nothing. For long clips set
`preview_limit` (20, say) and `preview_pace` to `playback`, or
`preview_every` higher.

## On an M5: matrix cores and the int8 tiers

On a GPU with matrix cores (M5 and later), Pro's W4A8 backbone GEMMs,
Mini's W8A8 backbone GEMMs and the refiner's W8A8 GEMMs run on the int8
matrix units. There is nothing to
switch on. The arithmetic is the simdgroup kernels' own: the same int8 x
int8 products summed in 32 bits, the same fold, one rounding. The output is
the same **bit for bit**, checked on every golden vector of all four
backbones and both refiners. At the release's shapes on an M5 Ultra the
backbone's W4A8 GEMMs run at 131-144 TOP/s (27-29 on the simdgroup
kernels) and the refiner's W8A8 at 162-190.

Two more parts run on the matrix units there, and are not bit for bit:

- the MoE router's logits, as three bfloat16 parts of each feature (so
  the sums keep float32's precision): the same picks and tie order as the
  restatement on its test rows, the weights 4e-6 from the one-kernel
  route;
- the LightVAE decoder's and the Wan2.2 encoder's convolutions (float16
  operands, float32 sums, as on other GPUs): 0.06-0.11x their bars, as
  before, at 2.1x (decode) and 2.3x (encode) the speed.

Four further keys trade accuracy for speed. All four are **lossy**, need
matrix cores, and do nothing on other GPUs:

| Key | What it does |
|---|---|
| `sage_attn` | SageAttention's int8 Q.K for the backbone's attention (the video over every key, and Editing's source over its own) and the refiner's joint attention. |
| `sage_pv8` | With `sage_attn`, the P.V in int8 too. |
| `i8_gemm`, `i8_gemm_tier` | T5Gemma's projections on the int8 GEMM tiers: `accurate`, `fast`, `token`, `token_plain`. The backbone and refiner are int8 as released, whatever this says. |
| `autotune` | `false` takes the int8 `accurate` tier's believed-fastest split instead of timing one, so a run repeats exactly. |

**Where Sage engages.** Sage pays only on long attentions, so it engages
from 4096 query rows. A backbone chunk at a preset of side *s* holds about
*s*² / 256 tokens per latent frame, three frames for Avatar and one for
Editing. So:

- the refiner takes it at every preset;
- Avatar's backbone takes it from `480p` up;
- Editing's backbone takes it only at `1080p`.

On the M5 Ultra the kernel loses below that line: 0.93x at 1024 rows,
even at 2048. Above it, 1.18x (Q.K) and 1.25x (with P.V) on a 768
Avatar chunk, and 1.36x and 1.63x on the refiner's attention at 768. The
release itself runs Avatar's backbone attention through SageAttention on
CUDA (int8 Q.K, fp8 P.V). vpipe's default is the exact attention.

**Accuracy**, as a multiple of the reference's bfloat16 distance from
float32. The goldens lower the 4096-row line so every attention takes the
tier:

| Component | `sage_attn` | `+ sage_pv8` |
|---|---|---|
| Avatar backbone | 0.99 | 1.13 |
| Editing backbone | 0.96 | 1.06 |
| Avatar Mini backbone | 1.18 | 1.30 |
| Editing Mini backbone | 0.99 | 1.09 |
| Avatar refiner | 1.00 | 1.03 |
| Editing refiner | 1.00 | 1.00 |

T5Gemma's tiers on the real 9B encoder, as multiples of the reference's
bfloat16 distance (the median row / the 90th-percentile row, over the
release's two example prompts and two short texts):

| `i8_gemm_tier` | Median row | 90th-percentile row | A 614-token prompt |
|---|---|---|---|
| (off) | 0.93 - 1.02 | 0.76 - 1.05 | 0.31 s |
| `fast` | 1.93 - 2.14 | 1.67 - 2.27 | 0.25 s |
| `token` | 3.37 - 3.61 | 2.53 - 3.65 | 0.25 s |
| `token_plain` | 19 - 24 | 9 - 27 | 0.25 s |

All 2,352 of its GEMMs take the tier (42 layers, from the 1024-row floor
on `accurate`, which a prompt this short does not reach). Held int8, its
projections take half the memory: 8.3 GB against 16.6. **Do not use
`token_plain` here**: Gemma's hidden states carry outlier channels, and
one unrotated scale per token cannot hold them. The stage warns when it is
chosen. The encoder is a fraction of a second either way, so `fast` buys
little.

**Speed** on an M5 Ultra (256 GB), measured with the first matrix-core
GEMMs (the per-phase table below has the current ones). These runs used
the full Pro stacks off an external Thunderbolt drive, with every MoE
block held. Times are
seconds of compute, each phase less its model's load. Loading took a
further 17.4 s (Avatar backbone), 15.6 s (Editing backbone), 4.1 s and
2.1 s (the refiners). The caption was a stand-in (random rows of the
encoder's width), which changes nothing the backbone times.

| Clip | Phase | Matrix cores off | On (default) | + `sage_attn` + `sage_pv8` |
|---|---|---|---|---|
| Avatar 384: 25 frames, 960 x 608 | backbone | 10.6 | 5.4 | 6.1 |
| | refine | 8.3 | 4.8 | 4.9 |
| Editing 384: 16 frames, 1024 x 576 | backbone | 9.5 | 4.6 | 4.6 |
| | refine | 9.9 | 4.7 | 4.7 |
| Avatar 768: 25 frames, 1952 x 1216 | backbone | 32.7 | 16.0 | 15.1 |
| | refine | 41.6 | 25.7 | 21.0 |
| Editing 1080p: 16 frames, 3840 x 2144 | backbone | | 45.7 | 39.0 |
| | refine | | 130.8 | 109.6 |

So the matrix cores halve the compute at every size. Sage adds 6-19% where
it engages, and nothing at 384, where only the refiner takes it.

**Where a clip's time goes.** At its end the stage logs each phase's
seconds and, for the GPU's work, its floating-point operations and
TFLOP/s, read from the models' own counts. Those counts are what the
process-wide FLOP/s meter is credited with, and the log checks the two
agree. One run on the M5 Ultra: Avatar, 10 s (241 frames) at 1920 x 1088
(the `540p` preset from a 16:9 picture), `i8_gemm_tier: token`,
`sage_attn` and `sage_pv8`, the real T5Gemma, every MoE block held, the
weights read from an external PCIe drive:

| Phase | Seconds | TFLOP | TFLOP/s |
|---|---:|---:|---:|
| VAE load | 0.37 | | |
| pictures: VAE encode | 0.30 | 4.41 | 14.5 |
| soundtrack: decode + resample (CPU) | 0.01 | | |
| prompt: T5Gemma load | 2.82 | | |
| prompt: T5Gemma encode (35 tokens) | 0.06 | 0.58 | 9.3 |
| soundtrack: DAC + wav2vec2 (CPU) | 1.87 | | |
| backbone load | 17.39 | | |
| backbone: 62 forwards over 21 chunks | 101.98 | 11,533.0 | 113.1 |
| refiner load | 4.51 | | |
| refine: upscaler + DiT, 20 windows | 101.93 | 14,710.4 | 144.3 |
| LightVAE decode, 241 frames | 12.14 | 585.0 | 48.2 |
| VAE re-encode of each window's last frame | 4.11 | 67.6 | 16.4 |
| frames to bytes + the mark, the refine's host work (CPU) | 0.50 | | |
| weights let go | 3.28 | | |
| the rest | 1.16 | | |
| **all** | **252.4** | **26,900.9** | **106.6** |

The GPU's phases alone come to 220.5 s, 122 TFLOP/s. Half the backbone's
and the refiner's time is attention (Sage's int8 Q.K and P.V, ~140-155
TFLOP/s counted as the exact attention's FLOPs); their GEMMs run at
100-135 (the backbone's, with its MoE) and 160-185 (the refiner's).
Loading the backbone (17.4 s) is the drive's: from an internal SSD it
would be several times quicker.

Avatar Mini, the same clip and settings: **208.4 s**. Its backbone loads
in 7.0 s and runs the 62 forwards in 72.3 s (9,215.9 TFLOP at 127.5
TFLOP/s), against Pro's 102.0 s. The refine and the decode run the same
models as Pro's: 96.5 s and 11.9 s.

Elementwise work is not counted, nor is anything on the CPU (the audio
encoders run there). A causal convolution counts only the taps that read
the clip, not its zero padding, so the figure is the same on every GPU.
Neither half of the VAE runs the taps that read only zero padding: a
session's first chunk skips them, which changes no bit.

Sage's operands are booked where it engages: in the decode phase at every
preset, and in the denoise from the presets above. Those bookings, too, were
checked against the GPU's peak growth.

## Sparse attention: Sol-Attn

The backbone's video attention reads every key it has: the history of
earlier chunks, the chunk itself and the conditioning (Avatar's pictures,
soundtrack and caption; Editing's source, pictures and caption). Over a
long clip that attention is half the backbone's time.
[**Sol-Attn**](https://nvlabs.github.io/Sana/Sol-Attn/), the training-free
sparse attention from NVIDIA's Sana project, cuts it. One key on
`vidu-s3-generate`:

```json
"sol_attn": true
```

**What it does.** Per block of keys it keeps the keys' centroid and the
values' mean, and scores every block against them at a fraction of the
dense cost. A block above a threshold is attended **exactly**; one below is
folded into the same softmax as if its keys all carried the centroid's
score. Nothing is dropped and there is no second pass. `sol_tau` sets the
threshold in standard deviations of that score's spread: **higher keeps
fewer**. It is **lossy**, and off by default.

**What stays exact, whatever `sol_tau` says:** the conditioning (every
caption, picture, soundtrack and source key), the blocks near each query's
own frame, the first block of the stack, and every attention too short to
route (under 16 key blocks).

**And the forward that commits a chunk.** A chunk's last denoising step
writes the keys and values every later chunk reads as history. Routed, its
error stays in the history and compounds chunk after chunk. In a 10 s
Avatar clip that showed as specks scattered over the backdrop from about
frame 140 on. So that forward runs dense unless `sol_route_commits` is
set.

| Key | Default | What it does |
|---|---|---|
| `sol_attn` | `false` | Route the backbone's video attention. |
| `sol_tau` | `1.0` | The threshold, in standard deviations. Higher keeps fewer blocks exact. |
| `sol_tau_steps` | `""` | A threshold per step of each chunk, comma-separated, in denoising order; the last value holds past the list. |
| `sol_dense_steps` | `0` | Each chunk's leading steps left dense. |
| `sol_dense_layers` | `1` | Leading blocks of the stack left dense. |
| `sol_threshold` | `diag` | How the threshold is computed: `diag` (per channel) or `exact` (the key centroids' full covariance). |
| `sol_key_block` | `0` | Keys per block: 32 or 64 (0 takes 64). |
| `sol_local_radius` | `1` | Key blocks either side of a query's own kept exact. |
| `sol_route_commits` | `false` | Route the committing forward too (see above). |

It runs on every GPU. On an M5 it composes with `sage_attn` /
`sage_pv8`: the exact half takes Sage's int8 where the dense attention
would (from 4096 query rows). Editing's source attention is not routed;
the refiner has keys of its own (below).

**What it saves.** The same 10 s Avatar clip as in "Where a clip's time
goes" (241 frames at 1920 x 1088, `i8_gemm_tier: token`, `sage_attn` +
`sage_pv8`, every MoE block held, M5 Ultra), one run each:

| Arm | Key blocks kept | Backbone (s) | Whole clip (s) |
|---|---:|---:|---:|
| dense | | 101.9 | 247.3 |
| `sol_tau` 1 | 20.7% | 81.9 | 227.0 |
| `sol_tau` 0 | 47.8% | 90.4 | 234.7 |
| `sol_tau` 1, `sol_route_commits` | 20.9% | 72.8 | 217.3 (specks) |

So **1.24x on the backbone** at `sol_tau` 1, 8% on the whole clip: the
refine (100 s) and the rest are untouched. The backbone's TFLOP/s reads
lower with Sol on (98.6 against 113.1), because the meter counts only the
key blocks attended exactly and not the routing.

**What it does to the clip.** Both dense-commit runs are clean, a different
take of the same scene. They sit 22-23 dB from the dense clip, as any
change of arithmetic over 62 forwards does. Frame to frame they move as
the dense one does (the median step between frames 1.92 and 1.87 against
1.88), and they hold as much fine detail on the face (the Laplacian's
variance 319 and 331 against 299). Judge a setting by watching the clip:
per forward, the goldens' tiny noise-token grids read 4-6x the
reference's bfloat16 distance at `sol_tau` 1 (Mini's 2-7x), which says
little about a real picture.

Mini takes the same keys, routed the same way.

### The refiner

The refiner's joint attention can be routed too, on keys of its own:

```json
"refine_sol_attn": true
```

The video's queries are routed over every key; the audio's (Avatar's
soundtrack rows) are attended dense. The audio's keys stay exact, and so,
with `refine_sol_exact_reference` (on by default), do the window's clean
leading frames: the reference picture in the first window, the previous
window's last frame after it. The refiner keeps no history, so a routed
error stays in its window and nothing compounds. The routing knobs
`sol_key_block`, `sol_threshold` and `sol_local_radius` are shared with
the backbone's.

| Key | Default | What it does |
|---|---|---|
| `refine_sol_attn` | `false` | Route the refiner's video queries. |
| `refine_sol_tau` | `1.0` | The threshold, as `sol_tau`. |
| `refine_sol_dense_layers` | `1` | Leading refiner blocks left dense. |
| `refine_sol_exact_reference` | `true` | Keep the window's clean frames exact. |

The same clip, M5 Ultra, one run each:

| Arm | Refiner's key blocks kept | Refine DiT (s) | Whole clip (s) | From the dense clip |
|---|---:|---:|---:|---|
| dense | | 96.3 | 247.3 | |
| `refine_sol_tau` 1 | 41.7% | 72.8 | 223.5 | 48.9 dB |
| `refine_sol_tau` 2 | 29.9% | 67.7 | 218.3 | 42.3 dB |
| `sol_tau` 1 + `refine_sol_tau` 1 | 41.7% (the backbone 20.7%) | 72.3 | 201.2 | 22.3 dB |

So **1.32x on the refine** at `refine_sol_tau` 1, and with the backbone's
routing too **1.23x on the whole clip**. The refiner's routing hardly
moves the picture: 48.9 dB from the dense clip on the same backbone output
(the worst frame 47.1 dB), its difference following fur and whiskers with
no block pattern. With both routed the clip is the backbone's routed take
(22.3 dB from dense, as that take is on its own), and refining it routed
sits 48.7 dB from refining it dense.

`refine_sol_tau` 2 buys another 7% on the refine, and the frames stay clean
(the worst 38.5 dB from dense), but the fur is drawn again strand by
strand, and it changes more from frame to frame: the face's fine detail
moved 12% more between frames than in the dense clip (3% at
`refine_sol_tau` 1), which reads as shimmer in the fur. Watch it before
choosing it. The refine's TFLOP/s reads lower with routing on (138 against
153), for the reason the backbone's does.

Routing the clean frames too (`refine_sol_exact_reference: false`) cost
the goldens 2.5-4x the error at a like share of blocks kept, which is why
it is on.

## Across hosts

`tensor_parallel` makes this stage one rank of a clip split between
machines. Each rank holds a share of the backbone's and the refiner's
attention heads, and the feed-forward rows that go with them. The ranks
add each other's partial sums through a transport that a plugin
registers. vpipe ships no transport of its own.

```json
"tensor_parallel": {"rank": 0, "ranks": 2, "heads": [0, 16],
                    "transport": "<the plugin's name>", "params": {}}
```

- **The share.** Without `heads`, the 32 heads are split evenly. Pro's
  backbone is stored for the release's four ranks, so a Pro share must
  be whole quarters (multiples of 8 heads). Mini and the refiner take any
  boundary. `ffn` is refused: the feed-forward follows the heads.
- **Every rank makes the whole clip.** The text, the soundtrack, the VAE
  encode, the decode and the mark run whole on each rank, and each rank
  emits the same frames. Give every rank the same prompt, files, seed and
  settings. `checkpoint_id: true`, set alike on every rank, makes the
  ranks check that they all run the same checkpoint before the first
  partial crosses.
- **One channel a clip.** The backbone's exchanges come first and the
  refiner's follow on the same channel.
- **Memory.** Each rank books and holds its share of both models: the
  backbone's floor, its experts and the refiner. The conditioning
  models and the VAE are held whole on each rank. Measured, a rank of
  two holds what it claims to within 16 KB (Pro Avatar at 16 of 32
  heads: 7.50 GB of the backbone with every MoE block streamed, the
  refiner 5.12 GB), and its run and refine stay within what it books.

The ranks' clips are bit-identical to each other. Against the unsplit
model, rounding each partial to bf16 before the sum is the one
difference (the release's own four ranks add bf16 partials too). On the
goldens a split's first forward lands 0.71-1.10x the reference's own
bf16-against-fp32 distance from the unsplit model, Sol-Attn, SageAttention
and the refiner included. Later forwards read keys earlier ones wrote, so
the roundings compound as the reference's own bf16 run's do: 0.87-1.40x
(the 1.40x Mini Editing cut in half on an M5 Ultra; the same model cut 12
and 20 reads 0.95x). A whole 1 s Avatar clip made by two ranks in one
process came out 41.9 dB from the unsplit clip on Pro (16 heads each)
and 36.6 dB on Mini (12 and 20), with the soundtrack unchanged.

## Accuracy

Each component is held to a restatement of the release's own code run in
float32. The bar is that restatement's own bfloat16 error: vpipe's
distance from float32, divided by the reference's bfloat16 distance from
float32. Under 1.0 means vpipe is closer to float32 than the reference's
own bfloat16 run.

| Component | Distance (x the bfloat16 bar) |
|---|---|
| Avatar backbone, 8 forwards (blocks 0, 1, 28; the routes float32 picks, forced) | 0.59 - 1.17 |
| Editing backbone, 9 chunks x 2 evaluations | 0.82 - 0.99 (velocities), 0.65 - 0.93 (cached keys) |
| Avatar Mini backbone, 29 forwards over 10 chunks (blocks 0, 1, 23) | 0.82 - 1.02 (velocities), 0.77 - 0.90 (cached keys, video) |
| Editing Mini backbone, 9 chunks x 2 evaluations (blocks 0, 1, 23) | 0.88 - 1.03 (velocities), 0.59 - 0.98 (cached keys, video) |
| Refiner, a step (both tasks) | 0.86 - 0.95 |
| Wan2.2 encoder + LightVAE decoder | 0.06 - 0.11 |
| DAC encoder / wav2vec2 | ~1e-5 / ~1e-3 of the bar |
| T5Gemma 9B encoder, the release's two example prompts (614 and 631 tokens) and two short texts; the median / 90th-percentile row | 0.93 - 1.02 / 0.76 - 1.05 |

Mini has no experts, so its goldens need no forced picks. Each covers the
loop's whole history: the sink, the cache filling and its first trims.

Expert routing is decided by near ties that bfloat16 flips run to run, so
the Pro backbone goldens force float32's picks on both sides and compare per
forward. Never compare trajectory endpoints: an 8-step endpoint is one draw
of a chaotic sum.

T5Gemma's encoder is held by its rows, not by the whole output. A few rows
of a long prompt are hypersensitive to rounding order: the five worst of
614 carry 36 - 74% of the squared error in every arm, and the reference's
own bfloat16 puts one row of its 631-token example 1.06 from float32.
Which rows those are is luck, so the whole output's distance ranged 0.52x
to 1.41x of the bar across arms whose every typical row agreed. The median
and 90th-percentile rows are what the test holds; the whole output is held
only to 2x. The tokenizer gives the reference's ids exactly on all four
texts.

The whole stage was run end to end on an M4 Pro (64 GB, simulated at
40 GB), at preset 384, on both full Pro stacks streamed from an external
Thunderbolt drive:

- Avatar: 25 frames (1 s) at 960 x 608 in 158 s. Condition took 1.7 s, the
  backbone 106 s (5 of 28 MoE blocks held, 23 streamed) and the refine 50 s.
- Editing: 16 frames at 1024 x 576 in 157 s. Condition took 2.3 s, the
  backbone 108 s (8 held, 20 streamed) and the refine 47 s.

The GPU's peak growth in each phase stayed within what the plan booked.
Those two runs fed the backbone a stand-in caption (random rows). With
T5Gemma's own, an Avatar clip from a picture and a 3.5 s soundtrack, 85
frames at 768 x 768: condition 4.3 s (a 35-token caption), backbone 293 s
(5 MoE blocks held, 23 streamed) and refine 162 s, 7 m 39 s in all. Two
runs gave the same frames.

The encoder alone, real weights: 16.6 GB held (booked to the byte), a
614-token prompt in 1.85 s on the M4 Pro and 0.31 s on an M5 Ultra.

## Limits

- **The quantized backbones only.** The bf16 backbones the repository
  also carries are refused by name.
- **Offline only.** There is no live session, no camera input, and no
  S3-Director (the release's prompt writer).
- **No Neural Engine tier.**
- **Mini Avatar can drift on long clips at the larger presets.** Every
  run below is 10 s, with one prompt, picture and soundtrack:
  - At `540p`, seed 42 swapped the dark backdrop for a lit hall at chunk 7
    (frame 76), and seed 7 grew streaks along the top edge from chunk 13.
  - At `768`, a second cat appeared at chunk 6.
  - Pro, with the same inputs and seed 42 at `540p`, kept its backdrop,
    and Mini kept it at `384`.
  - It starts in the backbone's latents, and runs the same with or without
    the int8 tiers.

  The goldens match the release through the first cache trim, but only on
  a small grid. A full-size comparison needs the release's CUDA path, so
  whether its own Mini drifts the same way is not known.
- **The int8 text tiers are measured on the encoder's output only** (see
  "On an M5"); what `fast` or `token` do to a finished clip is not.
- **Noise.** The backbone's noise is drawn as the release draws it (torch's
  CPU generator, seeded once). The release draws the refiner's from CUDA's
  generator, which cannot be reproduced here; vpipe draws it from torch's
  CPU one. So a seed gives the release's low-resolution clip but not its
  exact refinement.
