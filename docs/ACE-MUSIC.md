# ACE-Music V1 Flash on Apple Silicon

**ACE-Music V1 Flash** writes songs: a description of the music and a set of
lyrics in, a 48 kHz stereo song with vocals and accompaniment out, up to ten
minutes long. It is a model from [TimeDomain](https://acemusic.ai)
([ACE-Music/ACE-Music-V1-Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash))
in three parts:

- a **2B language model** derived from Qwen3.5-2B-Base, whose middle 8 of 24
  layers run twice per token with a learned "loop" between the passes. It
  first **plans** the song (tempo, key, metre, length, language), optionally
  writes an **ABC score**, then writes the music itself as 25 Hz codes;
- a **DiT** that renders those codes as 25 Hz audio latents, in overlapping
  windows, conditioned on the description and the lyrics through two text
  towers;
- a **decoder** that turns the latents into 48 kHz stereo.

vpipe runs all three on-device through its **metal-compute** backend: its
own Metal kernels, no Python and no third-party tensor runtime in the
forward pass.

**The weights are under the ACE Music v1 Flash Community License Agreement**
(TimeDomain, Inc.; `LICENSE` in the model folder — the reference's *source
code* is Apache 2.0, `LICENSE-APACHE-2.0.txt`). In short, and read the
license itself before you publish anything you make:

- Use, modification and redistribution are worldwide and royalty-free.
  Redistributing the model (or a derivative) needs a copy of the agreement,
  notices on files you changed, and a NOTICE file carrying its attribution
  line.
- A product or service you offer to others that uses it must show **"ACE
  Music" linked to https://acemusic.ai** (for a command-line tool: in its
  help or version output and its documentation).
- Commercial use is permitted. Once your annual revenue passes **USD
  500,000**, you must notify support@acemusic.ai within 30 days and obtain a
  separate license within 90.
- A **music-generation service** — an API, SDK, hosting or a website whose
  main purpose is generating music — needs a separate written license
  whatever the revenue (music inside a product whose main purpose is
  something else, a production service delivering finished works, and free
  non-monetized research or demos are excepted).
- You may not use the model or its outputs to train another model (except
  for detection or watermarking). TimeDomain claims no rights in what you
  generate. An acceptable-use policy applies (among it: no imitating a real
  singer without consent).

## What you need

| | |
|---|---|
| **Machine** | Apple Silicon Mac (M-series). On a Mac whose memory cannot hold both halves of the model with a song's working set, the language model and the DiT take turns (see [On a smaller Mac](#on-a-smaller-mac)). |
| **Memory** | Weights held: the DiT and its two text towers **4.6 GB**, the decoder **0.4 GB**, and the language model **1.2 GB** (`lm-mlx-4bit`), 2.2 GB (`lm-mlx-8bit`) or **4.0 GB** (`lm`, bf16), and the drafter **0.8 GB** unless `drafter` is off. On a Mac of 32 GB or more the 8-bit language model is the default, below that the 4-bit one. A song's working set comes on top: MEASURED for a 10 s song with the 4-bit language model, the plan books 7.5 GB in all and the GPU grew 6.8 GB; a 40 s song 8.4 GB booked, 6.9 GB grown. Drafting books ~0.5 GB more (the drafter's cache sized for the longest stage, the verify's DeltaNet ring, its taps); MEASURED for an 8 s song it grew 0.16-0.19 GB past the same song written plain. |
| **Disk** | **~16 GB** — the three precisions of the language model, the DiT, the decoder and the drafter (0.8 GB held). The repository also lists int8 / int4 / FP8 / MXFP8 builds of the language model for other runtimes; `prepare-ace-music` fetches only what runs here. |
| **Build** | An Apple Silicon build of vpipe — the default on arm64 macOS. See the main [README](../README.md). |
| **Account** | None. The repository is public and ungated. |

## The pipelines

- **[`prepare-ace-music.vpipeline`](pipelines/prepare-ace-music.vpipeline)**
  — fetch the model. Run once.
- **[`ace-music-text-to-music.vpipeline`](pipelines/ace-music-text-to-music.vpipeline)**
  — a description and lyrics in, `ace-music-song.m4a` and its score
  `ace-music-song.abc` out.
- **[`ace-music-instrumental-4bit.vpipeline`](pipelines/ace-music-instrumental-4bit.vpipeline)**
  — an instrumental (no lyrics) from the 4-bit language model, the
  smallest footprint.

Any of them runs from the terminal with `vpipe --launch <file>` or opens with
**Load** in the web UI's Pipeline Manager.

## Step 1 — get the model

```sh
vpipe --launch docs/pipelines/prepare-ace-music.vpipeline
```

One fetch, `ACE-Music/ACE-Music-V1-Flash`, pinned to the files that run here.

## Step 2 — write a song

Edit `style` and `lyrics` on the `generate-audio` stage, then:

```sh
vpipe --launch docs/pipelines/ace-music-text-to-music.vpipeline
```

### The shape of the graph

```
ace-music-model-config ─▸ generate-audio ─┬─▸ audio-vae-decode ─▸ save-audio   the song
                                          └─▸ save-text                        its score
```

`generate-audio` runs the language model and the DiT. With `streaming` on
(the default) the DiT renders its first window once the language model has
written 256 latent rows (about 10 s of music), and each later window as the
codes for it arrive; every window goes out on `audio_latent` as it is
rendered, its place in the song in the beat's `ace_music_window` sideband.

`audio-vae-decode`, pointed at the same model folder, decodes each window as
it arrives and joins the windows as the reference does (a linear cross-fade
over the re-rendered context). By default it hands on **one PCM beat per
song**, at the song's end, so `save-audio` writes one file a song. Set its
`stream_pieces: true` to hand on each window's settled PCM as soon as it is
decoded instead — for a live player; the pieces joined are the same samples.

`ace-music-model-config` is optional: unwired, the model runs as published.

### Writing the prompt

**`style`** is the description: genre, tempo, key, mood, instrumentation,
the voice. Free text; the example uses

> Genre: acoustic pop. BPM: 96. Key: C major. Warm and intimate, building
> gently into a wide final chorus. Vocals: a soft, breathy female lead; ...

**`lyrics`** are sectioned with headers on their own lines (`[verse]`,
`[chorus]`, `[bridge]`, `[intro]`, `[outro]`, ...). Empty lyrics, or lyrics
with no words outside the headers, make an **instrumental**.

The language model's plan names the lyrics' language. When it names none
— and when the graph does not say one either — the lyrics are sung as
**English**, and the stage warns, naming the `language` key. (The reference
guesses with `py3langid` there, which is not ported.) For lyrics in another
language, set `language` (an ISO 639-1 code: `zh`, `ja`, `ko`, `de`, ...) on
`ace-music-model-config` or in the prompt beat. An instrumental needs none.

A **prompt beat** on `generate-audio`'s `prompt` port can carry, per song,
any of `style` (or `caption`), `lyrics`, `language`, `duration` (seconds;
else the plan's), `bpm`, `keyscale`, `timesignature`, `instrumental`
(true drops the lyrics), `score` (`on` / `off`, or a score of your own — a
cover), and `seed`. What the beat gives, the language model's plan does not
re-decide.

## The knobs

On **`generate-audio`**:

| key | default | what it does |
|---|---|---|
| `hf_dir` | — | The model folder or `ACE-Music/ACE-Music-V1-Flash`. |
| `style` | — | The description. Required. |
| `lyrics` | — | The lyrics; empty for an instrumental. |
| `abc` | — | A score of your own (a cover): the language model writes the music to it. |
| `cot` | — | `off` skips the score (the plan, then the music). |
| `seed` | 0 | The draws of the plan, the score and the music codes, and the DiT's noise. A song is reproducible for a seed on one machine; it is not the reference's song for that seed (see Verification). |
| `max_seconds` | 0 | A cap on the song's length; 0 is the model's 600 s. The plan chooses the length within it. |

On a Mac with GPU matrix cores (the M5 family), the DiT's backbone takes
the same acceleration keys as the image and video stages:

| key | default | what it does |
|---|---|---|
| `i8_gemm` | false | The backbone's six projections (q/k/v, output, the DeltaNet in and out, gate/up, down) as int8 GEMMs. The two text towers stay as they are (the lyric tower in bf16). |
| `i8_gemm_tier` | accurate | `accurate` (16-bit weights quantized per call; only from 1024 rows, so a real window's 768 rows stay 16-bit), `fast` (weights held as rotated int8 at groups of 512), `token` (int8 per weight row x per token after a Hadamard rotation) or `token_plain` (the same unrotated). The last three hold the backbone in 1.5 GB where 16-bit takes 2.9. |
| `sage_attn` / `sage_pv8` | false | The backbone's attention QK^T in int8 (K smoothed), and with `sage_pv8` the P*V too. |

MEASURED on an M5 Ultra over the golden's two streaming windows, distance
from the reference's fp32 against the reference's own bf16: 16-bit 0.22x,
`accurate` 2.5x, `fast` 3.7x, `token` 2.3x, `token_plain` 7.3x, Sage 1.1x,
Sage + int8 P*V 1.5x, `token` + both 2.2x. Speed, a 768-row window / a
three-minute song's 10 windows: 16-bit 0.76 s / 7.1 s (52 TFLOP/s),
`token` 0.46 / 4.3 s (86 TFLOP/s, 1.65x), Sage + int8 P*V 0.78 / 7.3 s
(no gain: 768 rows is under the size where Sage pays), `token` + Sage +
P*V 0.48 / 4.5 s. So `i8_gemm: true` with `i8_gemm_tier: token` is the one
worth setting; listen to it first. On a Mac without matrix cores the keys
are declined with a line in the log. `ane_ffn` and `sol_attn` are not
wired for ACE-Music (the stage says so when they are set); the other
`generate-audio` keys are YuE2's or MiniMax-Music3's and do nothing here.

On **`ace-music-model-config`** (every key optional; unset is the release's):

| key | default | what it does |
|---|---|---|
| `lm` | 8-bit from 32 GB, else 4-bit | `lm` (bf16), `lm-mlx-8bit` or `lm-mlx-4bit`. A folder not installed falls back to one that is. |
| `loop_depth` | 2 | How many times the looped core runs a token: 1, 2 or 3. |
| `score` | on | Whether the language model writes an ABC score before the music. A request's own score is always used. |
| `plan_temperature` / `_top_k` / `_top_p` | 1.0 / 30 / 0.9 | The plan's sampler. |
| `score_temperature` / `_top_k` / `_top_p` | 0.7 / 30 / 0.9 | The score's sampler (with a 1.005 repetition penalty over its last 100 tokens). |
| `music_temperature` / `_top_k` / `_top_p` | 1.0 / 100 / 0.95 | The music codes' sampler (with a 1.2 penalty over the last 50). |
| `steps` | 15 | The DiT's sampler steps (third-order Adams-Bashforth; 16 forwards at 15). |
| `redo` | 16 | Context rows each streaming window re-renders and cross-fades: 12, 16 or 32. |
| `fixed_window` | false | Every window 768 latent rows (else a first window of 256, then hops of 512). |
| `streaming` | true | false: one DiT pass over the whole song once its codes are written. |
| `language` | the plan's | The lyrics' language for the DiT. |
| `drafter` | auto | Speculative decoding of the language model with the checkpoint's DSpark drafter (`drafter/`): `auto` loads it for the bf16 language model (`lm`) alone — on the 8-bit and 4-bit packs a round of verified rows costs more than it saves (see What it costs) — and measures, stage by stage, how many drafts a round pay, letting it go for the rest of a stage where none do; `on` loads it whatever the model and drafts at least one a round; `off` never loads it. Greedy, the plan, the score and the music are the plain decode's token for token; sampled, see `draft_acceptance`. |
| `draft_acceptance` | rejection | How a sampled round keeps the drafter's tokens: `rejection` samples each draft from the drafter's own distribution under the stage's recipe and keeps it with probability min(1, p / q), a rejected row redrawn from the normalized max(0, p - q) — the song follows the model's distribution (a chi-square test holds the kept-and-redrawn tokens to the model's distribution) but not the plain decode's draws; it keeps ~1.9-2.1 music tokens a round where `exact` keeps 1.2. `exact` keeps a draft while the model's own draw equals it: the plain decode's song token for token from the same seed. Greedy sampling is the plain decode either way. |

On **`audio-vae-decode`**: `stream_pieces` (false), as above.

## On a smaller Mac

The two halves — the language model, and the DiT with its towers — are only
needed one after the other when the Mac cannot hold both with a song's
working set and a 6 GB cushion. Then `generate-audio` holds them IN TURN:
the language model writes the whole song's codes, is let go, and the DiT
loads to render the windows; the next song starts with the language model
again. The memory plan books each half in its own phase. The decision is the
engine's, from the Mac's total memory before anything loads, and the log
says when it is taken; `VPIPE_ACE_MUSIC_SWAP=0` or `1` pins it for a test.
Taking turns, nothing is rendered while the codes are written, so the first
audio comes later.

## What it costs

MEASURED on an M4 Pro (64 GB), Release build:

| | |
|---|---|
| **The language model** | prefill ~1430 tok/s at 257 tokens, 1450-1560 at 2048; decode (plan / score / music tokens a second) bf16 48.9 / 48.9 / 58.5, 8-bit 84.3 / 84.3 / 99.0, 4-bit 135 / 135 / 154. A three-minute song (full lyrics, score on: a 203-token plan, a 1790-token score, 4500 music tokens): bf16 124 s, 8-bit 76 s, 4-bit 49 s. |
| **The drafter** | A three-minute song's language model, tokens a second plain / drafter (rejection, two drafts a round) / drafter (exact): bf16 music 57.6 / 70.4 / 44.3, score 47.5 / 59.4 / 57.6; 8-bit music 94.5 / 82.4 / 51.3; 4-bit music 142.8 / 143.3 / 86.7. Rejection keeps 1.94-2.05 music tokens a round, `exact` 1.12-1.29; the plan and score 2.3-3.2 either way. So the drafter pays on the bf16 model alone (1.22x a music token, a round 4.3 ms of drafting + 22.7 ms of verify against a 17.3 ms step), which is all `auto` loads it for; on the packs a 3-row verify costs ~1.8 steps and `auto`'s measurement lets it go after ~50 music tokens. |
| **The DiT** | a 768-row window 6.6-6.9 s (16 forwards); a three-minute song's 10 windows 61 s (367 TFLOP at 6.0 TFLOP/s, the M4 Pro's GEMM rate); the text towers 0.07 s. |
| **The decoder** | a three-minute song 49-50 s (3.6x real time). |
| **A whole song** | the example graph from the CLI, 8-bit language model: a 154 s song (a 144-token plan, a 1526-token score, 3851 music tokens) in 3 m 21 s — the language model 126 s with the DiT's 9 windows (63.5 s) rendered beside it, then the decode. The plan's peak: 9.9 GB. |

MEASURED on an M5 Ultra (256 GB), Release build. The language model's
prefill runs on the matrix cores (matmul2d GEMMs, the NAX attention), the
DiT's GEMMs on matmul2d with the bias in the tile, its attention on NAX:

| | |
|---|---|
| **The language model** | prefill 2048 tokens ~15,000 tok/s (all three precisions); decode (plan / score / music tokens a second) bf16 154 / 154 / 176, 8-bit 212 / 211 / 249, 4-bit 320 / 320 / 349. A three-minute song's language model: bf16 41 s, 8-bit 29 s, 4-bit 21 s. `VPIPE_I8_GEMM=1` engages int8 prefill GEMMs (8-bit 1.08x at 2048 tokens) but a song's prompts are a few hundred tokens, under its 1024-row floor, so it is not offered. |
| **The drafter** | The 8-bit stack's verify rows run on the matrix units (`qmv_nax_rows`, the decode step's own kernel, so a verify row is still a decode row), the bf16 stack's and the 4-bit stack's on the GEMVs (the matrix units lose there: a 4-bit step 3.37 against 2.79 ms). A verify of 1..8 rows, ms (a plain step: bf16 5.61, 8-bit 4.11, 4-bit 2.79): bf16 6.0 6.8 7.8 9.0 11.7 13.1 14.6 16.0; 8-bit 4.5 4.6 4.8 4.9 5.9 6.3 6.6 7.0 (on the GEMVs 4.4 5.0 5.5 6.0 7.5 8.4 9.5 10.0); 4-bit 3.2 3.4 3.8 4.1 5.5 5.9 6.6 7.0. A draft of two 1.5-1.7 ms (the drafter's ring attention split over 128-slot chunks and merged, its few rows on the matrix units). The whole example graph at a fixed 180 s, wall plain / drafter on (two runs each, identical to 0.3 s): bf16 57.7 / 54.5 s (LM 44.6 / 41.3, 1.69 music tokens a round), 8-bit 49.6 / 50.8, 4-bit 44.7 / 45.1. So `auto` loads it for bf16 here too. |
| **The DiT** | a 768-row window 0.76 s, a three-minute song 7.1 s (52 TFLOP/s); with `i8_gemm_tier: token` 0.46 s / 4.3 s (86 TFLOP/s). |

## What is inside

1. **The plan.** The description and lyrics go into the checkpoint's chat
   prompt; the language model writes a `<think>` block naming tempo, key,
   metre, length and language. What the request gave is forced, not
   sampled.
2. **The score** (unless off): an ABC score, cut back to its last complete
   bar.
3. **The music.** One music token per latent frame, 25 a second, until
   the planned length. Each token runs the model's 24 layers with layers
   8-15 visited twice (`loop_depth`), a learned boundary between the visits
   adding a fixed per-visit table.
4. **The latents.** The DiT conditions on the codes (no other audio) and
   on the description and lyrics (two text towers), and solves each window
   from MLX's normal noise for the song's seed in 15 third-order steps; the
   windows overlap by `redo` rows, re-rendered and cross-faded.
5. **Speculative decoding** (the `drafter` key). The checkpoint's DSpark
   drafter — five Qwen3 layers reading five of the target's visits — proposes
   up to 7 tokens after the last one drawn; the language model runs them as
   one verify of up to 8 rows. Greedy, a draft is kept while it is the
   model's pick, so the song is the plain decode's. Sampled, two rules
   (`draft_acceptance`): `rejection` (the default) draws each draft from
   the drafter's own distribution under the stage's recipe (penalty,
   temperature, top-k, top-p) and keeps it with probability min(1, p / q),
   a rejected row redrawn from the normalized max(0, p - q) and a bonus
   token drawn from p when every draft is kept -- the song follows the
   model's distribution exactly, though not the plain decode's draws;
   `exact` keeps a draft while the stage's own draw (its sampler and random
   stream, in order) equals it, so the song is the plain decode's token for
   token from the same seed. A rejected row's K/V and every visit's
   DeltaNet state are rolled back (a ring of 8 states a visit). A round
   is one submission: the kept rows' features are folded into the
   drafter's K/V in the command buffer that drafts the next block. The
   drafter attends its 2048-slot ring in 128-slot chunks merged in
   order; its head and the language model's are the music window (the
   16,384 codes and the two stop tokens) in the music stage.
6. **The audio.** The decoder (an f16 network, an f32 inverse STFT) decodes
   each window in hard-cut chunks; the windows' PCM join with a linear
   cross-fade over 256 frames, exactly as the reference's timeline.

## Verification

Against the reference (`~/dump/ace-music/ref`, read as data — restated in
`tools/dump_ace_music_{lm,dit,decoder}_golden.py`), fp32 the truth, its own
bf16 (fp16 for the decoder) as the bar; tests `ace_music_lm.*`,
`ace_music_dit.*`, `ace_music_decoder.*`, `ace_music_stage.*`:

| | vpipe, x the reference's bf16 distance |
|---|---|
| music codes' logits, 49 teacher-forced rows | 1.10x, 9 / 9 decisive picks |
| the plan, last 16 rows | 1.05x, 111 / 111 decisive picks over 131 rows |
| loop depth 1 / 3 | 1.04x / 1.09x |
| MLX 8-bit / 4-bit language model, against each pack's own fp32 | 0.99x / 1.05x |
| prompt texts and ids | 5 / 5 identical; 26 protocol cases identical |
| DiT backbone, one forward (f16) | 0.13x |
| a streaming window / a whole song (16 forwards) | 0.15-0.16x / 0.11x |
| the DiT's noise | bit-exact to MLX's `random.normal` |
| decoder PCM | 0.60-0.71x the reference's fp16 |
| windows joined | 0 samples differ from the reference's timeline |
| `generate-audio` -> `audio-vae-decode` against the library | 0 samples differ, one beat a song and in pieces |
| the drafter's logits for a block of 7, given the reference's taps | 0.75-0.88x, every pick the reference's (4 blocks: music and plan) |
| a verify's rows against decode steps (logits and the drafter's taps) | bit-identical, 49 rows over 14 verifies and steps, at both widths of the DeltaNet step (2 and 4 value rows a simdgroup), on all three precisions; on an M5 with the packs' projections and head on the matrix units (8960 matrix-unit projections a pack) |
| a short song drafted against plain (plan, score, every code) | identical at loop depth 1 / 2 / 3, greedy and sampled; four runs, one with the DeltaNet step forced to 2 value rows a simdgroup |

The DiT backbone and the caption tower run **f16** (ten times closer to fp32
than bf16); the lyric tower runs **bf16**, because its activations reach
2e5 at layer 23 and overflow f16.

### Known differences

- **Sampled songs match the reference only in distribution.** The plan,
  score and music codes are drawn by vpipe's own generator (reproducible
  per seed), not the reference's; greedy and teacher-forced runs are what
  is verified.
- **The loop table.** The release fills the per-visit table from a seeded
  normal draw, and its backends draw it differently (MLX, PyTorch CPU,
  CUDA). vpipe uses the PyTorch CPU draw; the MLX one moves the logits
  0.0014 (0.19x the bf16 bar), every argmax the same.
- **Top-p** follows the Mac (MLX) backend: the nucleus is measured against
  what top-k kept, renormalized (the PyTorch backend measures it against
  the whole row).
- **Language.** Not guessed from the lyrics; English when nothing says
  (above).
- **Guidance.** The release's guided DiT (APG, `cfg != 1`) is not ported;
  the DiT runs unguided, as published.
- **The drafter's norms are plain** (`w x`): its norm weights sit near 1, and
  a `1 + w` reading would double every scale. Its confidence head is not
  read (the reference's runtime does not read it either); how many drafts
  a round is measured on the run instead.
