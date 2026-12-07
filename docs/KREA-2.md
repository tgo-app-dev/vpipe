# Krea-2 on Apple Silicon

**Krea-2-Turbo** is a 12-billion-parameter text-to-image model — a dual-stream
MMDiT over a Qwen3-VL text encoder — and it is **CFG-distilled**, which is
what makes it pleasant to run locally: there is no second, unconditional forward
pass per step, and a finished image arrives in **8 steps** instead of 30+.

vpipe runs it on-device through its **metal-compute** backend: its own Metal
kernels, no Python and no third-party tensor runtime in the forward pass. On
an M5 the GEMMs and attention run on the GPU's matrix cores.

Nothing here is quantized. The numbers below are the **published bf16
weights**, run as they ship.

## What you need

| | |
|---|---|
| **Machine** | Apple Silicon Mac (M-series). |
| **Memory** | **16 GB** runs it; 24 GB is the faster row below. The bf16 DiT streams its blocks either way. |
| **Disk** | **~36 GB** for the model, **+0.3 GB** for the LoRA. The DiT streams, so read speed shows up in the timings — see [How long it takes](#how-long-it-takes). |
| **Build** | An Apple Silicon build of vpipe — the default on arm64 macOS. See the main [README](../README.md). |
| **Account** | A Hugging Face account, because **the model is gated**. See [step 1](#step-1--get-the-model). |

The download is ~35.6 GB rather than the repo's ~62 GB: the catalogue entry
pins the diffusers subfolders it needs and skips the redundant top-level
`turbo.safetensors`, which is a second copy of the transformer.

## The pipelines

- **[`prepare-krea-2.vpipeline`](pipelines/prepare-krea-2.vpipeline)** — fetch
  the model, the M87 LoRA and the live-preview TAE. Run once.
- **[`krea-2-text-to-image.vpipeline`](pipelines/krea-2-text-to-image.vpipeline)**
  — prompt in, `.jpeg` out. Plain, and the one to run from the terminal.
- **[`krea-2-preview.vpipeline`](pipelines/krea-2-preview.vpipeline)** — the
  same image, plus a **live preview of the denoising** in the web UI.

Follow a link and use **Raw ▸ Save as** to download one, or take them straight
from `docs/pipelines/` in your clone. Either runs from the terminal with
`vpipe --launch <file>` or opens with **Load** in the web UI's Pipeline
Manager. Both are plain JSON — read them, edit them, keep them in version
control.

## Step 1 — get the model

### Krea-2 is a gated repo

`krea/Krea-2-Turbo` is **gated on Hugging Face**, so a fetch with no
credentials fails with an authorization error no matter how the pipeline is
written. Three things, once:

1. **Sign in** to [huggingface.co](https://huggingface.co) and open
   [krea/Krea-2-Turbo](https://huggingface.co/krea/Krea-2-Turbo). **Accept the
   licence** on the model page — the download stays refused until you do, and
   a token alone will not substitute for it.
2. **Create a token** at
   [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).
   **Read** access is enough; this only ever downloads.
3. **Paste it** into the `fetch-krea-2` stage's **`hf_token`** in
   `prepare-krea-2.vpipeline`.

Leaving `hf_token` empty is also legitimate — the stage then falls back to
`$HF_TOKEN` / `$HUGGING_FACE_HUB_TOKEN`, and if the download turns out to be
gated it *prompts* for one. In the web UI that prompt is a masked field on the
User I/O page. Put it in the file when you want the pipeline to be
self-contained; use the environment when you would rather not have a token in
a file you might share.

> **A token is a credential.** The shipped pipeline has `hf_token` empty on
> purpose. If you paste yours in, that file now carries it — do not commit it
> or hand it round.

### From China: ModelScope, and no gate

The same model is published on **modelscope.cn**, where it is **not gated** —
no account, no licence click, no token. Set the fetch stage's **`source`**:

```json
"source": "modelscope"
```

That picks the SOURCE only. The registry key and the on-disk directory still
come from the Hugging Face path, so a model fetched from either side is one
model in one place and switching later does not produce a second copy.

For a machine that should always prefer it, set the environment variable once
instead of editing every stage:

```sh
export VPIPE_MODEL_SOURCE=modelscope
```

An empty `source` (what the pipeline ships with) reads that variable, then
falls back to `huggingface`.

### Then run it

```sh
cd ~/vpipe-work                                    # your work directory
cp ~/src/vpipe/docs/pipelines/prepare-krea-2.vpipeline .
~/src/vpipe/build/apps/vpipe/vpipe --launch prepare-krea-2.vpipeline
```

vpipe treats **the directory you launch it from** as its workspace: `models/`
and the LMDB registry are created there. Use the **same** directory in step 2,
or the run will not find what you just downloaded.

Two stages, in order:

1. **`model-fetch`** (`krea/Krea-2-Turbo`) — ~35.6 GB.
   `skip_existing_files` is on, so re-running after an interruption skips
   every shard already on disk at the right size and resumes the one that was
   cut off from the byte it stopped at.
2. **`model-fetch`** (`mgwr/M87`) — the **M87 aesthetic LoRA**, ~0.23 GB and a
   few seconds. It is wired to the first stage's output so the two run in
   order rather than fighting for the link. A LoRA is used as it ships, so
   there is nothing to quantize afterwards.

The LoRA is **not optional in the shipped pipelines** — both name it — but
it is one config key, and [Running without the LoRA](#running-without-the-lora)
says what to change.

## Step 2 — text to image

```sh
cd ~/vpipe-work                                    # the SAME directory
cp ~/src/vpipe/docs/pipelines/krea-2-text-to-image.vpipeline .
~/src/vpipe/build/apps/vpipe/vpipe --launch krea-2-text-to-image.vpipeline
```

That writes `krea-2-text-to-image.jpeg` next to wherever you started vpipe.
The path is **relative** on purpose, so the same file works from the CLI and
the web UI without editing.

The graph is eight stages:

```
text-prompt ──> diffusion-conditioner ──> generate-image ──> vae-decode ──> save-image

model-select       ──> diffusion-conditioner, generate-image, vae-decode
krea2-model-config ──> diffusion-conditioner (port 5), generate-image (port 7)
scheduler-select   ──> generate-image (port 4)
```

`model-select` names the checkpoint once and every model-holding stage latches
it, so you point **one** stage at a model rather than three.

### The settings worth knowing

| key | stage | shipped | notes |
|---|---|---|---|
| `width` / `height` | `generate-image` | 1024 × 1024 | Multiples of **16**. |
| `steps` | `generate-image` | 8 | The distillation's own count. Set it in **both** `generate-image` and `scheduler-select`, or the schedule and the loop disagree. |
| `seed` | `generate-image` | 0 | Same seed + same settings ⇒ same image. |
| `i8_gemm` | `generate-image` | `true` | An opt-in **lossy** accelerated mode. Matrix-core GPUs (M5 and newer) only — it does nothing on an M4, and the timing below assumes it is on. |
| `sage_attn` | `generate-image` | `false` | A second opt-in **lossy** accelerated mode, and an independent one — [SageAttention](https://arxiv.org/abs/2410.02367) runs the attention's QK^T product in int8 with one scale per attention block, where `i8_gemm` changes the GEMMs around it. Both are settable together and neither reads the other. Measured 1.20× on the attention at 8 heads × 20036 rows, at cosine 0.99992 against a double-precision reference — the same the f16 kernel scores. Matrix cores only; an M4 says so once and runs dense. `sage_dense_layers` (default 0) leaves a leading run of blocks in f16. |
| `sage_pv8` | `generate-image` | `false` | With `sage_attn`: the attention's P·V product in int8 too, held in int32 across key blocks, on every step and row. At 2048 × 2048 on an M5 Ultra the warm denoise went from 27.40 s to 25.61 s. |
| `guidance_scale` | `generate-image` | (default 1) | **Leave it.** Turbo is CFG-distilled; above 1 it runs a second DiT pass per step and pushes toward a negative prompt it was never trained against. |
| `shift` | `scheduler-select` | **0.3** | The tuned one. See below. |
| `sigmas` | `scheduler-select` | — | The schedule **as run**, strictly falling from at most 1 to exactly `0` (a ComfyUI `SIGMAS` list pastes as it is; one without its final `0` — a partial denoise — is refused, never completed). Replaces the grid `type`, `steps` and `shift` make; its length less one is the step count. A picture from noise needs it to start at 1. The same on FLUX.2 klein, Qwen-Image 2.1 (over a model config's `sigmas`, said) and Z-Image; FLUX.3, MOSS-Image and Fibo 2.0 take only its count, said; not for `boogu_v1`. |
| `lora` / `lora_scale` | `krea2-model-config` | `mgwr/M87` / 1.0 | The adapter, by registry key. |

### The scheduler shift, and why 0.3

This is the setting that earned the pipeline its name, and it is worth a
paragraph because the default is not tuned for eight steps.

The flow-matching schedule warps a linear sigma ramp by `shift`
(`sigma' = e^shift / (e^shift + (1/sigma − 1))`). At the **default 1.15** an
8-step run gets these per-step sigma drops:

```
0.043  0.052  0.064  0.081  0.105  0.142  0.202  0.311
```

The last step alone covers **31% of the whole journey**, and the largest step
is **7.2×** the smallest. The schedule dawdles in the noise and then jumps to
the finish — which is fine at 30 steps and is exactly where a turbo model
loses detail at 8.

At **`shift: 0.3`** the same eight steps become:

```
0.096  0.102  0.110  0.118  0.127  0.137  0.149  0.162
```

Largest step **16%**, and only **1.7×** the smallest — nearly even. The work
moves **earlier**, which is the "front-load", and the terminal leap is roughly
halved. Same model, same eight forwards, same cost: it is a schedule change,
not extra compute.

Push it lower and the run starts spending its budget on refinements the model
has no structure to hang them on. 0.3 is a good default for 1K squares at 8
steps; treat it as a starting point rather than a constant, and re-tune if you
move far from that geometry.

### How long it takes

**1024 × 1024, 8 steps, `i8_gemm` on, bf16 weights + the M87 LoRA**, end to
end from `vpipe --launch` to the written `.jpeg`:

| machine | GPU | | |
|---|---|---|---|
| **M5 Pro** MacBook Pro 16", 24 GB, its own fans | 20 cores | **35 s** | |
| **M5** MacBook Air 15", 16 GB, fanless | 10 cores | **81 s** | 2.3× |

Both are the *published bf16 weights* — no quantization pass, no prepared
variant beyond the download.

**It scales with GPU cores, and almost exactly.** Twice the cores and a
sustained-clock ratio of 1500 / 1300 predict 2.0 × 1.15 = **2.31×**, or
**80.8 s** against the **81 s** measured — within a third of a percent. Two
points and two factors is a fit, not a proof, but it is a good deal tighter
than the inputs deserve and it says something worth knowing.

**What it says is that this run is GPU-COMPUTE bound**, and that is not
obvious, because **both machines STREAM**. At bf16 the 28 transformer blocks
do not fit beside the conditioner's text encoder even on 24 GB —
`plan_streaming` says stream there too. If the block reads were the
constraint, halving the cores would not have cost a clean 2×; the reads hide
under the compute on both boxes. That is also why 16 GB is not a cliff here:
the smaller machine is slower in proportion to its GPU, not to its memory.

**Both runs had the weights on the machine's INTERNAL SSD**, and that
qualifier carries the conclusion. A streamed forward re-reads its blocks every
step, so "the reads hide under the compute" is a statement about a particular
drive keeping up with a particular GPU — and internal storage on these
machines does, comfortably enough that doubling the GPU still bought a full
2×. It is not a property of the model.

**On external storage, check before you assume.** Thunderbolt 4 carries
40 Gbps — a 5 GB/s ceiling — so the *link* is not necessarily the limit.
What varies is the drive and the enclosure behind it, and the range is wide.
One external SSD measured for [the drive
table](MODEL-MEMORY.md#reading-a-streamed-block) in the memory notes came in
at 0.77–0.82 GB/s against 3.1–6.3 GB/s internal, but that is one device and
not a verdict on the interface.

What matters is only whether yours keeps up. If it does not, a streamed run
becomes storage-bound instead of compute-bound — and a storage-bound run does
*not* scale with GPU cores, so the table above stops predicting anything.
**Internal storage is the safe default**; on an external drive, measure your
own before reading these numbers as an estimate rather than a ceiling.

**The Air row was measured with no cooling aid of any kind**, on a desk. It
starts around **1500 MHz** and throttles to about **1300 MHz** by the end —
so the clock is worth ~**1.15×** of the 2.3× and the core count is the other
**2.0×**. An 81-second run is long enough to spend most of itself past the
boost window; a shorter one (a 512² image, or fewer steps) sits nearer the
opening clock and comes in better than this row would predict.

`steps` is the setting that moves this most, and it moves it close to
linearly: the DiT is ~all of the time, and it runs once per step.

## The live preview

[`krea-2-preview.vpipeline`](pipelines/krea-2-preview.vpipeline) is the same
graph with one stage added, and it shows the image **forming** rather than
appearing:

```
generate-image ─0─> vae-decode ──> save-image
               └─2─> preview      (one picture per step)
```

**`generate-image` has a preview port.** After each step, port **2** takes
the model's current guess at the *finished* image and decodes it with a
**tiny autoencoder** (a TAE) instead of the real VAE. The guess is the
clean estimate, not the noisy state it is stepping. The `preview` stage
shows each one as it arrives. The TAE is madebyollin's **`taew2_1`**
(22 MB). It was trained for Wan 2.1's latent space, which is Krea-2's:
the Qwen-Image VAE kept Wan 2.1's encoder and retrained only the decoder.
[`prepare-krea-2.vpipeline`](pipelines/prepare-krea-2.vpipeline) fetches
it beside the model, registered as `madebyollin/taew2_1`.

**The knobs are on `krea2-model-config`:** `preview_vae` names the TAE,
`preview_every` renders every *N*th step (the last always renders), and
`preview_max_edge` scales the picture down before it is sent (512 by
default). Leave `preview_vae` empty, or port 2 unwired, and nothing is
loaded or decoded.

**What it costs**, measured at 1024 × 1024 with 8 steps on an M4 Pro:

- **No measurable cost to the denoise.** With a preview on every step the
  denoise took 143.6 and 143.8 s; without previews it took 144.9 s (runs
  alternated).
- Each preview arrived **2.2–2.4 s** after its step, but that is time
  queued behind the DiT's work rather than work: the last one, rendered
  with the GPU free, took 0.54 s.
- The decode runs on a thread of its own, so the generation never waits
  for it. A preview still queued when the next one is due is replaced,
  not kept.
- The step-4 preview is already recognisably the final picture (23.7 dB
  against the real decode). The last step's preview matches the real VAE
  at **36.1 dB**.

**Port 1 is still there.** `step_latent` emits the raw noisy state every
step, in the latent format. Wire a `vae-decode` to it to see exactly what
the sampler holds at each step, at the price of a full VAE decode per
step. That makes it a debugging view, where port 2 is the one to watch.

Open the web UI from your work directory, load the pipeline, and the preview
appears in the Composer panel while it runs.

## The M87 LoRA

`mgwr/M87` is an early-preview aesthetic LoRA for Krea-2 Turbo — a standard
rank-32 low-rank adapter, ~0.23 GB, in the ai-toolkit / ComfyUI key
convention.

**It has a trigger, and the shipped prompts end with it:**

```
… no readable text, no watermark, no logo --preview
```

That trailing `--preview` is the trigger token the adapter was trained with,
not a command-line flag. Drop it and you keep the adapter's weights but lose
most of what you loaded it for.

It is applied **at run time**, named by registry key on
`krea2-model-config` — nothing is written to disk and the base checkpoint is
untouched, so switching adapters or turning one off is a config edit rather
than a pass over 26 GB. `lora_scale` is live: `1.0` is what upstream tunes
for, and `0` skips the adapter's GEMMs entirely, so *off* is exactly off.

There are seven more slots, `lora2` / `lora2_scale` … `lora8` / `lora8_scale`,
if you want style or identity adapters riding alongside; each strength stays
live on its own.

### Running without the LoRA

Delete the `lora` and `lora_scale` keys from `krea2-model-config` and drop the
`--preview` trigger from the end of the prompt. Everything else is unchanged —
including the shift, which is a property of the schedule and not of the
adapter. The `krea2-model-config` stage can stay: with no keys set it emits
the defaults.

## Swapping the VAE

The VAE is a separate stage from the DiT, so it can be pointed at a different
checkpoint from the model that produced the latent. The catalogue carries one
such VAE:

| entry | what it is |
|---|---|
| `wikeeyang/Krea2-Turbo-HD-V1` — *HD fine-tuned VAE* | the Qwen-Image VAE retrained alongside an HD fine-tune of Krea-2-Turbo, published on its own as a 507 MB safetensors |

Fetch it like any other model — it pins the one VAE file, not the ten DiT
quantizations that share its repository — and give it its **own**
`model-select` source wired to `vae-decode`'s model iport, leaving the
model-select that feeds the conditioner and `generate-image` on
`krea/Krea-2-Turbo`:

```json
{
  "id": "vae-select",
  "type": "model-select",
  "iports": [],
  "config": { "hf_dir": "wikeeyang/Krea2-Turbo-HD-V1" }
}
```

```json
{
  "id": "vae-decode",
  "type": "vae-decode",
  "iports": [
    { "src": "generate-image", "oport": 0 },
    { "src": "vae-select",     "oport": 0 }
  ],
  "config": {}
}
```

Setting `vae-decode`'s own `hf_dir` config does the same thing with one stage
fewer; the iport exists so the choice can be made in the UI alongside the
model.

**What it changes.** Same DiT, same seed, same latent — only the decoder
differs. Measured over the shipped 1024x1024 text-to-image pipeline:

| | stock VAE | HD VAE |
|---|---:|---:|
| contrast (pixel std) | 80.0 | **88.1** |
| detail (gradient energy) | 8.61 | **9.87** |
| mean level, per channel | 120.2 / 109.3 / 92.8 | 117.2 / 106.4 / 90.1 |

So ~10% more contrast and ~15% more high-frequency detail, with the colour
balance essentially where it was — which is what the publisher claims for it.
The two images are otherwise the same picture (28.2 dB PSNR between them).

**It is a decoder fine-tune.** Tensor for tensor against Krea-2-Turbo's own
VAE, the decoder has moved a long way (median rel-L2 0.83) and the encoder
barely at all (0.010). The file does carry a full encoder, so `vae-encode`
accepts it too, but there is little reason to prefer it there.

**It also works for the other models on this latent space** — Qwen-Image and
Qwen-Image-Edit use the same VAE — though the catalogue lists it under Krea-2,
which is what it was trained beside.

**Under the hood**, two things about this checkpoint are unusual and are
handled at load. Its tensors use the *native* Wan/Qwen-Image names
(`decoder.upsamples.4.residual.2`) rather than the diffusers ones
(`decoder.up_blocks.1.resnets.0.conv1`); the loader maps them and refuses the
checkpoint rather than mapping it partially.

And it ships no `config.json`, so the per-channel `latents_mean` /
`latents_std` that un-whiten a latent have to come from somewhere. They are
never defaulted — the wrong sixteen numbers give a plausible, wrongly-graded
picture rather than an error — so they are borrowed, in this order:

1. `config.json` in the VAE's own directory, if you put one there;
2. the `vae/config.json` of an **installed** model this VAE attaches to. If
   you already have Krea-2 registered, that file is already on disk and is
   used in place. Nothing is downloaded and nothing is copied; the log names
   the file it read.

Only when neither answers does the fetch matter: the catalogue entry pulls
`vae/config.json` from `Qwen/Qwen-Image` as a companion. That repo and not
`krea/Krea-2-Turbo`, which is gated — this VAE is not, so requiring a Krea-2
token to complete an ungated download would fail for anyone who has not
separately accepted that licence. Every field the code reads is identical
between the two files; Krea-2's own copy records `"_name_or_path":
"Qwen/Qwen-Image"`.

If you see `companion 'vae/config.json' … failed (401)`, that is the
gated-repo case on an older build. Either register a Krea-2 checkpoint
(which is then used directly) or drop `Qwen/Qwen-Image`'s `vae/config.json`
into the VAE directory by hand.

## Community fine-tunes (one `.safetensors`, often FP8)

Fine-tunes of Krea-2 made in ComfyUI are usually published as **one
`.safetensors` file** holding only the DiT, in Krea's own tensor naming
(`blocks.0.attn.wq.weight`, `txtfusion.…`, `tproj.1.…`) rather than the
diffusers layout, with no `config.json` — and often stored as **FP8**
(`F8_E4M3`), about 12.8 GB.

### Run it as it is

Point `generate-image`'s `dit_dir` at the file, and keep `model-select` on
`krea/Krea-2-Turbo`, which supplies the text encoder, the VAE and the
scheduler:

```json
"config": {
  "height": 1024,
  "width": 1024,
  "steps": 8,
  "seed": 0,
  "dit_dir": "/path/to/the-fine-tune_fp8.safetensors"
}
```

Nothing is converted and nothing extra lands on disk. The tensor names and
the one reshape (the per-block modulation table) are translated as the file
is opened, and the weights **stay FP8 in memory**. Each projection is
expanded to bf16 on the GPU just before it is used. That computes exactly
what a bf16 copy of the file would, because every FP8 value is also a bf16
value. It was checked pixel for pixel against such a copy on an M4 Pro, with
and without the ANE tiers, and on an M5 Pro through the matrix cores. To pick
the file from the web UI's model lists, register it with `model-register`,
typing the file's path (that stage's browser picks directories). It detects
as a Krea-2 DiT and is offered for `dit_dir`.

**Measured** on a 12.8 GB `F8_E4M3` fine-tune of Krea-2-Turbo, 1024x1024,
8 steps, against the same file converted to bf16 and to 8-bit (below).
Rounds were interleaved, with the order reversed in the second:

| | M4 Pro 64 GB, s/step | peak | M5 Pro 24 GB, s/step | peak |
|---|---:|---:|---:|---:|
| **FP8 file, as is** | 17.5 / 16.8 | **21.2 GB** | 4.05 / 3.98 | **16.1 GB** |
| converted, 8-bit | 17.9 / 17.9 | 22.0 GB | 4.09 / 4.08 | 16.4 GB |
| converted, bf16 | 16.8 / 16.9 | 28.1 GB | 4.01 / 3.94 | 17.2–18.0 GB |

The M4 Pro ran GPU-only with every DiT block resident. The M5 Pro ran the stock
graph (`i8_gemm` on, blocks streamed from its internal SSD). The expansion
costs 0–4% against bf16 on the M4, and nothing measurable on the M5. The
file runs no slower than its 8-bit conversion on either box, and holds the
least memory of the three.

**Scaled FP8** — ComfyUI's `fp8_scaled` checkpoints — works the same way.
Each weight's codes are multiplied by a scale stored beside them, and the
expansion applies it. All three spellings in circulation are read:

- a `scaled_fp8` marker with a `<layer>.scale_weight` per layer;
- per-layer `<layer>.comfy_quant` records with `<layer>.weight_scale`, where
  the weights may even be stored as plain `U8`;
- the same records in the file header's `_quantization_metadata`.

A scale may be one value per tensor or one per output row. Encodings that
are not FP8-with-a-scale — MXFP8, NVFP4, int8, block-wise scales — are
refused with the reason, never loaded as if they were. Checked on a scaled
re-encode of the same fine-tune (a per-tensor scale on each of its 264
Linear weights): pixel-identical to that file's own bf16 conversion, on the
GPU and with the ANE tiers. A full ComfyUI
checkpoint whose DiT keys sit under `model.diffusion_model.` works too; any
bundled text encoder or VAE in it is ignored.

**FP8 LoRAs**, plain or scaled, are read wherever a LoRA is: the `lora` key
of `krea2-model-config` (and every other family's runtime LoRA), and
`lora-fuse`. They apply exactly as a bf16 copy of the same file would.
Prefer the scaled form: a LoRA's weights are small, and plain FP8 flushes
the smallest to zero. Measured with a real Krea-2 style LoRA re-encoded
both ways: the scaled FP8 copy lands at 41.9 dB PSNR from the bf16 original
in the final image, and the plain one at 39.5 dB. (`lora-fuse` does not fuse *into* an FP8 base;
apply the LoRA at runtime instead, as above, or fuse into a `bits: 16`
conversion.)

### Or convert it

`model-quantize` writes the same file out as an ordinary DiT directory, for
when you would rather keep a converted copy — to quantize it further, fuse a
LoRA into it, or share it in the diffusers layout:

```json
{
  "id": "model-quantize",
  "type": "model-quantize",
  "iports": [],
  "config": {
    "src_model": "/path/to/the-fine-tune_fp8.safetensors",
    "output_name": "my-krea2-finetune-w8",
    "bits": 8
  }
}
```

- **`bits: 8`** writes the usual 8-bit group-64 checkpoint, the same format
  the published model quantizes to.
- **`bits: 16`** quantizes nothing: every FP8 value is written as the bf16
  value it stands for, so the output computes what the FP8 file does, at
  twice the size.

Use the output as `dit_dir` exactly like the file itself (a bare
`output_name` registers it, so the key works there). The pass took 58 s
(`bits: 16`, 24 GB out) and 49 s (`bits: 8`, 13 GB) on an M4 Pro reading and
writing an external Thunderbolt SSD, and 13.6 s / 12.3 s on an M5 Pro's
internal one. Memory stayed under 0.9 GB: one tensor is in flight at a time.

Re-quantizing FP8 values to 8 bits adds 0.6–0.7% error per tensor; the same
prompt and seed through the 8-bit and bf16 outputs gives 34 dB PSNR between
the images. FP8 itself had already cost ~3% — this file's weights sit that
far from the published bf16 Turbo — so the 8-bit copy is effectively as
faithful as the file it came from.

## Split across two Macs

generate-image's `tensor_parallel` runs the stage as one RANK of the DiT
split across machines (`generative-models/tensor-parallel.h`, feature
`tensor-parallel-krea2/1`), as it does for FLUX.3 and Qwen-Image-2.1: each
rank holds its share of every main block's heads -- `to_q` and `to_gate` by
their rows, `to_k` / `to_v` by the rows of the kv heads those query heads
read, `to_out` by its columns -- and feed-forward rows (`ff.gate` and
`ff.up` by their rows, `ff.down` by its columns), cut at load from the
checkpoint (bf16 or an affine pack, the pack's columns in whole groups) and
laid out for the int8 tier asked within the share's own columns.

The attention is grouped -- 48 query heads read 12 kv heads, four to one --
so a share is WHOLE GROUPS: its heads a multiple of four at both ends (24 /
24, or 20 / 28 for a slower second Mac). Any other share is refused by name.
A block's attention and feed-forward are gated apart, so a rank exchanges
TWO partials a block, each added before its gate; the text-fusion tower,
the embeddings, the modulation and the final layer run whole on every rank.
A channel each picture. `min_band_rows` cuts each block's rows into bands of
at least that many, each band's partials crossing under the next band's
work; give it alike to both ranks (a peer listing the feature reads it).

A rank streams its share and keeps it as the whole model streams its
blocks, reading only its share's rows where a weight is cut by rows; the
plan books it at its share with every block kept, streamable to the trunk
and two blocks' shares. No runtime LoRA, no ANE tier, no FP8 / NVFP4
community file and no fused gate|up weave on a rank.

```json
{"type": "generate-image", "config": {"tensor_parallel": {
  "rank": 0, "ranks": 2, "heads": [0, 24], "ffn": [0, 8192],
  "min_band_rows": 1024,
  "transport": "<a plugin's>", "params": {}}}}
```

Measured on an M5 Max: on a random small model the split is the unsplit
forward to 3.0e-3 relative L2 (bf16 and an 8-bit pack; 4.2e-3 at int8 Per
Token), the two ranks bit-identical, a streamed rank the preloaded one bit
for bit, and the share held what the plan booked to the byte; the release's
first two blocks split 24 / 24 differ from unsplit by 3.9e-3 (`tensor_
parallel.a_split_krea2_forward_is_the_unsplit_one`). Timed on two M5 Macs
over an RDMA transport, a 2560^2 picture in bf16, banded: the denoise 39 s
split, against 100 s and 53 s on either Mac alone.

A rank's exchange buffers -- its partial and the others' sum a lane, at
the widest band -- are the picture's: made at its first forward and freed
with its channel, as the plan books them (with the forward's activations).

## Troubleshooting

**`model-fetch` reports an authorization failure.** The licence is not
accepted, or the token is missing or wrong. Both halves are needed — see
[step 1](#step-1--get-the-model). Or switch to `"source": "modelscope"`, which
is not gated.

**The model isn't in the picker.** `model-select`'s Browse list is filtered to
families the stages can run. Check the registry `model_type` is `krea2`; you
can always type the key or an absolute path instead.

**The image is soft, or over-smooth at 8 steps.** Check `shift` is on the
`scheduler-select` stage and that `steps` matches `generate-image`'s. A
default 1.15 schedule at 8 steps spends a third of the run in its last step.

**The LoRA seems to do nothing.** Check the prompt still ends with
`--preview`, and that `lora_scale` is not 0.

**It is slower than 35 s.** `i8_gemm` does nothing before M5, and 35 s is a
fan-cooled M5 Pro — see [How long it takes](#how-long-it-takes) for a fanless
16 GB row. The bf16 DiT streams its blocks on any box, so a slow drive shows
up here; a smaller box keeps fewer of them between steps.

## Under the hood

- 12B dual-stream MMDiT: 28 image blocks, head_dim 128, 48 query heads with
  GQA kv=12, 3D-RoPE, and an interleaved 12-layer text tower.
- The conditioner reads **12 selected hidden layers** of the Qwen3-VL text
  encoder, not just its last state — the choice is in the checkpoint's
  `model_index.json`.
- The VAE is 16-channel at 1/8 resolution with per-channel whitening; the
  `vae-decode` stage un-whitens.
- On **M5**, the GEMMs and attention run on the GPU's matrix cores
  (`matmul2d` / NAX flash attention).
