# Ideogram 4.6: text-to-image and editing

**Ideogram 4.6** (Ideogram) makes a picture from a prompt, or edits up to
several pictures from an instruction. It is known for lettering that comes
out right. vpipe runs the published **bf16** checkpoint on-device through
its own Metal kernels:

| | |
|---|---|
| Hugging Face | `ideogram-ai/Ideogram-4.6-dev` |
| **Denoiser** | a 9.3B single-stream DiT (18.6 GB bf16): the text, the pictures to edit and the picture being made in ONE sequence through 34 blocks of 4608 (18 heads of 256), each modulated from the time step alone |
| **Text encoder** | Qwen3-VL-8B-Instruct (16.3 GB), the prompt alone: thirteen of its hidden states, stacked per token |
| **VAE** | FLUX.2's `AutoencoderKLFlux2` (32 latent channels); its batch norm holds the latent statistics |
| **Steps** | 12, no guidance |
| **Licence** | **Ideogram 4.6 Non-Commercial** (commercial use only under US$1M annual revenue). Read it on the model page |

## Getting the model

The repo is **gated**. Accept the terms on the
[model page](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev), create a
**Read** access token, and put it in the `model-fetch` stage of
[`prepare-ideogram46`](pipelines/prepare-ideogram46.vpipeline), or in the
`hf_token` field of the stage in the web UI, which keeps the secret out of
a file. The download is **~35 GB**: `transformer/`, `text_encoder/`,
`tokenizer/`, `scheduler/` and `vae/`. The repo's `magic_prompt_lora/`
(an adapter that has the text encoder rewrite a prompt into a caption) is
not fetched: a prompt is used as written.

You do not need to quantize. On a machine that cannot hold the DiT beside
the text encoder, vpipe **streams** both from disk, block by block and
layer by layer, and keeps what fits; it decides this per run from the
machine's memory.

## Text to image

[`ideogram46-text-to-image`](pipelines/ideogram46-text-to-image.vpipeline):

```
text-prompt -> diffusion-conditioner -> generate-image -> vae-decode -> save-image
```

Sides are multiples of 16, each 256 to 8192 pixels, at most 4096² pixels
in all, and an aspect ratio of at most 6:1. A size outside that is refused
by name. The prompt is at most 2048 tokens; a longer one is refused, as
the reference refuses it.

## Editing

[`ideogram46-edit`](pipelines/ideogram46-edit.vpipeline) takes a picture
and an instruction:

```
load-image -> image-resample (shrink_to_grid) -+-> vae-encode --------------+
     |                                          +-> diffusion-conditioner ---+-> generate-image -> vae-decode
     |    text-prompt --------------------------^                                                    |
     +----------------------------------------------------------------------------> diff-snapback <--+
```

The DiT reads each picture to edit as its **latent**, 4 × 4 latent cells a
token, in the same sequence as the text and the picture it makes. The text
encoder never sees the pictures: wired to the conditioner's `ref_image`
port, they only tell it that this is an edit, which changes the prompt's
template. Wire both, from the same resampled picture.

Each picture is scaled down (never up) to at most 4096² pixels and its
sides floored to multiples of 32: `image-resample` with `fit:
shrink_to_grid`, `grid: 32`, `max_pixels: 16777216`, `algorithm: bicubic`
(Pillow's bicubic on an 8-bit picture, as the reference resizes it). Leave
`width` / `height` unset on `generate-image` and the result is made at the
first picture's size; `vae-decode` then resizes it back to the size the
picture came in at, which `image-resample` passes along on the beat.

The pictures to edit come in on generate-image's `ref_latent0` /
`ref_latent1` ports, or as many as you like on `ref_latents`. All of them
together are at most 20480 tokens.

### Keeping what the edit did not change

The reference pipeline ends an edit with **snapback**: wherever the edit
left a pixel alone, the picture it edited is put back, so a winter scene
keeps the house's exact brickwork rather than the codec's copy of it. The
`diff-snapback` stage does the same, after `vae-decode`, with the
original picture (load-image's, not the resampled one) on its
`reference` port:

1. the mean difference over the three channels, blurred (Gaussian, sigma
   `blur`, 8);
2. a pixel at `threshold` (15 levels) or more is the edit's; so is any
   pixel over 127 on the optional `mask` port;
3. the edge feathered over `feather` (60) pixels by the distance from the
   edit (smoothstep), the model's pixels inside, the original's outside;
4. with `shade_match`, the model's pixels shifted in LAB by the
   original's mean less theirs over a ring around the edit, so the two
   meet without a step in tone.

Each step is the reference's own OpenCV / numpy / Pillow arithmetic, and
the stage's output equals the reference's byte for byte (a release-built
OpenCV 5.1 run on nine pictures, a resized reference and a resized mask
among them). As in the reference, only a picture the size of its
reference is restored (`size_rule: same_size`); `fit` resizes a
reference of another size to it first (Pillow's LANCZOS). The optional
`change_reference` port measures the difference against another picture
(the reference through the codec, say) while still restoring the
original's pixels. Leave the stage out for the model's picture as it
came.

## Sampling, guidance, adapters

Nothing needs setting for a run as published. An `ideogram46-model-config`
stage, wired to generate-image's `model_config` port, changes:

| key | default | |
|---|---|---|
| `steps` | 12 | the published preset's |
| `mu`, `std`, `alpha` | 1.25, 2.25, 0.25 | the logit-normal schedule the steps are placed on |
| `guidance_scale` | 1 (none) | classifier-free guidance. Above 1 it needs a negative: wire the conditioner's `neg_conditioning` output (from its `negative` prompt input) to generate-image's `neg_conditioning`. The negative is encoded as text alone |
| `lora` .. `lora8` | none | runtime LoRA adapters, `_scale` per slot, live. Every linear layer binds: each block's attention (q, k, v, out; a fused `attention.qkv` is split into the three), feed-forward (w1, w3, w2) and modulation, and the model's own -- the conditioning, reference and input projections, the time embedding's two layers, `adaln_proj`, the final modulation and output layer. Read in diffusers / PEFT, ai-toolkit (`transformer.`, `diffusion_model.`) and kohya spellings |
| `preview_vae` | none | a live preview through a FLUX.2 TAE (`taef2`) |

Unset there, a generate-image `scheduler` port sets the step count, then
generate-image's own `steps`.

## What runs where

| | M4 | M5, M6 (matrix cores) |
|---|---|---|
| GEMMs | tiled steel GEMM | `matmul2d` |
| attention | steel flash, head dim 256 | the NAX flash kernel at head dim 256 |
| `i8_gemm` | — | every tier: `accurate` (int8 per call at groups of 64), `fast` and `token` (the block projections held in the int8 layout, rotated), `token_plain`; a w4 pack converts into the layout as a w8 one does |
| `sage_attn` | — | int8 Q.K^T at head dim 256; `sage_pv8` the int8 P.V too |
| `tensor_parallel` | split by heads across two or more Macs | the same, the int8 tiers and Sage on each rank |
| `ane_ffn`, `ane_qkv` | a share of each block's feed-forward (and q / k / v) rows on the Neural Engine, beside the GPU | the same; on an M5 the GPU is usually the faster arm alone |

Not offered: **Sol-Attn** (warned when asked for). The int8 route starts
at 1024 rows (a 512² picture's blocks clear it). Sage at head dim 256 needs a host whose kernel contract
carries the 256-wide quantizers; an older host runs the attention dense.

### The Neural Engine

generate-image's `ane_ffn` runs a share of every block's feed-forward on
the Neural Engine while the GPU runs the rest, and `ane_qkv` (which needs
`ane_ffn`) does the same for the q / k / v projections. The share starts
at half and follows the two engines' measured times (`ane_rows` pins it,
`ane_layers` limits the blocks); the module works in chunks of 2,048 rows,
so a sequence of 2,048 rows or fewer (about 700² with a short prompt)
keeps the GPU. `ane_int8` runs the modules on int8 inputs (rotated by
default, `ane_int8_tier: token_plain` for the unrotated form). Adapters
are folded into the weights the module is handed, block by block. Rows
the Neural Engine fails to deliver are run again on the GPU.

Beside the Neural Engine the `fast` and `token` int8 tiers do not hold
their int8 layout (the module needs the weights as stored): the int8
tiers there run the `accurate` route.

Both modules are claimed as one unit of CoreML residency for the denoise
(864 MB for the feed-forward at 1024 × 768, 1,327 MB with q / k / v),
revised to what was built after the first step. A rank of a split model
runs no Neural Engine tier.

Measured on the M4 Pro, 1024², four of the release's blocks at 4,160 rows
(GPU only 1,467 ms a forward): `ane_ffn` 1,172 ms (1.25x), with `ane_qkv`
1,064 ms (1.38x); at 2048² (16,448 rows) 1.17x / 1.25x. The whole
text-to-image graph at 1024², 12 steps: 101 s of denoising against 152
(1.50x), 106 s in all against 157; the picture is 26.3 dB from the
GPU-only one -- the same picture, its lettering intact.

### Split across Macs

generate-image's `tensor_parallel` splits the DiT by heads, the
feed-forward following, as it does FLUX.3, Qwen-Image-2.1, Krea-2,
MOSS-Image, Z-Image and Fibo 2.0. Each block's sandwich norms read the
WHOLE sublayer, so a rank exchanges its partial twice a block -- the
attention's and the feed-forward's -- before each post-norm; with
`min_band_rows` a block's rows go in bands, each band's exchange under
the next one's work. The time modulation and the model's own layers run
whole on every rank. A rank streams its share, keeps what fits, and is
booked at its share. Adapters bind whole and are cut to the rank's rows
and columns. The feature `tensor-parallel-ideogram46/1` says a peer
runs it.

The denoise shows on the perf lane and reports per block; a stop lands
within a few blocks of a forward whatever the DiT's residency. The FLOP/s
meter counts every GEMM (an adapter's two included) and the attention as
it encodes them, and credits them as each command buffer completes: the
figure counted, the figure derived from the shapes and the figure the
meter credits agree to the digit, on the M4 Pro and on matrix cores.

## Speed and memory

Measured with the default graphs, 12 steps, each run a fresh process
(the first forward reads the DiT's blocks):

| | M4 Pro, 64 GB (weights on an external SSD) | M5 Ultra (internal SSD) |
|---|---|---|
| text to image, 1024² (4,144 rows) | 2 min 36 s in all; 153 s of denoising, ~12.7 s a step | 15.5 s in all; 13.9 s of denoising, ~1.2 s a step |
| the same with `ane_ffn` + `ane_qkv` | 1 min 46 s in all; 101 s of denoising, ~8.4 s a step | |
| the same with `i8_gemm` (accurate tier) | | 14.5 s in all; 13.1 s of denoising |
| an edit of a 1024 × 1536 picture (7,698 rows) | 5 min 39 s in all; 333 s of denoising | |
| an edit of a 1000 × 1500 picture (generated at 992 × 1472, 7,148 rows) | | 34.4 s in all; 32.8 s of denoising |
| largest the process held | 21 GB | 21 GB |

On the M4 Pro neither model is held beside the other: the text encoder
streams its layers and is let go after the prompt, then the DiT streams
its blocks and keeps what fits. Two plain runs on the M5 Ultra give the
same picture to the pixel; the int8 tier's is 28.4 dB from it, the same
picture with its lettering intact.

## Accuracy

Each part is held against a float32 restatement of the reference pipeline
(the release's transformer and pipeline code, and diffusers'), with the
reference's own bfloat16 run as the bar:

| | ours from fp32 | the reference's bf16 |
|---|---|---|
| a DiT forward: four of the release's own blocks (0, 1, 16, 33) with its embedders and head, a 512² edit of one picture (2,168 rows) | 0.0054 | 0.0056 |
| a DiT forward (small / wide synthetic models) | 0.0054 / 0.0054 | 0.0056 / 0.0058 |
| its time conditioning | identical to the reference's bf16 | |
| the conditioning, the release's own encoder: a 238-token caption / a 17-token edit instruction, rows at unit RMS (what the DiT reads) | 0.0112 / 0.0106 | 0.0188 / 0.0148 |
| a runtime adapter on the attention and feed-forward, against the same adapter fused into the weights | 0.0055 | 0.0058 |
| a runtime adapter on every linear layer, against it fused | 0.0060 | 0.0063 |
| a 4-step text-to-image run through generate-image | 0.0023 | 0.0024 |
| a 3-step edit with two pictures | 0.0026 | 0.0027 |
| a 3-step guided run (g 4) | 0.0086 | 0.0086 |

Every projection that carries a bias adds it to the float32 product before
the one rounding, as the reference's linear layer does; added in a second
pass, the image rows' error grew 1.2x by the second block on the release's
weights.

A guided step equals `negative + g (prompt − negative)` of the two unguided
runs to 1.4e-7, and guidance 1 with a negative wired is the unguided run
bit for bit. Streamed is preloaded bit for bit. The time step is rounded
to bfloat16 before its sinusoid, as the reference's pipeline does.

On matrix cores, the wide synthetic model at 1163 rows, a forward's
distance from fp32 against the reference's bf16 (0.0058): the int8 tiers
`accurate` 0.0107, `fast` 0.0107, `token` 0.0107, `token_plain` 0.0108
(1.85-1.88x; a w8 pack the same, a w4 pack on `fast` 0.0177), each the
same bytes preloaded, streamed and promoted; Sage 0.0054, with the int8
P.V 0.0054 (0.94x). An adapter on any tier moves the velocity as the
reference's fused adapter does (0.3966), and at strength 0 is the base bit
for bit. A model split across two ranks is the same bytes on both ranks
and 0.0054 from fp32 against the whole model's 0.0054 -- with 2 + 2 and
1 + 3 heads, streamed, banded, under an adapter, a w8 pack, every int8
tier and Sage.

The Neural Engine tiers, four of the release's blocks at 1024² (4,160
rows, random inputs) against the same forward on the GPU alone: the
feed-forward split 0.0039, with q / k / v 0.0045; the modules on rotated
int8 inputs 0.0079, unrotated 0.041; with an adapter on the attention and
feed-forward (which moves the GPU's forward 0.45) 0.0056 from the GPU's
forward under it. Rows the Neural Engine lost and the GPU ran again: the
GPU's forward to the bit when every row is lost. The FLOP/s meter credits
the Neural Engine its rows and the GPU only its own.
