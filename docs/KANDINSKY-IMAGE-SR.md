# Image restoration and 2x / 4x upscaling with Kandinsky ImageSR 2.0

**Kandinsky ImageSR 2.0** enhances a picture at its own size (**x1**:
sharper edges, cleaner texture, restored detail) or upscales it to
exactly **twice** or **four times** its width and height. It is
[kandinskylab/Kandinsky-ImageSR-2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0)
(MIT; its VAE is FLUX.1-schnell's, Apache-2.0), with its reference code at
[kandinskylab/kandinsky-image-sr](https://github.com/kandinskylab/kandinsky-image-sr).

It is a **one-step** model: a 4-billion-parameter Kandinsky 5 diffusion
transformer retrained to move a picture's latent, in a single step, from
the low-quality picture toward a restored one. There is no prompt, no noise
and no seed: the same picture and settings always give the same output.

vpipe runs it on-device through its **metal-compute** backend, in the
**`kandinsky-image-sr`** stage: pictures in, pictures out. No Python is
involved; the checkpoint is read as data.

## What you need

| | |
|---|---|
| **Machine** | Apple Silicon Mac (M-series). |
| **Memory** | **7.7 GB of weights** (the transformer in bf16 and the VAE), plus a tile's working set (about 2.3 GB, most of it the VAE at 1024 px) and the picture being assembled (16 bytes an output pixel: 268 MB for a 4096 x 4096 picture). A 16 GB Mac runs it. |
| **Disk** | **8.1 GB**: `transformer/` (7.9 GB) and `vae/` (168 MB). |
| **Account** | None. The repository is public and ungated. |

## The pipelines

| Graph | What it does |
|---|---|
| `prepare-kandinsky-image-sr` | Downloads the model. |
| `kandinsky-image-sr-upscale` | `load-image` → `kandinsky-image-sr` (x4) → `save-image`, with `compare-image` showing the input beside the result. |

## Step 1 — get the model

Run `prepare-kandinsky-image-sr`. It fetches
`kandinskylab/Kandinsky-ImageSR-2.0` into the models folder and registers
it under that name. The card also links GGUF, INT8 ConvRot and W4A8
ConvRot repacks; those are not catalogued and have not been run here.

## Step 2 — upscale a picture

Open `kandinsky-image-sr-upscale`, point `load-image` at your picture and
run it. The stage writes the picture at four times its size; set
`upscale_factor` to 2, or to 1 to restore a picture at its own size.

### The stage's settings

| Setting | Default | |
|---|---|---|
| `hf_dir` | — | The model: `kandinskylab/Kandinsky-ImageSR-2.0`, or the path of its folder. |
| `upscale_factor` | 4 | 1, 2 or 4. |
| `creativity` | 4 | 0 .. 8, the release's calibrated presets: how far the model may move away from the picture. Low keeps it faithful; high invents more detail, and can change what is there. Each level is one of the timesteps the model was baked at, and the levels differ per factor (below). |
| `timestep` | 0 | A raw timestep in place of `creativity`: one of the 26 the model ships (0.005 .. 0.38). 0 takes the preset. |
| `overlap` | 0.25 | How much neighbouring tiles overlap, 0 .. 0.9. More is more tiles to run and softer seams. |
| `output_dtype` | auto | `auto`: u8 out for u8 in, f32 for f16 / f32 in. `u8` as the release saves its pictures; `f32` in [0, 1]. |
| `i8_gemm`, `i8_gemm_tier` | off | int8 projections, matrix cores only (an M5). See below. |
| `vae_i8_gemm` | off | the VAE decoder on int8 at `i8_gemm_tier`'s tier, matrix cores only. See below. |
| `sage_attn`, `sage_pv8` | off | int8 attention, matrix cores only. See below. |
| `ane_ffn`, `ane_qkv`, `ane_rows`, `ane_int8`, `ane_int8_tier` | off | the Neural Engine beside the GPU, for an M4-class Mac. See below. |
| `autotune` | true | false: the kernel tuners measure nothing, so a run repeats bit for bit. |

The creativity presets, as the release calibrates them (level 4 is each
factor's default):

| Level | 0 | 1 | 2 | 3 | **4** | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|---|
| x1 | 0.005 | 0.015 | 0.025 | 0.035 | **0.05** | 0.07 | 0.086 | 0.10 | 0.118 |
| x2 | 0.07 | 0.086 | 0.118 | 0.134 | **0.15** | 0.18 | 0.21 | 0.27 | 0.30 |
| x4 | 0.17 | 0.1885 | 0.207 | 0.2255 | **0.244** | 0.278 | 0.312 | 0.346 | 0.38 |

The input may be any size and u8, f16 or f32 (`load-image`'s); an RGBA
picture is composited over white. A picture smaller than one tile is
padded and cut back.

### How fast

Every 1024 px tile is one VAE encode, one transformer step and one VAE
decode. A picture of 1024 x 1024 takes **1 tile at x1, 9 at x2 and 25 at
x4** (the tiles overlap by a quarter).

MEASURED, bf16:

| Mac | transformer step | a whole tile | 1024 x 1024 at x1 / x2 / x4 (est.) |
|---|---|---|---|
| M4 Pro (steel kernels) | 6.1 s | 9-11 s | 10 s / 1.5 min / 4 min |
| M5 Ultra (matrix cores) | 0.40 s | 0.79 s | 0.8 s / 7 s / 20 s |

On the M4 Pro a 384 x 384 photo went to 1536 x 1536 (x4, 4 tiles) in
37 s through the shipped graph. On the M5 Ultra a 448 x 448 picture at x4
(4 tiles) takes 3.2 s: a tile's encode 0.13 s, transformer 0.40 s, decode
0.26 s -- about 71 TFLOP/s over the picture, the transformer alone about
103. The M5 Ultra's figures were taken with another app running on it;
read them as approximate.

## Faster on an M5: int8

On an M5 the GEMMs and the attention run on the matrix cores. Two lossy
options take the int8 pipes there (and do nothing on an M4):

- `i8_gemm` with `i8_gemm_tier`: the 50 blocks' projections (q, k, v,
  out and the feed-forward's two) in int8. `accurate` quantizes the bf16
  weights per call; `fast` and `token` hold them in int8 (about half the
  transformer's memory); `token_plain` the same without the rotation.
- `sage_attn` (with `sage_pv8`): SageAttention's int8 QK (and P*V) in the
  self-attention.
- `vae_i8_gemm`, asked apart: the VAE decoder's 3x3 convolutions on the
  hardware int8 convolution, at `i8_gemm_tier`'s tier (the encode stays
  f16 -- see below).

MEASURED on an M5 Ultra, the transformer's step at x4's timestep (0.244),
its distance from fp32 as a multiple of the reference's own bf16 run's:

| Arm | step | weights held | x the reference's bf16 |
|---|---|---|---|
| bf16 (default) | 396 ms | 7.6 GB | 0.99x |
| `i8_gemm` accurate | 366 ms | 7.6 GB | 1.21x |
| `i8_gemm` fast | 327 ms | 3.8 GB | 1.29x |
| `i8_gemm` token | 266 ms | 3.8 GB | 1.29x |
| `i8_gemm` token_plain | 266 ms | 3.8 GB | 1.94x |
| `sage_attn` | 385 ms | 7.6 GB | 1.02x |
| `sage_attn` + `sage_pv8` | 386 ms | 7.6 GB | 1.56x |

SageAttention buys nothing measurable at this model's 4096 tokens a tile.

A whole picture, 448 x 448 at x4 (4 tiles), and the release's three test
pictures from fp32 (dB, higher is closer; the reference's own bf16 run
reads 50.3 / 40.3 / 34.6 at x1 / x2 / x4):

| Arm | picture | x1 / x2 / x4 |
|---|---|---|
| bf16 (default) | 3.2 s | 54.6 / 46.6 / 40.5 |
| `i8_gemm` token | 2.7 s | 53.9 / 45.0 / 39.2 |
| `i8_gemm` token + `vae_i8_gemm` | 2.3 s | 46.3 / 42.7 / 38.4 |

The int8 transformer keeps every picture closer to fp32 than the
reference's own bf16 run. The int8 decoder is the larger loss, most of all
on a restoration (x1), where the transformer moves the picture least --
which is why it is a setting of its own and off by default. The VAE's
ENCODE is not offered: on its int8 route the pictures fell to 41.3 / 36.7
/ 32.1 dB for 0.02 s a tile.

## Faster on an M4: the Neural Engine

An M4's GPU has no matrix cores, so the transformer's GEMMs run the tiled
path and there is room for the Neural Engine to take a share. These
options split each block's rows between the two, running at once:

- `ane_ffn`: the feed-forward (the 2560 -> 10240 -> 2560 GELU projection
  pair). The ANE runs it in fp16, with the EXACT GELU the model was
  trained with, not the tanh approximation.
- `ane_qkv` (with `ane_ffn`): the q, k and v projections too, as a second
  module; their biases are added on the GPU.
- `ane_rows`: the ANE's share of a split, in whole 2048-row chunks (a
  tile is 4096 rows). 0, the default, balances it from the two engines'
  measured times.
- `ane_int8` (with `ane_qkv`): the q / k / v module in int8 (lossy;
  `ane_int8_tier` `token`, rotated, or `token_plain`). The feed-forward
  has no int8 form on the ANE and stays fp16.

Both modules are one CoreML claim in the memory plan (498 MB), granted at
load; where the plan leaves no room, or an int8 GPU tier holds the
weights (`fast` and up), the blocks keep the GPU and the log says so. The
modules are built at the first tile of a run: about 6 s where CoreML
compiles them, tens of milliseconds where it has them cached (MEASURED
both ways in separate runs on one Mac).

MEASURED on an M4 Pro, the transformer's step at x4's timestep, its
distance from fp32 as a multiple of the reference's own bf16 run's:

| Arm | step | x the reference's bf16 |
|---|---|---|
| GPU only | 6.15 s | 0.98x |
| `ane_ffn` | 4.7-4.9 s (1.26-1.31x) | 0.97x |
| `ane_ffn` + `ane_qkv` | 4.3-4.5 s (1.36-1.43x) | 1.00x |
| `ane_ffn` + `ane_qkv` + `ane_int8` | 4.4-4.5 s | 1.00x |

(Half the rows on each engine; the automatic share settles there too.)
The VAE does not move, so a whole tile gains less: a 384 x 512 photo went
to 1536 x 2048 (x4, 6 tiles) in 51.5 s against 55.4 s GPU-only, 6 s of
the 51.5 the modules' first build. The picture is 47 dB from the
GPU-only one. On an M5 the ANE shares the chip's power with a GPU that is
already much faster; it is not expected to help there and was not
measured.

## How it works

The stage runs the reference pipeline as it is:

1. The picture is padded (replicating its edge) to at least one
   low-quality tile, 1024 / factor px, and cut into tiles that overlap by
   `overlap`.
2. Each tile, **on its own**, is upsampled to 1024 px with torch's bicubic
   kernel, clamped to [0, 1], and encoded by FLUX.1's VAE — the posterior
   mean times the scaling factor, **without** the shift FLUX.1's config
   states (the model was trained on that latent).
3. The transformer takes ONE step from that latent at the chosen
   timestep t: x0 = lq − t·v.
4. x0 is decoded, and the tiles are blended back in pixels under
   Hanning windows (flat at the picture's own edges), then cut back to
   the picture's size.

The transformer is Kandinsky 5's visual stack, 50 blocks at 2560 (20 heads
of 128), with everything the text and the time feed it **baked** into
tables for the 26 timesteps it was trained at: each block's modulation,
the whole output of its cross-attention (a fixed context gives every
token the same vector) and the time embedding. So a block here is a
modulated self-attention with 3-D RoPE, that baked bias, and a GELU
feed-forward.

## Accuracy

Held against an fp32 restatement of the reference pipeline
(`tools/dump_kandinsky_image_sr_golden.py`: the reference code read, not
run) with the reference's **own bf16 run** as the bar. MEASURED on an M4
Pro:

| | ours vs fp32 | the reference's bf16 vs fp32 |
|---|---|---|
| transformer x0, t = 0.05 / 0.15 / 0.244 | 0.0062 / 0.0098 / 0.0119 | 0.0062 / 0.0101 / 0.0122 |
| VAE encode / decode (one 1024 px tile) | 0.0186 / 0.0004 | 0.0333 / 0.0028 |
| x4, 320 x 200 (2 tiles) | 0.0179 (40.5 dB) | 0.0355 (34.6 dB) |
| x1, 900 x 700 (padded, 1 tile) | 0.0069 (53.9 dB) | 0.0105 (50.3 dB) |
| x2, 640 x 512, creativity 6 (2 tiles) | 0.0138 (46.4 dB) | 0.0279 (40.3 dB) |

(relative L2; the pictures' PSNR in brackets.) The whole pipeline lands at
about half the reference's own bf16 distance, because the VAE runs f16
here where the reference's runs bf16. On an M5 Ultra (the GEMMs and the
attention on the matrix cores) the figures agree to the second digit: x0
0.0062 / 0.0099 / 0.0121, the three pictures 0.0180 / 0.0063 / 0.0135. The tiling — positions, padding,
bicubic, windows, blend — matches the reference's to 3e-7.

## Limits

- Not done: the GGUF, INT8 ConvRot and W4A8 repacks; block streaming
  (the transformer is held whole: 7.6 GB); the Neural Engine on an M5.
- The models load at launch and are let go at the end of the stream, so
  each run reads the weights again.
