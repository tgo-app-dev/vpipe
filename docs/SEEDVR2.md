# Image and video restoration and upscaling with SeedVR2

**SeedVR2** (ByteDance-Seed, Apache-2.0) restores a picture or a clip in
**one step**: a diffusion transformer trained to move a frame's latent from
a degraded picture to a clean one, in a single evaluation, over a causal
video VAE. vpipe runs it as ComfyUI runs it, from ComfyUI's repack
[Comfy-Org/SeedVR2](https://huggingface.co/Comfy-Org/SeedVR2): the 3B and
7B transformers (and the 7B "sharp" tuning), each in fp16 or ComfyUI's
int8 ConvRot, beside the one VAE.

SeedVR2 does not enlarge anything itself. Like ComfyUI's SeedVR2 workflow,
the **`seedvr2-upscale`** stage first resizes each frame (Pillow's Lanczos,
ComfyUI's "scale by multiplier": 4x in its image template, 2x in its video
template), then restores the resized frames. So the output is the size of
the resize, cut to even sides.

No Python is involved; the checkpoints are read as data.

## What you need

| | |
|---|---|
| **Machine** | Apple Silicon Mac (M-series). |
| **Memory** | The transformer's weights (3B: 6.4 GB fp16, 3.3 GB int8; 7B: 15.4 / 7.8 GB), the VAE's 0.5 GB, and the run's working set -- mostly the VAE, about **12 KB a pixel of a whole frame** (a 1920 x 1080 picture ~25 GB). Where a whole frame does not fit, the VAE runs in ComfyUI's 512-pixel tiles (~3-5 GB), so a 16 GB Mac runs the 3B int8 file on pictures. |
| **Disk** | 3.4-16.5 GB for the transformer you pick, 0.5 GB for the VAE. |
| **Account** | None. The repository is public and ungated. |

## The pipelines

| Graph | What it does |
|---|---|
| `prepare-seedvr2` | Downloads the 3B fp16 transformer and the VAE (`Comfy-Org/SeedVR2-3B`). |
| `prepare-seedvr2-7b` | Downloads the 7B fp16 transformer and the VAE. |
| `seedvr2-image-upscale` | `load-image` → `seedvr2-upscale` (4x, `mode: pictures`) → `save-image`, with `compare-image`. |
| `seedvr2-video-upscale` | `load-video` → `video-to-rgb` → `seedvr2-upscale` (2x) → `rgb-to-video` → `save-video`, the soundtrack carried over. |

Other catalogue records: `Comfy-Org/SeedVR2-3B-int8`, `-7B-int8`,
`-7B-sharp`, `-7B-sharp-int8`. The repo's fp8, MXFP8 and NVFP4 files are
not read (the transformer refuses them by name).

## The stage's settings

| Setting | Default | |
|---|---|---|
| `hf_dir` | — | A models-DB key above, ComfyUI's repo root (then `variant` and `dit_format` pick the file), or a transformer file (its VAE in the sibling `vae/`). |
| `variant` | 3b | At the repo root: `3b`, `7b`, `7b_sharp`. |
| `dit_format` | auto | At the repo root: `fp16`, `int8_convrot`, or `auto` (fp16 where it is there). |
| `scale` | 2 | The resize before restoration, 0.25 .. 8. |
| `output_width`, `output_height` | 0 | Resize to exactly this size instead (both or neither). |
| `mode` | video | `video`: every beat a frame of one clip. `pictures`: every beat restored on its own (sizes may differ). |
| `chunk_frames` | 0 | Video: frames restored together (1 + 4n), ComfyUI's `SeedVR2TemporalChunk` manual mode. 0 = auto: the most that fit this Mac's GPU working set beside the weights. |
| `temporal_overlap` | 0 | Video: latent frames (4 frames each) shared by adjacent chunks and cross-faded. |
| `vae_tile` | 0 | 0 = auto: the whole frame where it fits, else 512-pixel tiles. A size (128 .. 4096, a multiple of 16) forces tiles; -1 forces the whole frame. |
| `seed` | 959948902156062 | The step's noise (torch's CPU generator, drawn per chunk), the ComfyUI template's. |
| `color_correction` | none | `none` (the templates'), `wavelet`, `adain`: `SeedVR2PostProcessing`'s. |
| `output_dtype` | auto | `u8` for u8 in, `f32` for float in; or say. |
| `i8_gemm`, `i8_gemm_tier`, `sage_attn`, `sage_pv8`, `autotune` | off | int8 projections and attention in the transformer, matrix cores only (an M5). |
| `ane_ffn`, `ane_qkv` | off | Split each block's video feed-forward (and with `ane_qkv` its q\|k\|v) by rows between the GPU and the Neural Engine. For an M4-class Mac. |
| `ane_rows` | 0 | The ANE's share of the rows; 0 balances from the two engines' measured times. |
| `ane_int8`, `ane_int8_tier` | off, token | The q\|k\|v module in int8 (lossy). |

## How it runs

The stage follows ComfyUI's nodes from the resized frames on:

1. **SeedVR2Preprocess.** Clamp to 0..1, zero-pad the bottom and right
   edges to a multiple of 16, and make the clip 1 + 4n frames by repeating its last frame
   (a picture stays one frame; 2-4 frames become 5).
2. **VAEEncode.** The causal VAE gives one latent frame for the first frame,
   then one for every four.
3. **SeedVR2TemporalChunk / Merge.** The latents in chunks of
   `chunk_frames`, overlapping by `temporal_overlap`, each restored on its
   own and cross-faded back (a Hann fade over the middle third of the
   overlap).
4. **KSampler**, one Euler step from sigma 1: x0 = noise − v(noise | latent
   | 1, t = 1000), the noise drawn per chunk at the chunk's shape.
5. **VAEDecode** and **SeedVR2PostProcessing.** Cut back to the frame,
   colour-match if asked, cut to even sides.

A video **streams**. Frames are encoded as they arrive, a chunk is restored once
its latents are in, and its frames are decoded and handed on. The stage
holds a chunk's latents, not the clip. The order of the frames out is the
order in, each with its input's sideband.

A one-frame clip (every picture) runs the VAE's causal convolutions with
their three time taps summed, since all three see the same frame. That
is 3x less work, rounded once.

### The blocks stream, and are kept as the box has room

The transformer loads its model-level weights alone and reads its blocks
through two slots, the next block's read under the current block's GPU
work. After a block has run, block residency keeps it where the box has
room for it: the room left beside the stream's working set (the VAE's
encode and decode run between forwards), the wired pool, and a check that
the kept blocks are still in RAM, one given back when they are not. So a
roomy box holds every block after the first forward (the slot pair is
then given back) and a tight one holds what it really can, and the
pictures or chunks after the first find their blocks in memory.

Keeping a block costs a copy out of its slot, and that copy runs under the
next block's GPU work: at its wait the block leaves the slot for a spare
(the slot takes the spare's buffers and is refilled at once), and it is
copied out of the spare after the next block's commit. So the first
forward, which keeps every block on a roomy box, costs what a forward with
every block resident does (3B, 1280 x 960 out, M4 Pro: 3.8-3.9 s, against
4.3 s with the copy between blocks). The spare is one slot's worth more
while blocks are being kept, given back with the slots.

A slot keeps the file's own bytes (fp16, or the int8 file's codes and row
scales). On an int8 tier that holds its own layout, the slot also holds
that layout, rebuilt after each read; a kept block keeps that layout
without the source it was built from, as a block loaded resident does.
So a streamed or kept block runs the same arithmetic as a resident one:
the output is the same to the bit, on every tier and both files.

Where the plan finds the box tight (against total RAM, with the 8 GB
cushion an irreversible choice gets), the transformer declares its floor
(its model-level weights and the two slots: 662 MB for the 3B fp16, 346
MB for its int8 file) and revises the declaration as blocks are kept.
On a roomy box it declares the whole stack. `VPIPE_PRELOAD=1` loads every
block at once (the A/B).

### The Neural Engine

`ane_ffn` gives the Neural Engine the tail rows of each block's video
feed-forward while the GPU runs the head rows. The weights are staged
for the ANE under the attention. `ane_qkv` does the same for the q|k|v
projection, its weights staged during the block before -- a streamed
block's too: its read is issued at the start of the block before it, so
its weights are in memory in time. (On the M4 Pro at 1280 x 960 a q|k|v
staging takes ~2-3 ms against a ~2 ms drain, so staging at a block's own
turn was already nearly hidden: streamed, the transformer took 3.0-3.2 s a
picture either way.) The text's 58 rows stay on the GPU. The tier measures both
engines and keeps the GPU alone where that is faster. The modules are
claimed from the resource plan, and the claim is dropped where it is
not granted. A projection an int8 tier holds (`fast` and up) stays on
the GPU.

## Accuracy

Each part was held against an fp32 restatement of ComfyUI's SeedVR2 code
(`tools/dump_seedvr2_golden.py`), with that restatement's own bf16 / fp16
run as the bar. Measured on an M4 Pro:

| | vpipe from fp32 | the reference's bf16 / fp16 |
|---|---|---|
| 3B transformer, the full stack | 0.129 | 0.115 |
| 7B transformer, the full stack | 0.040 | 0.027 |
| VAE encode / decode (5 frames) | 0.00022 / 0.00033 | 0.00045 / 0.00055 |
| The whole chain, 7 frames, 2 chunks overlapping | 0.046 | 0.042 |
| The whole chain, a picture, wavelet colour | 0.033 | 0.056 |
| The whole chain in ComfyUI's tiled VAE | 0.038 (5 frames) | 0.065 |

## Speed

Measured on an M4 Pro (64 GB):

- **A picture**, 384 x 576 to 1536 x 2304, 3B fp16, 512-pixel VAE tiles:
  23.6 s. That splits into the transformer 10.8 s (6.8 TFLOP/s), the encode 4.0 s and the
  decode 8.8 s.
- **A clip**, 36 frames of 480 x 272 to 960 x 544 (one chunk), whole VAE:
  128 s. That splits into the transformer 16.5 s, the encode 31 s and the decode 81 s. The VAE is most of a
  video's time, at the GPU's GEMM rate.

On an M5 Ultra, where the matrix cores take the transformer's GEMMs and
attention and the whole frame fits the VAE:

| | plain | `i8_gemm_tier: token` | token + `sage_pv8` |
|---|---|---|---|
| A picture, 1536 x 2304 out | 2.4 s (transformer 91 TFLOP/s) | 1.9 s (151 TFLOP/s) | 2.0 s |
| 21 frames, 960 x 544 out | 7.3 s | 7.0 s | 7.1 s |

The int8 tiers speed the transformer only. On a clip the VAE is most of
the time, and the tiers do not touch it. SageAttention buys nothing at
SeedVR2's window sizes. Against the reference's fp32, the full 3B stack's
velocity sits at 1.20x the reference's own bf16 distance plain, 1.44x
`accurate`, 1.93x `fast`, 1.81x `token` and 2.71x `token_plain`. With
`sage_attn` it is 1.13x, and with `sage_pv8` 1.50x.

With `ane_ffn` and `ane_qkv` on the M4 Pro, 640 x 480 to 1280 x 960, 3B
fp16, four pictures in one run: the transformer takes 2.7-2.8 s a
picture against 3.8-3.9 s on the GPU alone (1.39x). The picture is 49.3
dB from the GPU's. The first picture also pays the modules' build (about
3.6 s; CoreML caches it for later runs). Against the reference's fp32,
with half the rows pinned on the ANE, the full stack's velocity sits at
1.07x the reference's own bf16 distance for the 3B and 1.23x for the 7B.

With every block streamed (an internal SSD, the same four pictures), the
transformer takes the same 3.8 s a picture as with every block resident.

The stage logs this split at the end of every stream.

### Progress and Stop

A chunk's restore and decode are one call inside the stage -- minutes on
a big frame -- and its frames come out only as it ends. So the stage
reports each chunk's steps as they go: `seedvr2 read` (its frames
encoded), `seedvr2 restore` (the transformer's blocks) and `seedvr2
decode` (its frames), a report each, reopened for each chunk, its detail
the clip's frames it covers ("frames 254-509", from 1). A stop is heard
between frames, between the transformer's blocks and between the latents
decoded: it ends the chunk there, with no error. A last chunk's read is
told only where that chunk will run. A frame pushed, or the
end, after a stop takes nothing and encodes nothing (no padding), and the
stage hands no frame on to the stream once it has heard one. A forward
abandoned on the streamed path leaves the next one bit for bit a fresh
load's. On an M5 Max (3B, 1280 x 960) a stop mid-restore ended the run in
0.1-0.4 s, mid-decode in 0.4 s.
