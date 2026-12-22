# Surface normals with normal-estimate: Sapiens 2

**`normal-estimate`** (Vision) gives each pixel of a picture or a video
frame its **surface normal**: the unit vector (x, y, z) the surface there
faces, in the camera's frame, at the picture's own size. It is tuned on
people -- skin, hair and clothing -- and is the input relighting,
3-D reconstruction and ControlNet-style conditioning want.

The stage is the TASK's: it reads pictures, writes normals and a colour
picture of them, and knows nothing of a model. The model is chosen by
`hf_dir`. One family is in:

- Meta's **Sapiens 2** normal models
  ([facebookresearch/sapiens2](https://github.com/facebookresearch/sapiens2)):
  a ViT pretrained on human pictures (0.4B-5B) and a head that upsamples
  its 64×48 patch grid to the full 1024×768 picture.

vpipe runs it on-device through its **metal-compute** backend, every step
on the GPU: the resize, the network, the cut and the resize back. No
Python is involved; the checkpoint is read as data.

## What you need

| | |
|---|---|
| **Machine** | Apple Silicon Mac (M-series). An M5 or later runs the GEMMs and attention on the matrix cores, and can take the int8 and SageAttention settings. |
| **Memory** | Weights in f16: 0.4B 0.87 GB, 1B 2.9 GB (0.8B and 5B in proportion: ~1.9 and ~10 GB). Working memory ~0.5 GB beside them whatever the picture's size (every picture is laid on a 1024×768 canvas), plus ~37 bytes a pixel of the picture for its copies and outputs: 0.54 GB for a 1280×720 picture. |
| **Disk** | The checkpoints are F32 safetensors: 0.4B 1.7 GB, 1B 6.2 GB, 5B ~20 GB. |
| **Licence** | Meta's **Sapiens2 License**: research and commercial use with restrictions, among them no surveillance, biometric identification or re-identification. Read it before using the weights. |

## The models

| catalogue entry | size |
|---|---|
| `facebook/sapiens2-normal-0.4b` | 0.4B (24 blocks × 1024) |
| `facebook/sapiens2-normal-0.8b` | 0.8B (32 × 1280) |
| `facebook/sapiens2-normal-1b` | 1B (40 × 1536) |
| `facebook/sapiens2-normal-5b` | 5B (56 × 2432) |

Each repository carries the checkpoint twice -- its own name and Hugging
Face's `model.safetensors`, the same bytes -- and the catalogue fetches
one.

## Step 1: get a model

```sh
vpipe --launch docs/pipelines/prepare-sapiens2-normal.vpipeline
```

## Step 2: a picture

```sh
vpipe --launch docs/pipelines/sapiens2-normal-picture.vpipeline
```

`load-image` → `normal-estimate` → `save-image` (the colour picture) and
`compare-image` (the picture beside it). Wire `normal-estimate`'s oport 0
wherever the normals themselves are wanted.

## The stage

| port | |
|---|---|
| iport0 `image` | planar RGB `[3, H, W]` (RGBA `[4, H, W]`: its colour planes), u8, or f16 / f32 in [0, 1] |
| iport1 `mask` | optional: a foreground mask a picture, `[H, W]` or `[C, H, W]` (its first plane), foreground above 0, resized to the picture where its size differs. Only the colour picture's background follows it |
| oport0 `normals` | f32 `[3, H, W]`: x right, y up, z toward the camera; sideband `normal_frame: "camera"` |
| oport1 `color` | u8 `[3, H, W]`: `(n + 1) / 2 * 255` truncated -- x red, y green, z blue, the release's visualization |

| key | |
|---|---|
| `hf_dir` | the model |
| `background` | the colour picture where the mask says background: `black` (default, the release's demo) or `picture` |
| `i8_gemm`, `i8_gemm_tier` | the backbone's block projections on the int8 GEMM tiers (matrix cores only) |
| `sage_attn`, `sage_pv8` | the attention in SageAttention's int8 (matrix cores only) |
| `autotune` | false: the int8 accurate tier's split-K tuner times nothing |

**What the model sees.** The picture is resized into 1024×768 keeping
its aspect (cv2's bilinear, as the release's `NormalResizePadImage`) and
centred on a black canvas; the normals at 1024×768 are made unit length,
the canvas's padding cut away and the rest resized bilinearly to the
picture (`align_corners` false), as the release's demo does. A portrait
picture fills the canvas; a landscape one is letterboxed, so the person
should fill a good part of the frame.

**Memory.** The stage books its model's weights and one picture's working
set (1920×1080 until the first picture says); a picture too large for
what the GPU and RAM have left is dropped with a warning and a `memory`
report naming what it needed.

## Faster on an M5 or later: int8 and SageAttention

On matrix cores the GEMMs run on `matmul2d`, the attention on the
matrix-core flash kernel and the head's convolutions on the hardware
convolution, by default. The hardware convolution alone takes a picture on
an M5 Ultra from 110 ms to 69 ms (`VPIPE_SAPIENS2_NO_HWCONV=1` turns it
off for comparison; the normals are the same to four digits). `i8_gemm` puts the backbone's block
projections on the int8 tiers; `sage_attn` its attention in int8. At 3081
tokens the attention is a small share of a picture, so Sage buys little;
`token` is the tier worth having. Measured on a base M6, 0.4B, a 1024×768
picture, model time / distance from the release's fp32 in units of the
release's own bf16 distance:

| arm | ms | × ref bf16 |
|---|---:|---:|
| f16 (default) | 618 | 0.15 |
| `i8_gemm` accurate | 579 | 0.61 |
| `i8_gemm` fast | 562 | 0.75 |
| `i8_gemm` token | 527 | 0.91 |
| `i8_gemm` token_plain | 527 | 7.97 |
| `sage_attn` | 615 | 0.57 |
| `sage_attn` + `sage_pv8` | 611 | 2.96 |

`token_plain` and the int8 P·V move the normals visibly further than the
release's own bf16 does; the others stay inside it.

## Speed and accuracy

One picture, warm, model time: 0.4B 0.82 s on an M4 Pro (6 TFLOP/s), 0.62
s on a base M6 (before the hardware convolution was wired), 69 ms on an M5
Ultra (56 ms with `i8_gemm` token). A picture is ~5 TFLOP on the 0.4B (the head's full
1024×768 convolutions are as much as the backbone).

Against an fp32 restatement of the release (`tools/dump_sapiens2_golden.py`
reads the repository as data), in units of the release's own bf16
distance from fp32: the 0.4B's normals 0.59× (0.15× fed the reference's
own canvas), the 1B's 0.62× (0.48×). The canvas is within one level of
cv2's resize on 2% of its bytes (this build of OpenCV resizes 8-bit
pictures in neither of its documented fixed-point forms), and that level
is most of what is left.

## Adding a family

`stages/vision/normal-family.h`: a `Family` (tells its checkpoints apart,
sizes a run before anything loads, loads) and a `Runner` (the loaded
model: a picture in, normals and their colour picture out), and a line in
`families()`.
