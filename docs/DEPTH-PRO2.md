# Metric depth with Depth Pro 2

**Depth Pro 2** gives every pixel of a picture its distance from the camera
in **metres**, at the picture's own size: no fixed input resolution, no
camera calibration needed. It is Apple's model
([apple/DepthPro2](https://huggingface.co/apple/DepthPro2)), four sizes of
one network (S, B, L, H) plus a small **focal-length estimator** that tells
it how wide the lens was when nothing else does. It also reads **video**:
frames attend to their neighbours, so a clip's depth holds still from
frame to frame instead of flickering.

vpipe runs it on-device through its **metal-compute** backend, in the
**`depth-estimate`** stage (Vision), with Depth Pro 2's own parameters
from a **`depth-pro2-model-config`** source on that stage's `model_config`
port — as generate-image and generate-video take a model family's. No
Python is involved; the checkpoints are read as data. Its output matches an fp32 restatement of the release
to a relative error of 0.0004–0.0017, which is 4–9× closer than the
release's own bf16 mode.

## What you need

| | |
|---|---|
| **Machine** | Apple Silicon Mac (M-series). An M5 or later runs its GEMMs and attention on the matrix cores. |
| **Memory** | Weights in f16: S 49 MB, B ~185 MB, L ~650 MB, H ~1.65 GB; the estimator 50 MB. Working memory grows with the picture: **S needs ~0.6 GB at 1920×1080** (~300 bytes a pixel). A video clip holds its window of frames at once. |
| **Disk** | S 97 MB, B 369 MB, L 1.3 GB, H 3.3 GB, the estimator 97 MB (F32 as published). |
| **Licence** | The weights are under Apple's **apple-amlr** licence: research and non-commercial use. Read it before using them. |

## Step 1 — get a model

```sh
vpipe --launch docs/pipelines/prepare-depth-pro2.vpipeline
```

fetches **apple/DepthPro2-S** and **apple/DepthPro2-focal** into the models
database. For another size, change the first stage's `model_path` to
`apple/DepthPro2-B`, `-L` or `-H`. A folder you downloaded yourself works
too: point `hf_dir` at it (config.json beside model.safetensors).

## Step 2 — a picture

```sh
vpipe --launch docs/pipelines/depth-pro2-picture.vpipeline \
  --stage-cfg load-image::url=photo.jpg
```

The graph shrinks a large photo to at most 4 MP on a grid of 2
(`image-resample`, `shrink_to_grid`), predicts its depth, shows the
picture beside its colour map, and writes `depth-pro2-color.png`. The
photo's EXIF focal length (35 mm equivalent) reaches the stage through
load-image's metadata port.

## Step 3 — a video

```sh
vpipe --launch docs/pipelines/depth-pro2-video.vpipeline \
  --stage-cfg load-video::input_url=clip.mp4
```

writes the colour map as `depth-pro2-color.mp4`, frame for frame. Add
`--stage-cfg depth-pro2-model-config::video_mode=unbuffered` to predict
each frame as it arrives instead of in cross-faded clips.

## The stages

The task and the model are two stages, so another depth model can join
later on the same task:

- **`depth-estimate`** — what every depth model shares: the checkpoint
  (`hf_dir`), the focal length (`f_px`, EXIF), picture or video, the int8
  / SageAttention tiers, the outputs.
- **`depth-pro2-model-config`** — what Depth Pro 2 does its own way: its
  focal-length estimator and how it reads a video. Wire its port into
  `depth-estimate`'s `model_config` (iport 2). None of its keys is needed
  for a run as published: unwired, the stage takes the release's
  defaults. It is **load-time**: the model is configured from its first
  beat (before the launch's plan, from a source like this one); a later
  beat that differs is reported and not applied. A config of another
  model family is reported and its keys left out.

### Outputs

| port | what |
|---|---|
| `depth` | f32 [1, H, W]: depth in metres; infinite where the model sees no surface (sky). The sideband carries `focal_length_px` and `depth_units` — `"m"`, or `"relative"` when no focal length is known. |
| `inverse_depth` | f32 [1, H, W]: 1 / depth, in 1/m; 0 at infinity. |
| `color` | u8 [3, H, W]: inverse depth through Google's Turbo colour map — near dark red, far dark blue. A picture is scaled to its own nearest point (+20% headroom); a video to its first frame's, so the colours mean the same distance throughout. |

Unwired outputs cost nothing.

### Where metres come from

Depth in metres needs the lens's focal length in pixels. The stage takes
the first of:

1. `f_px` — you give it (a calibrated camera);
2. the picture's EXIF `FocalLengthIn35mmFilm` (when `use_exif` is on and
   the metadata port is wired);
3. the **estimator** (the model config's `focal_dir`: by default a
   `DepthPro2-focal` folder beside the depth model's, or the models
   database's). A video's focal
   length is estimated once, over its first `window` frames.

With none of them (`focal_dir: none`, no EXIF, no `f_px`) the depth is
**relative**: right in shape, unknown in scale; `depth_units` says so.

### Modes

`depth-estimate`'s `mode` is `picture` (default: every beat its own
picture, with its own focal length and colour scale) or `video` (the
beats are one video, with one focal length). How Depth Pro 2 reads a
video is its model config's `video_mode`:

| `video_mode` | what |
|---|---|
| `buffered` (default) | predicted in clips of `window` frames (16) overlapping by `overlap` (4) and cross-faded where they meet. A frame sees the frames after it too, so it waits for them: output lags input by up to a clip. |
| `unbuffered` | each frame predicted as it arrives from itself and the `window − 1` frames before it (a cache of their keys and values). Lower latency; slightly less stable. |

A frame whose rows are padded (a decoder's line alignment) is copied
packed; a frame of another size starts a new video.

### Keys

`depth-estimate`:

| key | default | |
|---|---|---|
| `hf_dir` | — | the depth model: `apple/DepthPro2-S` … `-H`, or a folder |
| `f_px` | 0 | the focal length in pixels; 0 = from EXIF, else estimated |
| `use_exif` | true | read EXIF's 35 mm focal length |
| `mode` | `picture` | `picture` or `video` |
| `i8_gemm` | false | the encoder's block projections on the int8 GEMM tiers (M5 and later) |
| `i8_gemm_tier` | `accurate` | `accurate`, `fast`, `token` or `token_plain` |
| `sage_attn` | false | SageAttention's int8 QK for attentions of 2048 query rows or more (M5 and later) |
| `sage_pv8` | false | with `sage_attn`: the P·V in int8 too |
| `autotune` | true | false: the accurate tier's split-K tuner times nothing, so a run repeats bit for bit |

`depth-pro2-model-config` (each key emitted only when set):

| key | unset | |
|---|---|---|
| `focal_dir` | `auto` | the estimator: `auto`, `none`, a key or a folder |
| `video_mode` | `buffered` | `buffered` or `unbuffered` |
| `window` | 16 | video: frames attended together (1 .. 256) |
| `overlap` | 4 | buffered: frames consecutive clips share (< `window`) |

### Faster on an M5 or later: int8 and SageAttention

Both are **lossy** and need the matrix cores of an M5 or later; on any
other GPU they do nothing, and the stage's load line says so.

`i8_gemm` runs the encoder's block projections in int8: q|k|v, the
attention's output and the MLP's two layers, in the depth model and in
the focal-length estimator. The patch embedding and the decoder stay
f16. The tiers:

- `accurate` quantizes each weight per call in groups of 64. It takes
  only projections at least 1024 deep, so on S and B the attention's
  projections stay f16.
- `fast` and `token` **hold** the projections int8, about half their
  bytes: H's 1668 MB become 871 MB.
- `token_plain` is `token` without the rotation. Avoid it on S: there
  every projection takes it, and the picture reads ~9× the release's own
  bf16 distance.

`fast` and `token` need a depth divisible by 256, so on S (384 wide) they
take only the MLP's second layer.

`sage_attn` quantizes Q and K per token (K smoothed by its mean) for
every attention of 2048 query rows or more. That covers a picture's
blocks from about 1.5 MP, and a clip's or a stream's cross-frame blocks.
A batch of frames runs it a frame at a time. `sage_pv8` makes the
attention's P·V int8 as well.

Everything is booked at what it holds: the weights at the tier's size,
and the int8 context's and SageAttention's scratch in the working set.

### Memory

The stage books its weights and the working set of the frame size it
sees; a frame larger than the box can hold is **dropped with a warning**
that says how large a picture would fit — put an `image-resample` with
`shrink_to_grid` and a `max_pixels` in front of it. The working set is
the model's at the picture's own size -- the network has no input
resolution of its own -- so a 42 MP photo straight from a camera is
~13 GB for S. The example graph shrinks to 4 MP; raise `max_pixels`
where the box has room and the finer detail matters.

## Speed

One 1920×1080 picture, best of five, model time:

| | S | B | L | H | estimator |
|---|---:|---:|---:|---:|---:|
| M4 Pro (20-core GPU) | 283 ms | 679 ms | 2.05 s | 3.89 s | 78 ms |
| base M6 (12-core GPU, matrix cores) | 137 ms | — | — | 2.22 s | 53 ms |

S runs at 6.1 TFLOP/s on the M4 Pro and 12.6 on the M6.

On the base M6, 1920×1080, by setting:

| | S | H |
|---|---:|---:|
| f16 | 139 ms | 2.22 s |
| `accurate` | 139 ms | 1.81 s |
| `fast` | 140 ms | 1.95 s |
| `token` | 136 ms | 1.53 s |
| `sage_attn` | 132 ms | 2.14 s |
| `sage_attn` + `sage_pv8` | 124 ms | 2.07 s |
| `token` + `sage_attn` + `sage_pv8` | 120 ms | 1.35 s (1.64×) |

H gains the most: its projections are 1280 wide, and every tier takes
all of them. S gains little: at 384 wide, `fast` and `token` take only
the MLP's second layer. A whole graph on
a 42 MP photo (shrunk to 1672×2506, S, EXIF focal) runs in 1.5 s on the
M4 Pro; a 22-frame 256×256 clip, buffered, in 0.43 s.

## Accuracy

Against an fp32 restatement of the release, relative L2 of the inverse
depth (the release's own bf16 in brackets): picture S 0.0005 (0.0040),
B 0.0004 (0.0034), L 0.0005 (0.0026), H 0.0006 (0.0024); a buffered clip
0.0012 (0.0043), an unbuffered stream 0.0010 (0.0054); the estimator's
focal length within 0.06% of fp32's. The M6's matrix-core routes read
0.0005–0.0017, the same bars.

The int8 settings on the M6, as multiples of the release's own bf16
distance from fp32 (inverse depth, picture):

| | S | H |
|---|---:|---:|
| `accurate` | 0.99 | 0.68 |
| `fast` | 1.05 | 0.98 |
| `token` | 1.15 | 1.39 |
| `token_plain` | 9.25 | 2.48 |
| `sage_attn` | 2.74 | 0.44 |
| `sage_attn` + `sage_pv8` | 2.74 | 2.17 |
| `token` + `sage_attn` + `sage_pv8` | 2.88 | 3.02 |

S's clip and stream read 0.3–2.4× the bar on every setting.
