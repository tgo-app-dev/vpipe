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

## Depth Anything 3 on the same stage

`depth-estimate` is the task's stage, not Depth Pro 2's: `hf_dir` picks
the model, and the checkpoint decides the family. Depth Anything 3
(ByteDance Seed; `depth-anything/DA3-SMALL`, `-BASE`, `-LARGE-1.1`,
`-GIANT-1.1`, fetched by `prepare-depth-anything-3`) runs there too, with
its own parameters from a `depth-anything-3-model-config` source on the
`model_config` port.

```
load-video -> video-to-rgb -> depth-estimate (mode video) -> rgb-to-video -> save-video
           depth-anything-3-model-config ---^
```

Graph: `depth-anything-3-video-depth` (DA3-LARGE-1.1, clips of 8 frames).

What differs from Depth Pro 2:

- **Relative depth.** DA3's any-view depth is in its own scale, so
  `depth` comes out with `depth_units: "relative"` whatever the focal
  length. The sideband carries the camera (`intrinsics`, row-major 3x3 in
  the picture's pixels) and its focal length (`focal_length_px`).
- **A given focal length.** `f_px`, or the picture's EXIF
  (FocalLengthIn35mmFilm on the `metadata` port), is a PICTURE's camera:
  K = [f, 0, W/2; 0, f, H/2; 0, 0, 1] at the identity world-to-camera,
  reported on `cameras` and the sideband in place of the model's estimate.
  A model with a camera encoder (Small .. Giant) is conditioned on it, as
  generate-gaussians conditions it on given cameras. A video is not
  conditioned (a focal length is not a pose): its frames carry the given
  intrinsics alone, no camera beat. Feature `depth-anything3-picture/1`.
- **Confidence.** oport 3, `confidence`, gives each pixel's confidence
  (higher is surer). Depth Pro 2 leaves it empty.
- **Cameras.** oport 4, `cameras`, gives each frame's camera as a
  `vpipe.cameras/1` beat of one view (the record generate-gaussians takes
  and gives, `stages/camera-record.h`): `intrinsics` (3x3, the picture's
  pixels) and `extrinsics` (4x4 world-to-camera, row-major, OpenCV's
  axes: x right, y down, z forward). A picture's camera is the identity.
  A video's world is its FIRST frame's camera: each clip is carried onto
  the clip before through the last shared frame that has a camera, its
  translations scaled by the clip's depth scale, so the cameras and
  `depth` stay in one unit (`stages/vision/camera-join.h`). A shared
  frame's camera is cross-faded as its depth is (rotation slerped,
  centre lerped). With `overlap` 0, or after a clip that came back
  without cameras, a clip starts again at its first frame. The anchor is
  one frame, so its pose noise carries into the clips after it: drift
  over a long video. Each joined clip's frames carry `camera_join` on
  the sideband: `clip_scale` (its depth's scale against the clip
  before) and, with two shared frames, `baseline_ratio` (the distance
  between them here over the clip before's; about 1 when the cameras are
  in the depth's units). Depth Pro 2 leaves the port empty. `save-text`
  with `format: json`, `key: views` and `append: true` writes the beats
  out, a line a frame.
- **The model's size.** Each frame is resized to `process_res` (default
  504 on the longest side, each side then a multiple of 14), predicted,
  and the depth resized back to the picture bilinearly. The `*_crop`
  methods are refused here, because the depth must cover the whole
  picture.
- **Video.** Frames go in as clips of `window` views (default 8) that
  attend each other. Consecutive clips share `overlap` frames (default 2,
  fewer than half the window: refused otherwise).
  Each clip is scaled to the one before by the median depth ratio on the
  shared frames, then cross-faded across them, so the video keeps one
  scale.

### One picture: DA3MONO-LARGE and DA3METRIC-LARGE

The release's single-picture models (Apache-2.0; fetched by
`prepare-depth-anything-3-mono`; graph `depth-anything-3-metric-picture`)
run on the same stage: a plain DINOv2-L with a DPT head of one
channel and a sky branch, no camera head and no confidence.

- **Depth.** DA3MONO's is relative ("a dedicated model for relative
  monocular depth", predicting depth, not disparity). DA3METRIC's is in
  metres where the focal length is given (`f_px` or EXIF): f * depth /
  300, f in the processed picture's pixels (the release's README), so
  `depth_units: "m"`; relative otherwise. Neither predicts a camera: with
  no focal length the `cameras` port is empty; with one it carries the
  given camera, as above.
- **Sky.** oport 5, `sky`, gives each pixel's sky score (ReLU'd; sky at
  0.3 or more). As the reference does after its head, the sky's depth is
  set to the 0.99 quantile of the rest (all of them; the reference draws
  100,000 at random past that many). `confidence` stays empty.
- **Several pictures** in a video's clip are independent (the backbone
  has no cross-view blocks); clips are joined by their median depth ratio
  as the any-view models' are, except DA3METRIC with a focal length,
  whose frames are each in metres.

Checked against the reference (`depth_anything3.matches_reference`,
goldens by `tools/dump_depth_anything3_golden.py`, cases `one` and
`unposed`, M4 Pro): every tap 0.10-0.28x the reference's bf16 distance
from fp32, depth 0.14-0.46x, the sky 0.44-0.55x on a picture with sky
(the reference's own Sydney Opera House example; the mask flips 6 of
100,000 pixels, its bf16 5), the sky step on the reference's planes
exactly its. Through the stage (`depth_estimate_takes_a_given_camera`):
the library's planes bit for bit, the given K on the cameras port, metric
depth f / 300 times the library's. Bookings: device growth 137-332 MB
under 137-332 booked (`a_run_holds_what_it_books`), whole runs within
weights + booking.

The any-view models with one picture and a given camera (`posed1`, Small
and Giant): taps 0.13-0.18x, depth 0.07-0.23x the reference's bf16
distance; through the stage the library's conditioned run bit for bit, its
depth 1.5% from the unposed run's. (The reference's Gaussians of one posed
view are NaN -- Umeyama on one camera has no scale -- and ours too; not
held.)

Checked against the library (`tests/unit-tests/depth-anything3.cc`,
`depth_anything3.depth_estimate_runs_the_library`, Small and Giant on the
M4 Pro): a picture, and a video of one clip, come out BIT-IDENTICAL to the
model's own prediction, in order. Two clips of 3 sharing a frame land
1.4–3.1% from the one-clip depth, up to a scale. The booking covers the
device's growth (Small 55 MB of 75 booked, Giant 147 of 295).

The cameras (`depth_anything3.depth_estimate_writes_the_cameras`, Giant
on an M5 Max, 8 frames at 504 x 280 of three generated shots): a picture
the identity with the library's K exactly; a video of one clip the
library's cameras relative to its first frame to 6e-8; clips of 3 sharing
a frame within 0.18–1.34 degrees of the one clip's rotations, and where
the camera moves its path 2.3–2.6% from the one clip's up to a scale.
Clips of 5 sharing 2 on the two moving shots: baseline ratios 1.15 and
0.89 with the depth scale (1.22 and 1.06 without it: within the 25% the
clips disagree by, so this check does not catch a missing scale; clips of
4 sharing 2, before the overlap was held under half the window, did); the
shared frame before the anchor the two clips' cameras cross-faded to 3e-8.
The joining itself is tested with known worlds and scales
(`camera_join.*`, no model): exact to 1e-9, a missing scale or a restart
that ignores an unposed clip caught.

On the reference's example video (175 frames, 1024x576, the M4 Pro), the
graph with DA3-LARGE-1.1 took 30.5 s whole, peaking at 1.0 GB. Frame to
frame, the colour map steps no more across the clip joins than elsewhere.
