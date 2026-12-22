# Human pose with pose-estimate: Sapiens and RTMW

**`pose-estimate`** (Vision) finds each person's **keypoints** in a picture
or a video frame: body, hands, feet and face, in the picture's own pixels.
The persons come from a detector's boxes (yolo-detection, optionally
through byte-track), or, with no detector wired, the whole picture is one
person.

The stage is the TASK's: it reads pictures and boxes, writes keypoints and
an overlay, and knows nothing of a model. The model is chosen by `hf_dir`,
and its own parameters come from its **family's model-config source** on
the stage's `model_config` port, as generate-image and generate-video take
a model family's. Two families are in:

- Meta's **Sapiens** pose
  ([facebookresearch/sapiens](https://github.com/facebookresearch/sapiens)),
  configured by **`sapiens-pose-model-config`**: large ViTs (0.3B-2B), the
  most precise, ~1-3 s a person. **Sapiens 2**
  ([facebookresearch/sapiens2](https://github.com/facebookresearch/sapiens2))
  is the same family: its pose checkpoints (0.4B-5B, 308 Goliath
  keypoints) take the same model config and the same crop, heatmaps and
  decode.
- OpenMMLab's **RTMW**
  ([open-mmlab/mmpose](https://github.com/open-mmlab/mmpose)), configured
  by **`rtmw-pose-model-config`**: real-time whole-body pose (133
  COCO-WholeBody keypoints) from a small CSPNeXt network, 4-35 ms a person.

Later families (DWPose, RTMW-3D, SAM 3D Body) plug in the same way; see
[Adding a family](#adding-a-family).

vpipe runs both on-device through its **metal-compute** backend, every
step on the GPU: the crop, the network, the decode. No Python is involved;
the checkpoints are read as data. Sapiens' heatmaps match an fp32
restatement of the release to 0.06–0.08× the release's own bf16 distance,
its keypoints to a median of 0.015–0.026 px; RTMW's every stage to
0.03–0.19× its bf16 distance, its keypoints to under 0.001 px.

## What you need

| | |
|---|---|
| **Machine** | Apple Silicon Mac (M-series). An M5 or later runs the GEMMs and attention on the matrix cores, and can take the int8 and SageAttention settings. |
| **Memory** | Sapiens weights in f16: 0.3B ~0.6 GB, 0.6B 1.6 GB, 1B 2.3 GB, 2B ~4.4 GB; working memory ~0.6 GB a person in a forward (flip test included), whatever the picture's size: every person is cropped to 1024×768. RTMW: 65-184 MB of weights, ~30 MB working memory for the first person and a few MB each more. |
| **Disk** | Sapiens' published checkpoints are F32 torch files: 0.6B 2.6 GB, 1B 4.7 GB, 2B ~8.6 GB. RTMW's are F32 safetensors: 129 / 229 / 369 MB (m / l / x). |
| **Licence** | The Sapiens weights are under Meta's **CC BY-NC 4.0**: non-commercial use. Sapiens 2's are under Meta's **Sapiens2 License**, which forbids among other things surveillance, biometric identification and re-identification. Read each before using it. RTMW (mmpose and its weights) is **Apache-2.0**. |

## The models

| catalogue entry | size | keypoints |
|---|---|---|
| `facebook/sapiens-pose-0.3b` | 0.3B (24 blocks × 1024) | 308 (Goliath) |
| `facebook/sapiens-pose-0.6b` | 0.6B (32 × 1280) | 308 (Goliath) |
| `facebook/sapiens-pose-1b` | 1B (40 × 1536) | 308 (Goliath) |
| `noahcao/sapiens-pose-coco` variant `1b-coco` / `2b-coco` | 1B / 2B | 17 (COCO) |
| `noahcao/sapiens-pose-coco` variant `1b-coco-wholebody` / `2b-coco-wholebody` | 1B / 2B | 133 (COCO-WholeBody) |
| `facebook/sapiens2-pose-0.4b` | Sapiens 2 0.4B (24 × 1024) | 308 (Goliath) |
| `facebook/sapiens2-pose-0.8b` | Sapiens 2 0.8B (32 × 1280) | 308 (Goliath) |
| `facebook/sapiens2-pose-1b` | Sapiens 2 1B (40 × 1536) | 308 (Goliath) |
| `facebook/sapiens2-pose-5b` | Sapiens 2 5B (56 × 2432) | 308 (Goliath) |

| `akore/rtmw-m-256x192` | RTMW-m, 256×192 crops | 133 (COCO-WholeBody) |
| `akore/rtmw-l-256x192` | RTMW-l, 256×192 | 133 |
| `akore/rtmw-x-256x192` | RTMW-x, 256×192 | 133 |
| `akore/rtmw-l-384x288` | RTMW-l, 384×288 | 133 |
| `akore/rtmw-x-384x288` | RTMW-x, 384×288 (the most accurate) | 133 |

The RTMW entries are Hugging Face ports of mmpose's released weights (a
`config.json` with `model_type: "rtmw"` beside `model.safetensors`); their
model cards give the COCO-WholeBody scores.

**Sapiens 2** is a new backbone (a class token and 8 storage tokens, a
2-D rotary position embedding computed in bf16 as the release computes
it, RMSNorm, grouped-query attention in its middle blocks, a SwiGLU) with
the same heatmap head and the same 308 Goliath keypoints -- the release's
skeleton table is v1's, name for name. Its checkpoints are F32
safetensors; each repository carries the checkpoint twice (its own name
and Hugging Face's `model.safetensors`), and the catalogue fetches one.
Its heatmaps match an fp32 restatement of the release to 0.10-0.14× the
release's own bf16 distance (0.4B, 0.8B -- whose head dim of 80 runs
padded to 128 -- and 1B). Weights held in f16: 0.4B 0.89 GB, 0.8B 1.9 GB,
1B 3.1 GB; a person's forward (crop and its flip) ~0.58 GB beside them.
One person on an M5 Ultra, 0.4B (crop and its flip): 100 ms f16, 79 ms
with `i8_gemm` token (0.20× the bar); `sage_attn` 0.19×, with `sage_pv8`
0.67×. On matrix cores the head's transposed convolutions run on the
hardware convolution (144 ms without it). `sapiens-pose-model-config`'s
`keypoints` may be empty or `goliath` for it.

**Goliath**'s 308 keypoints are the release's own: the body and feet, 21
on each hand, and the face in detail (eyes, brows, nose, lips, the
jawline), plus a few on the limbs. **COCO-WholeBody**'s 133 are the common whole-body set (body,
feet, 68 face, 42 hands); **COCO**'s 17 the body alone.

The **2B** checkpoints and the COCO-trained 1B are published only in the
**gated** Hugging Face repository `noahcao/sapiens-pose-coco`. Accept its
terms on the model page with your account, then give model-fetch a token
(`hf_token`, or `HF_TOKEN` in the environment).

## Step 1: get a model

```sh
vpipe --launch docs/pipelines/prepare-sapiens-pose.vpipeline
```

fetches **facebook/sapiens-pose-1b** and the YOLOX-L person detector into
the models database. `prepare-sapiens-pose-2b.vpipeline` fetches the 2B
COCO-WholeBody checkpoint instead (gated, as above). A checkpoint you
downloaded yourself works too: point `hf_dir` at the `.pth` file or at its
folder.

```sh
vpipe --launch docs/pipelines/prepare-rtmw.vpipeline
```

fetches **akore/rtmw-x-384x288** and the same detector. For RTMW,
`hf_dir` names the folder holding `config.json` and `model.safetensors`.

## Step 2: a picture

```sh
vpipe --launch docs/pipelines/sapiens-pose-picture.vpipeline \
  --stage-cfg load-image::url='["photo.jpg"]'
```

load-image → yolo-detection → pose-estimate, with the picture on both. It
writes the keypoints as one JSON object a line to `sapiens-pose.jsonl` and
the picture with each skeleton drawn to `sapiens-pose-overlay.png`.
`rtmw-pose-picture.vpipeline` is the same with RTMW (`rtmw-pose.jsonl`,
`rtmw-pose-overlay.png`).

## Step 3: a video

```sh
vpipe --launch docs/pipelines/sapiens-pose-video.vpipeline \
  --stage-cfg load-video::input_url=clip.mp4
```

video-to-rgb → yolo-detection → byte-track → pose-estimate: each frame's
persons with the tracker's ids, four persons a forward and no flip test
(half the work a person), the overlay encoded to `sapiens-pose-overlay.mp4`.
`rtmw-pose-video.vpipeline` runs RTMW, eight persons a forward with the
flip test (it is cheap there).

## Step 4: a skeleton video

```sh
vpipe --launch docs/pipelines/sapiens-pose-skeleton-video.vpipeline \
  --stage-cfg load-video::input_url=clip.mp4
```

The same poses drawn by `skeleton-to-video` on black, as DWPose draws them:
the conditioning that pose ControlNets (the Wan and MiniMax-H3 Fun
ControlNets, ControlNet's DWPose annotator) were trained on, ready for
generate-video's `control_latent` after a vae-encode. Encoded to
`sapiens-pose-skeleton.mp4`.

## The stages

**`pose-estimate`** ports:

| port | | |
|---|---|---|
| in 0 `image` | required | planar RGB `[3, H, W]` (RGBA `[4, H, W]`: its colour planes), u8 or f16 / f32 in [0, 1]. Padded rows are fine. |
| in 1 `boxes` | optional | a yolo-detection (or byte-track) record, one a picture. Its `person` detections (by `class_name`, else `person_class`) at `min_box_score` or more are posed, the highest-scoring first, at most `max_persons`. Unwired: the whole picture is one person. |
| in 2 `model_config` | optional | the family's parameters from its model-config source. |
| out 0 `poses` | | the keypoints record (below). |
| out 1 `overlay` | | u8 `[3, H, W]`: the picture with each person's box and skeleton drawn. |

`overlay_style`: `skeleton` (default) draws the model's own skeleton in
its colours; `openpose` draws as `skeleton-to-video` does, over the
picture.

**`skeleton-to-video`** draws records as pictures, one a record, so a
stream of records is a video (the record's sideband, fps included, rides
on each frame):

| port / key | | |
|---|---|---|
| in 0 `poses` | required | a keypoints record a beat. |
| in 1 `image` | optional | a picture a beat to draw on, paired with the records in order. Unwired: `background`. |
| out 0 `frames` | | u8 `[3, H, W]`. |
| `style` | `openpose` (default) / `skeleton` | `openpose` converts the record to DWPose's 134-keypoint layout (below) and draws as DWPose draws -- the body's limbs as ellipses in its 18 colours at 0.6, its joints, both hands, the face's 68 points -- BYTE FOR BYTE what OpenCV draws for the same integer coordinates. `skeleton` draws the record's own skeleton. |
| `width`, `height` | default 0 | the frames' size; 0: the record's (or the wired picture's). The poses are scaled to it. |
| `background` | `#rrggbb`, default `#000000` | |
| `min_keypoint_score` | default 0.3 | DWPose's threshold. |
| `body`, `hands`, `face`, `feet` | default true, true, true, false | openpose: the parts drawn. DWPose draws no feet. |
| `line_scale` | default 1 | openpose: every width and radius scaled (DWPose's sizes suit ~512-768 px pictures). |
| `thickness`, `radius`, `draw_boxes` | | skeleton: link width, keypoint radius (0: by the frame's size), each person's box. |

What each model fills in `openpose` style: Sapiens' Goliath 308 gives the
body, feet and both hands (66 of 134; Goliath has no 68-point face
contour, so no face), its COCO-WholeBody 133 all of it, its COCO 17 the
body. RTMW's COCO-WholeBody 133 fills all of it.

**`sapiens-pose-model-config`** emits `{model_family: "sapiens-pose", ...}`
with only the keys you set; unset, the release's defaults run:

| key | | |
|---|---|---|
| `keypoints` | `goliath` / `coco_wholebody` / `coco` | which checkpoint, where `hf_dir` names a folder holding several. Unset: the folder's only one. |
| `flip_test` | default true | each crop also run mirrored and the heatmaps averaged, as the release evaluates (twice the work). |
| `batch` | 1 .. 16, default 1 | persons a forward. More is faster with many persons and holds ~0.6 GB more a person. |
| `box_padding` | 1 .. 3, default 1.25 | a box grown by this before its crop (mmpose's bbox padding). |

**`rtmw-pose-model-config`** emits `{model_family: "rtmw", ...}`, likewise
only the keys you set:

| key | | |
|---|---|---|
| `flip_test` | default true | each crop also run mirrored and the SimCC vectors averaged (mmpose's `flip_test`; twice the work). |
| `batch` | 1 .. 16, default 4 | persons a forward. |
| `box_padding` | 1 .. 3, default 1.25 | a box grown by this before its crop. |

RTMW takes neither `i8_gemm` nor `sage_attn` (a small convolutional
network: nothing there would gain); set, they are reported and do nothing.
On a GPU with matrix cores (M5 and later) its convolutions and head
matrix multiplies run on them, by themselves; the depthwise convolutions
and the rest stay on the shader cores. The load line says which.

The model config is read at load time: the first beat configures the model,
and a later beat that differs is reported and not applied. A config of
another family on the port is reported and ignored.

### The keypoints record

```json
{"format": "vpipe.pose/1", "frame_width": 2160, "frame_height": 3840, "skeleton": "goliath",
 "keypoint_count": 308,
 "persons": [{"x1": 664.7, "y1": 502.5, "x2": 1369.3, "y2": 3229.5,
              "box_score": 0.94, "track_id": 1, "score": 0.87,
              "keypoints": [x0, y0, s0, x1, y1, s1, ...]}],
 "sideband": {...}}
```

`keypoints` is `keypoint_count` triples in the picture's pixels, each with
its heatmap's score (0..1); `score` is the person's mean. `track_id` is
present when the boxes came from byte-track. `skeleton` names the keypoint
set; the order is the release's (`generative-models/pose/pose-skeletons.inc`
lists every name and link). `format` names the schema's version; a reader
refuses another.

A skeleton no built-in table knows travels with the record:
`keypoint_names` (one a keypoint) and `links` (`[[a, b], ...]`) beside
`skeleton`, so a later family's layout reaches skeleton-to-video, or a host,
without a table here. A key the schema does not name -- on the record or a
person -- is the family's own and is carried as is; it never replaces a
schema key.

**Layouts by name.** `stages/vision/pose-record.h`'s `convert` maps a
record to another layout keypoint by keypoint name: the same name, else
the same point under another spelling (Goliath's `left_hand_root` is
COCO-WholeBody's `left_wrist`, its `left_thumb1` the thumb's third joint);
a point the source lacks is there with score 0. OpenPose's `neck` is made
from the shoulders (their mean, seen where both score over 0.3), as DWPose
makes it. Layouts: `goliath` (308), `coco_wholebody` (133), `coco` (17),
`openpose` (18), `openpose_wholebody` (134: DWPose's order -- body 18, feet
6, face 68, left hand 21, right hand 21).

**Keys reserved for later families.** Every family writes the fields
above. What only some families read goes beside them in each person,
under these names, so a consumer can rely on them:

| key | | family |
|---|---|---|
| `keypoints_3d` | `[x, y, z, s, ...]` a keypoint, metres, camera space | RTMW-3D, SAM 3D Body |
| `root_depth` | metres | SAM 3D Body |
| `mesh_vertices` | `[x, y, z, ...]` metres, camera space | SAM 3D Body |
| `mesh_faces` | `[i, j, k, ...]` (once a record, where the topology is fixed: on the record, not the person) | SAM 3D Body |
| `body_params` | the body model's parameters (pose, shape) by name | SAM 3D Body |
| `camera` | `{fx, fy, cx, cy}` in pixels | SAM 3D Body |

A family adds a key here before using it.

### Faster on an M5 or later: int8 and SageAttention (Sapiens)

Both are **lossy** and need the matrix cores of an M5 or later; on any
other GPU they do nothing, and the load line says so.

`i8_gemm` runs the backbone's block projections in int8 (q|k|v, the
attention's output, the MLP's two layers); the patch embedding and the
heatmap head stay f16. `i8_gemm_tier`: `accurate` quantizes each weight per
call; `fast` and `token` **hold** the projections int8 (1B: 2310 MB become
1233 MB); `token_plain` is `token` without the rotation and loses accuracy
(below). `sage_attn` runs every block's attention (3072 tokens a crop) with
Q and K in int8; `sage_pv8` makes P·V int8 too. `autotune: false` makes a
run repeat bit for bit.

Everything is booked at what it holds: the weights at the tier's size, the
int8 context's and SageAttention's scratch in the working set.

### Memory

The stage books its weights and its working set for the persons a forward
(`batch`) before anything loads, and revises it per picture. A picture whose
run would not fit the box is dropped with a warning saying why.

## Speed

**Sapiens.** One person, crop and its flip, warm, model time:

| | 0.6B | 1B |
|---|---:|---:|
| M4 Pro (20-core GPU), f16 | 2.44 s | 3.08 s |
| base M6 (12-core GPU, matrix cores), f16 | 1.51 s | 1.78 s |
| M6 `accurate` | 1.20 s | 1.43 s |
| M6 `token` | 1.00 s | 1.13 s |
| M6 `token` + `sage_attn` + `sage_pv8` | 0.96 s (1.58×) | 1.11 s (1.60×) |

`sage_attn` alone buys nothing at 3072 tokens. Without the flip test a
person costs half. The whole picture graph
(YOLOX-L + the 1B, flip test, a 2160×3840 photo) runs in 5.0 s from the CLI
on the M4 Pro, 2.8 GB peak.

**RTMW.** Model time a person (the crop, the network, the decode and the
read back; all on the GPU), warm, 1920×1080 picture. M4 Pro (20-core GPU,
no matrix cores) / base M6 (matrix cores):

| | flip test, 1 a forward | flip, 8 a forward | no flip, 1 | no flip, 8 |
|---|---:|---:|---:|---:|
| RTMW-m 256×192 | 13.9 / 7.2 ms | 7.5 / 3.8 ms | 10.8 / 6.1 ms | 4.1 / 2.1 ms |
| RTMW-l 256×192 | 18.4 / 10.1 ms | 10.5 / 5.8 ms | 14.6 / 8.4 ms | 5.7 / 3.2 ms |
| RTMW-x 384×288 | 44.0 / 25.9 ms | 35.2 / 21.3 ms | 29.2 / 16.3 ms | 18.3 / 11.0 ms |

On the M6 the matrix cores take each row 1.7–2.3× under the same GPU's
shader cores (RTMW-x, flip, 8 a forward: 44.4 ms without them). Batching
pays most where a forward is small; RTMW-x at 384×288 runs at ~3.3 TFLOP/s
batched on the M4 Pro, ~5.5 on the M6, where the depthwise convolutions
(still on the shader cores) are now the largest part of a forward (~20%).
At the end of a stream the stage logs the run's persons, seconds and
TFLOP/s. The picture graph (YOLOX-L + RTMW-x, a
2160×3840 photo) runs in 1.7 s from the CLI, 0.4 GB peak.

## Accuracy

Against an fp32 restatement of the release, relative L2 of the
flip-averaged heatmaps as a multiple of the release's own bf16 distance,
and the decoded keypoints' median distance in pixels (2160×3840 picture):

| | 0.6B | 1B |
|---|---:|---:|
| f16 (M4 Pro and M6) | 0.08× / 0.024–0.026 px | 0.05–0.06× / 0.015–0.016 px |
| `accurate` | 0.69× / 0.30 | 0.32× / 0.085 |
| `fast` | 0.77× / 0.24 | 0.51× / 0.21 |
| `token` | 1.03× / 0.47 | 0.54× / 0.26 |
| `token_plain` | 5.50× / 3.4 | 2.04× / 0.76 |
| `sage_attn` | 0.37× / 0.17 | 0.16× / 0.07 |
| `sage_attn` + `sage_pv8` | 0.82× / 0.30 | 0.24× / 0.09 |
| `token` + `sage_attn` + `sage_pv8` | 1.18× / 0.34 | 0.63× / 0.25 |

The stage's keypoints equal the library's bit for bit, with and without
boxes, flip test and padded rows.

**RTMW** against an fp32 restatement of mmpose's RTMW (the crop by
OpenCV's own `warpAffine`, the network, the flip test, the SimCC decode),
relative L2 of each stage's output as a multiple of the restatement's own
bf16 distance, on four cases (m / l / x, whole persons and one cut by the
picture's edge):

| | |
|---|---:|
| crop | 0 bytes off OpenCV's, at every case; the crop matrix 0 of 400 boxes off cv2's |
| backbone stages, neck | 0.07–0.19× |
| head (GAU, SimCC vectors, the flip average) | 0.03–0.16× |
| keypoints | median under 0.001 px (bf16: 0–13.5 px) |

The same on the M6's matrix cores (stages 0.03–0.19×, keypoints the shader
cores' to the pixel).

The edge case is where bf16 strays (a SimCC argmax over a flat vector):
13.5 px median there, against ours under 0.001.

## Adding a family

A family is two small interfaces in `stages/vision/pose-family.h` and a
line in `families()`:

- **`pose::Family`** is stateless: it names its tag (the `model_family`
  of its config), tells its checkpoints from others' (`recognizes`), checks
  its model config, and **plans** a run (weights held, working set for a
  picture) before anything loads.
- **`pose::Runner`** is one loaded model: it describes itself, names its
  skeleton, states its holdings, and `estimate()`s the persons' keypoints
  in a picture given their boxes.

A family that reads more than 2-D keypoints puts it in each person's
`extra`, under the keys reserved above; the stage writes them through.
Its parameters come from a `<family>-model-config` source of its own.
Top-down helpers (box padding, the UDP crop and its inverse, heatmap
decoding) are in `stages/vision/pose-topdown.h`. RTMW's runner hands the
crop to the GPU (`MetalRtmw`, `generative-models/rtmw/`): the host
computes only each person's crop matrix; a family whose network takes none
of the int8 / SageAttention settings returns false from `takes_accel()`.
