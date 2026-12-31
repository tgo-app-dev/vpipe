# Segment

`segment` finds what is in a picture and hands each object on as a mask at
the picture's size, along with their union, the foreground and a cut-out.
The stage belongs to the task; the model is a *family* behind it, chosen by
`hf_dir`.

| Family | Checkpoint | What it gives |
|---|---|---|
| Sapiens 2 matting | `facebook/sapiens2-matting-1b` | the people in the picture as one soft alpha matte, and their colour |
| SAM 3 | `facebook/sam3` | every instance of what a short text prompt or exemplar boxes name, each its own mask, box and score; or, with its tracker, the objects you point at -- or every instance a prompt names -- followed through a video |

## Ports

| Port | What |
|---|---|
| in `image` | planar RGB `[3, H, W]` (RGBA: its colour planes), u8, or f16 / f32 in [0, 1] |
| out `masks` | `[N, H, W]`, one plane an object: f32 in [0, 1] or u8 0 / 255 (`output`). N may be 0. Sideband `segments`: each object's label, score and box |
| out `mask` | `[1, H, W]`: the union of the masks (each pixel's largest), as `masks`' type. This is `create-mask`'s convention, so masked-edit and inpaint graphs take it as is |
| out `foreground` | `[3, H, W]`: the objects' colour premultiplied by the union. A matting model gives its own foreground colour here. `color_dtype` u8 or f32 |
| out `rgba` | `[4, H, W]`: the straight colour and the union as alpha, a cut-out (sideband `alpha_mode` "straight"). `save-image` writes it as a PNG with alpha |
| out `segments` | a `vpipe.segments/1` record (below) |

### The record

```json
{"format": "vpipe.segments/1", "frame_width": 1280, "frame_height": 720,
 "family": "sapiens2-matting", "soft": true,
 "segments": [{"index": 0, "label": "person", "score": 1,
               "x1": 260, "y1": 42, "x2": 1081, "y2": 720,
               "area": 311063}],
 "sideband": {}}
```

A box is in the picture's pixels, `x2` / `y2` one past the last; `area` is
the pixels above `mask_threshold`. A tracked object's entry also carries
its `id`; its label is `object <id>` (tracked by a prompt: the prompt,
and its score the detection score it was found with). `soft` says the masks are mattes and
were handed on as probabilities.

## Settings

| Key | Default | |
|---|---|---|
| `hf_dir` | | the model: a models-DB key, or its folder or checkpoint |
| `output` | `auto` | `probability` (f32), `binary` (u8 0 / 255 at `mask_threshold`), or `auto`: probability for a matting model (an alpha matte keeps its soft edges), binary otherwise |
| `mask_threshold` | 0.5 | where a binary mask is cut, and where each box and area are measured |
| `color_dtype` | `u8` | the foreground and cut-out: `u8` or `f32` |
| `prompt` | | a prompted model (SAM 3): what to find, a short noun phrase. A beat's sideband `prompt` replaces it for that picture |
| `boxes` | | SAM 3: exemplar boxes, `[[x1, y1, x2, y2(, label)], ...]` in the picture's pixels (label 0: "not this"). A beat's sideband `boxes` replaces them |
| `points` | | SAM 3's tracker: one object by points, `[[x, y(, label)], ...]` (label 0: "not this") |
| `objects` | | SAM 3's tracker: `[{id, points, box}, ...]`, one mask an object. A beat's sideband `objects` (or `points`) prompts on that picture |
| `track` | `auto` | `video`, `pictures`, `off`, or `auto` (`video` where `points` / `objects` are set). `video` with no objects tracks the video by `prompt` |
| `score_threshold` | 0.3 | a prompted model: the score an instance must pass |
| `max_instances` | 16 | a prompted model: at most this many instances a picture, the best by score (1-200). The plan books this many masks |
| `i8_gemm`, `i8_gemm_tier` | off, accurate | the backbone's projections on the int8 tiers (matrix cores only) |
| `sage_attn`, `sage_pv8` | off | the backbone's attention in int8 (matrix cores only) |
| `ane_ffn`, `ane_qkv` | off | SAM 3: the ViT's feed-forward (and with `ane_qkv` its q / k / v) split by rows between the GPU and the Neural Engine. For an M4-class Mac |
| `ane_rows` | 0 | the ANE's share of each split's rows, in whole 2048-row chunks; 0 balances from measured times |
| `ane_int8`, `ane_int8_tier` | off, token | with both ANE keys: the q / k / v module in int8 (lossy; macOS 26) |
| `autotune` | true | false: the int8 accurate tier times nothing, so a run repeats bit for bit |

## Sapiens 2 matting

Meta's Sapiens 2 1B (the Sapiens2 License: research and commercial use with
restrictions, including no surveillance and no biometric identification;
read it before use), fine-tuned for human matting. It shares its backbone
with the pose and normal models (see [NORMAL-ESTIMATE.md](NORMAL-ESTIMATE.md)).
The head is the normal head's convs ending in four channels and a sigmoid:
the foreground colour premultiplied by alpha, and the alpha.

As the release's demo does it: the picture is **stretched** to 1024 x 768,
not kept to its aspect. cv2's area filter is used where the width shrinks,
bilinear where it grows. The four planes are resized back to the picture
(bilinear) and clipped to [0, 1].

It finds **people only**, all of them in **one** matte. The cut-out's
colour is the model's own foreground unpremultiplied by its alpha. Along
a light edge against a dark background that colour carries a thin dark
line: the reference's own composite shows it too.

**Accuracy**, against an fp32 restatement of the release
(`tools/dump_sapiens2_golden.py matte`), as a multiple of the reference's
own bf16 distance from fp32:

| | M4 Pro | M5 Ultra |
|---|---|---|
| the network, from the reference's resized picture | 0.07 | 0.09 |
| the four planes at the picture's size | 0.34 | 0.33 |

The stretch matches cv2's within one level, in every byte, for each of
its three cases (shrinking, growing, and one side each way).

On the M5 (matrix cores), against the same bar:

| Arm | Distance | ms a picture |
|---|---|---|
| f16 | 0.09 | 152 |
| int8 accurate | 0.26 | 139 |
| int8 fast | 0.31 | 122 |
| int8 token | 0.45 | 110 |
| int8 token_plain | 1.01 | 110 |
| Sage QK | 0.16 | 154 |
| Sage QK + P*V | 1.31 | 155 |
| token + Sage QK + P*V | 1.33 | 113 |

The ms are the model's forward at 1024 x 768 on the M5 Ultra. On the M4
Pro the forward is ~2.0 s (13.1 TFLOP at 6.4 TFLOP/s).

**Memory.** 2.9 GB of weights (f16; 1.5 GB on the `fast` and `token`
tiers), about 0.9 GB more for a 1280 x 720 picture.

## SAM 3

Meta's Segment Anything 3 (the SAM License; the repository is gated, so
accept its terms on the Hub before fetching). Given a picture and a short
noun phrase (`child`, `red car`, `yellow school bus`), it finds every
instance of it. The stage runs the checkpoint's **detector**, the image
path of transformers' `Sam3Model`, and, where objects are pointed at, its
**tracker** (below).

The picture is stretched to 1008 x 1008 exactly as the release's
processor does it (torchvision's antialiased bilinear on the bytes; the
same bytes, every one). A 32-layer ViT (windowed attention in all but
four layers, a 2-D rotary embedding) and its neck make three feature
levels. CLIP's text tower encodes the prompt. A DETR encoder (6 layers)
and decoder (200 queries and a presence token, 6 layers, each query's
box refined layer by layer) find the candidates. A query's score is its
match to the prompt times the probability that the prompt is in the
picture at all. Each kept query's mask is made at 288 x 288 and resized
to the picture (bilinear), so `masks` comes out binary at 0.5 by default
(`output: probability` keeps the probabilities).

There is no non-maximum suppression, as in the release: overlapping
instances (two people a box apart) stay two masks.

**Accuracy**, against transformers' fp32 run (`tools/dump_sam3_golden.py`),
as a multiple of the reference's own bf16 distance from fp32, on two
pictures (M4 Pro):

| Stage | Distance |
|---|---|
| ViT after layer 0 / its output | 0.13-0.17 / 0.37 |
| the three feature levels | 0.30-0.43 |
| the projected prompt | 0.07-0.11 |
| DETR encoder | 0.35-0.57 |
| decoder states, boxes, presence | 0.15-0.51 |
| query scores | 0.14-0.49 |
| mask logits | 0.17-0.42 |

Through the whole path from the picture: the same instances as the
reference (2 of 2 children on one picture; 30 of 30 people in a crowd,
where the reference's own bf16 run keeps 29). Scores are a median of
0.0002-0.0008 off (the bf16 reference: 0.0017-0.0047). The worst mask
IoU is 0.82, a 300-pixel figure at the edge of the crowd (the bf16
reference: 0.10).

On a base M6 (matrix cores) every figure is the same to within a few
hundredths.

**Speed and memory.** About 0.9 s a picture on the M4 Pro (5.6 TFLOP at
~6.5 TFLOP/s), 0.57 s on a base M6, 0.10 s on an M5 Ultra. Whatever the
picture's size it is resized to 1008 x 1008, so a 512-pixel crop costs
what a whole frame does. The ViT is ~96% of the work: on the M4 Pro its
MLP is 46% of a picture, its q / k / v and output projections 21%, its
attention 13%, all at the GPU's GEMM rate (`VPIPE_SAM3_PROFILE=1` prints
the sections; each is a commit and wait, so the total runs ~10% long).
Each fc1 runs with its exact GELU in the GEMM's own pass, and each
residual add with the LayerNorm after it (`VPIPE_SAM3_NO_FUSE=1` the
A/B: 5% on the M4 Pro, within noise on the Ultra). 1.6 GB of weights (f16). The working set is about 0.75 GB
plus the masks at the picture's size: `max_instances` x H x W x 4
bytes. A 42 MP photo at the default 16 is ~2.7 GB of masks; it ran in
1.5 s with an 8.4 GB peak.

**Exemplar boxes.** `boxes` (or a beat's sideband `boxes`) gives the
detector examples drawn in the picture: every instance like the positive
boxes is found, nothing like a negative one. With a `prompt` both count;
alone, the release's default text stands in. The boxes go through the
checkpoint's geometry encoder as the release's processor sends them
(normalized centre and size). Against the reference, a box alone and a
box with text: the geometry encoder 0.14x the bf16 distance, masks 0.29x,
the same instances (mask IoU 0.9998).

**int8 and SageAttention** (matrix cores: M5 and later). `i8_gemm` puts
the ViT's block projections on the int8 tiers; `sage_attn` / `sage_pv8`
its attention and the DETR encoder's. On a base M6 every tier stays
inside the reference's bf16 distance on every stage, and a picture took
559 ms in f16, 409 ms on `token` with SageAttention and its int8 P*V.
On an M5 Ultra: 102 ms in f16, 90 on `token`, 89 adding SageAttention
(its attention is already fast there at 5,184 tokens); `token` with
SageAttention and P*V reads 0.84-0.93x the reference's bf16 distance.

**The Neural Engine** (`ane_ffn`, `ane_qkv`; an M4-class Mac). Each ViT
layer's feed-forward -- one module with the exact GELU and its biases --
and its fused q / k / v -- a matmul module, the biases added on the GPU --
are split by rows: the ANE takes the tail rows while the GPU runs the
rest, the next layer's q / k / v weights staged under this layer's
attention. Both modules are one CoreML claim (~200 MB at 2048-row
chunks), granted at load. On the M4 Pro the balancer settles at 2048 of
5,184 rows a layer; 39 face crops took 33.9 s on the GPU alone, 27.8-28.8
with the feed-forward split, 25.3-27.0 with q / k / v too (0.65-0.69 s a
crop, 1.31-1.40x the GPU before the fusions); the ViT 0.35-0.39x the
reference's bf16 distance as on the GPU, the same instances. On an M5 it
is a loss -- pinned at half, a forward 347-423 ms against 102 -- and left
on auto the balancer keeps the GPU there.

### Tracking objects

Point at an object -- a click on it (`points`), points on and off it, a
box around it -- and SAM 3's tracker segments it; give several in
`objects`, each with your own `id`. It runs beside the detector (the
same ViT, a neck of its own) and needs no text.

With `track: video` (the default where objects are given) the pictures
are one video's frames. The objects in the settings are prompted on the
first frame; a beat's sideband `objects` prompts on its frame, a new id
starting a new object there and a known one correcting it. Every later
frame follows each object from a memory of the frames it was prompted
on and the last six it tracked, as the release does (transformers'
`Sam3TrackerVideoModel`: the prompt encoder, the two-way mask decoder,
the memory encoder and four layers of memory attention with axial
rotary embeddings). An object that leaves the frame gives an empty mask
and is looked for again on the next. The memories are forgotten at the
end of the stream. `track: pictures` segments each picture on its own,
every object prompted on it.

`masks` holds one plane an object, in the order the objects were first
prompted; `max_instances` caps how many a video may have.

**Accuracy**, against transformers' `Sam3VideoModel` on an 8-frame clip
with two objects (one a point, one a box and two points), frame 0
prompted and the rest tracked, as a multiple of the reference's own bf16
distance from fp32 (M4 Pro): the tracker's feature levels 0.23-0.24,
mask decoder 0.02-0.10, the object pointer 0.07, the frame's memory
0.23, memory attention on the next frame 0.19, every frame's masks 0.12
and object scores 0.04. Every frame's masks agree with the reference's
(IoU above 0.97). On a base M6 (matrix cores) every figure is the same
to the second digit.

### Tracking what a prompt names

With `track: video`, a `prompt` and no objects, the video is tracked by
the prompt, as the release's `Sam3VideoModel` does when frames are
streamed to it: on every frame the detector finds the prompt's
instances (score above 0.5, overlapping masks reduced to the best) and
the tracker carries the objects it has; a confident detection (0.7) that
no object covers becomes a new object, its id the next from 0, entered
as its mask. Every 16th frame an object the detector confirms (mask IoU
0.8, scores above 0.8) has its memory remade from the detection; of two
objects that come to cover each other, the one hidden more recently is
dropped from that frame; small holes and specks in a tracked mask are
filled and cleared. Objects are kept to the end of the stream (the
release's removals look at later frames), at most `max_instances` of
them. Each mask goes to the object with the higher tracker probability
where two meet.

The prompt is the first frame's (the settings', else the beat's sideband
`prompt`) and holds for the stream; `boxes` are unread. With neither
objects nor a prompt in the settings, the first beat's sideband decides:
its `objects` / `points` track objects, its `prompt` the prompt. A
video is tracked by one or the other, not both.

The 124-frame 960 x 544 clip prompted "flower" (16 objects at the start,
32 -- the cap it was given -- by frame 110) ran in 801 s on the M4 Pro
(6.5 s a frame, 4.2 TFLOP/s), with a 3.4 GB peak.

**Accuracy**, against the release (transformers' `Sam3VideoModel` in
streaming mode, the release's NMS and connected-component kernels
written in numpy) on 20 frames of a 960 x 544 clip prompted "flower" --
15 objects on the first frame, 21 by the 16th: every frame's object ids
are the reference's; their low-res masks 0.41x the reference's own bf16
distance from fp32 (median over objects and frames), each frame's worst
within twice the reference's; masks at the picture's size IoU 0.87 or
more (the reference's bf16 against its fp32: 0.71). On a base M6 with
the steel attention the same: every id, 0.45x, IoU 0.75 or more. With
its matrix cores' attention a query of the first frame scores 0.5001
against the 0.5 line the reference keeps it under: one more object
there, and every later id moves by one -- a tie on the threshold, which
any arithmetic can tip.

**Speed and memory.** The tracker holds 70 MB of weights beside the
detector's. A frame's working set is about 0.6 GB at 256 x 256; each
object keeps ~8 MB of memories (its frame memories and pointers). The
124-frame 640 x 384 clip with two objects ran in 174 s on the M4 Pro
(1.4 s a frame, 7.5 TFLOP a frame at 5.4 TFLOP/s; most of it the ViT),
with a 7.5 GB peak.


## Graphs

- `prepare-sam3` fetches the checkpoint (it needs an `hf_token` with
  access to the gated repository).
- `sam3-video-tracking` follows two objects through `input.mp4` (one
  given by a point, one by a box -- set them for your video): their
  union to `sam3-tracked.mp4`, the records to `sam3-tracked.jsonl`.
- `sam3-video-prompt-tracking` follows every person in `input.mp4`,
  each its own id: their union to `sam3-prompt-tracked.mp4`, the
  records to `sam3-prompt-tracked.jsonl`. Change `prompt` to track
  something else.
- `sam3-picture` finds the people in `photo.jpg`: their union as a cut-out
  to `sam3-cutout.png`, the record to `sam3-segments.json`. Change
  `prompt` to find something else.
- `prepare-sapiens2-matting` fetches the checkpoint.
- `sapiens2-matting-picture` cuts the people out of `photo.jpg`: the
  cut-out to `sapiens2-cutout.png`, the record to `sapiens2-segments.json`.
