# 3-D Gaussians from pictures: `generate-gaussians`

`generate-gaussians` turns pictures into a cloud of 3-D Gaussian splats.
`save-gaussians` writes the cloud as a 3DGS PLY or a `.splat` file. The
stage belongs to the task, not to a model: `hf_dir` picks the model, and
the model's own settings come from its family's model-config source on the
`model_config` port. pose-estimate and depth-estimate work the same way.

Three families run on it: TripoSplat (one cut-out picture of an object),
Depth Anything 3 (views of a scene, with or without their cameras) and
NoPo4D (unposed cameras' videos of a moving scene, to 4-D Gaussians).

## TripoSplat

[VAST-AI/TripoSplat](https://huggingface.co/VAST-AI/TripoSplat) (MIT)
takes one cut-out picture of an object and returns 32,768 to 262,144
Gaussians. It invents the sides the picture does not show.

How it works:

- DINOv3 ViT-H/16+ and the FLUX.2 VAE encode the picture.
- A flow model samples an 8192-token latent over 20 steps, with guidance 3
  against the empty condition.
- An octree decoder places points and turns each into 32 Gaussians.

```
prepare-triposplat              fetch the model (5 files, ~3.2 GB)
triposplat-image-to-gaussians   load-image -> generate-gaussians -> .ply + .splat
```

**The picture must be cut out.** Give the stage an RGBA picture
(load-image with `alpha: keep`), or an RGB picture with a mask on the
`mask` port. A picture with neither is refused by name. The repository
also ships BiRefNet for removing backgrounds; it is not fetched, and
background removal is not part of this stage.

`triposplat-model-config` takes these keys:

| key | default | meaning |
|---|---|---|
| `steps` | 20 | flow steps; with guidance, each step is two forwards |
| `guidance_scale` | 3 | guidance against the empty condition; 1 turns it off |
| `shift` | 3 | schedule shift: t' = s t / (1 + (s - 1) t) |
| `gaussians` | 262144 | 32,768 .. 262,144, rounded to a multiple of 32 |
| `erode_radius` | 1 | how far the alpha is eroded before the object's box is taken |
| `image_encoder`, `vae` | the repository's | those two models, if they are kept elsewhere |

`seed` (with `seed_sequence`) is a key of the stage. One picture and one
seed always make the same cloud. The noise is drawn as the reference draws
it (torch's CPU generator). The octree's sampling draws from a stream of
its own, so it is not the reference's draw.

**Accuracy.** Each part was checked against the reference run in fp32,
with the reference's own fp16 / bf16 error from fp32 as the bar. A figure
under 1x means we are closer to fp32 than the reference's own run is.

| part | result |
|---|---|
| preprocessing (Pillow) | byte-identical |
| DINOv3 features | 0.08x the reference's error |
| VAE tokens | 0.18x |
| flow velocity | 0.56-0.62x |
| 2-step sample | 0.51-0.71x |
| octree logits | 0.80-1.04x |
| Gaussian features | 0.94x |
| points, from the reference's draws | exact |

The reference's own PLY and `.splat` files are reproduced too:

- **PLY:** positions and colours are bit for bit. Rotations agree as
  covariances to 1e-3, the error of the reference's float32
  quaternion-to-matrix round trip.
- **`.splat`:** every record matches as a set. 87 records sit in other
  places, where the reference's sort key ties exactly.

**Speed** for the whole graph (262,144 Gaussians, 20 steps):

- **M4 Pro:** 158 s, of which the flow model is 153 s at 6.1 TFLOP/s.
- **M5 Ultra:** 10.1 s, of which the flow model is 9.3 s at 101 TFLOP/s.

The weights hold 3,166 MB. A run grows the device 908 MB, and the host
holds 49–65 MB beside it. The booking covers both: 963 / 987 MB at
32,768 / 262,144 Gaussians, with the picture's copies.

On a GPU with matrix cores, `i8_gemm` / `i8_gemm_tier` put the block
projections of the flow model and the decoder on the int8 tiers (104
GEMMs a flow forward, 98 in the decoder). Elsewhere those keys do
nothing, and the stage says so. On the M5 Ultra they buy little, because
the f16 flow already runs at 101 TFLOP/s:

| tier | run | flow velocity from fp32 | cloud vs f16 (chamfer) | weights held |
|---|---|---|---|---|
| off (f16) | 10.13 s | 0.19% | — | 3,166 MB |
| accurate | 9.79 s | 2.1% | 0.020 | 3,166 MB |
| fast | 9.41 s | 2.7% | 0.021 | 2,566 MB |
| token | 8.87 s | 3.1% | 0.022 | 2,566 MB |
| token_plain | 8.83 s | 5.2% | 0.012 | 2,566 MB |

Another seed's cloud lies 0.073 from the f16 one, so every tier keeps the
shape. token is the fastest that keeps the decoder's features close
(median row 1.1% from fp32); token_plain's decoder rows read 3.2%.
TripoSplat takes no `sage_attn`.

The decoder takes the steel attention on every GPU. The matrix cores'
flash kernel feeds its f32 probabilities into the P·V product, and the
matrix units read that operand at 16 bits without rounding to nearest.
On the M5 Ultra that put the decoder's typical row at 1.20x the
reference's fp16 distance, against 1.00x with steel.

## The cloud: `vpipe.gaussians/1`

A cloud is a `TensorListPayload` with these items:

| item | shape | meaning |
|---|---|---|
| `positions` | F32 [N, 3] | Gaussian centres |
| `scales` | F32 [N, 3] | linear, not log |
| `rotations` | F32 [N, 4] | unit quaternion, w x y z |
| `opacities` | F32 [N] | in 0..1, not logit |
| `sh` | F32 [N, K, 3] | colour; K = (degree + 1)², with SH degree up to 3 |

Its header (the sideband) carries `format`, `sh_degree`, `generator`,
`bounds` and the family's own `extras`. TripoSplat's `extras` hold its
camera token and the seed.

The cloud is in **glTF's frame**, the same as vpipe.mesh/1: +Y up, +Z
toward the viewer. `save-gaussians` writes OpenCV's frame by default
(`frame: opencv`): +Y down, +Z away from the viewer. That is what 3DGS
viewers and trainers take, and what TripoSplat's own files use. Choosing
the frame converts everything that has a direction: positions, rotations,
and the signs of the SH coefficients. A colour seen from a direction stays
the same colour.

A `.splat` file keeps only the DC colour. The stage says so when it drops
higher SH degrees.

**A moving cloud** (NoPo4D's) carries seven more items, all or none, and
`temporal: true` in its header:

| item | shape | meaning |
|---|---|---|
| `times` | F32 [N] | the Gaussian's own time, 0..1 |
| `time_variances` | F32 [N] | at time t its opacity is o exp(-(t - t_i)² / 2 var) |
| `velocities_forward` / `_backward` | F32 [N, 3] | at t the centre is p + v \|t - t_i\|, forward for t ≥ t_i |
| `angular_velocities_forward` / `_backward` | F32 [N, 3] | axis-angle rate in the Gaussian's own frame: q ⊗ aa(ω \|t - t_i\|) |
| `opacity_sh` | F32 [N, K] | a view-dependent opacity offset in the colour's SH basis |

A frame change turns the velocities as positions and the opacity SH as the
colour's; the angular velocities (local) stay. Neither file format holds
motion, so save-gaussians BAKES a moving cloud at `time` (default 0): each
centre moved, rotation turned, opacity faded and given its opacity SH's DC
term, clamped to 0..1 -- the reference renderer's arithmetic -- and
Gaussians under `min_opacity` (1/255) dropped. `frames: N` writes N files
at evenly spaced times (`x-t000.ply`, `x-t001.ply`, ...). What a baked
file loses: the view-dependent part of the opacity SH. The reference's
renderer also clamps every scale to 0.05 (scene units); the files keep the
model's scales.

## Depth Anything 3

`depth-anything/DA3-GIANT-1.1` (and the first release, `DA3-GIANT`;
ByteDance Seed, CC BY-NC 4.0) reconstructs a scene from one or more views:
one 3-D Gaussian for every pixel of every view. Other DA3 checkpoints
(Large, Base, Small) have no Gaussian head; the stage refuses them by
name. Fetch the model with `prepare-depth-anything-3`.

```
load-image (views) -> temporal-stack -> generate-gaussians -> save-gaussians
                       depth-anything-3-model-config ---^
```

Graphs: `depth-anything-3-views-to-gaussians` (photos of a scene) and
`depth-anything-3-video-to-gaussians` (a walk-around video sampled at two
frames a second, twelve views a cloud).

**What the model is.** A DINOv2 ViT-g (40 blocks) over every view. Its
blocks alternate between attending within a view and attending across all
views. A camera token on each view tells one view (the reference view)
from the rest. Three heads read four of its layers:

- a DPT head for depth and confidence;
- a camera head for each view's pose and field of view;
- a second DPT head for the Gaussians, which also sees the pictures
  through a small conv stack.

An adapter turns the Gaussian head's 37 channels a pixel into a Gaussian:
it moves the pixel along its ray by the predicted depth and offsets, and
sets scale, rotation, degree-2 spherical harmonics turned into the world
frame, and opacity.

**Views.** All views of a beat must be one size. Each view is resized as
the reference's input processor does it (`process_res`, default 504, on
the longest side; each side then to a multiple of 14). The resize uses
Pillow's bicubic in one step, where the reference uses OpenCV's area or
cubic resize, so the model's input differs from the reference's by that
resampler. The resized views come out on the `prepared` port.

**The reference view.** With three views or more and no cameras, the
model picks the view whose features are most typical of the set
(`ref_view_strategy`: `saddle_balanced`, `saddle_sim_range`, `first`,
`middle`). The cloud's extras name the view it picked.

**Cameras.** Wire `vpipe.cameras/1` to the `cameras` port, with every
view's intrinsics and extrinsics (world-to-camera, OpenCV's conventions),
and the model uses them: a camera encoder conditions the backbone. The
Gaussians are then scaled to the cameras' units: the scale that best maps
the estimated cameras onto the given ones (Umeyama), clamped to
[1/3, 3] as the reference clamps it. `use_cameras: false` ignores the
port. Intrinsics are scaled with the resize. The `cameras` output always
carries the cameras the model estimated, at the prepared size.

**The cloud.** By default the cloud is the reference's export:

- each view's border is trimmed (8/256 of each side);
- each view keeps its Gaussians up to the 0.9 quantile of its depth;
- only the DC colour term is kept.

`prune_border`, `depth_percentile`, `sh_degree` (up to 2) and
`views_interval` change it. The cloud is in the world of the estimated
cameras and goes out in glTF's frame. save-gaussians writes OpenCV's
frame by default, which reproduces the reference's PLY. The rotations are
the reference's numbers in the reference's slots.

**Accuracy** (`tests/unit-tests/depth-anything3.cc` against
`tools/dump_depth_anything3_golden.py`: the reference's modules, fp32 on
the CPU as the truth, its own bf16 autocast as the bar; 378x210, four
frames of the reference's example video, plus a two-view case and a posed
case). On the M4 Pro every output is 0.03-0.41x the reference's bf16
distance from fp32:

| | Small | Giant |
|---|---|---|
| taps | 0.11-0.13x | 0.08-0.17x |
| depth | 0.08-0.11x | 0.07-0.09x |
| confidence | 0.06-0.18x | 0.04-0.15x |
| cameras | 0.02-0.13x | 0.03-0.29x |
| Gaussians: means / scales / opacities | | 0.06-0.10x |
| Gaussians: rotations / SH | | 0.14-0.41x |

Through the stage with the export's defaults, the cloud keeps the
reference mask's Gaussians. 37 of 254,932 pixels sit on a view's depth
quantile and fall the other way. Means and opacities are 0.004 from
fp32.

**Speed and memory** (M4 Pro). Seven 504x280 views of the example video
make 795,867 Gaussians. The model takes 2.65 s at 16.6 TFLOP (6.3
TFLOP/s), and the whole graph runs in 3.9 s at a 4.1 GB peak footprint.
The Giant holds 2.6 GB of weights (f16), Small 71 MB. A run's working
set is booked before it allocates (283 MB for four 378x210 views on the
Giant, 640 MB for two 504x504 views), and measured device growth stays
within it. Before the first beat the launch books twelve views at the
planning size (the video graph's group); each beat then books its own.

The same checkpoints give plain depth through `depth-estimate` (all four
sizes; see docs/DEPTH-PRO2.md, "Depth Anything 3 on the same stage").

**Not supported yet:** the nested model (`DA3NESTED-GIANT-LARGE`) and the
metric / mono models (their DPT head with a sky branch). They are
refused by name.

## NoPo4D

`bralani01/nopo4d` (MIT) reconstructs a MOVING scene from C unposed
cameras' videos, F frames each: one 4-D Gaussian a pixel, each with its
own time, temporal extent, and motion forward and backward in time, fused
by voxel. Fetch it with `prepare-nopo4d`.

```
load-image (cam0_t0 .. camC_tF) -> temporal-stack -> generate-gaussians -> save-gaussians (frames)
                          nopo4d-model-config ---^
```

Graph: `nopo4d-videos-to-4d-gaussians` (the release's 4 cameras x 4
frames, ten baked frames out).

**What the model is.** Depth Anything 3 Large (24 blocks), fine-tuned,
plus:

- a time token on each view (a sinusoid of its timestamp), which rides
  through the backbone's blocks;
- a motion encoder: one ViT block over each pair of consecutive frames
  of every camera at each of the four taps, giving forward and backward
  motion tokens;
- two velocity heads and a Gaussian head (VGGT-style DPT heads; the
  Gaussian head also sees the picture through a 7x7 conv).

Cameras are estimated once per camera (each camera's frames averaged).
Each pixel becomes a Gaussian moved along its ray by depth, with scales
from its depth and focal length, a velocity unprojected from the image
displacement the heads predict over the frame interval, and a temporal
variance. The Gaussians are then fused by voxels of `voxel_size` (0.002)
and frame, each voxel the confidence-weighted sum of its pixels'.

**Views.** Camera-major: every camera's frames in turn (cam0_t0, cam0_t1,
..., cam1_t0, ...), as many for each; `cameras` says how many. Times
default to each camera's frames evenly over 0..1 (the release's
inference); `timestamps` gives them, `still: true` drops them (a static
scene). `process_res` defaults to 448, the release's size. Given cameras
are not read.

**Accuracy** (`tests/unit-tests/nopo4d.cc` against
`tools/dump_nopo4d_golden.py`: the reference's modules, fp32 on the CPU as
the truth, its bf16 autocast as the bar; 1 camera x 2 frames and 2 x 3 at
224², 4 x 4 at 448²). Every output is 0.03-0.41x the reference's bf16
distance from fp32, M4 Pro and M5 Ultra alike: taps 0.08-0.15x, motion
tokens 0.08-0.15x, depth / confidence 0.05-0.20x, cameras 0.03-0.12x,
velocity heads 0.08-0.22x, Gaussian head 0.08-0.12x, the Gaussians'
means / scales / opacities 0.06-0.14x, rotations 0.07-0.14x, SH
0.35-0.41x, velocities 0.07-0.26x, opacity SH 0.08-0.12x. The temporal
variance reads 1.4-2.9x: it depends on one velocity-head channel alone,
where our f16 head sits at the reference's distance (relative 2-4e-4).
The voxel fusion is the reference's to 1e-8 (2,969,022 voxels of
3,211,264 pixels on the full case), and a baked frame is the reference's
`transform_to_target_time` to 1.5e-8.

**Speed and memory.** The release example (4 cameras x 4 frames at 448²,
2,968,992 Gaussians): M4 Pro 9.8 s at 50.7 TFLOP (5.2 TFLOP/s), the whole
CLI graph with ten 170-210 MB frame files 4.0 GB peak RSS. 2 cameras x 4
frames: M4 Pro 2.3 s, M5 Ultra 0.63 s (11.0 TFLOP, 17.8 TFLOP/s). Weights
1.29 GB held (f16), booked to the byte. Before the first beat the launch
books the release's 16 views (4.4 GB: device working set, the host's
per-pixel Gaussians, fusion and cloud); each beat then books its own
views before anything is allocated. Device growth stays within 0.1 MB of
the booking (1.77 GB for 16 views at 448²), and a whole run's device and
host growth fit weights plus booking. save-gaussians books a moving
cloud's copy and one baked frame at a time.

**Not supported yet:** the int8 tiers and Sage are passed to the backbone
but not measured on NoPo4D; the opacity SH's view dependence (lost on
baking); a viewer for the moving record.

## Other families

The interfaces (`stages/gaussians/gaussians-family.h`) take any model of
either shape. A new family needs a Family, a Runner, a model-config
source and one line in `families()`. The stage itself does not change.

## Files

| file | contents |
|---|---|
| `stages/gaussians/gaussians-format.{h,cc}` | the record, PLY read / write, `.splat`, frame conversion |
| `stages/gaussians/gaussians-family.{h,cc}` | the family interface, cameras, TripoSplat's family |
| `stages/gaussians/generate-gaussians-stage.*`, `save-gaussians-stage.*`, `triposplat-model-config-stage.*` | the three stages |
| `generative-models/triposplat/` | the flow model, the decoder, the pipeline |
| `stages/gaussians/nopo4d-family.cc`, `nopo4d-model-config-stage.*` | NoPo4D's family and config source |
| `generative-models/depth-anything-3/` | Depth Anything 3 and NoPo4D (its `nopo4d` variant) |
| `gpu-kernels/metal/ops/triposplat.metal` | the kernels |

Tests are `triposplat.*` and `gaussians.*`. They need these environment
variables:

- `VPIPE_TRIPOSPLAT_TEST_MODEL_PATH`: the repository folder.
- `VPIPE_TRIPOSPLAT_GOLDEN`: the output folder of
  `tools/dump_triposplat_golden.py`.

NoPo4D's tests are `nopo4d.*`: `VPIPE_NOPO4D_TEST_MODEL_PATH` (the
repository folder) and `VPIPE_NOPO4D_GOLDEN` (the output folder of
`tools/dump_nopo4d_golden.py`, cases `two`, `small`, `full`).
