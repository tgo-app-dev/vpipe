# Generating meshes from pictures

`generate-mesh` turns a picture of an object into a textured triangle mesh.
`save-mesh` writes the mesh as a GLB (glTF 2.0 binary). `load-mesh` reads
GLB / glTF files back into a graph.

```
load-image (alpha: keep) -> generate-mesh -> save-mesh
```

Example graph: `docs/pipelines/trellis2-image-to-mesh.vpipeline`.

## The mesh beat: vpipe.mesh/1

A mesh travels as ONE `TensorListPayload` a beat, laid out the way glTF
stores it. That way the GLB writer copies buffers instead of converting
them, and dense data never goes through JSON.

| item | type | meaning |
|---|---|---|
| `positions` | F32 [V, 3] | required |
| `indices` | U32 [F, 3] | required; triangles, counter-clockwise faces front |
| `normals` | F32 [V, 3] | optional |
| `uv` | F32 [V, 2] | optional; (0, 0) is the texture's top-left |
| `colors` | U8 [V, 4] or F32 [V, 3 or 4] | optional; linear |
| `tangents` | F32 [V, 4] | optional |
| custom attributes | [V] or [V, k], sideband `attribute: true` | written as glTF's `_NAME` |
| `base_color_texture`, `metallic_roughness_texture`, `normal_texture`, `occlusion_texture`, `emissive_texture` | planar U8 [C, H, W], or the encoded file (U8 [N] + `mime_type`) | optional |

The header is the list's sideband: `format`, `name`, `bounds`,
`material` (glTF's PBR factors), `generator`, `extras`.

Coordinates follow glTF: +Y up, metres. Only `positions` and `indices` are
required. UVs, colours and textures are all optional, so a mesh made for
collision, printing or a depth pass carries only its geometry.

`save-mesh` writes 16-bit indices when every index fits in 16 bits, and
computes normals when the mesh has none (otherwise a viewer flat-shades
every facet). Decoded textures are stored as PNG by default, through an
exact codec, so a texture round-trips bit for bit. Encoded textures, as
`load-mesh` hands them on, are written back unchanged.

Both stages book what they hold. `save-mesh` streams the GLB to the file
(it is never assembled in memory): it books the mesh, the binary chunk
and the largest transient (computed normals, a texture's encode), at a
typical mesh at the launch and at each mesh before it is written.
`load-mesh` books each read at the launch from the files' JSON (the
file, the attributes read and their beats, textures copied or decoded);
it reads the binary chunk where the file's bytes lie. Writing a 6.5 M
vertex mesh (325 MB) takes 326 MB beside it, where assembling it had
taken 826.

## TRELLIS.2

[microsoft/TRELLIS.2](https://github.com/microsoft/TRELLIS.2) (MIT) uses
three model directories. `ss_decoder` and `image_encoder` default to the
models tree beside `hf_dir`.

| what | repo | key |
|---|---|---|
| the flow models and latent decoders (~16 GB) | `microsoft/TRELLIS.2-4B` | `hf_dir` |
| the sparse-structure decoder | `microsoft/TRELLIS-image-large` (only `ckpts/ss_dec_conv3d_16l8_fp16.*`) | `ss_decoder` |
| the image encoder | `facebook/dinov3-vitl16-pretrain-lvd1689m`, gated: accept the DINOv3 license on Hugging Face | `image_encoder` |

**The picture must be cut out:** RGBA with transparency, or RGB plus a
`mask` on iport1. The release removes backgrounds with RMBG-2.0, which is
non-commercial and is not ported. A picture with no transparency is
refused.

The release's default cascade (`pipeline: 1024_cascade`) runs these steps:

1. Crop to the alpha's box and premultiply (Pillow-exact: Lanczos for
   pictures over 1024 px, through Pillow's premultiplied RGBa).
2. DINOv3 features at 512 and at 1024.
3. A flow over a 16³ latent, decoded to 64³ occupancy and pooled to 32³.
4. The shape latent at 512.
5. Its decoder's four subdivisions, quantized to a 64³ structure.
6. The shape latent at 1024 on that structure.
7. The texture latent at 1024, with the shape latent beside the noise.
8. Both decoded. The texture decoder follows the shape decoder's
   subdivisions, so their voxels line up.
9. The mesh from the shape's flexible dual grid, on a 1024³ grid.

`pipeline: 512` stops after one 512 stage. It is faster and coarser.

Each flow stage takes 12 Euler steps with classifier-free guidance against
the zero condition, from `pipeline.json` (`steps` overrides). The noise
comes from torch's CPU generator at `seed`, drawn in the reference's order.

`texture` picks what the mesh carries:

- **`uv`** (the default) is the release's GLB export. The mesh is
  simplified to `faces` (1,000,000 by default; meshoptimizer), unwrapped
  into one atlas with xatlas, and the texture model's voxels baked into
  two `texture_size` textures (2048 by default): base colour with its
  alpha, and metallic / roughness in glTF's packing (B / G). Each texel
  takes the surface point under it and samples the voxels trilinearly, as
  the release's `grid_sample_3d` does (present neighbours only,
  renormalized). Texels outside every chart are filled outward from the
  charts, so filtering at a seam reads the chart's own colour. Normals are
  computed before the unwrap, so both sides of a seam share one.

  The unwrap follows the release's: faces are first grouped into
  clusters whose normals stay within 90 degrees of the cluster's mean,
  and xatlas charts each cluster on its own, in parallel. Charting the
  whole mesh at once took more than 9 minutes on 1 M faces. The atlas is
  packed at the largest density that fits `texture_size`, with a padding
  of 4 texels between charts. Where that does not fit, the padding drops
  to 2, 1, then 0: a busy object can have 125,000 charts at 1 M faces.
  A pack is serial (~2 s at that size), so the search for the density
  packs its candidates side by side, up to 8 a round on their own cores,
  then packs once at the winner: unwrapping 1 M faces took 62 s on the
  M4 Pro and 73-76 s on the M5 Max, and takes 14 s and 12-14 s.
- **`vertex`** gives each vertex its voxel's base colour (converted sRGB
  to linear for `colors`; the texture's alpha goes in A), plus `_METALLIC`
  and `_ROUGHNESS` attributes. The material factors are the mesh's means,
  so a viewer that ignores the custom attributes still reads plausible
  values. No UVs; every face unless `faces` is set.
- **`none`** skips the texture model, saving about a third of the time.

Where the bake differs from the release: the release projects each texel
back onto the mesh before simplification (a BVH) and samples there; here
the texel samples at its point on the simplified surface, which is within
the simplifier's error of it (about 1e-3 of the object's size at 1 M
faces). The release fills empty texels with OpenCV's Telea inpainting;
here they are dilated. Its hole filling and remeshing are not ported.

Face winding. The extracted surface's winding disagrees across about 10%
of its shared edges. In every mode, each patch of faces joined by
manifold edges is first made consistent, as the release's
`unify_face_orientations` does. Each patch then keeps whichever winding
most of its area already had, and the mesh as a whole is turned outward.
A voxel surface joins the two sheets of a thin wall through ordinary
edges, so no single orientation is right everywhere. The material is
therefore double sided, as the release's is. A renderer that shades only
front faces will show some panels dark; glTF viewers do not.

### Verified against the reference

The reference is restated in fp32 by `tools/dump_trellis2_golden.py`; its
own bf16 or fp16 run is the bar.

| part | ours, from fp32 | the reference's own precision |
|---|---|---|
| sparse-structure flow, pos / neg | 0.0088 / 0.0114 | bf16 0.0093 / 0.0119 |
| texture flow, pos / neg | 0.0436 / 0.0204 | bf16 0.0455 / 0.0215 |
| shape decoder | 0.00061 | fp16 0.00062 |
| texture decoder | 0.00070 | fp16 0.00070 |
| sparse-structure decoder | 0.00024 | fp16 0.00010 |
| DINOv3 at 512 / 1024 | 0.00063 / 0.00077 | bf16 0.0079 / 0.0082 (fp16 overflows) |

These are exact:

- the dual-grid mesh: every vertex and face, in order;
- the sampler's schedule and guidance (8e-8);
- the crop and the DINOv3 pixels: every byte, including a 1042 px picture
  that goes through Pillow's downscale.

The sparse-structure decoder's input and output convs are fp16 here, f32
in the reference.

### Speed and memory (M4 Pro)

| measure | value |
|---|---|
| time for one picture, 1024 cascade, `texture: vertex`, every face | 576 s (15,896 tokens at the 1024 stage) |
| output | 5.4 M vertices, 10.8 M triangles |
| compute | 3.6 PFLOP at ~6.3 TFLOP/s |
| DINOv3 encode | 146 ms at 512 px |
| `texture: uv`, a dense object (18,316 tokens) | 769 s whole: model 702 s (4.41 PFLOP), orienting 1.2 s, simplifying 13.2 M to 1 M faces 4.3 s, unwrapping 61 s (124,684 charts, 73% of 2048^2; 14 s since the density search packs on several cores), baking 0.2 s |

At the end of each picture the stage logs a table: each phase (encode,
structure, shape at 512, shape at 1024, texture, decode) with its seconds,
TFLOP and TFLOP/s. It then logs the model's total against what the
achieved-FLOP/s meter credited over the run; these are the same counts,
credited when each command buffer retires, so they agree exactly. Last
come the finishing steps' times; these run on the CPU and count no
FLOPs. The progress bar is one bar per picture. Each phase's share of the
bar is its measured share of the time, and the finishing steps take the
last 9% with `uv` (1% otherwise). A stop is honoured between denoising
steps and inside the unwrap.

The models load one at a time inside a picture and are released after
their step. The stage therefore books one arena, weights included, at
what a picture holds at its largest. That largest point is the final
decode: ~1 KB per voxel, about 340 voxels per token of the 1024 stage.
The arena is booked at launch for 20,000 tokens and revised once each
picture's structure is known. The measured peak growth was 5.5 GB of
device memory; the booking at that structure was about 7 GB.

Once the models are gone, the arena is revised to the finishing steps'
figure: the extracted mesh, its attributes and the texture's voxels,
then the largest of the steps' working sets on the host -- orienting
(~84 bytes a face), simplifying (meshoptimizer: ~110 bytes a vertex and
84 a face of the input), unwrapping (xatlas: ~160 MiB + 500 bytes a face
of the simplified mesh, + 4 a face for each concurrent pack), baking (the texels, 27 bytes a texel at 2048^2)
-- with the output beat. It is revised again at the real counts after
the simplification and after the unwrap, each before the step it covers.
Each figure is measured against the heap's sampled peak in the tests
(1.03-1.43x over it per step, 1.03-1.17x over the whole finishing). On
the dense object above (18,316 tokens) the stage booked 10.46 GB through
the model's run and 2.39 GB through the finishing.

### On an M5: matrix cores, int8 tiers and SageAttention

On a GPU with matrix cores every part runs on them: the flow models' and
the image encoder's GEMMs (matmul2d) and attention (NAX), and the
decoders' sparse convolution (`t2_spconv_nax`: the same gather, its
product by matmul2d over half tiles, f32 sums; the shape and texture
decoders at 0.61 / 0.70 x 10^-3 from fp32 against the reference's fp16
0.62 / 0.70; `VPIPE_TRELLIS2_NO_NAX_CONV=1` keeps the simdgroup kernel).
Four keys turn on the lossy modes, all four declined on a GPU without
matrix cores:

- `i8_gemm` + `i8_gemm_tier` (accurate | fast | token | token_plain): the
  flow models' six block projections (q|k|v, the two attention outputs,
  the cross query, the MLP's two) on the int8 GEMM tiers. fast and token
  HOLD them int8: a flow model 1.31 GB against 2.43.
- `sage_attn` (+ `sage_pv8`): SageAttention's int8 QK (+ P*V) on every
  attention of 4096 query rows or more -- the structure model's 4096
  voxels, the shape and texture models' tokens. The zero condition's one
  key stays exact.
- `autotune` false: the accurate tier's split-K tuner times nothing, so a
  run repeats bit for bit.

Against the fp32 restatement, a forward of the structure model (4096
tokens) / the texture model (1500 tokens, Sage's line lowered to reach
it), the conditional pass, x the reference's bf16 distance:

| arm | structure | texture |
|---|---|---|
| bf16 (matrix cores) | 0.96 | 0.93 |
| accurate | 1.24 | 1.33 |
| fast | 1.29 | 1.59 |
| token | 1.33 | 1.62 |
| token_plain | 4.12 | 3.20 |
| Sage QK | 1.16 | 1.51 |
| Sage QK + P*V | 1.21 | 1.67 |
| token + Sage QK + P*V | 1.51 | 2.12 |

token_plain (unrotated) is the one that moves the velocity far; the
others stay near the reference's own precision.

Whole pictures, 1024 cascade, M5 Max (40-core GPU, 64 GB):

| picture | arm | model | whole |
|---|---|---|---|
| boar, `texture: vertex` (~15,700 tokens) | bf16 | 78.5 s | |
| | accurate / fast / token | 74.9 / 73.3 / 66.5 s | |
| | Sage QK / QK + P*V | 70.7 / 66.2 s | |
| | token + Sage QK + P*V | 53.2 s (1.48x) | |
| tank, `texture: uv` (~17,500 tokens) | bf16 | 91.2 s | 110 s |
| | token + Sage QK + P*V | 61.2 s (1.49x) | 79 s |

At these sizes attention is a large share of a step, which is why the
int8 GEMMs alone buy 5-18% and Sage's P*V with them the rest. Every arm
makes a clean object; like any change of arithmetic over 12 steps, each
moves the details (another structure, another few hundred voxels). The
tank's whole times include the finishing: unwrapping its 1 M faces takes
13-14 s (73-76 s before the density search packed on several cores, when
the whole runs took 169 and 140 s). The graph `trellis2-image-to-mesh-fast-m5` sets token with Sage's
QK and P*V.

### Not done yet

- **Hole filling** (the release's `fill_holes`), its topology cleanup and
  remeshing.
- **The 1536 cascade** (TRELLIS.2's; Pixal3D's runs).
- **Background removal.**

## Pixal3D: posed views to a mesh

[TencentARC/Pixal3D](https://github.com/TencentARC/Pixal3D) (MIT,
SIGGRAPH 2026) is TRELLIS.2's cascade conditioned on **posed views**. Each
voxel is conditioned on its own feature lifted out of the pictures: its
centre is carried into each view's camera, projected, and DINOv3's patch
map read there. Past the sparse structure the stage also reads
[NAF](https://github.com/valeoai/NAF)'s upsampling of that map at the same
point. The features are averaged over the views, beside the pictures'
class and register tokens. generate-mesh runs its multi-view checkpoints.

| what | where | key |
|---|---|---|
| the flow models, its sparse-structure decoder and TRELLIS.2's shape / texture decoders (~22 GB) | `TencentARC/Pixal3D` (the `*_mv` checkpoints) | `hf_dir` |
| NAF's upsampler (2.6 MB, Apache-2.0) | a GitHub release, `naf_release.pth` from valeoai/NAF; put it in `<models>/valeoai/NAF/` | `naf` |
| the image encoder | `facebook/dinov3-vitl16-pretrain-lvd1689m` (gated) | `image_encoder` |

**The views** are a directory holding `transforms.json`, the layout of
the release's `assets/mv_images/example`:

```json
{
  "camera_angle_x": 0.349,
  "mesh_scale": 1.0,
  "frames": [
    {"file_path": "view00_azim000.png",
     "transform_matrix": [[1,0,0,0],[0,0,-1,-3.12],[0,1,0,0],[0,0,0,1]]},
    ...
  ]
}
```

- `camera_angle_x` is the horizontal field of view in radians, either
  top-level or per frame.
- Each `transform_matrix` is camera-to-world in Blender's axes (Z up, the
  camera looking down -Z).
- The first frame is the front view: every camera is taken relative to
  it.
- Each picture must have its background cut out (alpha). The release
  mattes pictures without alpha with RMBG-2.0, which is not ported; such a
  picture is refused.

Name the directory with `views` and leave the image port unwired. The
stage runs once on the views and ends (`num_views` takes the first N
frames). Graph: `docs/pipelines/pixal3d-views-to-mesh.vpipeline`.

`pipeline: auto` runs the release's `1536_cascade`. The structure is
quantized to resolution / 16, rounding `(c + 0.5) / 512 x (grid - 1)`
half to even. The resolution is stepped down by 128 while the structure
holds 49,152 voxels or more, never below 1024. `1024_cascade` runs the
same at 1024. Pixal3D has no 512 pipeline. The samplers come from
`pipeline_mv.json`: SS guidance 7.5, shape 7.5, texture 1.0, 12 steps
each. Everything after the condition is TRELLIS.2's: the decoders, the
dual-grid mesh and the finishing.

What is not the reference's:

- **NAF's upsampled map is never made.** Its value at a pixel is a 9 x 9
  neighbourhood attention over the patch map, and a bilinear read needs
  four pixels. The stage computes those four at each voxel. At the
  texture stage the reference's map is 1024² x 1024 f32, 4 GiB a view.
  This is the same arithmetic in another order.
- **The pictures:** PNGs are read with the exact PNG codec, because
  ImageIO's premultiplied decode moves a translucent pixel by a level.
  Pillow's LANCZOS resize is restated byte for byte, RGBA through RGBa as
  Pillow does it.

### Verified against the reference (Pixal3D)

`tools/dump_pixal3d_golden.py` restates the reference in fp32. Its bf16
(blocks) or DINOv3-in-bf16 (condition) run is the bar. M4 Pro, the
release's example views:

| part | ours from fp32 | the bar |
|---|---|---|
| SS flow, cond / zero cond | 0.0285 / 0.0106 | 0.0286 / 0.0112 |
| shape-512 flow | 0.0342 / 0.0392 | 0.0344 / 0.0395 |
| texture-1024 flow | 0.0175 / 0.0222 | 0.0168 / 0.0240 |
| condition, SS (4 views, 16³) | 3.1e-4 | 3.7e-3 |
| condition, shape-512 (NAF to 512) | 3.0e-4 | 3.5e-3 |
| condition, shape-1024 (2 views, 64³) | 3.5e-4 | 4.1e-3 |

The pictures match `to_cond_tensor`'s exactly, and so do the relative
cameras and the projected points. The cascade's quantization matches at
every resolution from 1024 to 1536.

### Speed and memory (M4 Pro, Pixal3D)

The release's four example views, 12 steps a stage, UV texture (1 M
faces, 2048² textures), seed 42, models on the internal SSD:

| | 1024_cascade | 1536_cascade (the default) |
|---|---|---|
| structure | 17,165 tokens at 1024³ | 39,570 tokens at 1536³ |
| encode (DINOv3 at 512 and 1024) | 3.4 s | 3.4 s |
| sparse structure | 45.7 s | 46.5 s |
| shape at 512 | 49.2 s | 48.9 s |
| shape at the cascade's resolution | 308 s | 1,258 s |
| texture | 186 s | 760 s |
| decode | 23.9 s | 53.8 s |
| model, all | 617 s, 3,849 TFLOP (6.2 TFLOP/s) | 2,170 s, 13,296 TFLOP (6.1 TFLOP/s) |
| finishing (orient, simplify, unwrap, bake) | 25 s | 29 s |
| booked through the model's run | 9,951 MB | 20,105 MB |

The views' condition is a small part of each stage: under a second at
the structure, ~2 s at 1024 with NAF. The flow models dominate, and the
1536 cascade's 2.3x the tokens costs ~4x the time at that stage, since
attention grows with the square of the token count. The int8 tiers and
SageAttention keys reach Pixal3D's flow models as they do TRELLIS.2's,
including each block's projected-feature GEMM.

### Speed on an M5 Ultra (Pixal3D)

The same views and settings, model time only (no finishing), M5 Ultra,
the decoders' sparse convolutions on the matrix cores in both columns:

| | 1024 plain | 1024 token + Sage P·V | 1536 plain | 1536 token + Sage P·V |
|---|---|---|---|---|
| encode | 0.6 s | 0.6 s | 0.6 s | 0.6 s |
| sparse structure | 5.8 s | 5.4 s | 5.2 s | 5.4 s |
| shape at 512 | 5.8 s | 4.6 s | 5.8 s | 4.6 s |
| shape at the cascade's resolution | 22.6 s | 15.0 s | 82.1 s | 52.3 s |
| texture | 14.5 s | 10.0 s | 53.7 s | 32.1 s |
| decode | 2.9 s | 2.9 s | 6.3 s | 6.2 s |
| model, all | 52.1 s (73 TFLOP/s) | 38.5 s | 153.6 s (86 TFLOP/s) | 101.2 s |

The token tier holds each flow model at 1.36-1.40 GB against 2.52-2.61
in bf16. Against the reference's fp32 velocity, in multiples of its own
bf16 run's distance (the three flow models' goldens): accurate 1.02-1.41x,
fast 1.16-1.49x, token 1.08-1.70x, token_plain 1.99-4.70x, Sage QK
1.00-1.51x, + P·V 1.00-1.55x, token + P·V 1.13-2.08x. The meshes
from the plain and the accelerated runs differ by 0.04% (1024) and 0.5%
(1536) of their triangles.

## Future families

**FLiTo** ([apple-aiml-research/ml-flito](https://github.com/apple-aiml-research/ml-flito)):
a one-step distilled generator of LiTo tokenizer latents.

- Outputs 3D Gaussians by default, a mesh through LiTo's SDF decoder, or
  (work in progress) a PBR mesh.
- The PBR path predicts TRELLIS.2 latents with an O-Voxel head and decodes
  them with TRELLIS.2-4B's shape and material decoders. Those decoders are
  this port's.
- Weights: `apple/FLiTo`, under its own model license.
- Its Mac demo runs on MLX.

Both families converge on TRELLIS.2's decoders and dual-grid extraction.
That is why the decoders and the mesh code here are kept separate from the
cascade.

The `text` port is reserved for text-to-3D families. No family takes a
prompt yet.
