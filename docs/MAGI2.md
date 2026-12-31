# MAGI-2-preview

[sand-ai/MAGI-2-preview](https://huggingface.co/sand-ai/MAGI-2-preview)
(Apache-2.0) generates a 10-second clip **with its soundtrack** from a
prompt, or from a prompt and a picture. vpipe runs it in `generate-video`
as the `magi2` family.

The repository is Apache-2.0 as a whole. Its `stable-audio-open-1.0/`
folder is a copy of Stable Audio Open's autoencoder, whose own release
(stabilityai/stable-audio-open-1.0) is under the Stability AI Community
License.

| graph | what it does |
|---|---|
| `prepare-magi2-preview` | fetches the release (307 GB; `model_variant: release` -- the repo also publishes its refiner alone, `refiner`) |
| `magi2-text-to-video` | prompt to a 896 x 512 clip with sound (the release's 540p preset) |
| `magi2-text-to-video-272p` | the same at 448 x 256 (its 272p preset) |
| `magi2-image-to-video` | prompt and picture to a clip with sound |
| `magi2-text-to-video-1080p` | the 540p preview refined to 1920 x 1088 at 25 fps (its 1080p preset) |
| `prepare-magi2-preview-8bit` | fetches the release and writes an 8-bit copy of it (below) |

## What runs

- **Text.** `diffusion-conditioner` on the release root reads its
  Qwen3.5-27B (`text_encoder/`), streaming the layers through two slots.
  The prompt is used raw (a JSON caption, the form the release's prompt
  enhancer writes, is turned into its compact markdown first), every CJK
  character is its own pre-token, and at most 7000 tokens are kept. The
  condition is the output of the third-to-last layer, un-normed, every
  row. The negative is the release's fixed negative prompt.
- **The denoise.** `generate-video` runs the preview DiT: 40 layers at
  3072 wide wrapped in four-stream hyper-connections; 36 of them a
  multi-head mixture of experts (12 heads of 256, each routed to 6 of
  256 experts). Video and audio latents are denoised together by UniPC
  over 100 steps at shift 7, with classifier-free guidance against the
  negative prompt (video 5, audio 7). Each step is ONE batched forward of
  the conditional and unconditional passes.
- **The refine (1080p).** With `refine_width` / `refine_height` set on
  `magi2-model-config`, `generate-video` hands the preview's video latent
  to the release's refiner (`refiner/`): a dense DiT, 30 layers at 4096
  wide, grouped-query attention (32 query / 8 key-value heads) with a
  sigmoid gate a head, and no time input. Its attention is a WINDOW: the
  video's latent cells are grouped into blocks of 8 frames x 4 x 4, and a
  block attends the blocks within two of it in each direction, plus the
  prompt; the prompt attends everything. The latent is upsampled
  trilinearly to 2T - 1 frames on the asked grid (the pixels floored to
  16-pixel cells), re-noised part way (the release's ZeroSNR schedule,
  entry 220: 0.839 of the latent, 0.544 of noise), then denoised by
  UniPC over 5 steps at shift 5 with guidance 2 against the negative
  prompt -- a conditional and a negative forward a step. The soundtrack is
  the preview's, untouched. The clip comes out at twice the preview's
  rate: 4 (2T - 2) + 1 frames at 25 fps (249 for the 10-second preview).
- **Decode.** `vae-decode` runs the release's distilled turbo decoder
  (`turbo_vae/`); `audio-vae-decode` runs Stable Audio Open's decoder
  (`stable-audio-open-1.0/`) and time-stretches its output by 441/512 to
  44.1 kHz, as the release does.
- **Image-to-video.** The picture goes to the conditioner (on its
  picture port), which addresses it from the prompt ("The first frame
  refers to <Figure 1>") and appends its special token, and to
  `vae-encode`, which encodes it with the Wan2.2 VAE's encoder
  (`vae/Wan2.2_VAE.pth`). `generate-video` takes the latent on its
  first-frame port. The picture keeps its aspect: resize it so its long
  edge is the clip's long edge (the shipped graph sets `width: 896`, for
  a landscape picture; set `height` instead for a portrait one); the
  encoder floors both sides to multiples of 32 as the release does.

## Knobs

`magi2-model-config` on `generate-video`'s model-config port (its
`model` unset or `preview`; `base` speaks for MAGI-2 itself, below):

| key | default | |
|---|---|---|
| `steps` | 100 | over generate-video's own `steps` (0: the release's) |
| `shift` | 7 | the flow shift of the sampling grid |
| `video_guidance` | 5 | 1 runs one pass a step and no negative |
| `audio_guidance` | 7 | |
| `refine_width`, `refine_height` | unset | refine to this size (the 1080p graph: 1920 x 1088); unset, the preview is the clip |
| `refine_steps` | 5 | the refine's steps |
| `refine_shift` | 5 | the refine grid's flow shift |
| `refine_guidance` | 2 | 1 runs one forward a step and no negative |
| `preview_vae` (+ `preview_every`, `preview_max_edge`, `preview_frames`) | unset | a LIVE PREVIEW on `generate-video`'s `preview` port: each step's clean estimate decoded by a tiny autoencoder -- madebyollin's `taew2_2` (catalogued, `madebyollin/taew2_2`), Wan 2.2's latent being MAGI-2's; the preview's steps alone, not the refine's |

The preview runs at **12.5 fps**: set `generate-video`'s and
`rgb-to-video`'s `fps` to 12.5 (a refined clip carries its own 25 fps;
the 1080p graph sets `rgb-to-video` to 25). Frame counts are rounded up to 4k + 1;
the model was trained on 125 frames (10 s) and the release supports no
other length, so other lengths are generated but are off its training.
The noise is drawn on the CPU (torch's generator, bit for bit), not on
CUDA as the release draws it, so a seed does not reproduce the
release's clip. The refine's re-noise is drawn from the seed + 1.

`taew2_2` against the release's turbo decoder, on a real 896 x 512 x 125
latent: 36.3 dB mean, 32.5 at worst (the fastest motion), every frame,
no seam at its 4-frame groups; the clip decoded in 0.45 s on an M5 Max.
Its `taew2_2_super` sibling is not read (its temporal blocks).

## Memory and speed

The preview DiT is 228 GB: a 10.7 GB trunk (held) and 36 MoE layers of
6 GB of routed experts each. As many MoE layers as the box has room for
are held and the rest STREAM through two slots, read once a step for
both guidance passes. On anything short of ~250 GB of RAM most of the
experts stream, so **the drive is the cost**: each step reads the
streamed experts again. Keep the checkpoint on the fastest drive you
have.

| box | geometry | per step | note |
|---|---|---|---|
| M4 Pro 64 GB, Thunderbolt 5 SSD | 448 x 256 | ~52 s | every MoE layer streamed, ~207 GB a step at ~4 GB/s |

The room for held layers is decided when the DiT loads, against
everything else the run holds at its widest: the held experts stay
through every phase of a clip -- the conditioning, the preview, the
refine (with the refiner and its forward beside them) and the decodes --
so they get what the plan's busiest phase leaves, after the trunk, two
slots and 8 GB of headroom. Each held layer is read uncached (not through
the page cache) and admitted through the session's wired pool: past the
pool it streams instead, and the model gives the pool its bytes back when
it is let go. `VPIPE_MAGI2_RESIDENT_MOE=<n>` pins the number of MoE
layers held (0: all stream). On a 64 GB box, run with a wired pool of
~30 GB (`--wired-pool-mb 30000`): the text encoder's resident layers
otherwise fill the default pool while the prompt is conditioned.

For image-to-video the picture's long edge may not pass the clip's (the
plan books the picture's tokens at that square); a larger one is refused
with a message to resize it.

The refiner holds 13 GB (bf16) and is loaded at the first refine, after
the preview DiT has let its scratch go; its forward at 1920 x 1088 works
in about 21 GB (522,240 tokens: the video's blocks padded to whole
attention tiles). A 1080p refine forward is ~5.5 PFLOP of projections and
~3.3 PFLOP of window attention (each query sees ~12,700 keys), ten of
them a refine:

| box | 1080p refine forward (30 layers) | the refine (10 forwards) |
|---|---|---|
| M5 Ultra | ~101 s (87 TFLOP/s; matmul2d + matrix-core attention) | ~17 min |
| M4 Pro | ~22 min (6.6 TFLOP/s; steel) | ~3.7 h |

The M5 routes (matmul2d projections, the matrix-core attention -- the
preview's with its sinks, the refiner's window) take over in both DiTs
where the GPU has them (`VPIPE_MAGI2_NO_MMA2=1`,
`VPIPE_MAGI2_NO_NAX_ATTN=1` turn them off). The turbo decoder decodes a
large clip in spatial tiles -- every op of it is local, so a tile with a
halo of its receptive field (15 latent cells) is the whole decode's, bit
for bit -- keeping its work buffers under 4 GB; a 1080p refined clip's
decode works in ~13.7 GB beside the clip. Run the 1080p graph on a box
with ~96 GB or more.

The achieved-FLOP/s meter (`GET /api/profiler/flops` in the web UI,
`vpipe.perf_flops()` from Python) counts the run's GPU arithmetic as it
retires: both DiTs' projections and f32 linears; the preview's attention
at every token pair, and the refiner's at the pairs its window's tiles
visit (the padding slots inside a tile included); SageAttention as the
attention it stands for; each routed expert pick as its three products;
and the turbo and Stable Audio decoders' convs, a turbo window's context
frames and a tile's halo included, since they are decoded again. The
text encoder and the host's picture encoder are not counted. On a split
DiT a rank counts its routed experts at its share of them (the GPU sorts
out which picks are its own).

The text encoder (Qwen3.5-27B, 52 GiB on disk) streams once per prompt and its
negative; what its prefill runs in (a 7000-token prompt's activations,
the K/V of its full-attention layers, its recurrent state) is booked in
the conditioning phase. The codecs are booked at what they hold, not at
their files: the turbo decoder 204 MB (its file is a 1.8 GB training
state), Stable Audio Open's decoder 149 MB (its file, 4.85 GB, is the
whole model), the picture encoder ~206 MB on the host (of the 2.8 GB
Wan2.2 VAE). A 540p clip's turbo decode works in ~4 GB; the picture
encoder encodes an 896 x 512 picture in well under a second, in at most
~0.5 GB of host memory beside its weights (booked in vae-encode's arena).

## Split across two Macs

generate-video's `tensor_parallel` runs the stage as one RANK of the DiTs
split across machines (`generative-models/tensor-parallel.h`, feature
`tensor-parallel-magi2-moe-heads/1`), as it does for MiniMax H3. vpipe moves no bytes
between machines: a plugin registers the transport (Thunderbolt RDMA,
sockets -- the plugin's), and the bag names it.

```json
"tensor_parallel": {"rank": 0, "ranks": 2,
                    "transport": "<the plugin's name>", "params": {}}
```

Each host runs the same graph -- conditioner, generate-video, decoders --
its own rank in the bag. `heads` and `ffn` (each `[first, end]`) give an
uneven share, for a slower Mac to take less; unsaid, an even split.

THE SPLIT IS BY HEAD, the MoE's as the attention's. A rank holds its
query heads (whole kv groups) and its MoE HEADS (`ffn` counts them: 12
on the preview, 16 on MAGI-2), each with every one of its 256 experts --
its rows of split_linear, its router and bias, its columns of
merge_linear -- so its heads route and run their experts as the whole
model's do, with nothing to exchange between heads. The shared, modality
and mm-layer MLPs are cut at the same fraction. Two partial sums a layer
join the ranks: after the attention's output projection and after
merge_linear (the merge mixes the heads, as the output projection does).
(An earlier build cut each head's experts instead and ran split_linear,
merge_linear and the router whole on every rank: feature
`tensor-parallel-magi2/1`, no longer listed; a rank of one refuses a share
cut the other way by name.)

A MODEL-QUANTIZE PACK (an 8- or 4-bit compressed copy, "Compressed
copies" below) splits too where both hosts list
`tensor-parallel-magi2-packs/1`: its projections widened and cut, its
experts its MoE heads' parts.

ONE CHECKPOINT. Every rank must run the same weights: each routes every
token on its own split projection and router, so ranks of two
checkpoints of one shape -- a pack beside its original, two fine-tunes --
would pick other experts and sum a silent mix. A host may have the ranks
CHECK it: `checkpoint_id: true` in the `tensor_parallel` bag, stated
alike to every rank, and only where every peer lists
`tensor-parallel-checkpoint-id/1` --

```json
"tensor_parallel": {"rank": 0, "ranks": 2, "checkpoint_id": true,
                    "transport": "<the plugin's name>", "params": {}}
```

-- and a generation's first forward then exchanges each rank's checkpoint
identity (a digest of every tensor's name, dtype and shape and of 64
bytes of each at its start, middle and end) before its first partial,
failing on every rank, naming both, where they differ. That exchange is
the generation's first (`seq` 0 for the preview DiT; the refiner's first
after the preview's). Unsaid, no identity crosses and the exchanges are
numbered as before -- as a peer before the feature numbers them -- and a
pair of two checkpoints runs unchecked.

WHAT A RANK HOLDS. The preview DiT is split by its 24 query HEADS -- their
rows of every q | k | v and gate, their sinks, their columns of the
attention's output projection -- and by EXPERTS: `ffn` counts each MoE
head's 256 routed experts, and a rank holds the run `[first, end)` of
every head's, read as one range a head (so a streamed layer reads only the
share). The shared, modality-specific and mm-layer MLPs are cut by rows at
the same fraction. The routers, the split and merge projections, the
hyper-connections, norms, embedders and heads run whole on every rank:
every rank routes every token alike and computes only the picks that land
on its experts. An even split holds ~6.3 GB of the 10.7 GB trunk and
~109 GB of the 217 GB of experts a rank -- room on a 256 GB M5 Ultra for
every MoE layer, so nothing streams.

THE EXCHANGES. Each sublayer's output on a rank is a partial sum, added to
the other rank's before its hyper-connection takes it: two exchanges a
layer a sample, bf16, `tokens x 3072 x 2` bytes each. A guided step's two
samples (the prompt and its negative) run interleaved, so each sample's
exchange crosses while the GPU works on the other; the last MLP's of a
layer alone waits. `VPIPE_MAGI2_TP_LAG=0` runs them in line (the same
arithmetic, bit for bit).

THE SUMS ARE AWAITED ON THE CPU. At each sum the rank commits what it has
encoded -- the partial's signal and the work that hides the exchange --
waits for the other's partial on the CPU, and only then opens the command
buffer that reads it: no committed buffer ever waits on the peer. A GPU
parked on the peer's progress is killed by the watchdog once the peer is
a few seconds behind (`GPU Timeout`, then every later buffer `Ignored`),
and a MAGI-2 rank falls that far behind as a matter of course: its experts
stream wherever its share does not fit (most of a 64 GB Mac's, some of a
256 GB one's, and all but a few layers of a 480B release's anywhere),
each streamed layer waiting on the CPU for its read, and the two ranks
stream unlike amounts. The overlap is kept: the work between a post and
its sum is committed before the wait and runs under it. A failed exchange
fails the forward at the end of that layer. The refiner waits alike.
Tested by `magi2.a_rank_that_falls_behind_is_waited_out` (rank 1
streaming, rank 0 holding, one exchange handed over 12 s late --
`VPIPE_MAGI2_TP_STALL_MS` -- the velocities the unstalled ranks' bit for
bit; GPU Timeout before) and the refiner's split test.

A REFINE splits its refiner at the same fractions -- its 32 heads in whole
groups of four (12 of the preview's 24 is 16 of its 32), its 10,920 MLP
rows -- on the clip's one channel after the preview. Its output projection
and MLP run in bands of 16,384 rows, each band's partial crossing while the
GPU works on the next band (a 1080p layer's attention output is ~4.3 GB a
rank, too large to wait for whole).

The plan books a rank's SHARE: its trunk, its experts and the refiner's
share at the int8 tier asked, its forward's scratch at its widths with its
exchange buffers. The int8 tiers and SageAttention take a rank's widths.

Both ranks must produce the same conditioning, so run the same graph on
the same kind of GPU: the conditioner and every whole part of the DiT are
computed on each host, and only the same kernels give the same bits.

WHAT IS TESTED (one process, two ranks on two threads over an in-process
channel): the preview split against the unsplit model on the small golden
-- even and uneven shares, experts held and streamed, overlapped and in
line -- its ranks bit-identical and within the unsplit test's bar of the
fp32 reference (0.96-1.04x the reference's own bf16 distance; unsplit
0.94x), each rank holding what its plan books; the same on the release's
own weights (its layer subset, 1.03x; unsplit 0.96x); the refiner split
likewise (1.07x; unsplit 1.00x); on an M5 the int8 token tier and
SageAttention's int8 P*V on a rank (preview 2.88x, refiner 3.85x -- the
tiers' own figures). No two-host run has been made: there is no transport
in this tree.

## int8 GEMMs and SageAttention (M5)

`generate-video`'s acceleration keys reach both DiTs, the preview and
the refiner. Both tiers run on the GPU's matrix cores only: on an M4 they
are declined with a log line and the DiTs run bf16.

| key | what it takes |
|---|---|
| `i8_gemm` + `i8_gemm_tier` | the block projections -- q\|k\|v, the attention's output, the MLPs, the preview's split / merge / shared experts -- in int8. `accurate` quantizes the bf16 weight per call (from 1024 rows and 1024 deep); `fast`, `token` and `token_plain` HOLD the projections in their int8 layout, converted at load (the preview's trunk 10.7 -> 5.6 GB, the refiner 13.5 -> 8.5 GB). The refiner's MLP down projection (10920 deep) fits no held layout and runs `accurate` on every tier. |
| `sage_attn` (+ `sage_pv8`) | the attention's QK^T in int8 (and its P*V), inside the matrix-core flash kernel: the preview's full attention with its per-head sinks, the refiner's block-sparse window. Every query row. `sage_pv8_from_step` counts each stage's own steps; `sage_dense_layers` leaves leading layers bf16. |
| `sol_attn` (+ `sol_tau`, `sol_tau_steps`, `sol_threshold`, `sol_dense_layers`, `sol_dense_steps`) | THE PREVIEW's attention (the refiner's window as it is) through Sol-Attn: each query block's key blocks exact or summarised by their centroid, the audio and text rows always exact (its kv sink), the per-head sinks taken at Sol's merge, Sage on its exact half where both are on. q\|k\|v go head-major into the MLP's buffers, dead through the attention (no memory of their own). `sol_tau_steps` gives a threshold a STEP ("0,0.25,0.5": entry i for preview step i, the last past the list). `sol_dense_steps` leaves the leading preview steps dense. The preview attends the whole clip, so it keeps more than H3 would at one tau: MEASURED on the release's MoE layer (a 25 x 32 x 58 sample, an M5 Max) tau 0 keeps ~51% of the key blocks, 0.25 ~41%, 0.5 ~32%, 1.0 ~16%; that layer's forward 1.33 s dense, 1.01 at tau 0, 0.64 at 1.0. A 1920 x 1088 clip at tau 0 (20 steps, token + Sage int8 P*V) clean. On a rank, its share's heads. |

Left in bf16 whatever the tier: the per-head gate (24 or 32 outputs a
row), the f32 embedders, routers and heads, and the preview's routed
experts, which run their own grouped kernel (on the matrix cores, below).

THE ROUTED EXPERTS RUN ON THE MATRIX CORES too (an M5; any expert width
of whole 64s; `VPIPE_MAGI2_NO_NAX_MOE=1` is the A/B): per 64 sorted rows
of one expert, gate and up, swiglu7 and down in one kernel, the hidden
width never leaving the threadgroup. They
had run on the simdgroup kernel at ~2.7 TFLOP/s and were 69-78% of a
preview forward on the M5 Ultra; now ~63 TFLOP/s, and the attention is
the larger part, which Sage takes. One mm layer and one MoE layer at the
release's widths, 896 x 512 x 125, a guided step's batch of two
(`VPIPE_MAGI2_DIT_PROFILE=1` splits a forward by section):

| arm (M5 Ultra) | preview: 2 layers, batch of 2 | refiner: 1080p forward, 30 layers |
|---|---|---|
| bf16, the simdgroup experts | 8.40 s | |
| bf16 | 2.64 s | 100.7 s |
| `i8_gemm` accurate | 2.61 s | 83.9 s (1.20x) |
| fast | 2.58 s | 79.8 s (1.26x) |
| token | 2.48 s | 71.9 s (1.40x) |
| `sage_attn` | 2.25 s | 93.0 s (1.08x) |
| `sage_attn` + `sage_pv8` | 2.00 s | 91.7 s (1.10x) |
| token + `sage_attn` + `sage_pv8` | 1.84 s (4.6x the first row) | 61.6 s (1.63x): the refine ~17 -> ~10 min |

A MoE layer alone 7.14 -> 1.45 s (1.07 s with token + Sage + int8 P*V), an
mm layer 1.28 s (0.86 s): for the release's 4 mm and 36 MoE layers, every
expert held, a preview step of ~261 s becomes ~54 s, ~40 s accelerated --
the release's 100 steps ~7 h -> ~90 min -> ~67 min on the Ultra (an
estimate from these benches; a box that streams experts adds their reads).
(Random weights at the release's widths; `magi2.refiner_bench` and
`magi2.preview_bench`, VPIPE_MAGI2_BENCH_ARMS.)

WITHOUT MATRIX CORES (an M4) the experts take a STAGED simdgroup kernel:
the expert's weights staged through threadgroup memory in coalesced loads
and shared by eight simdgroups, swiglu7 on the accumulators' registers --
the same products in the same order as the first kernel, so the same
output to the bit (`VPIPE_MAGI2_MOE_SG=1` runs the first kernel). On the
M4 Pro, one MoE layer at the release's widths over half the bench grid
(16 x 32 x 56), a batch of two: the routed experts 5.87 -> ~1.5 s (~5.5
TFLOP/s), the layer's forward 10.76 -> 6.64 s; an mm layer (no experts)
5.70 s. On a 64 GB box most experts stream, and at small geometries the
drive's reads, not the arithmetic, set the step.

ACCURACY, against the fp32 reference on synthetic DiTs 1024 wide (the
`wide` goldens, over every floor the tiers have), as a multiple of the
reference's own bf16 distance: SageAttention 0.99-1.04x, its P*V
included; the int8 tiers 2.7-4.6x (accurate 2.8 / 3.3, fast 3.8, token
3.8-3.9, token_plain 3.9-4.6 -- preview / refiner) -- on random weights,
the int8 floor of a GEMM (~1e-2 against bf16's ~4e-3). Not yet judged on
the release's weights: a clip made with them is the test of whether a
tier is good enough.

SINKS UNDER SAGE. The preview's attention carries a sink per head, which
the shared flash kernel had not met under the int8 QK: SageAttention
subtracts K's mean over tokens before quantizing it -- exact for a
softmax over keys alone, but a sink's logit must move with the scores --
and the int8 P*V quantizes P against a running max the sink had joined.
Both are fixed in the kernel (each row's sink shifted by its q.mean;
the sink kept out of the P*V's grid and added to the sum after); without
them the preview read 13x and 3.7x the bar. A host whose kernel predates
the fix cannot take an attention with sinks under Sage, so there the
preview declines it -- "attention stays dense", said in the log -- and
the refiner, which has no sinks, keeps it.

## Quantized

`model-quantize` takes the release ROOT (`src_model` the root or its
registered name) and writes a whole root beside it, the components it
does not quantize linked in (hard links; copied across volumes), so the
output is used as `hf_dir` exactly as the release is. Registered under a
bare `output_name`, it is detected as `magi2`.

| `target` | what is packed |
|---|---|
| `dit` (or empty) | the preview and the refiner |
| `preview` | the preview DiT: every block projection (q\|k\|v, the attention's output, the mm layers' MLPs, the split / merge projections, the shared and modality experts) and the routed experts, each along its last axis under its own name |
| `refiner` | the refiner's block projections; its MLP down projection (10920 deep, which no group of 64 divides) stays bf16 |
| `text_encoder` | the Qwen3.5-27B's 64 layers (attention, gated-DeltaNet and MLP projections); the token table and the vision tower stay bf16 |

`bits` 4 or 8 at `group_size` 64, MLX's affine layout with bf16 scales
(the models run bf16); `awq`, `mixed` and `run_dtype: f16` are refused.
Run the stage twice to pack both halves (the 8-bit graph does: the DiTs,
then the encoder on that output). The turbo decoder, Stable Audio Open
and the Wan2.2 VAE are conv nets and stay as they are.

How the packs run:

- **The DiTs' projections** are widened to bf16 per call into one
  scratch at the widest projection (kept with the model), then take the
  bf16 weight's routes, so a pack computes exactly what its dequantized
  weights would -- bit for bit (`magi2.a_pack_runs_as_its_dequantized_weights`,
  `magi2.a_refiner_pack_runs_as_its_dequantized_weights`). On an M5 a
  holding int8 tier (`fast`, `token`, `token_plain`) converts the pack
  into its layout at load instead.
- **The routed experts** run on the packed twins of their kernels (on the
  matrix cores, or the staged simdgroup kernel on an M4), which widen
  each weight as they read it -- the same products as the bf16 kernel
  over the dequantized weights, to the bit. A streamed MoE layer is read
  at the pack's size: an 8-bit layer is ~53% of a bf16 one, a 4-bit
  ~28%.
- **The text encoder's pack loads RESIDENT**: the layer slots that stream
  the bf16 encoder serve no pack of a Qwen3.5 hybrid, so the pack is held
  whole through the conditioning, and booked at what that holds -- its
  layers and its embedding table, not the head and the vision tower the
  directory also carries (26.5 GiB of an 8-bit pack's 29.7). Its
  zero-centred norms are written with their +1 folded, as an MLX pack
  carries them.
- **Split** (feature `tensor-parallel-magi2-packs/1`): a rank of a pack
  widens each projection to bf16 as it loads and cuts it as the bf16 is
  (held as a bf16 share: dense, or in the tier's layout), and reads its
  MoE heads' experts from each part of the pack -- codes, scales,
  biases -- running the packed expert kernels on them. Every rank
  must run the SAME checkpoint (above: "One checkpoint"); a pack beside
  its bf16 original is refused where the host states `checkpoint_id`,
  and runs unchecked where it does not.

MEASURED (M4 Pro, the release on a Thunderbolt 5 SSD), 8 bits:

| component | bf16 | 8-bit | against the reference's fp32, x its own bf16 distance |
|---|---|---|---|
| preview DiT | 228 GB (an expert layer 5760 MB) | 117 GB (3060 MB) | 1.4-1.5x video, 0.8-1.1x audio (five of its layers) |
| refiner | 13 GB | 8.2 GB (its down projections bf16) | 4.4x (five of its layers) |
| text encoder | 52 GiB | 29.7 GiB (26.5 held: layers + embedding) | 0.7-0.9x at its tap |

Each weight is ~0.56% (rel-L2) from its bf16 value at 8 bits -- about
five times bf16's own rounding -- and that is the whole of the
difference: the packs compute what their dequantized weights would, to
the bit. Writing the 8-bit root took 30 minutes. The 448 x 256, 13-frame,
4-step clip from it took 1 m 57 s against the bf16 release's 3 m 59 s
(9 of 36 MoE layers held where bf16 held none; the encoder resident):
the same scene, ~22 dB apart -- at 4 steps any change of arithmetic moves
the composition, so judge the pack by eye.


# MAGI-2 (the base model)

[sand-ai/MAGI-2](https://huggingface.co/sand-ai/MAGI-2) is
the full release: a 482B audio + video mixture-of-experts DiT (965 GB in
bf16) that writes a clip and its soundtrack in 16 Euler steps, without
guidance. vpipe runs it in `generate-video` as the `magi2-base` family.

**Licence.** The DiT (sand-ai/MAGI-2) and its video decoder
(sand-ai/MAGI-2-TurboVAED) are under the **MAGI Model Community License
Agreement v1.0** (since 2026-12-28 / 29; the repositories' `LICENSE`),
which is non-commercial:
- Any Commercial Use needs a separate written licence from Sand AI
  (opensource@sand.ai), at any scale. Commercial Use includes any use by a
  for-profit organization, internal evaluation and R&D included, and the
  clips the model makes.
- Its "Derivative Models" include quantized and converted copies, so a
  pack this tree writes (`prepare-magi2-base-int8`) is one: shared, it
  keeps the `LICENSE` and `NOTICE` (the pack writer copies both), says it
  is modified, and is named as a modification of MAGI.
- Output may not be used to train or improve another AI model, and use
  follows the licence's Acceptable Use Policy (Annex 1).

Its other parts are Apache-2.0: Qwen3.5-27B (the text encoder), the
Wan 2.2 VAE and earlab's EAR_VAE. `taew2_2` (the live preview) is MIT.

| graph | what it does |
|---|---|
| `prepare-magi2-base` | fetches the DiT and its four parts (~1 TB) |
| `prepare-magi2-base-int8` | packs the DiT's experts to int8 ConvRot (`local/MAGI-2-int8`, ~500 GB) |
| `prepare-magi2-base-pack-int8` / `-int4` / `-w4a8` / `-nvfp4` | fetches a community pack of the DiT (see "Community packs") and the four parts |
| `magi2-base-text-to-video` | prompt to a 896 x 512 clip with sound, 10 s at 25 fps |
| `magi2-base-image-to-video` | prompt and a first frame to a clip with sound |
| `magi2-base-reference-to-video` | prompt and reference pictures, clips and soundtracks (`ref_1`, `ref_2`, ...) to a clip with sound |
| `prepare-magi2-base-refiner` | fetches MAGI-2-preview's refiner alone (13 GB) for the refine below |
| `magi2-base-text-to-video-1080p` | a 896 x 512 clip at 12.5 fps refined to 1920 x 1088 at 25 fps by the preview's refiner (an option the base release does not have; see "The refine") |
| `prepare-magi2-base-frame` | fetches MAGI-2's FRAME (the release's files without its shards, a few MB) and the four parts, for a DiT given apart (see "A DiT of your own") |
| `magi2-base-dit-dir-to-video` | prompt to a clip with sound on the frame, the DiT given in `magi2-model-config`'s `dit_dir` (here a community pack) |

## Where its parts are

The graph names the DiT's directory (`sand-ai/MAGI-2`). The rest are
their authors' repos and are found beside it: as siblings, in the
release's `ckpt/` layout (`base/`, `turbo_vae/`, `text_encoder/`,
`vae/Wan2.2_VAE.pth`, `ear_vae/pretrained_weight/ear_vae_44k.pyt`), or in
the models directory as model-fetch lays them out:

| part | repo | used for |
|---|---|---|
| text encoder | `Qwen/Qwen3.5-27B` (55.6 GB) | the prompt |
| video decoder | `sand-ai/MAGI-2-TurboVAED` (0.4 GB) | the clip |
| soundtrack decoder | `earlab/EAR_VAE` | the 44.1 kHz stereo soundtrack; reference soundtracks (its encoder) |
| Wan2.2 VAE | `Wan-AI/Wan2.2-TI2V-5B` (`Wan2.2_VAE.pth`) | an image-to-video first frame; reference pictures and clips |
| refiner (optional) | `sand-ai/MAGI-2-preview`'s `refiner/` (13 GB; catalogued alone as `sand-ai/MAGI-2-preview-refiner`) | the refine (below); a sibling `refiner/` in the `ckpt/` layout |

The text encoder counts only with its weights: a directory holding its
tokenizer alone is passed over.

### Parts kept apart

A host that keeps models in more than one place names where each part
is (feature `magi2-parts/1`); a path or a models-DB key. The stage that
reads a part has the key:

| part | key |
|---|---|
| text encoder | diffusion-conditioner `text_encoder_dir` (its folder, with its weights' index) |
| video decoder | vae-decode `video_vae_dir` (the `MAGI-2-TurboVAED` folder) |
| soundtrack decoder | audio-vae-decode `audio_vae_dir`; magi2-references `ear_vae` (`ear_vae_44k.pyt`, or the `EAR_VAE` folder) |
| Wan2.2 VAE | vae-encode `video_vae_dir`; magi2-references `wan_vae` (`Wan2.2_VAE.pth`, or a folder holding it) |
| refiner | magi2-model-config `refiner_dir` (its folder, or the preview repository holding `refiner/`) |

magi2-model-config also takes `text_encoder_dir`, `turbo_vae_dir`,
`ear_vae` and `wan_vae` and puts all five on its beat, for a host that
hands one set of paths around; generate-video's family reads the
refiner's there, and sizes the launch's decode arena from the turbo
decoder's (named only on vae-decode, the launch books no decoder working
set until vae-decode's first latent revises it). Name a part on every
stage that reads it: each stage answers from its own keys. A part named is read from there and never searched
for, so a copy beside the checkpoint is neither read nor counted. A
path that holds no such part leaves it absent -- claimed nothing, and
refused at load with the key and the path named -- never answered from
another copy. A part not named is found as above.

## What runs

- **Text.** `diffusion-conditioner` builds the release's prompt: one user
  turn of its fixed rules, then `User Prompt:` and the prompt tokenized on
  its own (at most 16384 tokens). The condition is the encoder's
  `hidden_states[-3]` at the prompt's rows. No negative is encoded.
- **Denoise.** Video and audio share one sequence. The video runs on the
  release's grid at shift 7 and the audio at shift 3, 16 steps, with the
  release's seeded noise (`seed`). Image-to-video holds the first frame
  clean at time 0 through every step.
- **Length.** Give `frames` and `fps` (25 or 12.5, the release's rates).
  The family takes the release's latent count for that many frames and
  says the frames it makes on the latent: 250 frames at 25 fps is 63
  latents, decoded to 249 frames plus one more copy of the last, as the
  release ends a 25 fps clip.
- **Size.** Any multiple of 16. The release's sizes are 540p (896 x 512,
  512 x 896, 832 x 624, 624 x 832, 720 x 720, 1120 x 480) and 720p
  (1280 x 720, 720 x 1280, 1120 x 832, 832 x 1120, 960 x 960,
  1472 x 640); other sizes run, with a note in the log.
- **First frame.** `image-resample` (`fit: crop`, Lanczos) to the clip's
  size, then `vae-encode` on the same root, into `generate-video`'s
  `ref` port. A first frame of another size is refused.
- **Decode.** `vae-decode` runs the turbo decoder and `audio-vae-decode`
  EAR's decoder; both on the same root.

## References (reference-to-video)

The release's R2V: a prompt names reference GROUPS in order -- a picture
(`{"image_path": ...}`), a clip, optionally with a soundtrack
(`{"video_path": ..., "audio_path": ...}`, the clip itself for its own
track), or a standalone soundtrack (`{"audio_path": ...}`) -- and calls
them `ref_1`, `ref_2`, ... (the release also numbers them per kind,
`figure_1`, `video_1`, `audio_1`). Up to 50 pictures, 10 clips and 10
standalone soundtracks; each clip and soundtrack 2-30 s, at most 60 s of
either in all. A clip's own track is dropped where the file has none.

`magi2-references` (config `hf_dir`, the DiT's directory, and
`references`, the groups as a JSON list; a prompt object's own
`references` wins) sits between the prompt and the conditioner:

- its `prompt` out goes to `diffusion-conditioner`, which shows every
  group to the text encoder as the release does: the release's rules, then
  `ref_N / figure_k: ` and the picture, `ref_N / video_k: ` and the clip
  (a block for each pair of frames at 2 fps, each behind its timestamp,
  `<0.2 seconds>` ...) or `ref_N / audio_k: [音频素材]`, then the prompt.
  The pictures and clips run through Qwen3.5's own vision tower, and the
  turn through the encoder with Qwen3.5's 3-D rotary positions;
- its `references` out goes to `generate-video`'s `references` port: each
  picture and clip as Wan 2.2 latents (a picture on the nearest of the
  release's 14 buckets, padded to 16-px cells, Lanczos; a clip's first
  30 s at 12.5 fps on the 16-px grid within 896 x 512, its last frame
  repeated to 4k + 1 frames), each soundtrack as EAR latents (its first
  30 s at 44.1 kHz stereo, at most -31 dB RMS). The DiT places them as
  the release does: the soundtracks first, then the pictures and clips,
  each at time 0, ahead of the clip being made.

Checked against the release (tests `magi2.base_joint_prompt_matches_the_
processor`, `magi2.base_reference_media_match_the_release`,
`magi2.base_references_match_reference`, `magi2_base_stage.the_
conditioner_presents_the_references`, `magi2_base_stage.the_references_
stage_encodes_as_the_library`): the prompt's ids and 3-D positions equal
Qwen3.5's processor's (transformers 5.17); the pictures and clips the
release prepares byte for byte; the tower 0.86-0.98x the reference's own
bf16 distance from fp32, the Wan 2.2 latents 0.22-0.36x, EAR's 0.0001
from fp32; the DiT with references 0.99x / 1.01x (video / audio).

KNOWN DIFFERENCE: a JPEG picture is decoded by FFmpeg here and by Pillow
(libjpeg) in the release. The two decodes differ by about 0.4 of a level
on average, and that moves Qwen3.5's tower ~17% on a photo (the release's
own tower, on the two decodes); a PNG decodes the same in both.

A clip is read as the release's ffmpeg reads it: turned upright by its
display matrix (a phone's 90 / 270 degrees, a 180 with or without a
flip) at its displayed size, the 30 s counted from its first frame. A
soundtrack is decoded with ffmpeg's own timestamp bookkeeping, cut 30 s
from its first sample, and a clip's own track is padded with silence
where it starts later than the frames and across gaps in its timestamps
(`aresample=async=1:first_pts=0`), so it stays in step with them. Held
to the release's frames byte for byte and its soundtracks sample for
sample in length (`magi2.base_rotated_clips_and_late_tracks_match_the_
release`).

## Knobs

On `generate-video`: `steps` (16), `seed`, `frames`, `fps`, `width`,
`height`. And `magi2-model-config` with `model: base` on its model-config
port (the shipped base graphs wire one) -- the same stage as the
preview's, its beat then for family `magi2-base`:

| key | default | |
|---|---|---|
| `model` | `preview` | `base` for MAGI-2 (a config for the other model is ignored with a warning) |
| `steps` | 16 | over generate-video's own `steps` (0: the release's) |
| `shift` | 7 | the video grid's flow shift |
| `audio_shift` | 3 | the soundtrack grid's flow shift |
| `preview_vae` (+ `preview_every`, `preview_max_edge`, `preview_frames`) | unset | a LIVE PREVIEW on `generate-video`'s `preview` port, as the preview model's: each step's clean estimate x0 = x - t v (frame 0 the held picture under image-to-video) decoded by `taew2_2` -- MAGI-2's latent is the same Wan 2.2 space, decoded by the same turbo decoder |
| `refine_width`, `refine_height` (+ `refine_steps`, `refine_shift`, `refine_guidance`) | unset | refine the clip with MAGI-2-preview's refiner (below) |
| `dit_dir` | unset | the DiT to run in place of the root's: a `.safetensors` file, a folder of shards or a models-DB name (see "A DiT of your own"); generate-video's own `dit_dir` is read the same way where this names none |

The guidance keys are the preview's: with `model: base` they are not
passed on (the base model is guidance-free).

## The refine (an option)

The base release makes 540p or 720p directly and has no second stage.
vpipe can run MAGI-2-preview's refiner after the base's denoise, exactly
as the preview runs it (the same code): the base's video latent upsampled
to 2T - 1 latent frames on the asked grid, re-noised to the ZeroSNR
table's entry 220, and denoised by UniPC over 5 steps at shift 5 with
guidance 2 against the negative. The soundtrack is the base's.

It runs where three things hold, each refused by name otherwise:

- **12.5 fps.** The refiner was trained to take the preview's 12.5 fps
  clip to 25 fps (it doubles the latent frames). So set
  `generate-video`'s `fps` to 12.5; the refined clip is 25 fps. The
  release's shape is 896 x 512, 125 frames (32 latents), refined to
  1920 x 1088, 249 frames, then one more copy of the last frame as the
  base's 25 fps clips end -- the base clip's length.
- **The preview's conditioning.** The refiner was trained on the raw
  prompt against the release's fixed negative, not on the base's rules
  turn. With `diffusion-conditioner`'s `oport1` wired to
  `generate-video`'s `iport1`, the conditioner encodes both the preview's
  way beside the base's prompt (two more passes of the same encoder,
  shorter ones) and sends them as one beat; the base beat's sideband
  (`magi2_refine_rows`) says where the prompt's rows end. A
  `negative_prompt` on the conditioner replaces the release's negative.
  Image-to-video's refine reads the prompt alone (the base holds the first
  frame; there is no picture token to refer to).
- **The refiner beside the root** (the parts table; `prepare-magi2-base-
  refiner` fetches it alone).

The plan books the refiner (13 GB bf16, at the int8 tier's layout on
`fast` and up) and the larger of the base's forward and the refine's, and
the DiT keeps that much less of its experts. The base DiT lets its scratch
go before the refine; the refiner loads at the first refine and stays with
the generator. The int8 GEMMs and SageAttention reach the refiner as they
reach the preview's (Sol-Attn and Spark-Attn stay on the base DiT). On a
split DiT the refiner is split at the same fractions, as the preview's.

The refiner was trained to clean up the preview's 540p; the base's is
closer to real video, so it acts mostly as an upscaler. Only clips will
show how well. Not run end to end yet (the release's refiner is not on
this tree's boxes); the composition is tested bit for bit against the two
stages run by hand (`magi2_base_stage.the_family_refines_as_the_preview_
does`), and the refine's prompt rows against the preview's own text
golden (`magi2_base_stage.the_conditioner_encodes_the_refines_rows`:
0.0031 / 0.0044 from fp32, its bf16 0.0046 / 0.0056).

## Memory and speed

The DiT holds its trunk (38.7 GB) and streams each MoE layer's experts
(24 GB a layer) in head groups, keeping as many layers as the box has
room for. Every step reads every expert it does not keep, so on a box
that keeps none a step reads ~930 GB. No expert cache or router
prediction can cut that: a step routes thousands of rows to 8 of each
head's 256 experts, so every expert is used every step.

The groups are read through a READ-AHEAD RING: unit q (a group of heads
of a layer) into slot q mod K once unit q - K has run, two reads on the
drive at a time, in order, each group's tensors read at once. On an M5
Ultra at 540p the step is the GPU's, not the drive's (the drive busy
~250 s of a 466 s step), so the ring's depth barely moves it.
`VPIPE_MAGI2_STREAM_SLOTS` pins the depth, `VPIPE_MAGI2_SERIAL_READS=1`
reads a group's tensors in turn (the A/B).

The release is CFG-distilled to 16 steps, and the family runs 16 unless
the model config's `steps` or the stage's own `steps` says otherwise.

On the M5 the routed experts run on the matrix cores
(`VPIPE_MAGI2_NO_NAX_MOE=1` the simdgroup kernel). MEASURED, M5 Ultra,
540p (37,800 video rows), one step with 4 layers held: routed experts
226 -> 104 s, the step 465 -> 366 s; attention (174 s, 48%) is now the
largest part.

## int8, SageAttention and int8 experts (M5)

`generate-video`'s `i8_gemm` / `i8_gemm_tier` and `sage_attn` /
`sage_pv8` reach this DiT as they reach the preview's: the block
projections at the tier, the attention (sinks, GQA 64 / 8) through
SageAttention. On the lossy tiers (`fast`, `token`, `token_plain`) the
ROUTED EXPERTS run in INT8 too: int8 x int8 on the matrix cores over the
int8 ConvRot layout below -- a pack's codes as stored, a bf16
checkpoint's converted on the GPU with the pack writer's arithmetic
(held layers at load, a streamed head group as it is read), so a bf16
checkpoint and its pack give the same bits. A held layer costs half its
bf16 bytes, so the box keeps twice as many (`VPIPE_MAGI2_I8_EXPERTS=0`
the A/B).

Distance from fp32 on the release's weights, as a multiple of the
reference's own bf16 distance (video): accurate 2.3-2.8x, fast
3.3-3.7x, token 4.6-5.3x, Sage 1.3x, Sage + int8 P*V 1.3x; the int8
experts with the fast tier 3.1-3.4x.

The int8 experts run as two grouped GEMMs (gate|up with the SwiGLU, then
down), each threadgroup up to 128 sorted rows of one expert, every lane
loading its operands straight from device memory a 16-byte row at a time
-- the token tier's operand path. h is turned and quantized in gate|up's
epilogue (a 256-column group a threadgroup, staged in threadgroup memory,
the Hadamard on lane shuffles), so only its int8 codes reach memory; the
MoE runs over 2 GB chunks so an expert's rows fill those items.
`VPIPE_MAGI2_OM_H_PASS=1` quantizes h in a pass of its own (h written in
half first: ~4 GB more scratch at that chunk), `VPIPE_MAGI2_OM_FUSED=1`
is the earlier one-kernel form (1.8x slower).

MEASURED, M5 Ultra, 896x512x250 frames, one step through the graph,
the release's bf16 checkpoint: bf16 336 s (3 MoE layers held, 68
TFLOP/s); token + Sage + int8 P*V + int8 experts 163 s (8 held, 141
TFLOP/s), ~44 min for the release's 16 steps. A streamed layer costs
~0.4 s more than a held one there: its group converted to int8 as it is
read (the int8 pack reads its codes as stored). With every layer
resident (a bench of 1 dense and 3 MoE release layers, scaled) a forward
is ~151 s: attention 167 TOP/s (58%), gate|up with h's quantizer 0.56
s a layer (109 TOP/s counting gate|up alone), down 122, the token
projections 164-171
(`VPIPE_MAGI2_DIT_PROFILE=1` prints each; `VPIPE_MAGI2_LAYER_TIMES=1`
each layer's time and its read wait).

### Which rows and projections take int8

- **The prompt's and the soundtrack's rows stay 16-bit.**
  `generate-video`'s `i8_gemm_all_rows` (default off) says otherwise. A
  clip's few hundred audio and text rows (the special token's too) run
  their block projections in 16 bits beside the video's hundred thousand
  in int8, as `sage_pv8_all_rows` keeps them off the int8 P*V. On a tier
  that holds the int8 layout (fast, token, token_plain) their weight is
  that layout widened back to bf16, into one scratch made at load at the
  widest held projection (384 MB on the release, booked in the plan). The
  routed experts take every row in int8 either way. On the release's
  weights, a bench of 1 dense and 3 MoE layers at 896x512x250 shows the
  audio's distance from the bf16 forward at 0.0087 against 0.0132 with
  every row in int8. The video's is unchanged (0.0100), and the time
  is the same within the box's noise.
- **split_linear runs dense under every tier.** Its output is what the
  router picks experts from. `VPIPE_MAGI2_SPLIT_I8=1` is the A/B; the
  bench measured no clear speed difference (14.72 / 15.02 s against
  14.30 / 15.09).
- **The norms and the attention's gate are fused into the quantizer.**
  On a holding tier the attention's and the MLP's RMSNorm, and the gate
  before the output projection, are built and quantized in one pass
  (`magi2_nq_*`, `magi2_gq*`). The kernels write the codes the tier's
  quantizer would, so the result is bit-identical to the separate passes
  (`VPIPE_MAGI2_FUSE_QUANT=0` the A/B;
  magi2.base_int8_rows_split_and_fused_quantizers). The forward ties:
  14.30 / 15.09 s fused, 14.33 / 15.18 apart.
- **Held MoE layers are spread through the stack.** Of 36 MoE layers,
  4 held are layers 0, 9, 18 and 27, so each held layer gives the drive
  a layer's time to read ahead between streamed ones
  (`VPIPE_MAGI2_SPREAD_HELD=0` holds the first ones, as before).

`VPIPE_MAGI2_OM_DOWN64=1` is an experiment, off by default, and only
for a bf16 checkpoint's experts. W_down is rotated over every 64 instead
of 256, so h is quantized a scale a 64 and gate|up runs in 64-column
tiles (four times the threadgroups). gate|up gained ~8% and down lost
~3%, but the forward does not move beyond noise (14.90 / 15.17 s), and
the golden reads a touch further from fp32 (fast 3.80x against 3.73x).

## Sol-Attn and Spark-Attn

`sol_attn` (+ `sol_tau`, `sol_tau_steps`, `sol_threshold`,
`sol_dense_layers`, `sol_dense_steps`) and `spark_attn` (+ `spark_topk`,
`spark_dense_layers`, `spark_min_tokens`; its leading steps dense by
`sol_dense_steps`) reach this DiT's attention. The video rows are routed
(Sol) or reblocked and routed (Spark); the audio and text rows are always
exact, and the per-head sinks join each softmax (Spark takes them through
Sol's sink merge and a sink-aware dense pass; an older host without that
kernel refuses `spark_attn` with sinks by name). Spark reads K and V
repeated to the query heads (GQA 64 / 8), booked beside its call scratch.
SageAttention runs on the exact half of either. On a rank each runs over
its share's heads.

MEASURED, M5 Ultra, the release's bf16 checkpoint, 896x512x250 frames,
16 steps, seed 7, token + Sage int8 P*V + int8 experts, the denoise:
dense 2794 s (175 s a step), Spark top 10% 2144 s (1.30x), Sol tau 1
2111 s (1.32x). Against the dense clip Spark reads 20.5 dB PSNR-Y / SSIM
0.85 (it follows the dense walk for ~4 s, then takes another path), Sol
18.1 dB / 0.79 (more motion: a mean frame-to-frame change of 3.1 against
dense's 1.7). All three clips are clean, with no block patterns. The
gain stops near 1.3x because 28 of the 36 MoE layers' experts stream
every step, a fixed cost the attention does not touch (a 4-layer bench
with every expert held reads ~1.8x). Neither is on by default.

## Int8 ConvRot experts

`model-quantize` on the root (`format` int8_convrot, the default for
this model; `prepare-magi2-base-int8`) packs every MoE layer's
`W_gate_up` and `W_down` as ComfyUI's `int8_tensorwise` with `convrot`:
int8 codes of the weight rotated by a regular Hadamard over each 256
inputs, an f32 scale a row (`.weight_scale`), and a `.comfy_quant`
record a tensor. Everything else is copied as stored (the trunk stays
bf16) -- unless `quantize_trunk` is set: then the block projections
(attention, split / merge, the shared, modality and dense MLPs) are
packed the same way, in ComfyUI's `.weight` spelling (the community
INT8 pack's layout); routers, gates, hyper-connections, norms,
embedders and heads stay as stored. MEASURED on the release's five
golden layers (M5 Ultra): the trunk 11.3 -> 6.4 GB (the community INT8
pack's bytes to within 192), velocities 3.4x / 1.9x the reference's
bf16 distance (video / audio) against the experts-only pack's 1.0x --
the community INT8 pack's own figures, to two digits. It writes shard for shard, each output shard straight into
place, so it needs the pack's size of disk (~500 GB) and no more, and a
run stopped part way resumes after the last whole shard. The output is
a `magi2-base` root; give it to the graphs as `hf_dir` (its parts are
found beside the release as before).

The pack halves what a step reads and what a held layer costs (12.3 GB
a layer). Off the lossy int8 tiers each head group is widened to bf16 on
the GPU into a staging set (~3 GB) as it is used, and the bf16 expert
kernels run on it, so the pack computes exactly what a bf16 checkpoint
of its dequantized weights computes; on them the int8 experts read the
codes directly. Against the reference's fp32 on the small golden, the
pack's velocities are 1.3-1.5x the reference's own bf16 distance.

## Community packs

mesmertech publishes the release converted to four of ComfyUI's
quantized forms, trunk and experts alike (each a Derivative Model under
the same licence, its `LICENSE` and `NOTICE` inside). vpipe reads them as
stored -- each projection widened to bf16 per call, each expert head
group widened into the staging set as it is used -- so a pack computes
what a bf16 checkpoint of its dequantized weights computes:

| pack | form | size |
|---|---|---|
| `mesmertech/MAGI-2-INT8-ConvRot` | `int8_tensorwise` + ConvRot 256, an f32 scale a row | 486 GB |
| `mesmertech/MAGI-2-INT4-ConvRot` | `convrot_w4a4`: signed 4-bit codes, an f32 scale a row, ConvRot 256 | 245 GB |
| `mesmertech/MAGI-2-W4A8-ConvRot` | `asym_w4a8_int8`: 4-bit codebook indices, an E4M3 scale a 16 inputs, a row's scale, ConvRot 256 | 275 GB |
| `mesmertech/MAGI-2-NVFP4` | `nvfp4`: E2M1 codes, E4M3 block scales a 16 (cuBLAS's tiles), an expert's f32 scale | 272 GB |

The routers, gates, norms, hyper-connections and embedders stay f32 as
in the release. Give the pack's directory to the graphs as `hf_dir`
(`prepare-magi2-base-pack-*` fetch it with the other parts).

On an M5's lossy int8 tiers every pack's experts run on the int8 expert
kernels: INT8's codes as stored; INT4's and W4A8's 4-bit codes turned
into the int8 codes they stand for (exact -- that is their arithmetic)
as each head group is used, their row scales beside them; NVFP4's
widened to bf16 and quantized as a bf16 checkpoint's are. `tensor_parallel`
splits a pack as it splits the release: a rank widens and cuts the
trunk's projections to its share and reads its MoE heads' run of each
part (W4A8's codebook whole).

MEASURED (the M5 Ultra; the golden's five release layers range-fetched
from each pack, fp32's routes forced), velocity rel-L2 from the
reference's fp32, against its own bf16's 0.006 / 0.010 (video / audio):

| pack | video | audio | a weight's own (vs the release) |
|---|---|---|---|
| INT8 ConvRot | 0.019-0.021 | 0.018-0.025 | -- |
| W4A8 ConvRot | 0.125-0.156 | 0.105-0.182 | 0.073 |
| NVFP4 | 0.165-0.200 | 0.148-0.214 | 0.095 |
| INT4 ConvRot | 0.278-0.346 | 0.303-0.440 | 0.13-0.16 |

Each is 2-2.7x its weights' own error, so this is the packs'
quantization (the trunk's included), not their reading: on the small
golden every form computes its dequantized weights' velocity to the
bit. Judge a 4-bit pack's clips by eye; not yet run end to end. At the
token tier with Sage's int8 P*V the 4-bit packs read within 3% of the
figures above (INT8 ~1.8x them: the int8 tier's own rounding); split
evenly across two ranks the ranks agree to the bit, within 5% of
unsplit.

## A DiT of your own

`magi2-model-config`'s `dit_dir` (or generate-video's `dit_dir`, folded
into the model config where it names none; feature `magi2-dit-dir/1`)
gives the DiT apart from the root: a single `.safetensors`, a folder of
shards (an index, or shards alone) or a models-DB name. The root still
says it is MAGI-2 and supplies the soundtrack's statistics
(`audio_latent_stats.safetensors`) and the parts beside it; the DiT's
shapes are read off its tensors, and a `config.json` beside the given
DiT, if any, sets what the tensors do not say (the routing's top-k and
scale, the data proxy's rates; absent, the release's values). The plan
claims the DiT under its own path; `tensor_parallel` takes its widths,
and `checkpoint_id` its identity, from the given weights (a ComfyUI save
of the same weights has the same identity).

The root can be MAGI-2's **frame** (feature `magi2-frame/1`): the
release's `README.md`, `LICENSE`, `NOTICE`, `model.safetensors.index.json`
and `audio_latent_stats.safetensors` and no shards -- the catalogue's
`sand-ai/MAGI-2-frame` (`prepare-magi2-base-frame`), fetched into the
release's folder. No DiT config is needed. A frame with no `dit_dir` is
refused at load by name, and so is a `dit_dir` that is not MAGI-2's base
DiT (or is the preview's). Name `dit_dir` where the plan sees it -- on generate-video, or on a
`magi2-model-config` with no trigger wired: a `dit_dir` that first comes
on a triggered config beat is booked only once the DiT loads (the stage
warns).

What a given DiT may be (feature `magi2-comfy-forms/1`):
- the release's names, or ComfyUI's save -- every name under
  `model.diffusion_model.` (or `diffusion_model.`), one file or shards;
- bf16, or the trunk's projections and the expert stacks in ComfyUI's
  `int8_tensorwise` (ConvRot, or PLAIN -- W8A8, an f32 scale a row),
  `convrot_w4a4`, `asym_w4a8_int8` (ConvRot or not) or `nvfp4`, or NVFP4
  in ModelOpt's spelling (no record: the low nibble first, the E4M3
  block scales row by row, `weight_scale_2` an expert or one for the
  stack);
- anything else -- `w6a8_int8`, an AWQ `pre_quant_scale`, a
  `weight_correction`, layouts of their own (GPTQ-style `qweight`,
  `part_N` with `scales_swizzled`, QTIP / E8P codebooks) -- is refused at
  load by name.

Every form computes, on the small golden, its dequantized weights'
velocity to the bit, held, streamed and a head group at a time, holding
what the plan books (to 48 bytes); plain int8 experts are widened from
their codes (the M5's int8 expert kernels take ConvRot codes only, so a
plain pack's experts run widened there too).

## Split across two Macs

`generate-video`'s `tensor_parallel` splits this DiT as it splits the
preview's (see "Split across two Macs" above): a rank holds its query
heads (whole kv groups) and its MoE heads (of 16) with all 256 experts
each, the dense MLPs at the same share, and exchanges two partial sums a
layer. Its experts stream as the whole model's do -- by head group, each
group one contiguous read -- so a rank of an even split reads half the
experts a step. On the lossy int8 tiers a rank runs its experts in int8
as the whole model does. The plan books each rank at its share (its
trunk, held layers and ring).

## Not yet

A refine end to end with the release's refiner; a reference-to-video
clip end to end with the release's whole DiT.
