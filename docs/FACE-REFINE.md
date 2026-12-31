# Face refine: a face followed, refined and put back

A clip's subject is followed through it, cropped onto a square canvas,
refined there by MiniMax-H3 (a low-noise pass over the crops), and the
refined face is composited back into the original frames. This is
ComfyUI-H3-FaceRefine's chain (Carasibana, MIT, 1.1.3) on vpipe's
stages, with one difference by design: the face comes from the POSE
RECORD (RTMW's 68 face keypoints, an identity from person-reid or the
tracker) rather than a separate face detector, so a turned head keeps
its place from its head keypoints and the subject keeps its identity
across a cut.

Graph: `docs/pipelines/minimax-h3-face-refine.vpipeline`; its
`-fast-m4` twin turns on the Neural Engine tiers (SAM 3's ViT and the
DiT: `ane_ffn`, `ane_qkv`), its `-fast-m5` twin the int8 `token` tier
(SAM 3's ViT and the DiT) and SAM 3's SageAttention with its int8 P*V.

```
load-video -> video-to-rgb -> temporal-resample (24 fps)
   |-> yolo-detection -> byte-track -> pose-estimate (RTMW) --.
   |-> shot-detect ------------------------------------------+-> face-track
   |                                                         |    | crops -> temporal-stack -> vae-encode -.
   |                                                         |    | crops -> segment (SAM 3) -> masks --> face-stitch
   |                                                         |    | strength ------------------------------+-> generate-video (refine)
   |                                                         |    ` transform -.                         |       |
   |   load-audio -> audio-to-pcm (32 kHz) -> audio-vae-encode ----------------)-------------------------'       v
   |                                                                           |                           vae-decode
   `---------------------------------------------------------------------------+-> face-stitch <--------------'
                                                                                     |
                                                                    rgb-to-video -> save-video (+ the clip's sound)
```

## The stages

**face-track** (`stages/vision/face-track-stage.h`, geometry in
`face-track.h`). Frames, a `vpipe.pose/1` record a frame and, optionally,
shot-detect's beats in. The frames are held until the clip ends: the
trajectory is smoothed over whole shots and the canvas is sized from the
clip.

- The face box: the 68 face keypoints' width, and from the brows to the
  chin raised by 35% over the forehead (where a face detector's box would
  sit, which `crop_factor`'s default assumes). Under 20 face keypoints
  scored, or no brow or chin: no face, and the head (nose, eyes, ears)
  stands in for its position. Any layout converts to COCO-WholeBody by
  name, so Sapiens' Goliath records work too.
- A FACE DETECTOR as the fallback (`face_detector`): the operating
  system's own (Apple Vision's face-rectangle request -- no model to
  fetch). `auto` (default) runs it on the frames where the pose record
  locates no face, and on every frame when no poses are wired; `always`
  takes its boxes on every frame; `off`. A detected box joins the pose
  person whose head point lies in it (grown by half), else stands as a
  face of its own, followed by the continuity rule. Its box is a
  detector's (brows to chin), what `crop_factor` assumes.
- The subject: `person_id` (person-reid's, else the tracker's track_id);
  unset, the one whose face is largest over the clip; with no identities
  in the records, the reference's continuity rule within each shot.
- Per shot: gaps interpolated, the centre smoothed over `smooth_window`
  (21) and the size over `size_smooth_window` (51), Gaussian.
- The crop: height face x `crop_factor`, at the canvas's aspect, fitted
  in the frame, a float box sampled bilinearly (torch's grid_sample).
  Canvas `manual` (`canvas_width` x `canvas_height`), `auto` (the largest
  crop rounded up to 32, 512..1344) or `auto_capped_768`.
- The face's place in the crop (`face_rect`, the paste mask's rect and
  the SAM prompt) is where the smoothed face is. The reference centres it
  always, which is wrong where the crop box was clamped at the frame's
  edge (a face near the top: its rect fell below the face); off the edges
  the two are the same.
- Out: the crops (oport0; each sideband carries `frame` and `objects`, the
  face's box and centre as a SAM 3 prompt), one `vpipe.face-crop/1`
  transform record (oport1) and the per-frame `strength` (oport2).

**The strength** (the reference's H3PerFrameDenoise). A distant face has
no detail worth keeping and wants a strong pass; a near one has real
detail and wants a gentle one. Strength = `strength_small_face` (1) at
faces of `face_px_small` (30 px) or less, `strength_large_face` (0.35) at
`face_px_large` (120 px) or more, a ramp between (`strength_gamma`),
smoothed over `strength_smooth` (9) frames per shot, 0 in an absent shot.

**generate-video, refining.** The crops' latent on `init_latent` (iport
11) makes the clip a REFINE: re-noised to the first of its sigmas and
denoised from there. The graph names ComfyUI's schedule for the
reference workflow's BasicScheduler (8 steps at denoise 0.4, shift 12:
sigmas 0.889 .. 0) on minimax-h3-model-config's `sigmas`.

- `frame_strength` (iport 21, f32 [F], one a pixel frame) resampled to
  the latent frames: before each forward a frame's rows become
  `m x + (1 - m) ((1 - sigma) clean + sigma noise)`, and its velocity is
  blended as its clean estimate is (`x0' = m x0 + (1 - m) clean`). That
  is ComfyUI's noise_mask along time with the two patches the reference
  applies (the mask kept out of the timesteps, the held part re-noised to
  the step's sigma). A frame at 0 comes back as it went in. Euler or
  er_sde steps.
- The sampler: the reference workflow's `er_sde` (ComfyUI's ER-SDE-
  Solver-3, now a sampler any family stepping through the shared sampler
  can take, and MiniMax-H3) on diffusion-sampler-select, wired to the
  refine's sampler port.
- `soundtrack_latent` (iport 19): the clip's own sound, held clean in the
  refine's audio rows in place of its silence, so the refined mouth
  follows the speech (the reference's NativeAudioLock).

**SAM 3 face masks** (the reference's H3FaceMaskSAM, ImpactPack's bbox +
SAM path): `segment` with SAM 3 in `track: pictures` reads each crop's
sideband `objects` (the face's box and centre point) and segments that
face on the INPUT crops -- masking the refined result instead would let
the original face poke out where the refine pulled it in. face-stitch's
`masks` port takes them: binarized at 0.5, an empty one the face rect,
averaged over `mask_smooth` (5) frames (a per-frame segmentation wobbles
and its edge shimmers), then grown by `mask_dilation` and feathered, in
place of `paste_region`.

**face-stitch** (`stages/vision/face-stitch-stage.h`, compositing in
`face-stitch.h`). The original frames are read to their end first and
held: the refined crops cannot arrive before face-track has seen the
whole clip, and one decoder usually feeds both stages. Then the transform
and the refined crops, in order:

- The paste mask in canvas pixels: the face's box (`face_only`), its
  ellipse (`face_ellipse`) or the whole crop with cosine edges
  (`full_crop`), grown by `mask_dilation` and blurred by `feather` --
  given in SOURCE pixels, so the blend is the same width in the frame
  however far the face is.
- Warped back by the crop's inverse affine (bilinear, zeros outside:
  nothing outside the crop moves), colour matched under the mask
  (`colour_match`), blended at `blend` x the frame's weight (`fade_out`:
  face-track's smoothed weights; `skip`; `composite_anyway`).

## Differences from the reference

- The face from pose keypoints, with the OS's face detector as the
  fallback, not a YOLO face detector; no identity embedding model
  (person-reid's identity, or the tracker's).
- `face_rect` where the face is in a clamped crop (see above).
- The stitch's feather magnification is each frame's own; the reference
  takes one for a chunk of up to 32 frames (its middle frame's).

## Verified

`face_track.*` (tests/unit-tests/face-track.cc):

- Against `tools/dump_face_track_golden.py` (a restatement of
  H3FaceTrackCrop / H3FaceStitch / H3PerFrameDenoise, torch's
  affine_grid + grid_sample; `VPIPE_FACE_TRACK_GOLDEN`): boxes, face
  rects, kept frames, shots and weights to 1e-12, crops 3.7e-6 of a level
  (float sampling), strength 4e-15, the stitch 7.6e-6 over rect /
  ellipse / full crop, four clips (cuts, an absent shot, a short clip).
  Mutations -- a symmetric pad in place of reflect, the half-pixel offset
  dropped -- fail it.
- The stages in a pipeline: face-track == the library bit for bit
  (padded-row frames too), face-stitch == the library's composite of a
  stand-in refine bit for bit over 300 frames from one source feeding
  both (no deadlock), nothing outside the crops changed, both bookings
  released.

`minimax_h3_pins.a_per_frame_strength_holds_its_frames` (the synthetic
DiT): a strength of 1 everywhere is the plain refine bit for bit, frames
at 0 come back 1.9e-8 from their clean latent, at 0.5 between; a
re-noising update is refused. With the velocity blend removed the held
frames sit 0.62 from clean and it fails.

The SAM mask path (`face_track.stitch_matches_the_reference`'s `sam`
arm): the restated H3FaceMaskSAM post-processing + H3FaceStitch's mask
path on synthetic masks with every third empty, 1e-5 of a level;
`face_track.the_stitch_stage_pastes_through_masks`: the stage == the
library byte for byte over 120 frames with a stand-in for SAM 3 reading
the crops' prompts. The face detector: `face_track.the_face_detector_
finds_the_face` (VPIPE_FACE_DETECT_GOLDEN: three frames of a clip, one
face each where RTMW's keypoints put it). The edge rule: a golden case
with the face near the top (the reference's centred rect 111 px off).
er_sde: `er_sde.steps_as_comfyui` (ComfyUI's own sample_er_sde on a toy
model, 4-6e-8; tools in the test's header) and an arm of the strength
test (held frames land on their clean latent).

## Memory

face-track books `face-track:<id>` (every frame held at 3 B a pixel, one
crop, the plan; planned at 241 frames of 1080p, revised as frames come,
released at the end); face-stitch books `face-stitch:<id>` likewise plus
one frame and one crop in floats, and with masks the window of masks
and the crops waiting on it. A refine with a per-frame strength holds two
more copies of the generated rows (the clean latent and its noise) on the
host, booked in generate-video's preflight; er_sde's history (two states
a modality and the x0 it is handed) is booked by denoise_host_bytes.
The face detector books its frame copy and a fixed 20 MB for what Apple
Vision holds itself: about 13 MB from its first call (its model, which
the OS keeps for the process once loaded, so it outlives the stage) and
about 2 MB a call, the same at 720p and 4K.
