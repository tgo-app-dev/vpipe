# Shot detection: `shot-detect`

`shot-detect` reads a clip frame by frame and emits one beat per SHOT:
where it begins and ends, how it began (a cut, a dissolve, a fade, a wipe,
a whip pan), and how the camera moved in it. It runs no model: each frame
is reduced to a small signature and a small grey picture on the CPU, a
few milliseconds a frame.

Graphs: `docs/pipelines/shot-detect-video.vpipeline` (frames only) and
`shot-detect-people.vpipeline` (with detection, tracking and person
re-identification beside it). Feature flag: `shot-detect/1`.

## Ports

| port | what |
|---|---|
| iport0 `frames` | planar u8 RGB `[3, H, W]`, every frame, sideband `pts_us` (else frame n is at n / 24 s); padded rows are read where they lie |
| iport1 `people` | optional, one record a frame in step with the frames: yolo-detection's, byte-track's, person-reid's or a `vpipe.pose/1` record |
| oport0 `shots` | a FlexData beat a shot, and `{kind: progress, end}` every 48 frames |

A shot's beat:

```
{kind: "shot", index, start, end,           // seconds
 first_frame, frames,
 transition: "start" | "cut" | "dissolve" | "fade" | "wipe" | "whip",
 transition_frames, strength,
 camera: {words, pan, tilt, zoom, roll, shake, local, parallax, measured},
 phases: [{start, end, words}],              // two or more, else empty
 people: [{id, frames, share, at, box, cover, views: [{at, box}]}]}
```

`camera.words` tells the moves in a planner's words: "pan right" or
"truck right" (parallax tells a camera turning from one moving through the
scene), "tilt up" / "pedestal up", "zoom in" / "dolly in", "roll left",
"handheld", "static". `people` lists person-reid's identities seen in at
least 15% of the shot's own frames.

A beat follows its shot's end by up to ~72 frames: a boundary is only
certain once the frames after it say it was not a flash or a transition
still under way. Offline that costs nothing; live it is ~3 s at 24 fps.

## Keys

| key | default | |
|---|---|---|
| `cut_threshold` | 0.08 | a cut's step between two frames at least (0..1) |
| `min_shot_frames` | 5 | frames between two boundaries at least |
| `flow_width` | 160 | the optical flow's frame width (pixels) |
| `area_x0` / `area_y0` / `area_x1` / `area_y1` | 0 / 0 / 1 / 1 | the picture's area in shares of the frame: a film's letterbox bars left out |

## How

- **Boundaries** (`stages/vision/shot-detect.h`). A frame's signature is a
  64-bin colour histogram and a 16 x 9 brightness grid
  (`scene-cut.h`); a step is their mean distance. A cut is a step at
  least `cut_threshold` AND 4x the median step of the shot so far. A step
  that only brightens or darkens is no cut, nor a picture that comes back
  within 3 frames (a camera flash), nor a step that does not settle (a
  dissolve beginning). Dissolves are found in windows of 6-48 frames whose
  middle is a blend of their ends with the camera still; fades through
  black or white, wipes, and whip pans (a burst of blurred frames) too.
- **Camera** (`camera-motion.h`). Pyramidal Lucas-Kanade flow on a
  `flow_width` grey frame, a forward-backward check, a similarity fit
  (pan / tilt / zoom / roll) by RANSAC and Huber reweighting, with every
  box from `people` left out of the fit. A camera HELD (people crossing
  close in front of it) is told by matching the frame against one half a
  second back.

`VPIPE_SHOT_TRACE=1` logs every frame's measurements.

## Memory

The stage holds the open shot's history (a frame's time, camera motion
and boxes: ~150 bytes, and ~50 a box), let go at each boundary, so a
stream holds one shot and the detector's look-ahead rather than the clip;
the frame packed or cut to its area; ~15 small grey frames. It books it as
`shot-detect:<id>`: a 1920 x 1080 clip and a two-minute shot at launch,
revised at the first frame and whenever the open shot outgrows the
booking (doubling), and released at the end of the stream -- ~3 MB at
1080p. The frame rate it reads off the clip (the median step between
frame times) is kept as counts of each step, not recomputed from every
frame.

## Measured

Tests `shot_detect.*` (synthetic textures: every transition kind at its
frame, pan / zoom / roll / truck / handheld, masked people, a camera
held) and `shot_detect.the_stage_tells_the_detectors_shots` (the stage in
a pipeline == the detector driven by hand; padded rows, letterbox bars
with the area named and a person record each leave the shots where they
are; booked >= held; the history over 816 frames at most 172 frames,
not the clip). A 177-frame montage of three 448 x 256 clips: both cuts at
their frames, 0.49 s for the whole graph on an M4 Pro; 1416 frames, 24
shots, 3.5 s.

Not measured: accuracy on long real footage against a reference
detector.
