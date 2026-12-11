# Edge detection

The **`edge-detect`** stage finds the edges in a picture and emits one edge
map per picture: 255 on an edge, 0 elsewhere. Typical uses are a control
picture for edge-conditioned generation (a ControlNet "canny" input) and
analysis.

`method` chooses the algorithm. The stage is written to take more methods
later. Today there is one:

- **`canny`**: John Canny's detector, run on the GPU as four Metal
  kernels. Its output is **byte-identical to OpenCV's `cv2.Canny`**, which
  is the implementation ControlNet's canny annotator and most tools
  call. There is no model to download.

## What you need

| | |
|---|---|
| **Machine** | Apple Silicon Mac (M-series). |
| **Memory** | **About 18 bytes a pixel** for a u8 colour picture and three output planes: 12 on the GPU (the picture, the edge map, the union-find's labels, the output) and the stage's own copies in and out. That is 37 MB at 1080p, 150 MB at 4K and 724 MiB for a 42-megapixel photo. It is booked per picture and released when the stream ends. A picture too large for what the machine has left is dropped with a warning that names a `max_pixels` that would fit (shrink it first with `image-resample`), and the stream goes on. |
| **Model** | None. |

## A picture's edges

[`docs/pipelines/canny-edges.vpipeline`](pipelines/canny-edges.vpipeline)
reads `photo.jpg`, finds its edges, shows the photo and its edges side by
side, and writes `canny-edges.png`:

```
load-image -> edge-detect -> save-image
                          -> compare-image
```

```sh
vpipe --launch docs/pipelines/canny-edges.vpipeline
```

The stage reads planar pictures `[C, H, W]` (C = 1, 3 or 4; alpha is
ignored) or `[H, W]`, as u8, f16, or f32 in [0, 1], so it can sit after any
stage that produces pictures. Video frames work the same way: put it
between `video-to-rgb` and `rgb-to-video`. The picture's sideband (fps,
frame index, EXIF, ...) is carried to the edge map.

## Settings

| key | default | |
|---|---|---|
| `method` | `canny` | The algorithm. |
| `low_threshold` | 100 | A pixel whose gradient magnitude is above this is an edge if it connects to a strong one (`threshold1`). |
| `high_threshold` | 200 | A pixel above this is a strong edge (`threshold2`). If `low_threshold` is larger, the two are swapped, as OpenCV does. |
| `aperture` | 3 | Sobel size, 3 or 5. A 5 × 5 Sobel gives magnitudes roughly 4–8 times larger, so it needs higher thresholds. |
| `l2_gradient` | false | Magnitude `sqrt(dx² + dy²)` instead of `|dx| + |dy|` (`L2gradient`). |
| `channels` | `color` | `color`: at each pixel, use the channel with the largest gradient. This is what `cv2.Canny` does with a colour picture and what ControlNet's annotator feeds it. `luma`: use brightness only, which loses edges between colours of equal brightness. |
| `output_channels` | 3 | 3 planes (a picture for a ControlNet or a video writer) or 1. A 1-plane `[H, W]` input with 1 output plane gives `[H, W]`. |
| `invert` | false | Black edges on white instead of white on black. |

The thresholds are on OpenCV's scale. With L1 magnitude and a 3 × 3
aperture, a step of one grey level across a pixel scores 4. ControlNet's
examples use 100 / 200, and lower values (50 / 100) find more texture.

## How exact it is

The output is the same bytes `cv2.Canny` produces for the same picture
and settings. The test (`edge_detect.canny_matches_opencv`) checks this on
72 cases: a 2160 × 3840 photo, a 300 × 400 photo, noise, a synthetic
pattern, a single row and a 2 × 3 picture, each at six threshold,
aperture and magnitude settings, in colour and in luma. Every case has 0
bytes off. A second test restates the algorithm on the CPU and checks 154
more cases, including a spiral whose weak edge reaches its single strong
pixel only after winding across the whole picture.

The steps follow OpenCV's scalar path:

- Sobel derivatives with replicated borders.
- Thresholds floored, and for L2 clamped to 32767 and squared.
- Non-maximum suppression with OpenCV's tan 22.5° constant and its
  asymmetric `>` / `>=` tests.
- 8-connected hysteresis.

**Luma.** `channels: luma` uses OpenCV's documented grey formula,
`(4899 R + 9617 G + 1868 B + 8192) >> 14`. On Apple Silicon, recent OpenCV
builds route `cvtColor(RGB2GRAY)` through KleidiCV, which rounds with
15-bit coefficients and differs by one grey level on about 0.4% of pixels.
To reproduce that build exactly, convert to grey first and pass a
one-channel picture.

## Speed

Each picture runs four kernels: Sobel + non-maximum suppression on 16 × 16
tiles, then hysteresis as a union-find over the edge pixels (merge, mark
the strong sets, output). The dispatch count is fixed: hysteresis costs
the same however long an edge chain is.

Measured on an M4 Pro, warm, upload and download included:

| picture | time |
|---|---|
| 2160 × 3840 photo, colour | 5.5–5.8 ms |
| 5304 × 7952 photo (42 MP), colour, through the stage | 44 ms |

OpenCV 5.1's `cv2.Canny` takes 3.5–5.5 ms on the same 4K colour photo
using all 14 CPU cores. The GPU version leaves the CPU free for the rest
of the pipeline.

Integer work is not counted by the FLOP meter.
