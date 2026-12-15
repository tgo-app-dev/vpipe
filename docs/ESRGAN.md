# 4x image upscaling with ESRGAN

**ESRGAN** upscales a picture by the factor baked into its checkpoint.
[Kim2091/UltraSharp](https://huggingface.co/Kim2091/UltraSharp) is the
first one vpipe runs: a classic RRDB network (23 blocks, 64 features,
32 growth channels) that makes each side **exactly four times** longer.
The same stage loads any other checkpoint of that nearest-neighbour
layout, old-arch keys (`model.1.sub.*`) or the basicsr names
(`body.*.rdb*.conv*`).

It is a picture-in, picture-out network. There is no prompt, no noise
and no seed: the same picture always gives the same output. The weights
are published under **CC-BY-NC-SA-4.0** (non-commercial, share-alike).

vpipe runs it on-device through its **metal-compute** backend, in the
**`esrgan-upscale`** stage. No Python is involved; the checkpoint is
read as data.

A checkpoint whose upsampler is a pixel-shuffle (an up-convolution whose
output channels are four times the feature width) is a different network
and is refused by name.

## What you need

| | |
|---|---|
| **Machine** | Apple Silicon Mac (M-series). |
| **Memory** | **About 34 MB of weights** in f16 (about twice that on a GPU with matrix cores, which keeps a second layout of the 3×3s). Working memory is one tile plus the picture being assembled: 28 bytes an output pixel. A 1024 px input (4096 px output) is about 0.5 GB of that canvas. A picture whose canvas is more than the memory left is dropped with a warning that names the input size that would fit; shrink it first with image-resample. |
| **Disk** | **67 MB** for UltraSharp. |
| **Account** | None. The repository is public. The license is non-commercial. |

## The pipelines

| Graph | What it does |
|---|---|
| `prepare-esrgan` | Downloads UltraSharp. |
| `esrgan-upscale` | `load-image` → `esrgan-upscale` (×4) → `save-image`, with `compare-image` showing the input beside the result. |

## Step 1 — get the model

Run `prepare-esrgan`. It fetches `Kim2091/UltraSharp` into the models
folder and registers it under that name. The file is
`4x-UltraSharp.safetensors`.

## Step 2 — run it

Open `esrgan-upscale`, point `load-image` at your picture and run the
graph. Or from the shell:

```sh
vpipe --launch docs/pipelines/esrgan-upscale.vpipeline \
      --stage-cfg load-image::url=low-resolution.jpg \
      --stage-cfg esrgan::hf_dir=Kim2091/UltraSharp \
      --stage-cfg save-image::path=upscaled.png
```

`hf_dir` may be the catalogue key, the directory, or the safetensors
file itself.

## Settings

On `esrgan-upscale`:

| key | what it does |
|---|---|
| `hf_dir` | The checkpoint. Required. |
| `tile` | Input pixels on a side of one window, 8 to 1024. Default 128. A larger picture is cut into windows. |
| `overlap` | Input pixels a window shares with its neighbours, blended linearly in the output. Default 16, and less than half the tile. |
| `output_dtype` | `auto` (default): u8 out for u8 in, f32 for f16 or f32. Or `u8` or `f32`. The emitted picture is clamped to [0, 1]; u8 is rounded to the nearest level. |
| `i8_gemm` | Off by default. On a GPU with matrix cores, a stride-1 3×3 that fits the int8 hardware convolution runs there. One that does not, and whose contraction the tier accepts, stays an int8 GEMM. Elsewhere the convs stay f16. Lossy. |
| `i8_gemm_tier` | `accurate` (default), `fast`, `token` or `token_plain`. These choose the GEMM a conv falls back to. The int8 hardware convolution does not use them. |
| `sage_attn`, `sage_pv8` | Accepted, and ignored. An RRDB has no attention, so there is no QK or P×V product for them to quantize. |
| `autotune` | Whether the int8 accurate tier's split-K tuner measures. Default true. `false` repeats bit for bit. |

A picture is reported as it goes ("esrgan upscale", a window at a time),
and a stop is taken between windows.

The scale is the checkpoint's, not a setting. UltraSharp is ×4.

On a GPU with matrix cores, a 3×3 whose input and output channels are
both multiples of 32 uses the hardware convolution. The first convolution
(3 input channels), the last (3 output channels) and the nearest
upsamplers stay on the gather convolution. `VPIPE_ESRGAN_NO_HWCONV`
forces the gather path.

With `i8_gemm` on, a stride-1 3×3 whose output channels are a multiple of
16, whose input channels are a multiple of 4, and whose height and width
are multiples of 8 uses the int8 hardware convolution instead. It keeps
one scale per input channel, folded into the weight, then one scale per
output channel. Leaky ReLU is a following pass. A window whose side is
not a multiple of 8, and the first, last and nearest convolutions, stay
on the path above. `VPIPE_ESRGAN_NO_HWCONV` keeps the int8 op off too.
