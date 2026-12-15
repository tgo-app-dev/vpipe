# MOSS-SoundEffect v2 on Apple Silicon

**MOSS-SoundEffect v2** turns a short description into a sound effect: one
caption in, a 48 kHz mono clip out, up to 30 seconds. The weights are
[OpenMOSS-Team/MOSS-SoundEffect-v2.0](https://huggingface.co/OpenMOSS-Team/MOSS-SoundEffect-v2.0)
(Apache-2.0). It is three pieces in one repository:

- a **Qwen3-1.7B** text encoder;
- a **1.3B flow-matching audio DiT** that writes a continuous 128-wide latent;
- a **DAC** decoder that turns that latent into audio.

vpipe runs them through **generate-audio** and **audio-vae-decode**, both
pointed at the same directory. The text-to-speech stage is a different
family (discrete codec tokens) and does not load this checkpoint.

The DiT always denoises a full 30 second latent (1500 frames, 50 per
second). The decoder then keeps the length you asked for. `max_seconds`
is that length: 10 when you leave it at 0, and never more than 30. The
caption the encoder sees has ` duration: 10.0s` appended (one decimal).
Whitespace is collapsed. HTML unescape is not applied.

Guidance defaults to 4 and the sampler to 100 Euler steps. Set `cfg_scale`
below 0, or `ode_steps` to 0, to keep those. A prompt beat may carry
`style` (also `caption`, `description` or `tags`), `duration` or
`seconds`, `negative_prompt`, `seed`, `cfg_scale` and `ode_steps`. A bare
string prompt is the caption.

generate-audio reports a denoise the way generate-image and
generate-video do. The count is the DiT's own tally. The rate is that
count over the forwards, and again over the whole loop. The same line
says what the process-wide meter credited to the GPU over that loop.
audio-vae-decode reports the DAC decode's counted TFLOPs, the TFLOP/s
over the decode, and the GPU credit for that call.

On an M5 the DiT's block projections can run as int8
(`i8_gemm`, `i8_gemm_tier` of `accurate`, `fast`, `token` or
`token_plain`) and its GEMMs and attention on the matrix cores. A normal
caption is under 512 tokens, which is below the accurate int8 floor, so
that tier does not engage inside the text encoder. The decoder has no
int8 path; the stage says so once if you turn the flag on. `accurate`
needs the full 1500-frame latent before it engages. `fast` and `token`
also run on shorter clips.

An example graph is
[docs/pipelines/moss-soundeffect-m5.vpipeline](pipelines/moss-soundeffect-m5.vpipeline).
