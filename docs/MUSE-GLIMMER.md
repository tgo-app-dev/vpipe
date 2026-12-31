# Chat, pictures and speculative decoding with Muse Glimmer 1.5 on Apple Silicon

**Muse Glimmer 1.5 30B** is a dense vision-language model from Meta
Superintelligence Labs: a 30B decoder with a 50-layer vision tower. vpipe
runs it on-device through its **metal-compute** backend from **llama.cpp
GGUFs**: the weights are read in the blocks the file stores them in, by
vpipe's own Metal kernels, with no Python and no third-party tensor runtime
in the forward pass. The vision tower comes from the `mmproj` file beside
the model, and a **DFlash 2** drafter (the `dflash-*.gguf` beside it, or in
its `dflash/` folder) decodes speculatively.

Two publishers' GGUFs are catalogued: **Unsloth**'s of the release
(`unsloth/Muse-Glimmer-1.5-30B-GGUF`), and **AtomicChat**'s of an
uncensored fine-tune of it (`AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-
GGUF`). Both carry the same vision tower and drafter.

## What makes it different

- **Three sliding layers to one global.** Of its 52 layers, three of every
  four attend a window of the last 2048 tokens with rotary positions; the
  fourth attends the whole context **with no positional encoding at all**.
- **Sandwich norms and a gated attention.** Each sublayer is normed before
  and after; the attention's output passes a sigmoid gate a head; queries
  and keys are normed a head.
- **A softcapped head.** The logits are scaled and squashed through
  `20 tanh(x / 20)`.
- **A windowed vision tower.** 50 layers over 14-pixel patches, attending
  in windows of 32×32 patches, with every fourth layer (and the last)
  attending the whole picture; 2×2 patches are merged into one token.

## What you need

| | |
|---|---|
| **Machine** | Apple Silicon Mac (M-series). |
| **Memory** | 32 GB or more for a 4-bit quant (Q8_0: 48 GB or more). The weights take 15.2–16.9 GB at 4 bits and 29.6 GB at Q8_0; the vision tower 3.7 GB; the drafter 3.0 GB (Q8_0) or 1.9 GB (Q4_K_M). A conversation's K/V adds ~54 MB per 1024 tokens. |
| **Disk** | **~23 GB** for a 4-bit quant with the tower and the drafter (Q8_0 ~37 GB). |
| **Hugging Face** | Nothing. Both repos are public and need no account or token. |
| **License** | Apache 2.0 (both). Meta's usage policy applies to the release. |

## The pipelines

Six quants are catalogued, each with the tower and the Q8_0 drafter
fetched beside it:

| Publisher | Quant | prepare graph |
|---|---|---|
| Unsloth | UD-Q4_K_XL | [`prepare-muse-glimmer-ud-q4-k-xl`](pipelines/prepare-muse-glimmer-ud-q4-k-xl.vpipeline) |
| Unsloth | UD-IQ4_XS | [`prepare-muse-glimmer-ud-iq4-xs`](pipelines/prepare-muse-glimmer-ud-iq4-xs.vpipeline) |
| Unsloth | Q8_0 | [`prepare-muse-glimmer-q8-0`](pipelines/prepare-muse-glimmer-q8-0.vpipeline) |
| AtomicChat (uncensored) | Q4_K_M | [`prepare-muse-glimmer-uncensored-q4-k-m`](pipelines/prepare-muse-glimmer-uncensored-q4-k-m.vpipeline) |
| AtomicChat (uncensored) | IQ4_XS | [`prepare-muse-glimmer-uncensored-iq4-xs`](pipelines/prepare-muse-glimmer-uncensored-iq4-xs.vpipeline) |
| AtomicChat (uncensored) | Q8_0 | [`prepare-muse-glimmer-uncensored-q8-0`](pipelines/prepare-muse-glimmer-uncensored-q8-0.vpipeline) |

Two chat graphs:
[`muse-glimmer-ud-q4-k-xl-chat`](pipelines/muse-glimmer-ud-q4-k-xl-chat.vpipeline)
and
[`muse-glimmer-uncensored-q4-k-m-chat`](pipelines/muse-glimmer-uncensored-q4-k-m-chat.vpipeline);
point `text-chat`'s `hf_dir` at another registered quant
(`unsloth/Muse-Glimmer-1.5-30B-GGUF-Q8_0`, ...) or the `.gguf` file itself
for the others.

```sh
cd ~/vpipe-work
~/src/vpipe/build/apps/vpipe/vpipe --launch prepare-muse-glimmer-ud-q4-k-xl.vpipeline
~/src/vpipe/build/apps/vpipe/vpipe --launch muse-glimmer-ud-q4-k-xl-chat.vpipeline
```

The graphs sample as the model's generation config does (temperature 1.0,
top-k 64, top-p 0.95). The [Qwen3.5 9B chat guide](QWEN35-CHAT.md)
explains the work directory, the chat graph and the web UI.

## Chatting about a picture

`media: true` on `text-input` lets a turn carry an attachment; in the web
UI the attach and drag-and-drop controls build the marker:

```
you> What is in this picture? <|__vpipe_fs_im_start__|>/path/to/fox.jpg<|__vpipe_fs_im_end__|>
```

How a picture becomes tokens: it is resized (bicubic, antialiased, as the
release's processor does) to whole **28×28-pixel cells** keeping its
aspect, one token a cell, at most **4096 tokens** — a 1024×768 photo is
36×27 = 972 tokens. `visual-qa` and `realtime-vqa` take the model
too; a live frame gets the stage's frame budget.

### Video in the tower

The tower also reads a clip the way the release's video path does:
frames taken at 2 a second (at most 600, an even count, the last one
repeated if needed), each resized with Lanczos to whole 56-pixel cells,
at most 256 tokens a pair. Each **pair** of frames goes through the
tower as one item, both frames in one patch. The pair's patch grid is
averaged 2×2 before the merge, so a pair is a quarter of a picture's
tokens: an 896×896 pair is 256 tokens. The chat stages do not send video
this way yet. A clip still goes in as separate pictures (see Limits).

Measured against an fp32 restatement of the release's video path (its
bf16 as the bar), merged rows and output, rel-L2:

| clip | pairs, tokens | M4 Pro | M5 Ultra | release bf16 |
|---|---|---|---|---|
| 3 frames at 24 tokens a pair | 2, 36 | 0.044 / 0.028 | 0.050 / 0.031 | 0.325 / 0.240 |
| 5 frames 960×544 | 3, 540 | 0.114 / 0.055 | 0.111 / 0.054 | 0.337 / 0.183 |

### How fast the tower is

The tower's GEMMs and attention are counted on the FLOP meter. M5 Ultra
(matmul2d + NAX attention), warm:

| input | tokens | time | TFLOP | TFLOP/s |
|---|---|---|---|---|
| picture 896×896 | 1024 | 217 ms | 17.6 | 81 |
| picture 1792×1792 | 4096 | 1014 ms | 86.4 | 85 |
| video, 32 frames 896×896 | 4096 | 3.29 s | 279.7 | 85 |

A clip costs ~3x a picture with the same token count: a pair runs 4x
the patches, and the 2×2 pool cuts them back down to tokens.

## Thinking

Muse Glimmer writes its reasoning as a message to itself before its answer
to the user. The chat template states a **reasoning strength**:
`text-chat`'s `reasoning_effort` low / medium / high / xhigh (8, 32, 256
and 512; xhigh by default, as the release's template). `disable_thinking`
asks for low; the model still reasons briefly. The reasoning shows in the
reply's think block and is dropped from what the stage reports as the
answer.

Tools are offered in the release's own format (`<atem:function_calls>`)
and their results go back as `tool` turns; vpipe reads the calls the model
writes.

## Speculative decoding (DFlash 2)

`text-chat`'s `mtp` (on by default) loads the DFlash 2 drafter beside the
model (or in its `dflash/` folder): a small block drafter that reads
features the model computes anyway and drafts several tokens in one pass;
the model checks them in one forward and keeps the prefix it agrees with.
**The output is the model's own**: greedy decoding gives the same tokens as
without the drafter, and sampled decoding draws each kept token from the
model's distribution with the same sampler. Name another drafter file with
`mtp_model` (or `draft_model`); set `mtp: false` to decode without it.

## Speed

Measured with UD-Q4_K_XL on an M4 Pro (64 GB, the model on an external
SSD) and an M5 Ultra (the prompt's GEMMs, the tower's and a verify's rows
on its matrix cores):

| | M4 Pro | M5 Ultra |
|---|---:|---:|
| Prefill, 2048 tokens | 134 tokens/s | 1880–1910 tokens/s |
| Prefill, 2048 tokens, `i8_prefill` (token tier) | (not offered) | 2720–2760 tokens/s |
| Decode | 14.5 tokens/s | 39.5 tokens/s (41.9 on the ALU tiles) |
| Decode, 4 conversations batched | — | 131 tokens/s (115 on the ALU tiles) |
| Decode with DFlash 2, a coding answer (block 8) | — | 106–125 tokens/s |

The decode reads about 15 GB of weights a token, so it is bound by the
memory's bandwidth. With DFlash 2 a round drafts 8 tokens and the model
checks them in one forward that costs about what one decode step does
(rows 1 to 16 cost nearly the same on the M5's matrix units); how much
the drafter gains follows how many drafts the model keeps -- 3.2 to 3.9
a round on three coding prompts (Python, C++, TypeScript).

On a GPU with matrix cores every decode step runs the verify's kernels,
drafter or not: a verify row must be a decode row, and one route means a
reply does not change at a near tie with the drafter attached or with
how many conversations share a step. One conversation decodes about 6%
slower than it would on the ALU tiles; three or more batched
conversations run 11-14% faster (M5 Ultra, 512-token coding answers).
`VPIPE_MUSE_NAX_ROWS=0` runs everything on the ALU tiles instead.

`i8_prefill` (text-chat, visual-qa, realtime-vqa; matrix-core GPUs, from
1024 prompt rows) runs the prompt's projections in int8. It is LOSSY: on
a 2622-token prompt the logits sit 0.0127 from float32 at the default
`token` tier (the reference's own bfloat16: 0.0095), 0.0074 `accurate`,
0.0092 `fast`, every decisive pick kept; `token_plain` 0.063 loses one --
the model's hidden states carry outlier channels a row's single scale
cannot hold without the rotation.

## Accuracy

The port was checked against a restatement in numpy of transformers'
`MuseGlimmerForConditionalGeneration`, run in float32 over each GGUF's own
dequantized weights, with the same reference's bfloat16 run as the bar:

| | vpipe | reference bf16 |
|---|---:|---:|
| Prefill logits, UD-Q4_K_XL (rel-L2, median) | 0.0004 | 0.0064 |
| Decode logits, UD-Q4_K_XL | 0.0003 | 0.0064 |
| Prefill / decode logits, UD-IQ4_XS | 0.0005 / 0.0004 | 0.0061 |
| Prefill / decode logits, Q8_0 | 0.0004 / 0.0004 | 0.0075 |
| Prefill / decode logits, uncensored Q4_K_M | 0.0004 / 0.0004 | 0.0062 |
| Prefill / decode logits, uncensored IQ4_XS | 0.0004 / 0.0003 | 0.0068 |
| Prefill / decode logits, uncensored Q8_0 | 0.0004 / 0.0003 | 0.0071 |
| A 2622-token prompt (past the window), prefill and decode | 0.0005 | 0.0095 |
| Vision tower, merged rows (two pictures) | 0.029–0.031 | 0.16–0.20 |
| Vision tower + adapter output | 0.024–0.026 | 0.12–0.16 |
| A turn with a picture (logits) | 0.0087 | 0.0395 |

Every decisive greedy pick agrees, on the M4 Pro and on the M5 Ultra's
matrix-core paths alike. The picture's resize matches
torchvision's byte for byte, and the chat template renders the release's
`chat_template.jinja` token for token (plain, effort, picture, tools,
history and tool-result turns) on both publishers' files.

The tower's last layer writes values past f16's range (about 1.9×10⁵ on
every picture tried); vpipe runs that one projection at a 64th and scales
the residual back.

## Limits

- Text and pictures in, text out. In the chat stages a clip goes in as
  separate pictures. The tower reads pairs of frames (above), but no
  stage sends a clip to it that way yet.
- The original safetensors release is not read; these GGUFs are.
