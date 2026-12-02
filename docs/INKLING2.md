# Chat, pictures and speculative decoding with Inkling 2 Mini on Apple Silicon

**Inkling 2 Mini** is Thinking Machines' looped mixture-of-experts language
model: 26.2B parameters, 3.4B active a token, with a vision tower for
pictures. vpipe runs it on-device through its **metal-compute** backend
from **Unsloth's llama.cpp GGUFs**: the weights are read in the blocks the
file stores them in, by vpipe's own Metal kernels, with no Python and no
third-party tensor runtime in the forward pass. The vision tower comes from
the `mmproj` file beside the model, and Inkling's own block drafter
(**DSpark**, the `dspark-*.gguf` beside it) decodes speculatively.

## What makes it different

- **A loop.** Of its 24 layers, the middle 12 run **three passes** a token,
  so a token visits 48 layers; each later pass reads a message from the
  pass before it through a learned gate.
- **No RoPE.** Attention learns a **relative bias** over the last 1024
  positions instead. Most layers are sliding-window (1024 tokens); every
  sixth layer attends the whole context. Keys and values go through short
  causal convolutions first.
- **Depth attention.** Each block of six layers reads the earlier blocks'
  states through a small attention over depth, not a plain residual sum.
- **256 experts, 8 a token**, picked by a sigmoid router; the experts are
  stored mostly in NVFP4 in these GGUFs.

## What you need

| | |
|---|---|
| **Machine** | Apple Silicon Mac (M-series). |
| **Memory** | 32 GB or more. The UD-Q4_K_M weights take 16.6 GB (UD-IQ4_XS 15.7 GB), the vision tower 0.6 GB, the drafter 0.5 GB. A conversation's K/V adds ~0.2 GB per 1024 tokens (48 attention visits a token). |
| **Disk** | **~18 GB** for one quant with the tower and the drafter. |
| **Hugging Face** | Nothing. The repo is public and needs no account or token. |
| **License** | Apache 2.0. |

## The pipelines

Two quants are catalogued, each with the tower and the drafter fetched
beside it:

- **[`prepare-inkling2-mini-q4-k-m.vpipeline`](pipelines/prepare-inkling2-mini-q4-k-m.vpipeline)**
  / **[`prepare-inkling2-mini-iq4-xs.vpipeline`](pipelines/prepare-inkling2-mini-iq4-xs.vpipeline)**
  — download one quant (`unsloth/Inkling-2-Mini-GGUF`, variant `UD-Q4_K_M`
  or `UD-IQ4_XS`) and register it. Run once.
- **[`inkling2-mini-q4-k-m-chat.vpipeline`](pipelines/inkling2-mini-q4-k-m-chat.vpipeline)**
  / **[`inkling2-mini-iq4-xs-chat.vpipeline`](pipelines/inkling2-mini-iq4-xs-chat.vpipeline)**
  — the chat, text and pictures, with speculative decoding.

```sh
cd ~/vpipe-work
~/src/vpipe/build/apps/vpipe/vpipe --launch prepare-inkling2-mini-q4-k-m.vpipeline
~/src/vpipe/build/apps/vpipe/vpipe --launch inkling2-mini-q4-k-m-chat.vpipeline
```

A third entry fetches UD-Q4_K_M with the **BF16** projector twin instead
(variant `GGUF UD-Q4_K_M + mmproj BF16 + DSpark (unsloth)`): its matrices
are narrowed to f16 by the tower at load, and its rows come out the F16
twin's to the bit.

The [Qwen3.5 9B chat guide](QWEN35-CHAT.md) explains the work directory,
the chat graph and the web UI. `text-chat`'s `hf_dir` names the registered
quant (`unsloth/Inkling-2-Mini-GGUF-UD-Q4_K_M`) or the `.gguf` file itself.

## Chatting about a picture

`media: true` on `text-input` lets a turn carry an attachment; in the web
UI the attach and drag-and-drop controls build the marker:

```
you> What is in this picture? <|__vpipe_fs_im_start__|>/path/to/fox.jpg<|__vpipe_fs_im_end__|>
```

How a picture becomes tokens: the model reads it at its own resolution,
padded to whole **40×40-pixel cells**, one token a cell — a 1024×768
photo is 26×20 = 520 tokens. A picture of more than 4096 cells (about 6.5
megapixels) is scaled down to fit first. `visual-qa` and `realtime-vqa`
take the model too; a live frame gets about a megapixel (or
`vlm_max_soft_tokens` cells).

## Thinking

Inkling always writes a reasoning section before its answer; the chat
template states a **thinking effort** (0.9 by default). `text-chat`'s
`disable_thinking` sets it to 0, which makes the reasoning short but does
not remove it — as the model card says, the minimum effort does not fully
disable reasoning. The reasoning shows in the reply's think block and is
dropped from what the stage reports as the answer.

## Speculative decoding (DSpark)

`text-chat`'s `mtp` (on by default) loads the drafter beside the model:
llama.cpp's `dflash` format of Inkling's own three-layer block drafter. It
reads features the model computes anyway (three layer visits and the final
norm) and drafts several tokens in one pass, then a Markov head refines
each in turn; the model checks them in one forward and keeps the prefix it
agrees with. **The output is the model's own**: greedy decoding gives the
same tokens as without the drafter, and sampled decoding (the model's
generation config samples at temperature 1.0) draws each kept token from
the model's distribution with the same sampler, one draw a token. Name
another drafter file with `mtp_model` (or `draft_model`); set `mtp: false`
to decode without it.

How many drafts a round asks for is measured on the machine, per
checkpoint: the count with the most expected tokens a millisecond, from
how often each draft position is kept and what a round of each count
costs, retried now and then (`draft_block` pins it). How many it keeps
follows the text and the quant: from 2 to about 3.5 tokens a round on the
prompts measured, more inside code.

## Speed

Measured with UD-Q4_K_M on an M4 Pro (64 GB, the model on an external SSD)
and an M5 Ultra (256 GB; a prompt's GEMMs, routed experts and attention
and the tower's attention on its matrix cores):

| | M4 Pro | M5 Ultra |
|---|---:|---:|
| Load | 2.5 s | 2.6 s |
| Prefill, 1024 tokens | 399 tokens/s | 4590 tokens/s |
| Prefill, 16,384 tokens | — | 4220 tokens/s |
| Decode | 38.3 tokens/s | 78 tokens/s |
| Decode with DSpark, a coding answer | 54 tokens/s | 125–148 tokens/s |
| Picture, 1280×960 (768 tokens) | the tower in 0.42 s | 0.04 s |

On UD-IQ4_XS (M4 Pro) decode runs at 37.1 tokens/s.

The coding answers are three prompts (a Python class, a C++ sort, a
TypeScript function) answered greedily with the default thinking effort,
2048 tokens each, the reasoning included; the code itself runs faster
(150–200 tokens/s on the M5 Ultra), the prose before it slower.

What DSpark gains follows the text: it is the tokens a round the model
keeps (about 3 at a block of four on code, 2–2.5 on prose) against the
cost of a round, about 22 ms for four rows on the M5 Ultra and 56 ms on
the M4 Pro. How many drafts a round asks for is measured as it decodes.

The routed experts are read in their own NVFP4 blocks at about the
memory's rate in a decode, and in a prompt run as grouped GEMMs on the
matrix cores where the GPU has them. In a verify the rows' picks are taken
in expert order, so an expert two rows picked is read from memory once.

## Accuracy

The port was checked against a restatement in PyTorch of transformers'
`Inkling2LoopForConditionalGeneration`, run in float32 over each GGUF's own
dequantized weights, with the same reference's bfloat16 run as the bar:

| | vpipe | reference bf16 |
|---|---:|---:|
| Prefill logits, UD-Q4_K_M (rel-L2, median) | 0.0009 | 0.0079 |
| Decode logits, UD-Q4_K_M | 0.0008 | 0.0079 |
| Decode logits, UD-IQ4_XS | 0.0010 | 0.0071 |
| Vision tower output | 0.0029 | 0.0267 |
| Projector output | 0.0026 | 0.0241 |
| A turn with a picture (logits) | 0.0045 | 0.0079 |
| DSpark draft logits (llama.cpp's graph restated) | 0.0002 | 0.004–0.006 |

Every decisive greedy pick agrees, and the drafts match the restatement's
token for token — on the M4 Pro and on the M5 Ultra's matrix-core paths
alike.

## Limits

- Text and pictures in, text out. No audio.
- The vision tower and the drafter are wired for these GGUFs; the
  original safetensors release is not read.
