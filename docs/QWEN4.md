# Chat with Qwen4-35B-A3B (text and images) on Apple Silicon

**Qwen4-35B-A3B** is the first open model of Qwen's Qwen4 series: a sparse
mixture-of-experts vision-language model of 35 billion parameters, of which
a token reads about 3 billion -- eight of 256 experts a layer and a shared
one -- plus a 20-billion-parameter n-gram embedding (one row a token) and a
one-layer multi-token-prediction head. It reads pictures as well as text.
vpipe runs all of it on-device through its **metal-compute** backend -- its
own Metal kernels, no Python and no third-party tensor runtime in the
forward pass.

The checkpoint is the release itself, `Qwen/Qwen4-35B-A3B`, in bf16
throughout: 114 GB, of which the routed experts are 64 GB and the n-gram
table 41 GB.

## What it is, under the hood

The architecture is Qwen3.8-Flash-Next's (vpipe's
[Flash-Next guide](QWEN38-FLASH-NEXT.md)) at 2048 wide: 40 layers -- 30
gated-DeltaNet layers and 10 gated full-attention layers with Qwen's sparse
attention indexer -- every sublayer under four-stream hyper-connections; the
hashed 2- and 3-gram embedding on layer 2; 256 routed experts top-8 with a
shared expert. transformers' `qwen4_moe` is that same code under a new
name. What is new is how it ships:

- **The weights are bf16, as published.** vpipe reads every projection as
  stored, and the routed experts as Hugging Face stacks them
  (`experts.gate_up_proj`: the gate rows, then the up rows; and
  `experts.down_proj`) -- with kernels that take those stacks where they
  lie, so an expert read from disk is used as its file's bytes.
- **Its chat format is its own** (the repo's `encoding_qwen4.py`): every
  conversation opens with a system turn *Reasoning effort is set to
  high.* (or `xhigh`, `low`, `off`), a tool's result is a `tool` turn of
  its own, and the reply opens on `<think>` with no newline. vpipe renders
  it exactly -- token for token against the repo's own example -- and
  tokenizes a message's text as data, so a `<think>` a user types stays
  text (the reference's `allow_special=False`).

## What you need

| | |
|---|---|
| **Machine** | Apple Silicon Mac (M-series). |
| **Memory** | 24 GB runs it (a GGUF or MLX's 4-bit pack, the experts cached and read from the SSD: unsloth's Q4_K_M decoded about 17 tok/s in text-chat on a 24 GB M6; multi-chat's figures are in [MULTI-CHAT.md](MULTI-CHAT.md#memory)); 64 GB runs it well; 128 GB or more holds every expert. The model need not hold all of itself: the n-gram table is read a row at a time from disk (or held in memory with `ngram_resident` where everything fits), and the routed experts (64 GB) live in a cache sized to the box -- the most-selected kept, the rest read from disk when a token picks them. Everything else is ~6 GB. |
| **Disk** | **~115 GB** for the release, **57 GB** for its 8-bit pack, **34-60 GB** for a GGUF, **32 GB** for MLX's 4-bit pack -- on the internal SSD where it fits: a token that misses the expert cache reads from the drive, so the drive's speed is the decode's speed. |
| **Hugging Face** | Nothing. The repo is public and needs no account or token. |

## The pipelines

- **[`prepare-qwen4-35b-a3b.vpipeline`](pipelines/prepare-qwen4-35b-a3b.vpipeline)**
  -- download the model and register it. Run once.
- **[`qwen4-35b-a3b-chat.vpipeline`](pipelines/qwen4-35b-a3b-chat.vpipeline)**
  -- the chat, text and images, thinking on at effort `high`.
- **[`prepare-qwen4-35b-a3b-w8.vpipeline`](pipelines/prepare-qwen4-35b-a3b-w8.vpipeline)**
  and **[`qwen4-35b-a3b-w8-chat.vpipeline`](pipelines/qwen4-35b-a3b-w8-chat.vpipeline)**
  -- the release quantized to 8 bits on your Mac (57 GB), and the same
  chat on it (see [An 8-bit pack](#an-8-bit-pack)).
- **[`prepare-qwen4-35b-a3b-gguf-q4-k-m.vpipeline`](pipelines/prepare-qwen4-35b-a3b-gguf-q4-k-m.vpipeline)**
  and **[`qwen4-35b-a3b-gguf-q4-k-m-chat.vpipeline`](pipelines/qwen4-35b-a3b-gguf-q4-k-m-chat.vpipeline)**
  -- unsloth's UD-Q4_K_M GGUF (36 GB with its projector) and the chat on
  it (see [llama.cpp's GGUFs](#llamacpps-ggufs)).
- **[`prepare-qwen4-35b-a3b-gguf-q4-k-m-dflash2.vpipeline`](pipelines/prepare-qwen4-35b-a3b-gguf-q4-k-m-dflash2.vpipeline)**
  and **[`qwen4-35b-a3b-gguf-q4-k-m-dflash2-chat.vpipeline`](pipelines/qwen4-35b-a3b-gguf-q4-k-m-dflash2-chat.vpipeline)**
  -- the same GGUF with RadixArk's DFlash 2 drafter, and the chat
  decoding with it (see [A DFlash 2 drafter](#a-dflash-2-drafter)).
- **[`prepare-qwen4-35b-a3b-mlx-4bit.vpipeline`](pipelines/prepare-qwen4-35b-a3b-mlx-4bit.vpipeline)**
  and **[`qwen4-35b-a3b-mlx-4bit-chat.vpipeline`](pipelines/qwen4-35b-a3b-mlx-4bit-chat.vpipeline)**
  -- mlx-community's 4-bit pack (32 GB) with the DFlash 2 drafter, and
  the chat on it (see [MLX's 4-bit pack](#mlxs-4-bit-pack)).
- **[`prepare-qwen4-35b-a3b-uncensored-gguf-ad-q4-k-m.vpipeline`](pipelines/prepare-qwen4-35b-a3b-uncensored-gguf-ad-q4-k-m.vpipeline)**
  and **[`qwen4-35b-a3b-uncensored-gguf-ad-q4-k-m-chat.vpipeline`](pipelines/qwen4-35b-a3b-uncensored-gguf-ad-q4-k-m-chat.vpipeline)**
  -- AtomicChat's uncensored AD-Q4_K_M GGUF (39.5 GB with its projector)
  and the chat on it (see
  [AtomicChat's uncensored GGUFs](#atomicchats-uncensored-ggufs)).

Run either with `vpipe --launch <file>` from your work directory, or open it
with **Load** in the web UI's Pipeline Manager. The steps are the same as in
the [Qwen3.5 9B chat guide](QWEN35-CHAT.md), which explains the work
directory, the five-stage chat graph and the web UI in detail.

```sh
cd ~/vpipe-work
~/src/vpipe/build/apps/vpipe/vpipe --launch prepare-qwen4-35b-a3b.vpipeline
~/src/vpipe/build/apps/vpipe/vpipe --launch qwen4-35b-a3b-chat.vpipeline
```

## Settings that matter

- **Reasoning effort** (`reasoning_effort` on `text-chat`): `xhigh`,
  `high` (the default, as the release's own), `low` or `off`. It is the
  system turn every conversation opens with; `off` also pre-fills an empty
  `<think></think>`, so the reply starts at once. `disable_thinking: true`
  reads as `off`. The model may still answer a simple question without
  thinking at any effort.
- **Speculative decoding** (`mtp`, on by default). The model's own draft
  head guesses ahead and the model checks the guesses in one pass, keeping
  the ones it agrees with; how many it guesses (none to three) is measured
  as it decodes. The output is the model's own, token for token, greedy
  or sampled; only the speed changes. On a box that holds only part of the
  experts a checked guess can cost as much as the step it saves, and the
  measurement then drafts nothing.
- **Sampling.** The shipped pipeline uses the release's thinking-mode
  settings (temperature 1.0, top-p 0.95, top-k 20, no presence penalty).
  With thinking off the release recommends temperature 0.7, top-p 0.8,
  top-k 20 and presence penalty 1.5.
- **Context.** `page_tokens` x `max_pages` is how long a conversation can
  grow. Past 2051 tokens the full-attention layers stop attending every
  earlier token: a small indexer ranks blocks of four and each query reads
  the best 512 blocks, as the model was trained to.
- **Tools** (`enable_tools`). The release's XML call format; a result is
  a `tool` turn.
- **Faster prompt reads on an M5** (`i8_prefill: true` on `text-chat`;
  `i8_prefill_tier` defaults to `token`): the projections run as 8-bit
  integers on the matrix cores, a long prompt read 11-13% faster. The
  continuation is no longer exactly the 16-bit one, though as close to it
  as an f16 run is. Prompts under 1024 tokens and the decode are
  untouched; an M4 ignores it. See the figures under
  [How fast](#how-fast).
- **The n-gram table in memory** (`ngram_resident` on `text-chat`). The
  table is read a row at a time from disk unless this asks for it in
  memory -- the release's 41 GB, a GGUF's 11.5-21.8 GB, the MLX 4-bit
  pack's 11 GB -- taken only where the model, every expert and the table
  fit. It fills in a few seconds after the load (from a warm drive), and
  a long prompt then stops waiting on the drive: see the GGUFs' figures
  below. The GGUF and MLX chat graphs ask for it.

## Chatting about a picture

`media: true` on `text-input` lets a turn carry an attachment. In a terminal
you type the marker around a path; in the web UI the attach and
drag-and-drop controls build it for you:

```
you> <|__vpipe_fs_im_start__|>/path/to/panda.png<|__vpipe_fs_im_end__|> Describe this picture in two sentences.
```

A picture becomes one token per 32x32 square, at its own size within the
model's processor bounds (65,536 to 16.7 million pixels). Video frames go
in as pictures with their times; the release's own video placeholder is not
used.

## An 8-bit pack

`prepare-qwen4-35b-a3b-w8.vpipeline` quantizes the release on your Mac
with **model-quantize** (`bits: 8`, `group_size: 64`, `run_dtype: bf16`;
about 3 minutes on an M5 Ultra) into a 57 GB pack: every projection, the
hyper-connections, the n-gram projections and the n-gram table, the MTP
head and the routed experts as 8-bit codes at groups of 64, their scales
in bf16. The routers and the indexer's projection stay as published (the
expert picks and the sparse-attention picks are near-tie decisions), as
do the vision tower and every norm. The pack's tokenizer folder
(`tokenizer-compat/`) comes along.

Against the same fp32 reference, on an M5 Ultra with every expert held:

| | pack | release (bf16) | reference's own bf16 |
|---|---|---|---|
| prompt (56 rows) | 0.105, 33 / 33 decisive | 0.093 | 0.082 |
| decode | 0.133, 17 / 17 | 0.118 | 0.095 |
| MTP head, median pair | 0.075 | 0.073 | 0.073 |
| picture turn | 0.227, 234 / 240 | 0.220 | 0.273 |
| 2,605-token prompt | 0.221, 20 / 24 | 0.225 | 0.240 |

Speculative decoding keeps the plain decode's tokens, greedy and sampled.
The MTP head misses one decisive pair of 30 (its fp32 margin 1.09, just
past the test's 1.0): quantization's own error, not a mistake.

What it buys is speed: the decode reads half the bytes, and the fused
8-bit expert kernels take over. The same Ultra, the same prompts:

| context | decode, pack / release | with MTP, pack / release |
|---|---|---|
| 1K | 129-130 / 102 tok/s | 158-162 / 109-111 tok/s |
| 4K | 123-124 / 95 | 153 / 126-128 |
| 16K | 122-123 / 94 | 146 / 104-105 |

A prompt reads at about the release's rate: both read their n-gram rows
from disk, and that read sets the pace (a 1K piece of the pack is 154 ms
of GPU work beside ~250 ms waiting for 14,911 rows; run right after
model-quantize wrote the pack, with those rows still in the page cache,
it read 4,592 / 5,522 / 6,934 tok/s at 1K / 4K / 16K).

## llama.cpp's GGUFs

unsloth publishes the model for llama.cpp
([`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)),
and vpipe reads five of its quantizations as they are: **UD-Q4_K_M,
UD-Q4_K_S, UD-Q5_K_M, UD-Q6_K and Q8_0**. Each is a folder of two files --
the model, then its n-gram table (IQ4_NL for the two Q4s, Q5_1 for
UD-Q5_K_M, Q8_0 for the other two) -- and every one carries the MTP head.
The vision tower is the repo's `mmproj-BF16.gguf`, at its root; vpipe
finds it in the folder above the quantization. The catalogue fetches a
quantization with its projector (`model_variant`: `UD-Q4_K_M`, ...;
registered as `unsloth/Qwen4-35B-A3B-GGUF-UD-Q4_K_M` and so on), and
the conversation format is the release's own, the same as above. The
tokenizer is the file's: the same ids as the release's.

Against the same fp32 reference, on an M5 Ultra with every expert held
(the release's and the 8-bit pack's figures for comparison):

| | size | prompt (56 rows) | decode | picture turn | 2,605 tokens | MTP head |
|---|---|---|---|---|---|---|
| UD-Q4_K_M | 35.2 GB | 0.124 | 0.152 | 0.263, 228 / 240 | 0.190, 23 / 24 | 0.182, 28 / 30 |
| UD-Q4_K_S | 34.2 GB | 0.125 | 0.161 | 0.260, 226 / 240 | 0.263, 20 / 24 | 0.181, 27 / 30 |
| UD-Q5_K_M | 42.4 GB | 0.106 | 0.123 | 0.240, 233 / 240 | 0.251, 20 / 24 | 0.128, 29 / 30 |
| UD-Q6_K | 51.0 GB | 0.106 | 0.131 | 0.236, 228 / 240 | 0.232, 20 / 24 | 0.084, 30 / 30 |
| Q8_0 | 60.0 GB | 0.098 | 0.118 | 0.225, 232 / 240 | 0.203, 22 / 24 | 0.090, 30 / 30 |
| 8-bit pack | 57 GB | 0.105 | 0.133 | 0.227, 234 / 240 | 0.221, 20 / 24 | 0.075, 29 / 30 |
| release (bf16) | 114 GB | 0.093 | 0.118 | 0.220, 231 / 240 | 0.225, 20 / 24 | 0.073, 30 / 30 |

Every one keeps every decisive pick of the short prompt and the decode
(33 / 33 and 17 / 17); speculative decoding keeps the plain decode's
tokens on each. (The MTP head's figure is the median pair, beside its
decisive picks; the picture turn's and the long prompt's, the decisive
picks.)

A GGUF's experts run in their own block formats from the expert cache.
Where the cache holds every expert -- on the Ultra, always -- the load
reads them all into place (23 GB for UD-Q4_K_M in 1.6 s from a warm page
cache), and a decode step then asks the cache nothing: no turn a layer,
no first tokens waiting on the disk. A decode step's experts run in two
launches with the shared expert, each layer's block formats compiled into
them, and read the five formats these files use (Q4_K, Q5_K, Q6_K,
IQ4_XS, Q8_0) four codes at a time; a prompt's experts run on the matrix
cores, each block widened once into the tile they multiply. On the Ultra,
tokens a second at 1K / 4K / 16K (two runs each):

| quant | decode | with MTP | prompt read |
|---|---|---|---|
| UD-Q4_K_M | 140 / 129 / 128 | 136-165 / 124-151 / 141-142 | 5,880 / 7,380 / 8,180 |
| UD-Q4_K_S | 140 / 129 / 127 | 161-167 / 149-150 / 139 | 5,930 / 7,350 / 8,200 |
| UD-Q5_K_M | 140 / 129 / 128 | 152-155 / 153-167 / 144-150 | 4,400 / 5,370 / 6,650 |
| UD-Q6_K | 138 / 128 / 126 | 160-167 / 154-160 / 140-143 | 5,090 / 6,200 / 7,380 |
| Q8_0 | 135 / 124 / 122 | 164-165 / 157-160 / 142-146 | 5,180 / 6,290 / 7,480 |

The quantizations decode alike, ahead of the 8-bit pack (129-130) and the
bf16 release (102), whatever their bits: their projections are 8-bit in
every one of them, and a step is launch-bound rather than bandwidth-bound.
How many guesses MTP checks is measured as it decodes, so its figures move
from run to run. A prompt's figures above follow the n-gram table, whose
rows are read from the drive as the prompt needs them (UD-Q5_K_M's
waited 0.28 s on them in a 4K prompt). With the table in memory
(`ngram_resident`, which the GGUF chat graphs ask for: a GGUF's table is
one tensor of the second file, held in 1 GB pieces) a prompt waits on
nothing -- the same Ultra, two runs each:

| quant | prompt read, table on disk | table in memory |
|---|---|---|
| UD-Q4_K_M | 5,930-5,940 / 7,650-7,700 / 8,560 | 6,930 / 9,270-9,290 / 9,470-9,490 |
| UD-Q5_K_M | 4,410-4,460 / 5,500-5,520 / 7,090-7,110 | 6,760-6,830 / 9,170-9,180 / 9,420-9,440 |

(tokens a second at 1K / 4K / 16K; the decode the same either way). The
table takes 11.5 GB of memory for the two Q4s, 15.4 GB for UD-Q5_K_M and
21.8 GB for UD-Q6_K and Q8_0. On a Mac that cannot hold every expert, the
cache reads the rest from disk as they are picked, a turn a layer.

### AtomicChat's uncensored GGUFs

AtomicChat publishes an uncensored edit of the model as llama.cpp GGUFs
([`AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF`](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF),
Apache-2.0: an abliteration adapter merged into the bf16 at 1.1, then
quantized with an importance matrix). The catalogue has three of them,
each fetched with the base release's BF16 projector (the vision tower);
every one carries the MTP head, as unsloth's do:

- **AD-Q4_K_M** (38.6 GB; `model_variant` `AD-Q4_K_M`, registered as
  `AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF-AD-Q4_K_M`),
- **AD-Q6_K** (54.1 GB, two files; `AD-Q6_K`),
- **Q8_0** (60.0 GB, two files; `Q8_0`).

`prepare-qwen4-35b-a3b-uncensored-gguf-ad-q4-k-m` fetches AD-Q4_K_M and
`qwen4-35b-a3b-uncensored-gguf-ad-q4-k-m-chat` chats with it. The files
lie side by side at the repo's root (a two-file quantization is opened by
its first); each holds its n-gram table in its first file (Q5_0 in
AD-Q4_K_M, Q8_0 in the other two: 14.1 / 21.8 GB, held in memory under
`ngram_resident`). Their projections are 8-bit in every quantization
(Q8_0 in the files, as unsloth's), the experts Q4_K / Q5_K / Q6_K / Q8_0
in their own blocks.

Against the same fp32 reference -- the ORIGINAL release's, so these
figures measure the edit as much as the quantization (unsloth's Q8_0 sits
at 0.098 on the prompt):

| | size | prompt (56 rows) | decode | picture turn | 2,605 tokens | MTP head |
|---|---|---|---|---|---|---|
| AD-Q4_K_M | 38.6 GB | 0.183, 31 / 33 | 0.195, 16 / 17 | 0.287, 229 / 240 | 0.252, 20 / 24 | 0.148, 28 / 30 |
| AD-Q6_K | 54.1 GB | 0.176, 32 / 33 | 0.189, 17 / 17 | 0.277, 230 / 240 | 0.258, 20 / 24 | 0.150, 27 / 30 |
| Q8_0 | 60.0 GB | 0.176, 32 / 33 | 0.196, 17 / 17 | 0.271, 229 / 240 | 0.254, 22 / 24 | 0.145, 28 / 30 |

(each figure beside its decisive picks; the MTP head's the median pair).
They answer, read the picture, and decode speculatively with the plain
decode's tokens (MTP and DFlash 2, greedy and sampled); the DFlash 2
drafter, trained on the original model, keeps about as many drafts.

Each runs at its unsloth counterpart's speed: the same kernels, the same
8-bit projections. On the Ultra with the matrix-unit rows (above), every
expert and the n-gram table in memory, tokens a second, two runs each --
the prompt read, the plain decode and MTP on prose at 1K / 4K / 16K, DFlash
2 on a coding question at 1K / 4K:

| | prompt read | decode | MTP | DFlash 2 block 4 | adaptive |
|---|---|---|---|---|---|
| AD-Q4_K_M | 6,910 / 8,780-8,830 / 8,990-9,000 | 140-141 / 129-130 / 127-128 | 151-152 / 161-165 / 141-142 | 210-217 / 211-213 | 209-232 / 216 |
| unsloth UD-Q4_K_M | 6,900-6,940 / 8,770-8,800 / 8,970-9,010 | 140-142 / 129-131 / 128-129 | 153-157 / 151-152 / 151-153 | 219-221 / 190-191 | 205-220 / 179-196 |
| MLX 4-bit | 7,390-7,420 / 9,460 / 9,520 | 166-167 / 152 / 149 | (no head) | 241 / 203 | 237-239 / 199-201 |
| AD-Q6_K | 6,510-6,560 / 8,490-8,570 / 8,810-8,850 | 133-135 / 123-124 / 121-123 | 167-170 / 147-160 / 146-152 | 198-201 / 168-170 | 190-195 / 164-170 |
| unsloth UD-Q6_K | 6,560-6,570 / 8,490-8,550 / 8,800-8,820 | 133-135 / 124 / 123 | 150 / 159-165 / 143-145 | 183-188 / 173-191 | 179 / 186-189 |
| AtomicChat Q8_0 | 6,690-6,700 / 8,750-8,780 / 8,980-8,990 | 130-132 / 121-122 / 120 | 151-157 / 153-159 / 148-152 | 187 / 181 | 180-192 / 175-179 |
| unsloth Q8_0 | 6,690-6,710 / 8,760-8,790 / 9,000-9,010 | 131-132 / 122 / 120 | 168-170 / 149-152 / 143-144 | 179-196 / 172 | 172-173 / 168-170 |
| 8-bit pack | 6,830-6,880 / 8,780-8,820 / 8,910-8,950 | 130-131 / 123-124 / 121-123 | 157-159 / 158-165 / 142 | 199 / 180-185 | 196-201 / 180-185 |

The speculative columns follow how many drafts a model's own text keeps
(the MTP depth and DFlash's adaptive block are measured as it decodes),
so they move run to run more than the rest.

## MLX's 4-bit pack

mlx-community's
[`Qwen4-35B-A3B-4bit`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit)
(32 GB) quantizes everything but the routers and the vision tower to 4
bits at groups of 64 -- the projections and the head too, which every
other form here keeps at 8 bits or more. vpipe keeps those projections
as the pack stores them (the attention's q, k, v and output, the indexer's,
the DeltaNet layers' in- and out-projections, the head: 4-bit codes read
by 4-bit kernels), and widens the rest to 8 bits as it does any pack's.
The pack carries no MTP head, so its chat graph decodes with the DFlash 2
drafter. Three things about how it is stored, each handled at load: its
zero-centred norms are stored with the 1 already added (vpipe tells this
from the weights and says so in the log), each hyper-connection's two
input matrices are stored as one, and the n-gram table's hash parameters
are not stored at all -- vpipe builds them from the config, as the
reference does, and holds them to the release's own in a test.

Against the same fp32 reference, on an M5 Ultra with every expert held:

| | MLX 4-bit | UD-Q4_K_M | release (bf16) |
|---|---|---|---|
| prompt (56 rows) | 0.277, 30 / 33 decisive | 0.124, 33 / 33 | 0.093 |
| decode | 0.297, 16 / 17 | 0.152, 17 / 17 | 0.118 |
| picture turn | 0.416, 218 / 240 | 0.263, 228 / 240 | 0.220 |
| 2,605-token prompt | 0.463, 17 / 24 | 0.190, 23 / 24 | 0.225 |

Its 4-bit projections cost accuracy against the GGUF, whose projections
are 8-bit. The loss is the format's, not the reading: widened to 8 bits
(`VPIPE_QWEN_HC_W4=0`) the pack reads the same 0.277 and 0.299. Reading
them at 4 bits buys speed. Decode, tokens a second at 1K / 4K / 16K (two
runs):

| projections | decode | prompt read (table in memory) |
|---|---|---|
| 4-bit, as stored | 164-166 / 151-152 / 148-149 | 7,250-7,260 / 9,420-9,490 / 9,490-9,510 |
| widened to 8-bit | 142-144 / 133 / 130-131 | 7,140-7,160 / 9,440-9,470 / 9,480-9,510 |

With the DFlash 2 drafter (its chat graph's), on the coding question of
the next section, tokens a second (two runs):

| context | decode | DFlash 2, block 4 / adaptive | ...projections widened to 8-bit |
|---|---|---|---|
| 1K | 165-166 | 215-217 / 215-225 | 190-191 / 188 |
| 4K | 151-152 | 200-225 / 190-201 | 188-189 / 184-189 |

-- the fastest form of the model here (UD-Q4_K_M with the drafter:
171-179 / 165-168), at the accuracy above.

## A DFlash 2 drafter

RadixArk's DFlash 2 drafter for this model
([`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2),
0.8 GB) drafts up to seven tokens at once from the model's own hidden
states, and the model checks them in one pass. Name it on `text-chat`
(`draft_model`; it takes over from `mtp`); `prepare-qwen4-35b-a3b-gguf-q4-k-m-dflash2`
fetches it with UD-Q4_K_M and `qwen4-35b-a3b-gguf-q4-k-m-dflash2-chat`
chats with it. The output is the model's own, token for token, greedy or
sampled, at every block size.

It reads the model's layers 19, 23, 27, 31 and 35 -- each as the next
layer's attention reads it, its four hyper-connection streams mixed for
that read. No reference states which reduction the drafter was trained
on; this is the one that kept the most drafts (3.1 a round at block 8 on
code, against 2.2 for the four streams' mean).

On the Ultra with UD-Q4_K_M, a coding question, tokens a second (two
runs):

| context | decode | with MTP | with DFlash 2 (block 4 / adaptive) |
|---|---|---|---|
| 1K | 138-140 | 166-168 | 171-178 / 177-179 |
| 4K | 128-129 | 163-166 | 167 / 165-168 |

It keeps 2.5-2.6 tokens a round at block 4, 2.8-3.1 at its trained 8, but
a check of eight rows costs about two decode steps here, so block 4 (or
the adaptive size, which settles there) is the faster. The drafter's model
card reports 4.8-4.9 tokens a round on HumanEval / MBPP under SGLang with
thinking on; on this box's prompts it keeps fewer.

unsloth's GGUF of a drafter (`MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf`) loads
the same way. With several clients on `multi-chat`, one round of every
client's turn is drafted in one drafter pass and checked in one forward
(see [multi-chat](MULTI-CHAT.md#speculative-decoding)): on the Ultra,
Q8_0, three clients asking coding questions decode 327-334 tok/s in all
against the batched step's 271, every reply the one decoded alone.

## A verify's rows on the matrix units

On an M5, every projection a decode step or a speculative check runs on
its few rows -- the attention's q / k / v and output, the indexer's, the
DeltaNet layers' in- and out-projections, the n-gram projection and the
output head -- goes through one matrix-unit kernel. The rows (one to
sixteen) are a 16-row tile padded with zeros, so one row and eight cost
the same matrix work, where the ALU GEMVs pay each extra row's
multiply-adds. A decode step and a check run the same kernel and a row's
sums do not depend on the rows beside it, so speculative decoding still
gives the plain decode's tokens, greedy or sampled. 4- and 8-bit codes go
in as exact integers, their group's scale and bias applied to the sums
as the one-row GEMV applies them. Weights stored unquantized (the bf16
release's) keep the GEMVs: inside a decode's long command buffers their
rows on the matrix units decoded at ~88 tok/s against the GEMVs' 101.

On the Ultra, a coding question, tokens a second at 1K / 4K (two runs
each; matrix units off is `VPIPE_QWEN_NAX_ROWS=0`):

| | matrix units off | on |
|---|---|---|
| MLX 4-bit, decode | 166 / 151-152 | 161-163 / 147-150 |
| MLX 4-bit, DFlash 2 block 4 | 227 / 201 | 237 / 201 |
| MLX 4-bit, DFlash 2 block 8 | 200 / 166 | 208-222 / 174-175 |
| MLX 4-bit, DFlash 2 adaptive | 227-228 / 184-189 | 233-238 / 202-207 |
| UD-Q4_K_M, decode | 138-141 / 130 | 137 / 126-128 |
| UD-Q4_K_M, MTP | 165-172 / 164-169 | 168-172 / 161-162 |
| UD-Q4_K_M, DFlash 2 block 4 | 173-174 / 169-170 | 218 / 188-189 |
| UD-Q4_K_M, DFlash 2 block 8 | 138-143 / 145 | 214 / 168-169 |
| UD-Q4_K_M, DFlash 2 adaptive | 170-178 / 166-171 | 220-222 / 186-187 |

An eight-row check's projections took 4.42 ms there before (UD-Q4_K_M,
a GPU profile of its sections) and 2.10 after, its head 1.08 and 0.60;
at a row the kernel runs at 0.9-1.25x the GEMV's speed by shape. The
decode itself is 1-3% slower; with DFlash 2, block 8 -- the drafter's
trained size, 2.8-3.5 tokens a round -- now pays.

What stays on the ALU: the routed and shared experts (a version on the
matrix units, each expert's tile holding every row that picked it, ran
1.1-2.5x slower than the fused launches: an expert is shared by about two
of eight rows' picks, and the fused launches read those repeats from the
cache) and the hyper-connection blocks (their cost at eight rows is the
per-row work around the products, not the products).

## How it was checked

Against transformers' own modules for this architecture over the release's
weights, run in fp32 (the truth) and bf16 (the bar a bf16 port is held to):

- a 56-token turn: logits 0.0946 from fp32 in bf16, 0.0708 in f16, against
  the reference's own bf16 0.0817; every decisive pick;
- the decode path, a token at a time: 0.0892 in f16 (the reference's bf16
  0.0950), every decisive pick;
- a 2,605-token prompt, past the sparse-attention line: its last 48 rows
  0.2398 from fp32 (the reference's bf16 0.2403), as many decisive picks
  as the reference's bf16; the indexer's choices differ from fp32's by 372
  tokens over the ten full layers (the reference's bf16: 356);
- the vision tower on a 512x512 picture: 0.0049 from fp32 (the
  reference's bf16 0.0446); the picture turn's 302 rows 0.224 (0.273);
- the MTP head teacher-forced (the reference's head restated, as mlx-vlm
  runs it): the median pair 0.0708 from fp32 (its bf16 0.0732); with one
  guess a step it keeps 71% of them on the model's own text; speculative
  decoding token-exact against the plain decode, greedy and sampled;
- the chat format against the release's own example, token for token;
- the expert cache against every expert held: the same logits to the bit;
- the DFlash 2 drafter on a GGUF (UD-Q4_K_M and Q8_0): greedy at blocks
  8, 4 and adaptive and sampled with penalties, the plain decode's tokens
  every time, and attaching it changes nothing of the plain decode;
- a GGUF's prompt experts on the matrix cores against f64 over the CPU's
  decode of the same blocks, every format the files use: 3-4e-4;
- a GGUF's n-gram table read from memory against the same rows read from
  its file (IQ4_NL, Q5_1, Q8_0 tables): a prompt's and a decode step's
  logits bit-identical;
- the n-gram hash parameters vpipe builds from the config against the
  ones the release stores (and a GGUF's metadata carries): the same;
- MLX's 4-bit pack with its projections kept at 4 bits: the DFlash 2
  drafter's output token-exact, greedy and sampled; the tower 0.0050
  from fp32;
- the matrix-unit rows against f64 at every format and K split (half's
  and bf16's own rounding, 2e-4 / 1.7e-3), each row's outputs the same
  bits alone as among sixteen; DFlash 2 and MTP token-exact, greedy and
  sampled, on the release, the 8-bit pack, MLX's 4-bit pack and
  UD-Q4_K_M with them; the decode goldens within 0.004 of their
  earlier figures (UD-Q4_K_M 0.152 -> 0.156), the rest unchanged;
- the int8 prefill's tiers on the release, UD-Q4_K_M and MLX's 4-bit
  pack, every row of the 2,605-token prompt against the same model in
  16 bits: `accurate`, `fast` and `token` 1.01-1.06x the model's own
  f16-vs-bf16 distance, `token_plain` 1.18-1.38x.

## How fast

On an M5 Ultra with every expert in memory, the release in bf16, real
text (prose and code) for the prompts:

| context | prompt read | decode | with MTP |
|---|---|---|---|
| 1K | 4,060-5,500 tok/s | 102 tok/s | 109-111 tok/s |
| 4K | 4,850-6,950 | 95 | 126-128 |
| 16K | 6,140-7,560 | 93.5-94 | 104-105 |

A prompt reads its n-gram rows from the 41 GB table on disk, uncached,
and its figures move from run to run with what else the SSD has been
doing (the lower ones after a few hundred GB of other reads and writes on
it that hour). `ngram_resident` holds the table in memory where
everything fits (not measured on this model).

A decode step reads about 6.35 GB of bf16 weights (the projections 2.5,
the routed and shared experts 2.3, the head 1.0, the hyper-connections
0.5), so at ~10 ms a token it moves ~640 GB/s. What it runs, a step:
the hyper-connections in two launches a sublayer, the routed experts with
the shared expert and its gate in one launch and the down projections
and the combine in another, the full-attention layers' attention through
the GQA decode set, and every dense GEMV at 32 values a lane. The wide
loads matter most: at 8 values a lane the GEMVs reached 430-650 GB/s and
were slower still inside long command buffers (a step took 21 ms
committed every 50 dispatches, 13 every 4, 25 in one buffer); at 32 the
GDN in-projection runs ~900 GB/s and the 1 GB head ~1,150, and the
command-buffer length no longer matters. The 8-bit pack decodes at
7.5-8 ms a token (122-130 tok/s, 146-162 with MTP); see
[An 8-bit pack](#an-8-bit-pack).

The prompt's time on the Ultra at 4K: the routed experts 28%, the
gated-DeltaNet layers 21% (their sequential step 16%), the projections
18%, the sparse attention 6%. The **int8 prefill** (`i8_prefill` on
text-chat, matrix cores only) takes the projections and the shared
expert; the routed experts, the DeltaNet step, the attention and the
hyper-connection blocks keep their own arithmetic. Which int8 is
`i8_prefill_tier`: `token` (int8 per weight row x per token, each
256-wide block rotated) runs those GEMMs 1.7-1.9x, converted from each
weight as it is used (nothing more is held), and reads a prompt 11-13%
faster from 4K tokens, and is the default; `accurate` 2-3%. Prompt reads,
tokens a second at 1K / 4K / 16K on the Ultra with the n-gram table in
memory:

| | int8 off | `accurate` | `token` |
|---|---|---|---|
| bf16 release | 6,300 / 8,524 / 8,601 | 5,933 / 8,712 / 8,792 | 6,112 / 9,538 / 9,627 |
| 8-bit pack | 6,881 / 9,254 / 9,329 | 7,115 / 9,609 / 9,634 | 7,692 / 10,473 / 10,422 |
| MLX 4-bit | 7,394 / 9,467 / 9,493 | 7,567 / 9,700 / 9,603 | 8,257 / 10,667 / 10,636 |
| UD-Q4_K_M | 6,887 / 9,210 / 9,409 | 6,943 / 9,476 / 9,634 | 7,408 / 10,277 / 10,383 |

On the 2,605-token prompt every row's logits stay as close to the 16-bit
run as the same model in f16 is to bf16 (1.01-1.06x that distance, the
argmax moving on as many rows); unrotated (`token_plain`), 1.2-1.4x.

The gated-DeltaNet step picks, per GPU, how many value rows each
simdgroup carries (four suit a GPU of few cores, two a large one: on the
Ultra 1.33x the step), timed once a session; the results are the same to
the bit. With it, UD-Q4_K_M reads a 4K prompt at 9,648 tok/s and 10,788
with the int8 `token` tier.

On a 64 GB M4 Pro with the experts cached at 24 GB and the model on an
external Thunderbolt drive: about 93 ms a token, most of it the drive.

### Loading

On an M5 Ultra from its internal SSD, from cold, wired as text-chat
loads it, the whole load (weights, vision tower, tokenizer, the
kernels' tuning and a warm-up step):

| | read from disk | load | rate |
|---|---|---|---|
| MLX 4-bit | 20.6 GB | 1.92 s | 10.7 GB/s |
| 8-bit pack | 39.1 GB | 3.41-3.43 s | 11.4 GB/s |
| bf16 release | 72.7 GB | 6.31-6.32 s | 11.5 GB/s |
| UD-Q4_K_M | 24.6 GB | 2.48-2.56 s | 9.6-9.9 GB/s |
| AD-Q4_K_M | 25.4 GB | 2.85 s | 8.9 GB/s |

(The drive reads 13.2 GB/s.) The layers load on four threads; the
token table, the head, the MTP head, the vision tower and the tokenizer
load beside them; a GGUF's experts are read into their pools while the
layers load. The rest of a load is its first step's one-time costs,
0.14-0.38 s. A GGUF whose expert layers mix block types (AD-Q4_K_M)
holds every layer's experts at the widest layer's size: 33.5 GB of
memory for 21.3 GB of experts.
