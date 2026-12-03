# Chat with Qwen3.8-Flash-Next (text and images) on Apple Silicon

**Qwen3.8-Flash-Next** is a sparse mixture-of-experts vision-language
model: about 180 billion parameters stored, of which a token reads a small
fraction -- ten of 512 experts a layer, a shared expert, and one row of a
51-billion-parameter n-gram table. It reads pictures as well as text and
carries its own speculative-decoding head. vpipe runs all of it on-device
through its **metal-compute** backend -- its own Metal kernels, no Python
and no third-party tensor runtime in the forward pass.

The checkpoint the pipelines name is
`mlx-community/Qwen3.8-Flash-Next-Uncensored-oQ5e-mtp`, an MLX
mixed-precision pack: the experts and the n-gram table at 5 bits, the rest
at 5 to 8 bits, the vision tower in bf16. It is 128.5 GB.

## Other packs of the model

vpipe reads the model's other MLX packs too; put the repo's name where the
pipelines name the oQ5e one (`model_path` in the prepare pipeline, `hf_dir`
in the chat pipeline).

| Pack | Size | Its layout |
|---|---|---|
| `mlx-community/Qwen3.8-Flash-Next-4bit-mtp` | 113 GB | everything 4-bit at group 32, the routers 8-bit; its MTP head's attention and shared expert in bf16 |
| `mlx-community/Qwen3.8-Flash-Next-4bit` | 112 GB | the same without the MTP head |
| `mlx-community/Qwen3.8-Flash-Next-oQ6e-mtp` | 151 GB | as the oQ5e pack, the experts at 6 bits |
| `mlx-community/Qwen3.8-Flash-Next-oQ8e-mtp` | 195 GB | the experts at 8 bits |

Any other MLX affine pack of it loads as well, whatever its widths and
groups -- with two limits. Its routed experts must be 4, 5, 6 or 8-bit at
group 32 or 64, one width throughout (the 2-bit OptiQ pack and 3-bit packs
are refused, by name). And on a box too small to hold every expert, the
expert cache needs one width and group across the layers; a pack that
mixes them loads its experts resident instead.

The 4-bit packs hold their attention and gating weights at 8 bits once
loaded (the kernels' one width), about 6 GB where they take 3 on disk;
vpipe sizes the expert cache with that in mind. The load reports the layout
it found, e.g. `Qwen3.8-Flash-Next weights: projections w8g32; router w8g32,
experts w4g32, shared expert w8g32 (fused decode); MTP head: fc dense, ...`.

## llama.cpp's GGUFs of it

vpipe also reads the model as llama.cpp writes it (GGUF architecture
`qwen4exp`): [orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF),
the same abliterated release, in these quantizations:

| quantization | download | experts held as (gate·up / down) | an expert in memory | distance from the 5-bit pack (decisive picks) | decode, ms a token |
|---|---|---|---|---|---|
| IQ3_XXS | 85.2 GB | 6 / 8 bits | 4.5 MB | 0.38 (70 of 80) | 193 |
| Q3_K_S | 88.8 GB | 8 / 4 bits | 4.5 MB | 0.44 (63) | 182 |
| IQ3_M | 89.5 GB | 4 / 8 bits | 3.7 MB | 0.33 (73) | 129 |
| Q3_K_M | 94.1 GB | 8 / 5 bits | 4.7 MB | 0.42 (64) | 206 |
| Q3_K_L | 96.7 GB | 8 / 5 bits | 4.7 MB | 0.38 (71) | 234 |
| IQ4_XS | 97.5 GB | 8 / 8 bits | 5.3 MB | 0.27 (78) | 131 (a 38 GB cache) |
| Q4_K_S | 111.8 GB | 4 / 5 bits | 3.1 MB | 0.26 (75) | 124 |
| Q4_K_M | 119.2 GB | 4 / 8 bits | 3.7 MB | 0.26 (77) | 143 |
| Q5_K_S | 127.7 GB | 5 / 5 bits | 3.5 MB | 0.18 (78) | 183 |
| Q5_K_M | 134.1 GB | 5 / 8 bits | 4.1 MB | 0.18 (77) | 167 |

The distance is an 86-token turn's logits (relative L2) from the same
release's 5-bit MLX pack (`oQ5e`) run in fp32 -- that pack's own bf16 run
is 0.07 from it, so most of what the table shows is the GGUF's
quantization; a decisive pick is a token where that reference leads by
more than half a logit. The decode is a 128-token story's second half on
an M4 Pro with 64 GB and the files on an external Thunderbolt drive, the
expert cache held at 24 GB (85-87% of picks hit): a drive's speed and a
cache's size move it more than the quantization does. Each one measured
answered a short question right and wrote a fluent story.

The repo is gated: accept its terms on Hugging Face and give
`model-fetch` your token. Each quantization is split across two or three
files; the catalogue fetches one quantization's files and registers the
first, which opens the rest. Point `hf_dir` at that first file (a
directory holding several quantizations would otherwise pick by name).

What vpipe does with the blocks:

- **The projections** (attention, the gated DeltaNet's, the hyper-
  connections', the shared expert, the embedding and the head) are held
  as 8-bit affine codes at group 32. Every block format in these files
  takes that form with its own codes -- what rounds is each group's scale
  in bf16 (0.17% of a weight), and where a format has a free offset
  (Q4_K, Q5_K, Q5_1) the offset too (~0.45%) -- except Q6_K and IQ2_S
  (two scales a group), which are re-encoded: 8-bit codes over each
  group's range, ~0.5% of a weight.
- **The routed experts** run from the expert cache as on the MLX packs,
  in the files' own blocks wherever every expert stack is one of Q8_0,
  IQ4_NL, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ3_XXS, IQ3_S, IQ2_XXS, IQ2_XS,
  IQ2_S or IQ1_M: a slot holds each expert's gate, up and down bytes as
  the file stores them, the decode's and a prefill's kernels read them as
  they are, and nothing is converted on a miss -- an expert takes its
  file's bytes. A file with another format among its experts (Q4_0, Q5_0,
  Q5_1), or `VPIPE_QWEN_GGUF_NATIVE=0`, has them converted from their
  blocks into the cache's affine layout as they are read, which is how the
  table's memory and decode columns were measured -- with their own codes,
  at the narrowest width each format takes:
  Q4_0, Q4_K and IQ3_S at 4 bits, Q5_K / Q5_0 / Q5_1 at 5, IQ3_XXS at 6,
  IQ4_XS / IQ4_NL / Q3_K / Q8_0 at 8 (a codebook or two scales a group
  need the byte). The IQ4 and Q3_K experts therefore take two to three
  times their file's bytes in memory, which a box holding every expert
  does not notice and a smaller box pays in cache hits.
- **The n-gram table** is read a row at a time from the file, as on the
  MLX packs (not held in memory: `ngram_resident` does not apply).
- **The DFlash 2 drafter** works with any of them.
- **The mmproj** (pictures, 0.9 GB) comes with every quantization's
  fetch -- each record lists it -- and alone as "GGUF mmproj F16" for a
  quantization fetched before. The GGUF loader reads a sibling
  `mmproj*.gguf` of projector `qwen3vl_merger` as the model's Qwen-VL
  tower: its merger's width checked against the model's, an mmproj with
  deepstack layers refused, the release's picture bounds (65,536 to
  16,777,216 pixels) given it, its bytes booked by the plan and counted
  beside the expert cache. No mmproj beside the GGUF: a load line says
  it reads text only. Not yet run against the reference.
  A GGUF now pays for its tower as the MLX pack does, text-only use too:
  the tower held (0.9 GB) and its scratch booked at the largest picture
  (~5.3 GB at 16.7 MP), the expert cache ~6 GB smaller than a GGUF's
  without the projector -- as the MLX pack's has been since its plan
  counted the tower's scratch. On a 64 GB Mac, a little slower to
  decode. A text-only user who wants it back removes the mmproj file
  (the record "GGUF mmproj F16" fetches it again).
- Not read: the `-MTP` builds (their draft head).

## What you need

| | |
|---|---|
| **Machine** | Apple Silicon Mac (M-series). |
| **Memory** | 64 GB is comfortable. The model need not hold all of itself: the n-gram table is read a row at a time from disk (or held in memory with `ngram_resident` where everything fits), and the routed experts (83 GB) live in a cache sized to the box -- the most-selected kept, the rest read from disk when a token picks them. Everything else is ~6 GB. |
| **Disk** | **~130 GB**, on the internal SSD: a token that misses the expert cache reads from the drive, so the drive's speed is the decode's speed. |
| **Hugging Face** | Nothing. The repo is public and needs no account or token. |

## The pipelines

- **[`prepare-qwen38-flash-next.vpipeline`](pipelines/prepare-qwen38-flash-next.vpipeline)**
  -- download the model and register it. Run once.
- **[`qwen38-flash-next-chat.vpipeline`](pipelines/qwen38-flash-next-chat.vpipeline)**
  -- the chat, text and images.
- **[`prepare-qwen38-flash-next-dflash2.vpipeline`](pipelines/prepare-qwen38-flash-next-dflash2.vpipeline)**
  and **[`qwen38-flash-next-dflash2-chat.vpipeline`](pipelines/qwen38-flash-next-dflash2-chat.vpipeline)**
  -- the same with the DFlash 2 drafter, which decodes faster (below).

Run either with `vpipe --launch <file>` from your work directory, or open it
with **Load** in the web UI's Pipeline Manager. The steps are the same as in
the [Qwen3.5 9B chat guide](QWEN35-CHAT.md), which explains the work
directory, the five-stage chat graph and the web UI in detail.

```sh
cd ~/vpipe-work
~/src/vpipe/build/apps/vpipe/vpipe --launch prepare-qwen38-flash-next.vpipeline
~/src/vpipe/build/apps/vpipe/vpipe --launch qwen38-flash-next-chat.vpipeline
```

## Chatting about a picture

`media: true` on `text-input` lets a turn carry an attachment. In a terminal
you type the marker around a path; in the web UI the attach and
drag-and-drop controls build it for you:

```
you> <|__vpipe_fs_im_start__|>/path/to/panda.png<|__vpipe_fs_im_end__|> Describe this picture in two sentences.
This watercolor illustration depicts a charming giant panda with soft
black-and-white fur, gently holding and nibbling on a fresh green bamboo
stalk. The panda's expressive eyes and slightly open mouth give it a
friendly, endearing appearance against a clean white background.
```

A picture becomes one token per 32x32 square, at its own size within the
model's processor bounds: from 65,536 pixels (a smaller one is enlarged)
to 16.7 million (a larger one is shrunk). A 1024x1024 picture is 1024
tokens; 2048x2048 is 4096 tokens, read in about 85 s on an M4 Pro; the
largest, about 16,000 tokens, needs ~5 GB beside the model while the
vision tower runs, which the chat books when it starts.

## Settings that matter

- **Speculative decoding** (`mtp`, on by default). The model's own draft
  head guesses ahead and the model checks the guesses in one pass,
  keeping the ones it agrees with. How many it guesses (none to three) is
  measured as it decodes: what each extra checked row costs against a
  plain step, and how often a guess at each position is kept -- the
  answer moves with the machine, how much of the model is in memory, and
  the text. The output is the model's own, token for token, greedy or
  sampled; only the speed changes. The draft head is primed with the
  prompt as it is read (`mtp_prefix_seed`, on by default).
- **Context copy** (with the draft head; `VPIPE_QWEN_HC_COPY=0` turns it
  off). When the reply's last six tokens occurred earlier in the
  conversation, the next pass checks the tokens that followed them there
  -- up to seven -- instead of the head's guess: a reply that quotes,
  rewrites or re-emits what it was given goes several tokens a pass. Its
  passes are timed against the head's, and while they cost more for each
  token kept it stands aside. The output is still the model's own.
- **Sampling.** The shipped pipeline uses the vendor's instruct-mode
  settings (temperature 0.7, top-p 0.8, top-k 20, presence penalty 1.5)
  with thinking off. For thinking mode the vendor recommends temperature
  1.0, top-p 0.95, top-k 20 and no presence penalty.
- **Context.** `page_tokens` x `max_pages` is how long a conversation can
  grow. Past 2051 tokens the model's full-attention layers stop attending
  every earlier token: a small indexer ranks blocks of four and each query
  reads the best 512 blocks, as the model was trained to. vpipe does the
  same, an image's blocks ranked at the image's positions.
- **Precision.** `compute_dtype: bf16` is the model's own. `f16` measured
  closer to the full-precision reference on every check here (its values
  stay far inside f16's range).
- **The n-gram table in memory** (`ngram_resident`, off by default). A
  prompt's n-gram rows are read from disk: a few hundred thousand small
  reads, most of them hidden under the GPU's work, but the first part of a
  long prompt waits for its own. With `ngram_resident: true` the table
  (38 GB in the oQ5e pack) is held in memory instead -- filled after the
  model loads, so loading takes no longer -- and the rows come from there.
  It is taken only where the model with every expert in memory and the
  table fit the machine (and `memory_limit_mb` / `expert_cache_mb`, when
  set); otherwise the rows stay on disk, and the load says which. The
  output is the same either way.

## Faster decoding: the DFlash 2 drafter

[`incoai/Qwen3.8-Flash-Next-DFlash2`](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2)
is a five-layer DFlash 2 drafter (1.2 GB) trained for this model. It reads
the model's own hidden states and drafts up to seven tokens in one forward;
the model checks the whole block at once and keeps the longest prefix it
agrees with. As with the built-in draft head, **the output is the model's
own, token for token**, greedy or sampled; only the speed changes. It
takes over from the draft head when it is set (`draft_model` on
`text-chat`, as the DFlash 2 pipelines do), and
[the Qwen3.8-27B DFlash 2 guide](QWEN38-DFLASH2.md) describes the settings
(`draft_block_size`, `draft_bits`) and how a round works.

Two things are particular to this model. The drafter conditions on five
of its layers (5, 15, 25, 35 and 45), each one's output averaged over the
model's four residual streams -- what the drafter was trained on. And
because the model hashes the token ids themselves into its n-gram table,
a round reads the drafts back before the model checks them, so the
drafter's forward and the check are two command buffers rather than one.

## What to expect

Measured on an **M4 Pro, 64 GB**, the checkpoint on the internal SSD, the
expert cache ~46 GB, 128 greedy tokens:

| | |
|---|---|
| decode right after the first prompt (the cache still filling) | ~11 tok/s (88-97 ms a token); ~13 with the draft head |
| decode, experts already cached | ~23 tok/s (44 ms a token); ~27-29 with the draft head |
| an 8,192-token prompt, the cache empty | 34-38 s |
| a 16,384-token prompt, the cache empty | 59 s |
| a 982-token image turn: prefill | 28 s |

With the DFlash 2 drafter, on a math word problem through the chat
template (greedy, the drafter held at 8 bits, which drafts as well as its
stored bf16 here):

| | decode | tokens a round |
|---|---:|---:|
| a fresh conversation (the cache still filling), `text-chat` | 9.4 tok/s | 3.4 |
| experts cached, plain decode | 20 tok/s (50 ms a token) | 1 |
| experts cached, block 4 | 32 tok/s (31 ms a token) | 3.3 |
| experts cached, block 8 (the drafter's trained block) | 21 tok/s (47 ms) | 4.8 |
| experts cached, adaptive (`draft_block_size: 0`, the default) | 31 tok/s (32 ms) | 3.2 |

A longer block keeps more tokens a round, but every row it checks routes
to ten experts in every layer, so a round's cost grows with its length --
91 ms at block 4 against 213 ms at block 8 here -- and the adaptive length
settles near 4.

The decode's cost is the drive's: a token that picks an expert the cache
lacks waits for a ~3 MB read. A machine whose memory holds every expert
decodes several times faster.

Measured on an **M5 Ultra, 256 GB**, every expert in memory (the oQ5e
checkpoint, greedy, the draft head pinned to one guess a pass -- the
count that measured fastest there):

| | plain decode | with the draft head |
|---|---:|---:|
| a 300-word story from a one-line prompt | 89.8 tok/s | 109 tok/s |
| a summary of a 7,257-token document | 82.7 tok/s | 102.5 tok/s |
| the same summary asked of that document four times over (29,000 tokens) | 81.0 tok/s | 104.2 tok/s |
| copying a 3,000-character passage it was given, one word changed | 79.7 tok/s | 184.6 tok/s (118.0 without context copy) |

Reading a prompt there (bf16, the prompt's tokens real text):

| prompt | the n-gram table from disk | `ngram_resident: true` |
|---:|---:|---:|
| 4,096 tokens | 2,924 tok/s | 4,648 tok/s |
| 8,192 tokens | 3,196 tok/s | 5,012 tok/s |
| 16,384 tokens | 3,920 tok/s | 4,951 tok/s |
| 20,000 tokens | 4,037 tok/s | 4,879 tok/s |
| 32,768 tokens | 4,360 tok/s | 4,967 tok/s |

The table in memory adds 36 GB to what the model holds (86 -> 122 GB
there) and fills in about 10 s after the load. The DFlash 2 drafter
decodes the story at 89.4 tok/s and the 7,257-token summary at 66.2: with
every expert in memory the draft head is the faster drafter, and the
DFlash drafter's own attention over a long context costs it most.

Correctness is checked against the reference implementation (transformers'
`qwen4_exp`, its layers run one at a time from the same checkpoint;
`tools/dump_qwen4_exp_golden.py`), with the reference's own bf16 run as the
bar: an 86-token conversation's logits as close to its full-precision run
as the reference's bf16 is, and every decisive pick; a 2422-token one
through the sparse attention, its block picks as close as the reference's
bf16 picks are; the draft head's predictions likewise. A picture turn: the
vision tower ten times closer to the reference's full-precision run than
its bf16 run is, and the language model reading it -- a short turn whose
every row is compared, and the picture before a 2400-token prompt, the
picture's blocks ranked by the sparse attention -- within the reference's
bf16 distance. Speculative decoding -- the draft head and the DFlash 2
drafter alike -- keeps the plain decode's tokens exactly, greedy and
sampled. The drafter itself is held to its reference implementation
(z-lab's `model.py`) on a synthetic context, closer to the reference's
full-precision run than the reference's own bf16 run is.
