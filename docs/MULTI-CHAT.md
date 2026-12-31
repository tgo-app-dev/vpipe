# Multi-client chat (`multi-chat`)

One language model serving many clients at once. The turns in flight
decode together, in one batched forward a step, and clients join and
leave between steps. Each client's conversations are kept as a tree of
contexts that share their K/V pages. The model can also fan a turn out to
sub-agents, which decode in parallel branches of that turn.

Example graph: `docs/pipelines/multi-chat-qwen35-4b.vpipeline`. It has no
request port wired, so requests come in as `chat` commands.

## Requests

A request is a FlexData object, sent either on in-port 0 or as a `chat`
command. A plain string on the port is one user turn of no conversation.

| key | meaning |
|---|---|
| `client`, `request` | echoed back (the stage numbers requests that bring none) |
| `context` | the conversation's key: the turn continues that context and leaves its end there |
| `fork` | start from the context of this name instead, leaving it as it was |
| `messages` | the whole conversation, `{role, content}` (system, user, assistant, tool) |
| `text` | one user turn, after the context's end |
| `system` | the system turn of a conversation started from `text` |
| `tools` | the host's tools, `{name, description, parameters}`. A reply that calls them ends with `tool_calls`; the stage never runs them |
| `agents` | tasks for sub-agents: the prompt is read as context and each task decodes in a branch of it |
| `max_new_tokens`, `sampler` | this turn's budget and sampler spec |
| `disable_thinking`, `reasoning_effort` | this turn's thinking mode, over the stage's (see below) |
| `stream_speed`, `stream_answer_only` | how out-port 1 streams this turn, over the stage's keys of those names |

Each request produces one record on out-port 0, and the `chat` command is
answered with the same record. The record carries:

- `client`, `request`, `context`
- `text`, plus `content`, which is the text without its thinking or
  tool-call blocks
- `tool_calls`
- `finish`: one of `stop`, `length`, `tool_calls`, `cancelled`, `stopped`
  or `error`
- `prompt_tokens`, the tokens actually read
- `reused`, the tokens shared from the tree
- `decoded`, `prefill_ms`, `decode_ms`
- `ctx_pos`
- `agents`
- `rounds`: the sub-agent rounds the turn ran
- `spec_rounds`, `drafted`, `accepted`: its speculative rounds, the
  drafts offered and kept (text-chat's `rounds`, `drafted`, `accepted`)

Out-port 1 streams the replies as they decode:
`{client, request, context, agent, text, end_of_response}`. `agent` is -1
for the request's own turn.

With `stream_answer_only`, the stream carries the answer alone: the
reasoning and (when tools are offered) the tool-call blocks are folded
out as they decode. The record keeps everything.

With `stream_speed`, each beat also carries `speed`:

- `phase`: `prefill` or `decode`;
- `prefill_tps`, `prefill_tokens`: the last prompt piece read, its rate
  and its length;
- `prefill_done`, `prefill_total`;
- `decode_tps`: this request's own rate over its last 128 tokens;
- `decoded`;
- `batch_decode_tps`, `batch`: every turn decoding now, their rates
  summed, and how many.

A turn that sends nothing for 250 ms (reasoning folded out, a long
prompt being read) gets a beat with empty `text`, so a meter keeps
moving.

Commands:

- `chat`: a request, answered with its record.
- `cancel {request | client}`: ends the request(s) within a step; the
  record's `finish` is `cancelled`.
- `contexts`: lists the tree and the page pool. `memory` says what the
  stage books by use (`weights`, `draft_weights`, `run`, `vision`,
  `media`, `spec`), the `limit`, and `kv_bytes`, what the K/V and state
  pools have grown to.
- `release {context}`: drops a context; its pages go back at once.
- `save {context, path, release}`: writes a context out -- its K/V pages
  and recurrent state, its tokens, tools and thinking mode -- and with
  `release` lets it go. The file is written whole, then moved into place.
- `restore {context, path}`: reads such a file back under a key. The next
  turn under that key reads on from it, as if it had never left.

**Thinking mode per request.** `disable_thinking` and `reasoning_effort`
on a request render its turn through a template of that mode, made once
and kept. Contexts are matched by their tokens, so a request that sends
its whole conversation as `messages` under another mode renders it
afresh and shares only what comes out the same. A `text` follow-up of a
context rendered under another mode is refused with an error naming the
context: two renderings must not mix in one context.

## Pictures, sound and video

A message's `content` (and a request's `text`) may carry attachments, in
either of two forms:

- an array of parts: strings or `{type: "text", text}`, and
  `{type: "image" | "audio" | "video", path | url | data}`. The OpenAI
  spellings `image_url`, `input_audio` and `video_url` are read too.
- a string with text-chat's media-line markers in it.

A source is one of three things:

- a local path or `file://` URL;
- a `data:` URL (base64);
- `data` / `base64` bytes.

Each attachment runs through the loaded model's own tower: Qwen3.5's
Qwen3-VL tower, Gemma-4's vision and audio towers, Pixtral, LFM3-VL, and
so on.

| attachment | how it is read |
|---|---|
| picture | at most `max_picture_tokens` (0 = the checkpoint's own bound) |
| sound | resampled to 16 kHz |
| video | from a file, at `video_fps` (default 2), at most `video_max_frames` frames (32) and `video_max_seconds` (120). A request part may set `fps` / `max_frames`. Qwen3-VL towers merge each pair of frames into one block; other towers take a block per frame, marked with its time. |

The record's `prompt_tokens` counts the attachments' rows.

What the model cannot take is dropped, and the record's `warnings` says
so. This covers:

- a modality without a tower (sound to Qwen3.5);
- a file that does not decode.

The words of the request are still answered.

Limits:

- Attachments go in user messages.
- A video goes in the turn being answered, alone: no pictures or sound
  beside it in that turn.
- Pictures and sound in EARLIER turns of a resent conversation are
  rendered where the template's turn is the answered turn's rendering
  less its generation prompt. That is checked at load, and is true for
  ChatML / Qwen and Gemma-4. The load line says which.

**In the tree.** A placeholder id is the same for every picture, so
the tree keys an attachment's rows by its content instead: its bytes,
or its file's path, size and modification time. As a result:

- A conversation resent whole, picture included, matches the context
  its first turn left behind, and reads only its new turn.
- The same conversation over another picture shares nothing past the
  system turn.

The stage remembers each attachment's token count, so a picture already
in the tree is not encoded again. Only attachments the prompt actually
reads are run through the tower.

A context is never cut short (`branch_at`) through an attachment: its
rows moved the rotary positions (mROPE), which a cut does not carry.

Encoding runs on the scheduler, between decode steps, so a large picture
or a long video holds the other clients' steps while it encodes.

Measured on Qwen3.5-4B (M4 Pro):

- Two clients asked about a red and a blue picture in one batch; both
  answered right.
- A follow-up over the first picture read 21 tokens, with 90 reused.
- A 4-second red-then-blue clip came to 319 rows and was answered "red,
  blue".

On Gemma-4 e4b:

- A spoken "the secret word is pineapple" (macOS `say`) and a picture,
  batched together, were answered "Pineapple" and "Red".
- The same clip came to 2147 rows (8 frames at about 256 each), answered
  "red, blue".

## The context tree and the ContextManager

Every context the stage keeps is a node of a tree. A node has its token
ids, its key (if any), and the node it branched from. A request starts
from the node that already holds most of its prompt. How that works
depends on what `LoadedLanguageModel::can_branch_at()` says about the
model.

**Models whose every layer is paged attention** (Llama, Ministral, dense
Qwen):

- A request can share any node's common prefix with its prompt.
- `ContextManager::branch_at(parent, n)` makes the child. It shares every
  page that covers the first `n` tokens by refcount: the last of those
  pages is shared cut short, so the child's next token lands on a fresh
  page. The parent is not changed.

**Models with a recurrent layer** (Qwen3.5's Gated DeltaNet):

- The context's state exists only at its end, so a request can only start
  from a node whose whole token list begins its prompt, and that nothing
  is still writing.
- With `share_system`, the system turn is kept as an *anchor* node, and
  every conversation under it branches from that anchor.

Admission and eviction follow the model's page pool
(`LoadedLanguageModel::kv_pool`):

- A request is admitted when the pages its prompt and reply can take are
  free, after counting what the turns already in flight may still claim.
- Otherwise it waits while other turns run. It fails only when nothing is
  running.
- `max_contexts` counts every context the stage holds: idle nodes,
  turns in flight, and their agents. A request that would pass it waits
  (it fails only when nothing is running). Agents past it start as
  others finish. A `run_agents` call that finds no room at all answers
  each task with "not run".
- When more room is wanted, or a new context would pass `max_contexts`,
  nodes that nothing needs are released oldest first, in this order:
  anonymous nodes, then anchors, then named conversations.
- `exclusive_pages(ctx)` (exposed by the `contexts` command) is what a
  release frees.

These ContextManager entry points are reached through the exec extension
`vpipe.context-tree/1` (`generative-models/context-tree-ext.h`). The
metal Qwen exec serves it. A model without it (Gemma's contiguous layout)
is kept by count only, and can only branch at a context's end.

## Batching

Each pass of the scheduler does three things:

1. Admits what the batch (`max_batch`) and the page pool allow.
2. Reads up to `prefill_chunk` prompt tokens (4096 by default) across the turns still being
   read, so a long prompt never holds back the turns that are decoding.
3. Runs one `m_batched_decode_step` over every turn that is decoding.

A model without a batched step (the hyper-connection Qwen family) decodes
the turns one at a time.

When a turn decodes alone, it uses the single-row decode kernel, which
sums in another order than the batched kernel. A near tie can therefore
go the other way depending on whether the turn ran alone or alongside
other clients. `batch_invariant: true` runs every step on the batched
kernel, so a client's reply does not depend on who else is decoding.

Measured on Qwen3.5-4B (M4 Pro, f16, greedy):

- Four clients asked for two-sentence answers.
- Together they took 51 batched steps of 4, against 168 steps one by one.
- With `batch_invariant`, all four replies are byte-identical to the same
  requests run alone.
- On the single-row kernel, three of four were identical when the batch
  ran with split-K disabled (`VPIPE_QMV_KSPLIT=1`), and four of four with
  the default split-K.

### Prefill speed

`prefill_chunk` (default 4096) trades prefill speed against how long the
turns already decoding wait. `i8_prefill` (off by default, lossy) runs the
prefill GEMMs at int8 on matrix-core GPUs, and `ngram_resident` holds a
Qwen4 / Flash-Next n-gram table in memory. Measured on the M5 Ultra
(`multi_chat_stage.prefill_bench`; ~9-10K-token prompts, prefill tok/s;
1 and 4 clients read alike):

| | chunk 1024 | 2048 | 4096 | 8192 | 8192 + i8 token |
|---|---:|---:|---:|---:|---:|
| Qwen4 AD-Q4_K_M, n-gram table in memory | 6,169 | 8,394* | 9,312* | 8,862 | 9,723 |
| Muse Glimmer Q4_K_M | 1,065 | 2,093* | 2,095* | 1,605 | 2,105 |

(* with i8 token.) Muse's own piece is 2048 rows, so nothing past it
helps; Qwen4 keeps gaining to 8192.

## Sub-agents

With `sub_agents`, the model is offered a tool, `run_agents(tasks)`. When
a reply calls it:

- Each task decodes in a branch of the caller's context, after the call:
  the whole conversation is read once and shared by page refcount.
- The agents decode batched with every other turn in flight.
- When the last agent answers, the answers are rendered as the call's tool
  result, and the caller decodes on.

Limits:

- `max_agents`: tasks per call.
- `max_agent_depth`: how deep agents may delegate in turn.
- `max_agent_rounds`: calls per turn.

A request's `agents` key fans out directly, without the model choosing to.

Measured on Qwen3.5-4B:

- A request with three tasks decoded them as one batched step of 3.
- A prompt asking the model to delegate three lookups called `run_agents`
  with three tasks, and its final answer combined the agents' answers.

## Speculative decoding

When the model carries a drafter -- an MTP head (the Qwen family), a
DFlash 2 drafter beside its GGUF (Muse Glimmer) -- or `draft_model` names
one, turns can decode a round at a time: drafts, one verify, the
agreeing prefix kept. Every verify row runs as a decode row, so each
client's greedy reply is the one its turn decodes alone, however many
clients decode beside it.

Two shapes, chosen by the model:

- **Rounds verified together.** A model that can verify several
  contexts' drafts in one forward (Muse Glimmer; the hyper-connection
  Qwen family -- Qwen4, Flash-Next -- with a DFlash 2 drafter; up to 16
  rows) runs one round of every decoding turn at once: their drafts in
  one command buffer, each conversation on its own drafter cache, then
  one forward over all of them. Muse measures the draft count per width;
  the Qwen family gives each verify row to the conversation whose next
  draft is likeliest kept (its record of kept drafts by position), while
  that chance is at least 0.3. On the Qwen family every conversation's
  block is drafted in ONE drafter forward, and a round's replays and the
  drafter's reads of the kept rows ride the next round's draft buffer.
- **A round a turn.** Otherwise each turn runs its own round in turn.

**Not through a small expert cache.** Under `speculative: auto`, a
mixture of experts whose expert cache will hold under half its routed
experts -- a cache within `memory_limit_mb` or `expert_cache_mb`, or a
box too small for them -- loads no drafter and does not speculate. A
verified draft's rows pick experts of their own, so a round reads more
of them from the SSD than it saves, and the drafter's bookings come out
of the cache. Measured on Qwen4 AD-Q4_K_M (M5 Ultra), tok/s at 1 / 2 / 3
/ 4 clients:

| limit | cache holds | plain batched | speculative |
|---|---|---|---|
| 20 GB (8 GB cache asked, 2.7 GB given) | 8% of the experts | 29.0 / 27.1 / 31.4 / 35.4 | 12.4 / 25.2 / 24.2 / 25.2 |
| 48 GB | 92%, 97-99% hits | 95.8 / 103.4 / 140.9 / 175.4 | 101.7 / 161.8 / 172.1 / 211.2 |

The decision is taken once, before the load, as the loader will size the
cache. `speculative: on` speculates anyway.

The drafter keeps a context cache per conversation it drafts for (up to
8 beside the one it follows, the least recently used given back), so
interleaved clients do not reset one another's drafts. They are booked
as `spec:<id>`. A turn's speculative state (a GDN ring's shadow slots)
goes back when the turn ends, so the run books it only for the turns
that can hold it at once: every decoding turn under `on`, a batched
verify or a model with no batched step; otherwise `speculative_max_turns`
of them (one under `auto`).

`speculative`:

- `auto` (default) speculates where rounds verify together, or where the
  model has no batched step to lose (the hyper-connection Qwen family);
  otherwise only for a lone turn, since one batched step of n rows costs
  about one step and n rounds cost a verify each. `speculative_max_turns`
  > 0 replaces the rule: speculate while at most that many turns decode.
- `on`: always. `off`: never.

`mtp` (default true) loads the drafter the model carries; `draft_model`,
`draft_bits` and `draft_block` as in text-chat.

Measured (`multi_chat_stage.speculative_turns_are_the_plain_ones`; each
client a different 1.7-1.9K-token code prompt, 256 tokens greedy; every
reply token-exact against its turn decoded alone; decode tokens a second
summed over the clients):

| | clients | plain batched | speculative |
|---|---:|---:|---:|
| Muse Glimmer Q4_K_M, DFlash 2, M5 Ultra | 1 | 41 | 138 |
| | 2 | 74 | 188 |
| | 3 | 90 | 171 |
| | 4 | 108 | 167 |
| Muse Glimmer Q4_K_M, DFlash 2, M4 Pro | 1 | 13.2 | 22.4 |
| | 4 | 27.0 | 25.2 |
| Qwen4-35B-A3B AD-Q4_K_M, MTP, M5 Ultra | 1 | 132 | 147 |
| | 4 | 130 | 170 |
| Qwen4-35B-A3B Q8_0, DFlash 2, M5 Ultra | 1 | 130 | 183 |
| | 3 | 261 | 275 |

And on coding questions (no code in the prompt, 512 tokens; the drafts
kept more often), Qwen4 Q8_0 with unsloth's DFlash 2 GGUF, M5 Ultra:

| clients | plain batched | speculative |
|---:|---:|---:|
| 1 | 137 | 236 |
| 2 | 214 | 300 |
| 3 | 271 | 327-334 |
| 4 | 326 | 372 |

Muse Glimmer Q4_K_M with its DFlash 2 drafter on the same questions
(reasoning low), M5 Ultra: 1 / 3 / 4 clients 179 / 233 / 263 tok/s
against 42 / 95 / 115 for the plain batched step on the ALU tiles
(39.5 / 104.6 / 131.3 now that plain decode takes the matrix units too,
as the verify does: one route, so a reply does not depend on the drafter
or the batch). Muse drafts TREES: a
lone turn a 16-row tree of the drafter's candidates, several turns a
tree of the rows the measured chain would take, each row verified as the
decode row at its depth (chains there: 153 / 224 / 248).

Qwen4 drafts trees too, with the same rules, at most 8 rows a turn (its
linear layers' prework holds 8 rows). Each row runs as the decode row at
its depth. Its keys and QSA's pooled keys are read along its path, its
DeltaNet state continues from its parent's, and its n-gram history is its
path's. The kept path is then moved into place. The gain is smaller than
Muse's, because every extra verify row routes to experts of its own. On
the M5 Ultra (Q8_0, unsloth's DFlash 2 GGUF, reasoning low, chains / trees,
tok/s): coding questions 1 / 2 / 3 / 4 clients 182 / 272 / 319 / 338 ->
189 / 276 / 334 / 357; code reading 1 / 3 clients 165 / 258 -> 166 / 266;
the three edits (reasoning off) 489 -> 498. `VPIPE_QWEN_HC_TREE=<rows>`
sets a lone turn's tree (0: chains).

Where a reply copies what it was given, rounds keep far more. Three
clients each asking for 3,000 characters of code back with a change
("Output the complete code, nothing else", reasoning off), Qwen4 Q8_0,
M5 Ultra: 510-550 tok/s against 270 for the plain batched step, 14.6 to
17.5 tokens a round. Two things carry it: a turn whose next tokens
already appear in its conversation is verified from that copy with no
draft at all, and a round verifies up to 32 rows across the turns (a
turn's rows at most 8).

Prefill is the same either way (M5 Ultra: Muse ~1,050-1,090 tok/s, Qwen4
~4,800-5,400). On the M5 the verify rows run on the matrix units, so 16
rows cost about one decode step; on the M4 Pro they run on the ALU and
cost about a row each, so at 4 clients the batched step is as fast.
Qwen4's batched step and batched rounds keep every row a decode row; its
MTP head has no batched round (a round a turn: +12-31%). What bounds the
rounds there is bandwidth: the routed experts a verify reads grow with
its rows (21.5 distinct experts a layer at 3 rows, 39 at 8), so the gain
follows how many drafts are kept.

## Memory

`memory_limit_mb` caps what the stage holds in all: the model's weights
as held, its expert cache, the run arena, the vision tower's encode, the
attachments, the speculative caches and a named drafter. A mixture of
experts sizes its expert cache within what the rest leaves (the stage's
own bookings come first); a dense model loads whole whatever the limit.
`expert_cache_mb` caps the cache itself, within the limit. `far_memory`,
`wire_weights`, `mtp_model` and `vision_model` mean what they mean on
text-chat.

**Beside other graphs.** A host that keeps this graph running while it
launches others (a picture on another lane) needs those launches to count
what the chat holds. Every launch's plan begins by dropping the
declarations, so the stage keeps its weights and arenas on the model
manager's books as standing holdings
(`GenerativeModelManager::hold_standing`). They are declared again in
every later launch's plan, and weighed where a warm model is weighed,
until the graph stops. In the memory report, the stage's and its model's
buffers are listed under the checkpoint by use: `weights`, `experts`,
`kv`, `scratch`.

The stage claims through `lm_claims`:

- the model's weights;
- one run arena (`lm:<dir>`). It covers the whole page pool, the state
  of `max_contexts` contexts (each holds its own recurrent state, about
  49 MB on Qwen3.5-4B), and the prefill and decode scratch;
- the vision tower's encode (`vision:<id>`), at the largest picture it
  admits (or `max_picture_tokens`);
- the attachments (`media:<id>`): what is decoded during an encode, and
  the rows held until they are read. A launch books the larger of a
  picture at the tower's bound and a video at `video_max_frames` 1080p
  frames. The arena is revised upward, before a tower makes rows, when
  more is held at once.

The K/V pool itself grows as pages are claimed, up to `max_pages`.

Measured on Qwen3.5-4B (M4 Pro), with the model loaded first so only the
run grows: 12 clients, a request with three agents, three pictures (one
at 2048^2) and a video. The device grew 1266 MB, 20 contexts were held
at most, and the booking's own terms at 20 contexts come to 4221 MB. The
default launch books 6730 MB. Attachments peaked at 20.9 MB against 348
MB booked, and nothing was left held once the replies were out
(`multi_chat_stage.a_run_allocates_what_it_books`).

Not booked: a request's own bytes in the queue (base64 attachments
included), and frames of a source larger than 1080p beyond what the
revision catches before the tower runs.

**Speculative decoding** adds to `spec:<id>`: a DFlash drafter's cache
per conversation (at most eight kept aside), and the context-copy index
of each decoding turn (about 80 bytes a token of its conversation).
A model with linear layers (Qwen3.5 and after) keeps two more copies of
a context's recurrent state while that context is in a forward. On the
hyper-connection models (Qwen4, Flash-Next) those copies go back to a
shared pool once the forward or round has waited, so only the contexts
in one round (at most 16) hold them. Measured on the M5 Ultra with four
clients (`multi_chat_stage.a_speculative_run_allocates_what_it_books`):
Qwen4 Q8_0 grew 1071 MB against 15446 booked, Muse Glimmer Q4_K_M 572 MB
against 3808.

**A box that cannot hold every expert.** A mixture-of-experts model
loads its routed experts into a cache sized to what the plan leaves,
and reads the rest from the SSD when a token picks them. The stage's
bookings come first, so a smaller `max_contexts` or
`max_picture_tokens` leaves the cache more room. On a 24 GB box Qwen4's
AD-Q4_K_M runs every way: plain, batched, and speculative with its
DFlash 2 drafter, every reply token-exact. Three clients decode 7-8
tok/s in all, measured on an M4 Pro limited to 24 GB, internal SSD.
That figure is set by the drive. A token misses about 180 of its 320
expert picks, each 3.2 MB. Growing the cache from 0.8 GB (the default
64 contexts) to 2.8 GB (8 contexts, pictures up to 4,096 tokens) raised
the hit rate from 28% to 43%, and decode only from 7.0 to 7.9 tok/s.
Speculation gains little there: each verify row reads experts of its
own.

## Tests

`multi_chat_stage.*`, `multi_chat_host.*`, `chat_context_tree.*`, and
`context_manager.branch_at_*`. The host cases (`multi_chat_host.*`) take
`VPIPE_MULTI_CHAT_HOST_MODEL` (else the Qwen3.5 model),
`VPIPE_MULTI_CHAT_HOST_DRAFT`, and `VPIPE_MULTI_CHAT_HOST_CFG`, a JSON
object of stage keys, which the speculative case also reads. The model cases need
`VPIPE_QWEN35_TEST_MODEL_PATH`; the speculative case
`VPIPE_MULTI_CHAT_SPEC_MODEL` (a model with a drafter; optionally
`VPIPE_MULTI_CHAT_SPEC_DRAFT`, `_USERS` "1,2,3,4", `_TOKENS`, `_CHARS`,
`_TEXT` a prompt file); the sound case
`VPIPE_GEMMA4_TEST_MODEL_PATH` and macOS `say`; the video case the
`ffmpeg` command (it writes its clip).
