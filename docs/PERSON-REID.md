# Person re-identification with person-reid: PersonViT

**`person-reid`** (Vision) gives each person in a picture or a video frame
an **identity**: a number that stays the same when the person walks out of
view and comes back, when a tracker loses them behind someone else, or
when a video cuts away and back. It works from each person's
**appearance**: a feature vector computed from a 256×128 crop of their box.
The stage keeps a **gallery** of the identities it has seen, matches each
new box against it, and can save the gallery to a file so the identities
carry over to the next run or to another camera.

The model is **PersonViT**
([hustvl/personvit](https://github.com/hustvl/personvit), Apache-2.0): a
ViT pre-trained without labels on millions of crops of people, then
fine-tuned for re-identification on one public dataset (TransReID's recipe).
vpipe runs it on-device with its **metal-compute** backend. The crop, the
network and the feature all run on the GPU, and the checkpoint is read as
data with no Python involved. Its features match an fp32 restatement of the
release to 0.08× the release's own bf16 distance (rel-L2 0.0005–0.0006
against 0.006–0.009). Its crops are byte-identical to Pillow's.

## What you need

| | |
|---|---|
| **Machine** | Apple Silicon Mac. An M5 or later runs the GEMMs and attention on the matrix cores and can use the int8 settings. |
| **Memory** | ViT-S 43 MB of weights, ViT-B 165 MB. A forward of 16 crops needs ~9 MB (S) / ~17 MB (B) of working memory; the flip test doubles it. |
| **Disk** | The published checkpoints are F32 torch files: ~90 MB (S) / ~340 MB (B). |
| **Speed** | ms a person at 8+ persons a call. M4 Pro: S 1.3, B 4.0. Base M6: S 0.6, B 1.8 (B with `i8_gemm_tier: token` 1.1). A single person a call costs about twice that. |

## The models

`lakeAGI/PersonViTReID` holds every dataset and size as a folder, and each
is a catalogue record:

| record | trained on | notes |
|---|---|---|
| `lakeAGI/PersonViTReID-msmt-vitb` | MSMT17 | **the default to use**: 4,101 people, 15 cameras, indoor and outdoor |
| `lakeAGI/PersonViTReID-msmt-vits` | MSMT17 | a quarter of the cost, a little less discriminating |
| `-market-vitb` / `-market-vits` | Market-1501 | one campus, summer, six cameras |
| `-duke-vitb` / `-duke-vits` | DukeMTMC-reID | one campus, winter |
| `-occ_duke-vitb` / `-occ_duke-vits` | Occluded-Duke | people partly hidden |

Fetch one with `model-fetch` (graph `prepare-person-reid` fetches the
MSMT17 ViT-B, YOLOX-L and RTMW-l) or point `hf_dir`
at a folder or a `.pth` directly. The repository's root holds several
folders and is refused with their names listed.

## With the other vision stages

The stage reads the persons from a record on its `boxes` port, and hands
the same record on with every person **enriched in place**. Any of these
can feed it:

```
video-to-rgb -> yolo-detection -> byte-track -> person-reid -> pose-estimate
                                                     |
                                                     +-> overlay, embeddings
```

- **yolo-detection** alone: no track ids. Every box is matched by
  appearance, one identity per box.
- **byte-track** (recommended): a track id per box. A box whose track the
  gallery has already named keeps that identity without being asked again.
  Tracks that break (an occlusion, the person leaving) come back on a new
  track id and are named by appearance. A track that the tracker **carried
  over to someone else** (a cut, two people crossing) is caught: a crop
  good enough to judge that scores under `switch_threshold` against its
  track's identity breaks the link (`track_switch: true`) and is matched
  afresh. We measured this case: byte-track kept one track id through two
  hard cuts between two different people, and the second person scored
  0.05 against the first.
- **pose-estimate** upstream (its `poses` record on `boxes`): the record
  is a `vpipe.pose/1` record, and its keypoints judge each crop. With
  `require_torso` (default), a person is only **remembered** (made a new
  identity, added to its identity's bank of views) when both shoulders and
  both hips are visible.
- **pose-estimate** downstream (person-reid's record on its `boxes`):
  pose-estimate carries every key of a box it does not read itself onto
  the person's record, so the poses come out with `person_id`,
  `reid_similarity` and the rest.

Each person in the record handed on gains:

| key | |
|---|---|
| `person_id` | the identity, from 1; absent when no identity was named (a crop too poor to remember, unlike every known one) |
| `reid_similarity` | cosine similarity to the identity (1 for a new one) |
| `new_person` | `true` the frame the identity was made |
| `track_switch` | `true` when the box's track id belonged to someone else until now |
| `person_name` | the identity's name, when one is set in the gallery file |
| `embedding` | the feature, D numbers (`emit_embeddings`, default on) |

Other classes in a detection record (cars, ...) and boxes under
`min_box_score` are handed on untouched. Unwired `boxes`: the whole picture
is one person, and a detection record of it is written.

The `embeddings` port carries the features as one f32 [N, D] tensor a
picture (sideband `person_ids`, `track_ids`). The `overlay` port draws each
person's box in its identity's colour, with its id and name.

## Matching and remembering

A box is **matched** (given a known identity) at cosine
`match_threshold` or more: by default 0.5 on the BNNeck feature (`feature:
bnneck`, the default), 0.88 on the backbone feature (`feature: backbone`,
the release's evaluation feature, good for ranking and poor for a fixed
threshold). Within a frame each identity is given to at most one box, and
the assignment is the optimum over the frame's boxes (the Hungarian
algorithm), so two similar people are not both named the same.

A box is **remembered** only when its crop can describe a person: at
least `min_box_height` (64) pixels tall, a score of `update_min_score`
(0.5) or more, covered no more than `max_overlap` (0.5) by another
person's box, and its torso visible when a pose record says so. A crop
that cannot be remembered is still matched against known identities, but
it never creates a new one. Each identity keeps up to `bank_size` (16)
distinct views. A new view joins only when it differs from those it has,
and the oldest leaves when the bank is full. A box is matched by its best
cosine to any of them.

`forget_after` forgets an identity unseen for that many frames, and
`max_identities` caps the gallery (the longest unseen leaves first).

## The gallery file

`gallery_path` names a JSON file (`format: vpipe.reid-gallery/1`):

```json
{"format": "vpipe.reid-gallery/1", "dim": 768, "next_id": 3,
 "identities": [
   {"id": 1, "name": "ann", "seen": 412, "bank": ["<base64>", "..."]},
   {"id": 2, "seen": 97, "bank": ["<base64>"]}]}
```

Each bank entry is one view's feature as base64 of its `dim` float32
values, little-endian (exact, and about a fifth the size of decimal text);
a hand-written list of `dim` numbers is read too. The file is read at the
first picture when it exists, and written at the end of the stream (an
identity at a time, through a `.tmp`, then moved into place). Add a `name`
to an identity and it rides that identity's boxes as `person_name`. A file
from another model (another `dim`) is refused, and a file that does not
parse is left as it was (the run starts with an empty gallery and does not
write over it). A file of more identities than `max_identities` keeps its
last ones.

## Accelerated mode (M5 and later)

`i8_gemm: true` runs the backbone's block projections on the int8 GEMM
tiers. Measured on a base M6 (the MSMT17 models), against the fp32
reference, in multiples of the release's own bf16 distance:

| tier | ViT-B | ViT-S | |
|---|---|---|---|
| `accurate` | 0.8× | 0.8× | int8 only on the feed-forward's down projection, and only from 8 crops a forward (1024 rows) |
| `fast` / `token` | 1.9× | 1.7× | weights held at half the size; ViT-B 1.6× faster with `token` |
| `token_plain` | 4.5× | 5.4× | not recommended |

SageAttention is not offered: a crop is 129 tokens, too short for it to pay.

## Memory

The stage claims its weights at what the model holds. Its working set is
booked at a 1920×1080 picture and 64 persons, and revised to each
picture's size and to the most persons a picture has had. It includes:

- the model's scratch at a forward's crops;
- the crops, the box region and Pillow's resize pass;
- the picture packed to bytes, for a strided or float beat (read row by
  row, never a whole copy of the beat), and the overlay;
- each person's feature three times over: the model's output, the
  record's `embedding` and the embeddings beat;
- the gallery at its cap, `max_identities` × `bank_size` features (about
  50 MB for ViT-B at the defaults, so lower `max_identities` to book less);
- until the gallery file is read, its parse.

The gallery is let go at the end of the stream. A picture whose working
set does not fit the GPU's room or the RAM left is dropped, with a warning
and a `memory` report.

## Verification

`tools/dump_personvit_golden.py` restates the release's inference (the
TransReID ViT, the BNNeck, torchvision's crop transform) in fp32. The
repository is read as data, never run. The tests (`personvit.*`,
`person_reid.*`, `reid_gallery.*`; `VPIPE_PERSONVIT_GOLDEN`,
`VPIPE_PERSONVIT_TEST_MODEL_PATH`, and `VPIPE_RTMW_TEST_MODEL_PATH` for the
hand-off to pose-estimate) check:

- crops byte-identical to Pillow;
- features and the BNNeck under the bar;
- the gallery's assignment against brute force;
- the stage's records against the model's own features, bit for bit;
- held == booked, and growth within the booking.

Graph: `docs/pipelines/person-reid-video.vpipeline` (YOLOX-L → byte-track →
person-reid → RTMW pose).
