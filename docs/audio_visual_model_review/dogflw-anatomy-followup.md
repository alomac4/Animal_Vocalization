# DogFLW lip-index follow-up

Reviewed 2026-11-07. No model/data downloads, new dependencies, training, researcher
contact, credentials or access bypass. This document is the only edited file.

The author-linked 2024 schema now supplies explicit anatomical names. Together
with the pinned model's order-preserving loader and output contract, it supports
an experimental **predicted separation between indices 38 and 41**. This resolves
the documented schema ambiguity; it does not validate the predictions, visibility,
a mouth-open classifier, physical AV alignment or barking-source attribution.

## Newly accessible primary source

The [arXiv v1 paper](https://arxiv.org/html/2405.11501v1), section 2, links a
[different public author spreadsheet](https://docs.google.com/spreadsheets/d/1M0fFfigULMu-qup-PjmE6_n_tzAJcZDiSGxMrCo6_ck/edit?usp=sharing)
from the blocked manual URL in the earlier review. Its explicit landmark-number
column runs from 0 through 45. Spreadsheet row ordinals are separate: point 38 is
sheet row 40, and point 41 is row 43. The following small excerpt preserves that
column and its names exactly, including the author's spelling:

| Zero-based landmark number | Author's name |
|---:|---|
| 18 | `eye.left.outer` |
| 19 | `eye.right.outer` |
| 35 | `nose.bottom` |
| 36 | `wiskerspad.left.middle` |
| 37 | `wiskerspad.right.middle` |
| 38 | `lip.upper.middle` |
| 39 | `lip.left.corner` |
| 40 | `lip.right.corner` |
| 41 | `lip.lower.middle` |
| 42 | `chin` |
| 43 | `lip.left.upper.middleof(42)and(41)` |
| 44 | `lip.right.upper.middleof(43)and(41)` |
| 45 | `tongue.tip` |

The mid-lip descriptions distinguish the opposing lip edges. Point 41 can be
below the tongue in an open mouth; it is not the tongue tip. Some embedded
cross-references in names/descriptions retain inconsistent numbering: use the
explicit number column, not those parenthetical references. The old 35–45
coordinate envelope mixes nose, whisker pads, lips, chin and tongue. It remains a
coarse facial-region proposal, never pure lip aperture.

Source snapshot: SHA-256 of the **transcribed excerpt**, not the publisher file:
`0efcf58b7ce2273460d85801840451ffd72d2cdfc6e78e04b78c550c41959a3a`.
Canonicalization is UTF-8 `json.dumps(rows, ensure_ascii=False, separators=(',', ':'))`,
where `rows` is the ordered list of `[number, exact_name]` pairs in the table.
Ordinary CSV export returned a proxy403; no publisher-file hash is claimed.
The public page was readable through the web tool. No inaccessible endpoint was
bypassed.

## Model-array order evidence

Pinned [training source](https://github.com/hugocornellier/dog-face-landmarks-training/blob/82097b5f5368b137c54c69e7361e1509b3cf6330/scripts/train_dog_face_landmarks.py):

- `load_split_records`, lines 1823–1854, takes the annotation's `landmarks` list
  directly, retaining iteration order while cleaning coordinates.
- `build_tf_dataset`, lines 1902–1905, flattens consecutive x/y pairs in that order.
- Export/sanity/metadata, lines 2791–2905 and 2944–2958, retain the coordinate
  output and describe consecutive pairs for points 0 through 45.
- The flip permutation fixes 38 and 41, swaps 18/19, 39/40 and 43/44, consistent
  with the primary schema. This corroborates order; symmetry alone would not
  identify the anatomy.

The [pinned model card](https://huggingface.co/hugocornellier/dog-face-landmarks/blob/ffe69649279e0c226e7061f917550ca8608abbfe/README.md)
and [pinned inference renderer](https://github.com/hugocornellier/dog-face-landmarks-training/blob/82097b5f5368b137c54c69e7361e1509b3cf6330/scripts/infer_dog_landmarks_tflite.py)
confirm 92 consecutive normalized coordinates reshaped to 46 x/y pairs, with no
semantic permutation. The local acquired card SHA-256 is
`8e75a6c78245ed12cb7b6c3a7fd87286444bb1667cd8e7a39c638af33f667e31`.
The supported local landmark artifact remains SHA-256
`4036cd3d332f75be99e267b414ab74e08d4c3a2d4e123d5df7db543b995dcaca`.
No claim is made for arbitrary 46-point models or future reordered schemas.

No original training-label sample was newly acquired or independently checked
against a named annotated image. The conclusion is documented schema/order
support, not empirical landmark accuracy. The earlier review remains a record of
what was then inaccessible; its claim that no exact names could be read is now
superseded by this specific newly accessible author link.

## Consequence for a bounded experiment

A diagnostic can report Euclidean predicted 38–41 separation with explicit
normalization, source/model hashes and unavailable quality states. Eye-corner
indices 18/19 are documented for an IOD denominator, but hidden far-side eyes may
still be estimated. A 0–34 RMS-radius denominator instead includes ears, brows,
eyes, snout and nose: it is not a rigid-head or breed-independent aperture scale.
Head pose, moving ears, fur and perspective can alter either denominator.

Do not assign a universal opening threshold or call separation a probability.
Require reviewed visibility/pose/size for observational claims; a complete output
vector does not establish those conditions. Keep nose/whisker/tongue controls
separate, compare shifted/shuffled audio and panting, and leave source unknown.
The [2025 paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12218811/) explicitly
allows estimated coordinates for hidden anatomy, so names alone cannot supply
visibility. No new training is required merely to calculate this diagnostic.
