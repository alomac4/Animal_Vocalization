# DogFLW anatomical-index verification

Current follow-up: [author-sheet and pinned model-order verification](dogflw-anatomy-followup.md)
resolved the documented zero-based upper/lower lip midpoints as38and41.
The decision below records the earlier blocked review and is superseded for
schema-index identification only. Landmark visibility, prediction accuracy and
physical mouth opening remain unverified;35–45includes surrounding anatomy.

Review date:2026-11-07. This is a source-verification result, not an inference
benchmark. Only this document was edited. No dataset, model weights, new packages,
training, authentication or researcher contact was used for this review.

## Decision

**The exact mapping of model output indices35–45 to upper/lower lips, jaw, chin,
tongue and surrounding anatomy is not verified. Do not implement a named lip-pair
aperture formula from those indices yet.** Index numbers below are zero-based
Python/model output positions. Published anatomical labels, paper figure positions
and output-array positions are distinct until an explicit correspondence is read.

A coordinate envelope of35–45 may be retained as a publisher-rendered provisional
region proposal, with explicit manual overlay review. It is not an automatically
verified mouth ROI and its vertical span is not a mouth-opening measurement.

## Primary evidence and limits

The [original Scientific Reports paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12218811/)
(DOI10.1038/s41598-025-07040-3), section“Landmark scheme”, says Figure1 presents
the anatomical scheme and links a comprehensive annotation manual. Figure1 names
mouth anatomy, but the accessible article text does not give an output index table.
Importantly, section“Annotation” explicitly says partially occluded faces were
included and hidden landmark locations estimated. Therefore output coordinates
on a far-side lip, closed/occluded mouth or turned-away head cannot be interpreted
as observations of that anatomy. Their motion may reflect model prediction error.

Author-provided manual locations:

- [Paper supplementary XLSX](https://pmc.ncbi.nlm.nih.gov/articles/instance/12218811/bin/41598_2025_7040_MOESM1_ESM.xlsx), advertised71KB.
- The article's [short manual link](https://rb.gy/r6srv9), which redirects to
  [the Google spreadsheet](https://docs.google.com/spreadsheets/d/10egvbyme7UcSXtUn5U_xuR5fVK9BXxmT/edit).
- [Publisher Figure1](https://www.nature.com/articles/s41598-025-07040-3/figures/1).

The live manual contents could not be read here: PMC supplementary/figure access
returned a browser-check page, the Google link was inaccessible, and ordinary
bounded requests to its public export and publisher supplement returned403 in
this environment. The publisher figure/PDF redirected to an inaccessible identity
endpoint. No login, captcha bypass, alternate credentials or terms acceptance was
attempted. A search-indexed publisher PDF representation shows anatomical names,
not model-output positions; this is insufficient to resolve the numeric mapping.

The [original dataset repository](https://github.com/martvelge/DogFLW) contains a
README, license and example montage, not an explicit46-row name/index map or manual
in its inspected tree. Its README describes46points while an example JSON comment
says48coordinates; do not infer a different ordering from that documentation typo.

## Why the model publisher's comments cannot settle it

Pinned [training inference renderer](https://github.com/hugocornellier/dog-face-landmarks-training/blob/82097b5f5368b137c54c69e7361e1509b3cf6330/scripts/infer_dog_landmarks_tflite.py):
13,397bytes, SHA256
`ec6a2866d26fca145f68d1a0517b9566386e33b3338d2994a3eba3ce2fbe657c`.

The grouping code calls35–45 `mouth`, and32–34 participate in its `nose_tip`
group. But its introductory comment calls0–13 eyes whereas the actual drawing
lists them as ears. These comments expressly describe geometry inference;
they are not the dataset authors' anatomical annotation specification. Exact
upper/lower lip points cannot be recovered reliably from a broad color group.

Pinned [Dart definitions](https://github.com/hugocornellier/dog_detection/blob/ba74ebd42cc3f501c55ab7c3078ceed9f1790f5b/lib/src/types.dart):
13,672bytes, SHA256
`eaf9e5d6260be47a4270c424d5ec8a592b6025c3a0543dc16a94dd3762aa5442`.

They give32–45 generic numbered mouth/chin names rather than upper/lower lip
semantics. A left/right flip permutation identifies mirror pairs, not which
anatomy each point follows. Neither an overlay that looks plausible on one dog
nor a symmetric flip map proves a lip-aperture pairing across head poses.

## Safe experiment while the exact mapping remains unresolved

The following are proposed conservative operating rules, not published model
accuracy guarantees or calibrated numerical thresholds:

1. Keep the face/crop/original-frame transforms and the full46predicted points.
   Record `anatomical_index_mapping_verified=false` separately from whether the
   model executed correctly. Never silently clip points to make the ROI plausible.
2. Use the35–45 envelope only to propose a region. Review overlays on original
   pixels at the start, end and representative mouth/head poses in every pilot
   track. Confirm it follows the visible mouth and does not mainly capture nose,
   whiskers, tongue tip or chin. Save manual reviewer/provenance, not source labels.
3. If that proposal fails, use a manually specified mouth rectangle/polygon on
   the original frames, with sampled/keyframe annotations and explicit availability
   masks. Mark this as a manual-localization/oracle condition. A tracked/interpolated
   rectangle remains a hypothesis and requires reinspection after head rotation,
   occlusion or rapid motion. Do not interpolate across missing observations.
4. Extract pixel motion within the reviewed region. Retain a non-mouth head-region
   motion control and the whole-dog control. Head translation/rotation, camera
   motion, crop resizing and detector jitter must not be relabeled lip movement.
   Anatomically named keypoint distances stay unavailable; do not replace them
   with `max_y-min_y` of an unverified point group.
5. In side profiles, use only the genuinely visible mouth region when it can be
   manually verified, and mark the condition as profile. Hidden far-side points
   are unavailable evidence. Do not require symmetry or assume a predicted second
   lip/corner is visible. Do not compare profile aperture against frontal distances.
6. Turned-away, fur-covered, tiny, blurred, cropped or occluded mouth regions remain
   unavailable. A complete coordinate vector is not per-point visibility evidence.
   If only pixels of a cheek/nose are visible, call the measurement local face
   motion rather than mouth motion and do not attribute a bark from it alone.
7. Evaluate audio-aligned motion against shifted/shuffled audio, panting/yawning
   and silent-mouth negatives. Keep uncertain or simultaneous candidates unknown.
   Neither manual region quality nor a sound alignment score establishes the
   human-confirmed source identity needed for the final evaluation.

## What would resolve the map

Read the author manual's actual ordered labels and compare that ordering with the
training dataset loader's original label arrays, retaining exact source/revision
and zero/one-based conversion. Check several original annotated frontal and
profile/open-mouth examples with explicit visibility. Only after both the naming
and array order agree should named lip distances be enabled. When manual data
becomes normally accessible, this review can continue without changing any model
weights or retraining. No guessed numeric pairing is supplied in this report.

Documentation verification: primary links and two pinned publisher source files
read; source-file hashes reproduced; whitespace check passed. No anatomical index
mapping or mouth-opening accuracy is claimed.
