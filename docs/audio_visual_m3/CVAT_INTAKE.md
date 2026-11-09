# Sparse CVAT intake for source-label review

Implemented2026-11-07. This imports existing labels; it does not manufacture
annotations, interpolate boxes, select a vocalizer or approve evaluation truth.
No real team XML was available in this workspace during implementation.

The public team's evaluator reads video-mode tracks/boxes and the exact named
attribute `Vocalization` with value `Barking`. Our independent adapter preserves
those fields while requiring original source clocks. See
[contract review](../audio_visual_model_review/uta-annotation-contract-research.md)
for upstream nominal-FPS/clip stretching/off-screen assumptions that are not used.

`backend/audio_visual/cvat.py:parse_cvat_video` requires XMLbytes, recording ID,
original sourceSHA256, complete original VideoFrame table, original width/height,
explicit allowed dog labels and an optional known integer frame offset. It does
not open paths/URLs from XML or load any model. XML `source="manual"` is preserved
but not treated as independent human review. Exact Barking is a supplied positive
declaration, not enrollment or accepted evaluation truth.

- Only supplied non-outside keyframes enter `observations`.
- Nonkeyframes and missing-keyframe-status rows remain separately available for
  later review; they are not promoted to observed boxes or silently discarded.
- Outside rows remain separate; occlusion flags remain explicit. Neither implies
  that an audible source is off-screen or that a mouth was visible.
- Missing/other vocalization values remain unknown. No negative audio labels or
  complete frame coverage are inferred from omitted boxes.
- CVAT reference IDs are scoped by recording and annotation-file hash, and are
  separate from detector/tracker/display/profile IDs. The first adapter accepts
  canonical numeric CVAT track IDs and rejects aliases such as01rather than
  collapsing them into1. Exact dog-label casing is configured, not silently folded.
- Frame indices map through an explicitly known integer source offset and actual
  PTS/durations. No FPS multiplication, gap interpolation or first/last-frame
  stretching. Resized/flipped task declarations require a geometry adapter and
  reject rather than silently scaling. Absent declarations stay caller-bound.

CLI example, with existing source inspection metadata containing `video_pts`:

```sh
/opt/venv/bin/python scripts/import_dog_cvat.py \
  --annotations /path/to/existing-video-export.xml \
  --recording-metadata /path/to/original-recording.json \
  --recording-id rec-original-source \
  --width 1280 --height 720 --dog-label dog \
  --original-frame-offset 0 \
  --output /path/to/new-import-report.json
```

Use `--dog-label Dog` if that is the actual exported class. Supply both labels
explicitly if appropriate. An integer clip offset is valid only for consecutive
original frames with unchanged coordinates; sampled/re-encoded/cropped annotation
media need a verified mapping, not a guessed offset. Dimensions must describe the
original pixel space. The CLI does not probe source media itself and records the
metadata hash; the source binding remains caller-supplied, not newly verified.

Limits:16MiB UTF8XML,2,048tracks,100,000boxes,200,000native frames; reject DTD/entities,
unsupported shapes/modes, duplicate ownership, invalid/rotated/out-of-bounds boxes,
frame/PTS inconsistencies, deep XML and oversized content. Output publication is
atomic and refuses existing reports. No framework/dependency added.

Verification:11focused tests passed. Synthetic VFR/clip-offset/occlusion/outside/
nonkeyframe/XML abuse/scope/geometry tests and an actual CLI fixture check passed;
repeat CLI correctly refused overwrite. Fixtures are synthetic schema examples,
not animal-class ground truth or real reviewed team annotations. Full backend381
successful tests,4optional model skips. No source-label accuracy or dataset
license/retention permission is established merely by successful parsing.
