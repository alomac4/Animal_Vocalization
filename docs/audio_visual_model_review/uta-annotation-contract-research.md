# Compatibility review for incoming UTA/team annotations

Review date:2026-11-07. Inspected the public UTA release at commit
`06ac6b00e7c8c744daee8a4d588f8b96337a7c29`. Only this document was edited.
No upstream code was imported, run or copied into the implementation; no videos,
weights or private annotations were downloaded. **No person was contacted.**
Annotation paths may be supplied locally or publicly; no external contact is authorized.

## What the pinned release actually reads

The [full-video CVAT evaluation documentation](https://github.com/UTA-ACL2/dog_av_id_tracking/blob/06ac6b00e7c8c744daee8a4d588f8b96337a7c29/04_evaluation/README_CVAT_EVALUATION.md)
requires original video, XML, candidate predictions/tracks and a track→profile
mapping. Its [batch instructions](https://github.com/UTA-ACL2/dog_av_id_tracking/blob/06ac6b00e7c8c744daee8a4d588f8b96337a7c29/04_evaluation/README_BATCH_CVAT_EVALUATION.md)
explicitly warn that CVAT track IDs may be event fragments rather than persistent
animals. There is no inspected real annotation fixture establishing which mode
was used for any particular video. Documentation is a contract lead, not labels.

Observed parser contract, paraphrased from the pinned
[full-video evaluator](https://github.com/UTA-ACL2/dog_av_id_tracking/blob/06ac6b00e7c8c744daee8a4d588f8b96337a7c29/04_evaluation/evaluate_cvat_barker_identity.py):

- Root has video-mode `track` children; each has `box` children. Image-mode CVAT
  `image` annotations and polygons/points are not handled by this parser.
- Track `id`, `label`, `source` are recorded; the dog class label is not enforced.
- Box attributes include frame, xtl/ytl/xbr/ybr, outside, occluded and keyframe.
- Vocalization is a per-box named attribute; default matching is case-sensitive
  `Vocalization` / `Barking`. Other states are filtered out for this evaluator.
- Outside boxes are discarded; occlusion is recorded but not excluded from scoring.
- Non-numeric/missing predicted track IDs are dropped before evaluation, removing
  abstentions. Candidate/profile IDs are aligned to CVAT IDs using a Hungarian
  assignment fitted on the evaluated matched events.

The identity alignment is a scoring convention, not trusted enrollment or a
permanent animal-ID map. This project's source-set/unknown evaluation must retain
all events rather than inherit the candidate-only denominator.

## Frame and event mappings differ between scripts

These three paths must not be confused or treated as interchangeable:

| Path in pinned release | Observed mapping | Compatibility issue |
|---|---|---|
| Full-video evaluator | OpenCV FPS; seconds multiplied by FPS, floor/ceil boundaries; nearest annotation/detection within frame tolerance | No original PTS table; not valid proof of variable-frame-rate alignment |
| Clip-local XML evaluator | Numeric event suffix selects annotation folder; event-relative sample position is stretched over min/max annotated clip frames | Not an exact clip→source map; padding, sparse annotation and differently cut clips can shift it |
| Combined evaluator | Manifest `bark_id` selects clip; adds `clip_start_frame` to local annotation indices | Better explicit offset, but requires a verified source-frame relationship; its time fallback still assumes constant FPS |

The [clip-local script](https://github.com/UTA-ACL2/dog_av_id_tracking/blob/06ac6b00e7c8c744daee8a4d588f8b96337a7c29/04_evaluation/evaluate_full_dataset_clipxml.py)
normalizes bark/barking and silent/not-barking variants. It samples at most15event
positions by default; FPS is inferred from median frame/time ratio, falling back
to30. It interpolates annotation boxes between recorded rows and preserves state
only when endpoint states agree. Because outside rows were removed, this can
bridge an unobserved interval. No mouth landmarks or explicit source-visibility
field are parsed. Event visibility is computed from presence of barking boxes;
absence becomes off-screen, even when annotation completeness is unknown.

The [combined script](https://github.com/UTA-ACL2/dog_av_id_tracking/blob/06ac6b00e7c8c744daee8a4d588f8b96337a7c29/04_evaluation/evaluate_combined_dataset.py)
uses full-video XML for one dataset and per-event XML plus a CSV clip offset for
another. Annotation interpolation has a two-frame gap limit. Timing may come
from supplied event frames, frame/time ratios or a30FPS fallback. Its visibility
also depends on sampled barking boxes, not an independent off-screen label.

**Do not copy the fallback30FPS, clip stretching, missing-box→off-screen inference,
unknown-track dropping or hidden outside-gap interpolation into our canonical
adapter.** Missing source labels remain unknown; `outside=1` means that box is
outside the visible image/track extent, not that the audible source is established.
A valid XML containing only silent/unknown states is not proof the audio is silent.

## Minimal illustrative shape, not real labels

This independently constructed example demonstrates the field layout only. It is
not an approved fixture, actual dog observation or right to use any media:

```xml
<annotations>
  <track id="example-track" label="Dog" source="manual">
    <box frame="0" xtl="10" ytl="20" xbr="110" ybr="160"
         outside="0" occluded="0" keyframe="1">
      <attribute name="Vocalization">Barking</attribute>
    </box>
  </track>
</annotations>
```

The original full-video parser treats IDs as text; other upstream evaluators
coerce them to integers. A project adapter should preserve the supplied ID as an
opaque namespace-scoped string, not collapse `01`, `1` or missing IDs together.

## Incoming-label requirements for this pilot

These are our compatibility requirements, not claims about labels already
available. They can be satisfied by a read-only import of existing team exports;
no reannotation or new training should be requested until the files are inspected.
Imported labels begin as unverified caller-provided annotations. An XML
`source="manual"` value or reviewer-name field alone does not establish trusted
evaluation/enrollment truth. Trust changes require an explicit owner-declared
review/provenance record and must never be inferred from model agreement.

**Media and scope:** identify each original source file by SHA256 and recording ID;
retain annotation export hash, source revision, author/reviewer provenance,
license/allowed-use evidence and source-video/session grouping. Label-author
permission, video rights and model licenses remain distinct records. Never store
names or correspondence in public reports when opaque IDs suffice.

**Clock binding:** provide original video dimensions and whether annotations refer
to original frames, a full-video re-encode or a cut clip. Declare frame base,
frame sampling/stride/filter, CVAT task start/stop and whether boxes are interpolated.
For each clip, preserve its source video ID and exact clip-frame→original-frame
mapping, plus original PTS/time base/durations. An integer start-frame offset alone
is sufficient only when the clip preserves consecutive source frames exactly.
Cropped/resized media additionally require the box-coordinate inverse transform.
If these facts are missing, keep temporal alignment unverified; do not derive it
from a guessed FPS or the first/last annotated frame.

**Barks and truth:** provide original audio sample rate/count, bark start/end
sample frames, any audio/video offset and how it was established. If labels are
only in seconds or video frames, preserve their original values and clock first;
convert using verified media timelines, with explicit outward rounding and
half-open intervals. Confirm whether one event means a single bark or a contiguous
bark sequence. Keep automatic bark proposals separate from human audio truth.

**Vocalizer and visibility:** bind event IDs to all human-confirmed barking track
IDs, including multiple simultaneous sources. Preserve unresolvable and missing
review states. Off-screen needs an explicit reviewed event label, not absence of
a barking box. Keep silent candidate labels separate from background/negative
audio, and include non-barking visible dogs for attribution controls. An event
can have both visible and off-screen sources; do not reduce this to one Boolean.

**Identity and geometry:** declare whether a track ID means an event-local fragment,
a full-video animal or a persistent identity across sessions. Use recording/task/
track namespaces and a separate manually verified alias map when identity is known.
Do not infer stable identity from exported ID integers, Hungarian evaluation maps,
breed, a channel name or the fact that only one dog is visible. Retain every box's
outside/occluded/keyframe state, annotation source and any availability flags.
Body boxes support candidate localization; they are not mouth/head annotations.

**Mouth-motion pilot additions:** inspect whether team exports already include
head/mouth boxes, per-point face landmarks, pose/visibility flags or face crops.
If not, the existing body/source labels can still evaluate which dog was selected;
a manually reviewed mouth-region condition can test the cue without claiming
that mouths are ground-truth localized automatically. Missing per-point visibility
must not be inferred from a complete predicted landmark vector.

## What can be checked immediately when labels arrive

Inventory export formats and hashes without invoking external code; map each
annotation to its exact source, clip and clock. Count total events, resolvable
source sets, explicit off-screen/unknown cases, candidate dogs and available
mouth regions. Audit duplicate source/session groups and keep held-out footage
separate before parameter selection. Produce a conversion report with unmapped
IDs, clock ambiguities and missing-source labels; never silently repair these by
predictions. The existing audio-only intake schema is not yet a full CVAT/PTS/mouth
adapter, so structural compatibility still requires implementation and tests.

## Reproducibility and remaining uncertainty

Pinned source hashes, read as text only:

| Source | SHA256 |
|---|---|
| `evaluate_cvat_barker_identity.py` | `7c48602e1067019c91c0a6fde2c2b73f03caee075a891a097675d440a7ed624f` |
| `evaluate_full_dataset_clipxml.py` | `fc1ba554c9a862f8726cf97f90feb48518098432071314e5604ed021588e0744` |
| `evaluate_combined_dataset.py` | `53a5e72f1ca0fda31449c5a4ff2eff9974f4f81ef253e6b0b8adecbb54653101` |

No actual team annotation export has been reviewed in this task. Exact dog-label
vocabulary, event completeness, review agreement, raw media rights, global animal
aliases, clip provenance and timestamp corrections remain unverified. Public code
availability is not a license grant: the pinned repository has no inspected
LICENSE file, so its implementation is not imported. Documentation whitespace
check passed; no runtime/evaluation result is claimed from reading source.
