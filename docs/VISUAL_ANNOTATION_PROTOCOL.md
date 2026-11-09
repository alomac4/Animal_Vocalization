# Visual identity annotation and frozen detection comparisons

M2 preparation only. This protocol and a cache contract are not an evaluated
visual identity system, an enrollment policy, or evidence that M1/M2 acceptance
has passed. No new detector, learned ReID model, persistent profile, host service
change, or identity ground truth is introduced by these files.

## 1. Admit recordings and freeze the protocol

Record the source SHA-256, rights/owner permission, recording/session provenance,
retention scope, original decoded frame count, frame dimensions and original PTS
table before annotation. Keep original media as primary evidence. A rendered,
resized, interpolated or enhanced video is a separate artifact with an explicit
mapping and its own hash. Unknown session or rights provenance stays unknown.

Define validation and held-out test recordings before selecting association
thresholds, crop thresholds, embedding models or retrieval examples. Group all
cuts, audio/video re-encodes, crops, frame extracts and augmented derivatives of
one recording in one split. Keep sessions separate where known; do not claim
session-held-out results when session metadata is absent. Adjacent or randomly
sampled frames from one video are not independent train/test sessions. Record
pretraining overlap as unknown unless it has actually been audited.

Write the intended use explicitly: this milestone compares within-recording
association and retrieval. It does not establish cross-recording pet identity.
Within-video offline galleries may use later frames only if the evaluation is
explicitly declared offline; they cannot support online/causal performance claims.
No held-out labels may tune association margins, thresholds or crop selection.

## 2. Human reference annotation

Start a first annotation pass without tracker IDs, breed votes, expected animal
counts or identity suggestions displayed. Inspect original frames and nearby
continuous video. Assign recording-scoped reference individual IDs only where
physical-individual continuity or visible evidence supports the identity. Species
and breed similarity do not establish an individual. The owner's reported animal
count is context, not a constraint on annotations or tracker output.

For every reviewed frame record:

- Original zero-based decoded frame index, original integer PTS, stream time base,
  presentation interval and source SHA. Never replace this clock by nominal FPS.
- Coverage: `reviewed_complete`, `reviewed_partial` or `not_reviewed`.
- Each observable animal's original half-open pixel box and category, with separate
  reference individual ID or `null` when the visible individual is unresolved.
- Visibility: clearly visible, partial occlusion, tiny/blurred, rear view, or fully
  occluded. Fully occluded objects have no fabricated observed box. Any continuity
  hypothesis across full occlusion is recorded separately and excluded from visible
  identity scoring until human evidence resolves it.
- False-object/duplicate-detector annotations and difficult negative frames. An
  empty detector list does not prove that no animal was present; only a complete
  manual review can establish an annotated no-visible-animal frame.
- Reviewer ID, annotation revision, evidence frames, adjudication state and reason
  for any uncertain identity. Do not put unrelated private owner metadata here.

Two simultaneously visible distinct animals must have distinct reference IDs
when their identity is resolved; unknown observations may remain anonymous rather
than being forced into known identities. Preserve simultaneous cannot-link evidence
and its time ranges. Check transitive contradictions before accepting tracklet
merges. A short exit, long exit, pose change or occlusion may remain unresolved.

A second reviewer checks reconnects, visually similar individuals, simultaneous
animals, duplicate detections, false objects, crop overlap and final ID mappings.
Resolve disagreements with evidence or retain `unknown`; do not manufacture a
consensus. Report actual agreement/adjudication counts when available. Do not
mark an automatic/pseudo label as `human_verified` merely because it was exported
by an annotation tool. Every trusted reference must have an actual review record.

Manual interpolation between keyframes is not a measured box on each intervening
frame. Mark interpolation provenance and human verification separately. If an
IDF1/HOTA evaluation claims dense references, manually verify all evaluated frames
or use a clearly declared reviewed subset with consistent masking. Mask unreviewed,
ambiguous, fully occluded and out-of-inventory observations; missing annotations
must not become negative ground truth. Preserve the mask in every comparison.

## 3. Keep identity and index spaces separate

| Field | Meaning and scope |
|---|---|
| `frame_index` | Original decoded presentation-order video frame, zero-based |
| `detection_id` | Original detector observation ordinal, scoped to recording/run |
| `tracklet_id` | One association algorithm's transient track output, scoped to its run |
| `visual_identity_id` | Conservative within-recording association hypothesis |
| `reference_individual_id` | Human/dataset reference physical individual, recording-scoped |
| `profile_id` | Separately consented enrollment identity; absent from M2 raw caches |
| `display_id` | Render-only label; never a source/reference identity key |

Preserve raw mappings when display IDs change. Store tracker outputs separately
from raw caches and manual reference annotations. Breed predictions and appearance
scores must never be copied into the reference individual field. Acoustic matches,
backtracked labels and other pseudo labels are not visual identity ground truth.

## 4. Freeze identical original detections

`backend/audio_visual/detection_cache.py` defines an offline standard-library
JSONL import/export contract. It does not run or integrate a detector/tracker.

The header declares schema `1.0`, recording/run IDs, media SHA-256, detector weight,
configuration and class-map SHA-256, detector version/seed, frame count and original
dimensions. Its spaces are explicitly `original_decoded_video_pixels`,
`original_decoded_presentation_order` and `unassigned_detections`.

There is exactly one frame record for every original decoded frame, including
frames with an empty detection list. Each retains integer native PTS, rational
stream time base and presentation duration. Stream time bases cannot silently
change. Presentation intervals must be positive, ordered and non-overlapping.
Do not re-index event-only frame extracts into this cache format.

Each raw observed detection has category, uncalibrated detector score and original
half-open pixel box; the cache rejects out-of-bounds, degenerate, boolean or
nonfinite values rather than silently clipping/replacing them. The producer must
use the existing validated original detector boxes and keep any upstream clipping
policy in its hashed configuration. No predicted Kalman boxes, super-resolution
coordinates, embeddings, labels, image bytes or external crop paths are stored.

Detection IDs are deterministic `det_<frame_index>_<ordinal>` keys in original
per-frame detector order. The cache enforces this format so global uniqueness
needs no growing in-memory ID registry. These are observations, not persistent
animals. A footer authenticates counts, canonical frame/observation content and
original PTS intervals through separate hashes. It does not authenticate the
truth of detector predictions or the source license.

For a fair association comparison, replay the exact same complete accepted cache
and compare media/detector/config/class-map hashes. Retain `cache_sha256`,
`observation_sha256` and `pts_sha256` in every benchmark result. An observation hash
alone is not sufficient provenance: it intentionally excludes the header's run
metadata. A different run ID can change the file hash while leaving observations
identical. Changed detections, clocks, confidence thresholds or source resolution
must not be disguised as a tracker/ReID-only comparison.

The downstream association adapter must call its sequential tracker on every
cached original frame in order, including empty lists. The current temporal
adapter enforces frame-by-frame updates; this contract does not replace it or
permit dropping silent/event-free frames. Any decoder used for appearance/motion
must deliver the matching original frame alongside the observation; rendered-frame
IDs and timing must not be substituted. No event-only tracker time-gap behavior
is implemented here.

## 5. Cache budgets and safe use

Defaults are 128 MiB per cache, 256 KiB per line, 200,000 frames, 256 detections per
frame and 16,384 pixels per dimension. These are explicit engineering ceilings,
not measured throughput or model memory claims. Limits may be tightened by the
caller. JSON duplicate fields, nonfinite constants, unsupported schemas, unknown
fields, missing/repeated frames, invalid IDs and content checksums are rejected.
No cache document can name a file path to be opened by the reader.

`write_detection_cache(path, header, frame_iterator)` validates while writing one
bounded frame at a time, fsyncs a same-directory temporary file and atomically
publishes a new file without overwriting an existing destination. The explicit
parent directory must already exist. A competing writer or dangling destination
symlink cannot replace owner data. Failed writes remove their own temporary file.

Use `DetectionCacheReader` with expected media and recording identities:

```python
with DetectionCacheReader(
    cache_path,
    expected_source_sha256=source_hash,
    expected_recording_id=recording_id,
    expected_cache_sha256=previously_recorded_cache_hash,
) as cache:
    for frame in cache:
        # Supply every frame to the offline comparison; retain original clocks.
        consume_original_observations(frame)
# Publish a benchmark result only after the context exited successfully.
accepted_summary = cache.summary
```

Import is streaming and bounded; it rejects non-regular files, symlinks on the
Linux agent platform, oversized files, incomplete footers and trailing content.
A normal early exit drains the remaining records to validate the full cache.
Frames yielded before final verification are provisional; consumers must not
publish metrics, tracker maps or trusted galleries before a successful context
exit and accepted summary. This is a corruption/provenance contract, not a
cryptographic signature or sandbox for a hostile media decoder. Retention and TTL
cleanup remain the caller's responsibility; no second job manager is introduced.

## 6. Gallery quality and initial retrieval verification

Crop only original pixels from reviewed detections. Record source/frame IDs,
original crop bounds, crop hash, decoder/preprocessing version and quality flags.
Do not use enhanced mouth details as real visual evidence. A future enhanced-crop
experiment is a separately hashed ablation, never the trusted gallery by default.

Review several diverse views where available. Mark tiny, blurred, occluded,
truncated or overlapping crops, rear views and crops containing a second animal.
Do not silently treat missing head/mouth detail as negative activity evidence.
Freeze measured quality thresholds on validation data; this protocol invents no
unmeasured blur/scale cutoff or embedding accuracy. Duplicate pixels and adjacent
near-duplicate crops do not count as independent views or enrollment evidence.

Before a full-video model run, evaluate manually reviewed same/different crop
pairs and a small ranked retrieval gallery. Include hard lookalikes, pose changes,
short and long exits, overlaps, false objects and low-quality crops. Keep query
and gallery pixels distinct and report their recording/session split semantics.
Inspect top/runner-up margins, failures and abstentions; do not force every query
to an existing individual. A crop-level retrieval result is not a whole-video
tracking result or cross-session acoustic identity result.

## 7. Evaluation and acceptance report

Compare current association with the permitted embedding comparator on the same
accepted detection cache, reference revision and ignore masks. Report actual
IDF1/HOTA using a documented metric implementation, identity switches, false
merges, fragments, false detections, missed detections and unresolved links. Keep
all raw tracklet-to-visual-identity-to-display mappings and an original-PTS visual
timeline so a reviewer can inspect failures. Fewer rendered IDs alone is not a
success metric. Disclose tiny/occluded/multi-animal and exit/reconnect subsets.

No manual labels, crop retrieval results, IDF1, HOTA, FPS or precision are created
by the cache unit tests. Until rights-cleared manually/dataset-verified reference
identities and a held-out comparison exist, M2 acceptance is unresolved. If the
embedding comparator does not improve the agreed evaluation, retain conservative
tracklets and disable automatic enrollment. Trusted audio memory remains a later,
separately validated milestone.
