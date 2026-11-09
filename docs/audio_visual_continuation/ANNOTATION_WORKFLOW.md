# Local human annotation intake

The missing supervision cannot be recovered from detector predictions. Use original
recordings with permission, retaining media and personally identifying mappings
outside the repository. No collection, upload or retention consent is inferred by
this tooling. The plan proposes a 20–30 minute pilot, including negatives, overlap,
off-screen sound, camera motion, playback and hard near-identical-animal cases.

Create a local JSON manifest with exactly these fields:

```json
{
  "schema_version": "1.0",
  "protocol": "unseen_individual",
  "recordings": [{
    "recording_id": "local-recording-id",
    "source_sha256": "<64 lowercase hexadecimal characters of original file>",
    "session_id": "opaque-session-id",
    "household_id": "opaque-household-id",
    "duplicate_group_id": "opaque-shared-content-group-id",
    "split": "train",
    "sample_rate": 48000,
    "sample_frames": 480000
  }],
  "reviews": [{
    "recording_id": "local-recording-id",
    "event_id": "human-event-id",
    "reviewer_id": "opaque-reviewer-id",
    "label_source": "human_verified",
    "start_sample": 48000,
    "end_sample": 96000,
    "category": "dog",
    "call_type": "bark",
    "source_status": "unresolvable",
    "vocalizer_ids": [],
    "visibility": "unknown",
    "occluded": false,
    "confidence": 0.5
  }]
}
```

This is a schema illustration, not a real annotation or valid source hash. Bounds
are half-open ORIGINAL decoded audio sample frames, never interleaved channel
samples, model bins or nominal video frames. This initial intake does not validate
video boxes/PTS, identity enrollment quality or consent; those require separate
review. Unknown category/call type can be the string `unknown`. Categories and call
types are human text, not inferred behavioral intent.

`source_status` is `resolved`, `unresolvable` or `negative`. Only `resolved` permits
one or more distinct, manually verified animal IDs. These are annotation identities,
not tracker/display/profile IDs. Off-screen sources may be resolved only with
independent evidence; otherwise keep them unresolvable. Negative intervals have
category/call type `none`, no animal IDs. Visibility is `visible`, `off_screen`,
`mixed` or `unknown`. Reviewer confidence describes the reviewer, not a calibrated
model probability. A syntactically valid `human_verified` claim is not independent
proof of label correctness; never relabel model suggestions to pass this check.

Assign splits before cropping. `unseen_individual` rejects shared households,
sessions, source hashes and declared duplicate groups across splits. `known_pet`
explicitly permits shared households/individuals across splits but still rejects
shared sessions, exact hashes and duplicate groups. This exception supports
separate-session enrollment evaluation; it does not permit training a backbone or
thresholds with held-out identity labels. Device separation, perceptual duplicate
search and internet-source overlap are still separate required audits. Unique
duplicate group IDs are not evidence that clips differ.

Independently review a subset using the same recording/event IDs and different
reviewer IDs; up to eight reviews per event are supported. The report retains
pairwise absolute onset/offset differences in seconds, category/call/source-status,
vocalizer-set and visibility disagreement. It does not adjudicate disagreements,
match differently named events, compute agreement for missing events, or silently
average conflicting boundaries. Track missed/extra events separately before
assigning shared event IDs. Empty reviews are permitted for an unannotated manifest
and do not declare the recording silent or exhaustively reviewed.

```sh
/opt/venv/bin/python scripts/validate_audio_visual_annotations.py \
  --annotations /path/to/private-annotations.json \
  --output /path/to/new-validation-report.json
```

Inputs are bounded to 16 MiB by the existing evaluation reader. The report binds
the input SHA-256 and refuses to overwrite any existing output. It never reads
media, modifies annotations, enrolls profiles or trains models. The report includes
opaque IDs: treat it with the same access controls as its annotations. No manifest
was created from owner frames or pseudo predictions during implementation.
