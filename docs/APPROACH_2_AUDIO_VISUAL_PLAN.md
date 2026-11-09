# Approach 2: animal vocalizer attribution and acoustic identity memory

> Current priority (owner clarification, 2026-11-07): run the
> [dog-only mouth-motion/audio pilot](DOG_VOCALIZER_PILOT_PLAN.md) to test approach
> effectiveness and processing cost. Other behavior, additional species, persistent
> identity and separation are deferred. The broader plan below is retained as a
> future research reference; its full scope is not the immediate pilot deliverable.

**Owner-approved direction:** dog-first, multi-species-ready, offline uploaded-video
processing on the PC backend. This document is a coding-agent handoff, not a claim
that the research pipeline is implemented. Prepared November 4, 2026.

Host root: `C:\Work\Classes\Animal_Vocalization`.
Sandbox root: `/workspace/Animal_Vocalization`.
Resolve all relative paths below against the applicable root.

## 1. Mission and deliverables

For every audible animal vocalization, output:

1. Start/end audio sample frames and corresponding original video-frame indices.
2. Coarse animal category and vocalization type, allowing simultaneous categories.
3. A ranked list of visible candidate animals, or off-screen/unknown/ambiguous.
4. An optional stable individual profile, distinct from detector and tracker IDs.
5. Separate confidence values for event, category, attribution and identity.
6. An optional isolated waveform when separation passes its own quality gates.
7. Separate behavior/context predictions; never present inferred intent as fact.
8. Traceable, reversible retrospective identity suggestions for earlier events.

The central idea is to learn an animal's acoustic profile from trustworthy
audio-visual observations, then recognize it in other events, including events
where it is not visible. Do not assume this works perfectly across vocalizations,
recording devices, environments, individuals or species.

### Non-goals for the first version

- Universal detailed biological species recognition.
- Guaranteed attribution, emotion decoding, veterinary diagnosis or translation.
- Sound distance from a single microphone or Depth Pro-based audio localization.
- Whole-video segmentation, large video transformers or depth as default stages.
- On-phone training or running the complete model stack on the mobile device.
- Persistent household recording retention without explicit owner consent.
- Simultaneous source separation of two same-species animals without evaluation.

## 2. Verified local starting point

Inspect these existing files before implementation:

| File | Current role / integration constraint |
|---|---|
| `backend/worker.py` | Dog detection, crop breed inference, two-pass rendering; currently muxes original audio rather than analyzing it |
| `backend/tracking.py` | Confirmed tracks, appearance heuristics, fragment linking, final display-ID mapping |
| `backend/temporal_tracking.py` | OC-SORT/BoT-SORT/FastTracker adapter; requires every frame sequentially, including empty frames |
| `backend/frame_batches.py` | Bounded prefetch; preserve memory bounds and decoder ownership |
| `backend/jobs.py` | Job lifecycle, subprocess inference, expiration/cancellation |
| `backend/settings.py` | Serving config; CUDA requirements and local secret config |
| `backend/app.py` | Existing authenticated API; retain backward compatibility |
| `backend/DOG_IDENTITY_RESEARCH.md` | ReID candidates, known identity failure modes and evaluation proposals |
| `backend/DISTANCE_ESTIMATION.md` | Historical distance method; currently disabled |
| `mobile/package.json`, `mobile/AGENTS.md` | Expo/React Native/TypeScript with version-specific constraints |
| `Benchmarks/Bark_recog_model/Bark Timing Review/` | Existing audio review artifacts; not a reproducible trained inference module |

The documented five-dog clip produced 28 OC-SORT identities; fewer IDs alone do
not prove correct identity. Fix/evaluate association before trusting automatic
sound enrollment. Current appearance descriptors are not learned animal ReID.
Breed votes must never become identity ground truth.

Existing packages include PyTorch 2.7.1, torchvision 0.22.1, Ultralytics 8.4.173,
lap 0.5.12, Pillow, FastAPI, uvicorn, httpx and imageio-ffmpeg. YAMNet, TensorFlow,
audio-specific libraries and new ReID models are NOT confirmed installed. Keep
new experimental dependencies separate and pinned after compatibility testing.

The source has Windows paths, PowerShell launchers, local secrets, nested mobile
Git metadata and external E: dataset references. A Linux copy is not automatically
a fully functional serving deployment. Port paths deliberately; do not silently
run original host configuration or reconfigure the live service.

## 3. Research basis and limits

Primary reference [R1] proposes an unusually close dog audio-visual identity
pipeline. It reports 61.83% visible-event localization and 91.33% visible/off-screen
F1 on 46 videos with 213 bark events. Its eight-frame mean baseline obtained
73.3% multi-dog top-1; five enrollment barks yielded 65.36% known-dog acoustic
accuracy versus 40.69% with one. These are author results on their protocols,
NOT predictions for this project. Small benchmark size and domain shift require
independent validation. Locate code through the paper; confirm licenses for
code, checkpoints and original videos separately before copying anything.

YAMNet [R2] is already pretrained on 521 AudioSet classes. It accepts mono 16 kHz
audio and supplies scores/embeddings from roughly 0.96-second windows at 0.48-second
hops. This is a category router and proposal generator, not precise boundary
ground truth or an individual-animal encoder. Sigmoid class scores are not
automatically calibrated probabilities of correct species identity.

PANNs [R3] supplies PyTorch tagging and sound-event models; do not infer precise
temporal accuracy merely from dense interpolated output frames. Benchmark an
actual SED checkpoint against strongly labeled events.

## 4. Architecture

```text
input video + optional user-known pet profiles
  |
  +-- media inspection -> original video PTS table + source audio stream clock
  |
  +-- audio extraction -> original-rate waveform + separately resampled model view
  |     -> coarse multi-label proposals -> refined event boundaries + quality
  |
  +-- existing visual detector/tracker -> observed animal tracklets
  |     -> sparse original-crop ReID -> constrained persistent identity hypotheses
  |
  +-- for each event: gather time-aligned candidate tracklet crops
        -> visual active-vocalizer baseline
        -> audio-motion synchrony / candidate-conditioned AV ranker
        -> off-screen, unknown, multi-source hypotheses
        -> calibrated fusion and abstention
        -> species-specific call-type/context heads as appropriate
        -> optional overlap separation + candidate verification
        -> quality-controlled enrollment from trusted observations only
        -> acoustic profile scoring for other events
        -> reversible within-video backtracking
        -> annotated video + JSONL + optional source stems + diagnostics
```

### 4.1 Distinguish identity spaces

- `tracklet_id`: transient visual tracker output, scoped to one recording/run.
- `visual_identity_id`: constrained association of tracklets within a recording.
- `profile_id`: explicitly enrolled individual, possibly across recordings.
- `display_id`: presentation-only number; may change after postprocessing.
- `event_id`: stable event key; cannot be derived solely from a mutable label.
- `source_stream_id`: separated waveform slot; never automatically an animal ID.

Keep the original mappings when final display IDs are renumbered. Never key
sound memory by the rendered `Dog #1` label alone. Names are user metadata.

### 4.2 Event and visual scheduling

Run a lightweight audio pass first. Expand event windows with approximately
0.5-1 second of context for synchrony experiments. Gather eight uniformly sampled
candidate crops as the initial visual baseline; compare 4/8/12 in ablations.
Short calls require full local frame cadence for motion analysis, not 1 FPS.
Sparse ReID can start at 0.5-1 second intervals and uncertain reconnect points.
These are proposed cadences, not measured performance guarantees.

Reuse full-video detections if the UI needs full-video boxes. Event gating saves
the added attribution cost; it does not make the existing all-frame detector and
rendering cost disappear. Never skip tracker update calls in the current adapter.
An event-only mode would need its own explicit tracker/time-gap behavior.

### 4.3 Visual identity

Start with current OC-SORT and cache identical detections for fair comparisons.
Add a small tested pretrained visual embedding comparator before any large model.
Candidate references: official DINOv2 baseline, MiewID model card, and the research
comparators in `backend/DOG_IDENTITY_RESEARCH.md`. Review licenses and remote code;
never enable `trust_remote_code` blindly.

Use several original, high-quality views per identity; include pose diversity.
Reject tiny/blurred/occluded/overlapping crops from trusted galleries. Use temporal
continuity and position for short gaps; appearance for longer gaps with margins.
Forbid merging tracklets of distinct animals visible simultaneously, including
transitive contradictions. Do not force a known animal count or breed match.
Keep ambiguous links unresolved; expose a future owner-correction mechanism.

Do not use super-resolution hallucinated mouth details as ground-truth vocal motion.
Original crops are the primary evidence; enhanced crops are a separate ablation.

### 4.4 Visible-vocalizer model

Baseline A: time-overlap/species compatible candidates + abstention, no claim of
causal ownership. Baseline B: compact per-frame image embeddings + logistic head
with eight-frame mean. Baseline C: head/body motion correlated with audio envelope.

Improvement D: audio embedding + candidate video embedding + synchrony features
fed into a small candidate-scoring head. A dog head/mouth detector may be needed;
whole-box upper-half is only a measured fallback, not a universal anatomy rule.
AP-10K provides body pose [R11], not guaranteed fine mouth landmarks.

Suggested feature groups:

- Audio event/call-type embedding, envelope, onset sequence and quality.
- Head crop feature sequence, local frame difference / flow, mouth aperture if reliable.
- Camera/global-motion compensated relative movement.
- Track continuity, visibility fraction, crop scale, blur and occlusion flags.
- Species compatibility and separate acoustic/visual identity scores.
- Missing-feature masks; missing mouth evidence must not mean silent.

For single-source events rank candidates plus a learned off-screen/none class.
For overlapping events allow multiple independent candidate scores. A source
may be visible but unresolvable; distinguish that from definitely off-screen.
Optimize cross-entropy/ranking loss only where annotations support one source;
use masked BCE for true multi-source labels. Calibrate on held-out recordings.

### 4.5 Synchronization and negatives

Preserve PTS and measured offset. Search a bounded relative time shift only on
training/validation data; do not hide upload desynchronization with unrestricted
per-event shift fitting. Reflections, lip motion lead/lag, frame exposure and
audio buffering mean exact zero lag is not guaranteed.

Mandatory negative sets:

1. Same event, wrong animal from the same frame.
2. Same animal, adjacent non-vocal motion.
3. Correct crop with audio shifted +/-0.25, 0.5 and 1 seconds where valid.
4. Dog panting/yawning/chewing during another dog's bark.
5. Visible silent animals and genuine off-screen sound.
6. TV/playback/toy sounds and speech/music overlays.
7. Occluded faces, rear views and insufficient crop resolution.
8. Camera pan or shake producing global motion on all candidates.

If an audio-shuffle or mute ablation leaves attribution unchanged, investigate
visual shortcut learning rather than claiming effective audio-visual fusion.

### 4.6 Acoustic identity memory

Baseline: frozen general-audio embedding + cosine similarity, marked exploratory.
Next: dog-specific encoder/contrastive projection using identity-labeled training
data. Never assume human speaker encoders or YAMNet embeddings identify dogs.
Use bark-type-specific prototypes and several enrollment examples across sessions.

Build separate call-type prototype banks with sample provenance and quality.
Store encoder hash/version, preprocessing config, embedding dimension and sample
hash. Do not compare incompatible encoder versions or silently mix embeddings.
Similarity is not identity probability. Tune score threshold plus runner-up margin
on known/unknown validation animals. Aggregate independent clean events before
accepting an off-screen identity; one repeated waveform is not independent evidence.

Provisional default: 1-2 observations form a provisional bank; 3-4 a candidate bank;
at least five diverse, trusted observations allow validation for a trusted bank.
This is a safety policy to test, not a statistical guarantee of correctness.

Do not enroll mixture embeddings when multiple animals vocalize. Separation output
may contain leakage or erase identity; only enroll after independent quality tests.

### 4.7 Trust, conflicts and backtracking

Keep evidence roles separate:

- `human_verified`: manually checked source identity, eligible as trusted anchor.
- `av_high_confidence`: calibrated AV evidence, provisional enrollment only until
  the enrollment policy passes independently validated precision.
- `acoustic_match`: identity suggestion, never independent enrollment evidence.
- `backtracked_pseudo`: retrospective hypothesis, never trusted ground truth.

An acoustic match must not raise its own similarity by feeding its embedding back
into the profile. Backtracked labels must never recursively train or enroll the
same memory. Use evidence dependency IDs to prevent cycles.

If audio and visual identity disagree, record `modality_conflict`; do not merge
profiles. Run at most a bounded two-pass within-video inference initially:

1. Direct AV anchors and frozen profile construction.
2. Match remaining events against the frozen trusted profile version.

Every profile update/version has added/removed enrollment IDs and a reason.
Relabel suggestions have old label, new label, profile version, evidence IDs,
threshold config and timestamp. Removal of a bad anchor invalidates all dependent
labels. Support dry-run, review, acceptance and rollback. Reconstruct from the
event ledger rather than overwriting the only copy of annotations.

### 4.8 Optional source separation

Detection and attribution are NOT waveform extraction. Preserve the original
requirement for isolated sound as a separately benchmarked stage:

- Trigger on overlap/noisy ambiguity, not on every event by default.
- First tackle dog versus background with paired UTA stems [R6].
- Generic synthetic mixture training can use FUSS [R14] after license review.
- Same-species simultaneous dogs require extra data and identity-conditioned tests.
- Unknown source count and output permutation must be represented explicitly.
- Report separation quality, leakage and attribution change; do not treat cleaner
  sound as inherently more identity-faithful.

Evaluate SI-SDR improvement on aligned clean references, event retention and
downstream identification with/without separation. Do not compute source metrics
against nonexistent clean references for real uncontrolled videos.

## 5. Timeline and data contracts

### 5.1 Canonical timing

All intervals are zero-based and half-open: `[start, end)`.
Keep original-rate sample frames as canonical audio boundaries:

```python
start_sample = floor(start_seconds * original_sample_rate)
end_sample = ceil(end_seconds * original_sample_rate)
```

A sample frame contains one sample per channel. Preserve original channels for
future spatial experiments; produce mono resampled model inputs separately.
Record resampling ratio, input/output sample counts, stream start PTS/time base,
any trim/padding and encoder delay handling. Clamp to valid decoded bounds.

For a feature hop `H`, `floor(start_model_sample/H)` and
`ceil(end_model_sample/H)` describe feature indices only after window centering,
padding and receptive-field conventions are documented. YAMNet output indices
are not 10 ms sample frames. Never use its 0.48-second hop as precise onset truth.

For video create a table with decoded frame index, original PTS, time base,
presentation start and duration. Select frames whose presentation intervals
intersect the event after audio/video clock alignment. On variable-frame-rate
video use this table, not nominal FPS multiplication. Keep any normalized render
frame mapping separate from original-frame annotations.

### 5.2 Recording metadata

```json
{
  "schema_version": "1.0",
  "recording_id": "rec_0001",
  "source_sha256": "computed_at_ingest",
  "original_audio_sample_rate": 48000,
  "original_audio_channels": 2,
  "audio_sample_frames": 480000,
  "model_audio_sample_rate": 16000,
  "video_frame_count": 300,
  "video_pts_table": "rec_0001/video_pts.jsonl",
  "sync": {"offset_seconds": 0.0, "status": "unverified"},
  "retention_policy": "ephemeral_job_default"
}
```

### 5.3 Event example (illustrative, not measured probabilities)

```json
{
  "schema_version": "1.0",
  "recording_id": "rec_0001",
  "event_id": "evt_0007",
  "start_sample": 60000,
  "end_sample": 96000,
  "sample_rate": 48000,
  "original_video_frame_start": 37,
  "original_video_frame_end_exclusive": 60,
  "category_scores": {"dog": 0.9, "bird": 0.1},
  "vocalization": "bark",
  "event_score": 0.93,
  "overlap_status": "single_source_candidate",
  "source_visibility": "ambiguous",
  "candidate_scores": [
    {"tracklet_id": "track_12", "visual_identity_id": "visual_3", "score": 0.7},
    {"tracklet_id": "track_18", "visual_identity_id": "visual_5", "score": 0.2}
  ],
  "unknown_source_score": 0.1,
  "assigned_profile_id": null,
  "attribution_status": "abstained",
  "identity_status": "unknown",
  "quality": {"occluded": false, "clipped_audio": false},
  "label_source": "direct_inference",
  "evidence_ids": [],
  "model_versions": {"event": "model_hash", "attribution": "model_hash"},
  "separated_audio": null,
  "behavior_predictions": []
}
```

Use nullable fields with explicit statuses, not fabricated IDs or confidence=0
to mean missing. A schema validator must check finite scores, valid indices,
matching sample rate, unique IDs, legal enum states and dependency references.
Export JSONL for events and CSV for simple timeline consumers. Overlapping rows
are valid; do not force a mutually-exclusive single-label timeline.

### 5.4 Profile and ledger storage

Initially prefer append-only JSONL plus NPZ arrays and an index manifest rather
than adding an external vector database. A handful of pets needs only normalized
matrix cosine search. Atomic writes, file locks, per-owner namespacing, schema
migration and deletion propagation are required before multi-job persistence.

Profiles include: profile UUID, species category, optional owner name, visual
gallery references, call-type prototypes, trusted/provisional enrollment IDs,
encoder versions, profile version, creation/update time and consent/retention scope.
No cross-user matching, enrollment or automatic identity merging.

## 6. Dataset and model acquisition register

**Do not download everything.** Start with cards/metadata and a small approved
subset. Record exact URL, revision, license text/hash, original media rights,
compressed/expanded size, annotation semantics, preprocessing and split provenance.
Dataset license does not automatically license upstream YouTube content or weights.
If a license is absent/unclear, mark blocked for redistribution/commercial use.

| Priority/resource | Use | Annotation limitations / access gate |
|---|---|---|
| P0: owner videos + bark review artifacts | In-domain event/source/identity benchmark | Current predictions are not truth; manually annotate, obtain permission |
| P1: UTA AV dog paper/code [R1] | Closest reference and external benchmark | Small benchmark; inspect current artifact availability and license before reuse |
| P1: Barkopedia Vocal Detection [R4] | Strong event boundaries, noisy dog intervals | Not visual active-dog labels; license confirmation required |
| P1: DogSpeak [R5] | Dog identity contrastive learning / enrollment evaluation | CC BY-NC-SA 4.0 per card; background/session leakage risk |
| P2: UTA Dog Vocal Separation [R6] | Dog-versus-background paired separation | MIT-listed card; not a guarantee of per-dog separation |
| P2: Barkopedia Activity/Environment [R7] | Later call-context expert | Clip labels, not fine vocalizer ownership; confirm derivation/license |
| P2: Voxaboxen [R8] | Event-detection framework plus linked bioacoustic data | Code declares AGPL-3.0; dataset/weights licenses separate; owner review before adoption |
| P2: V33DA [R9] | Research caller attribution and candidate-aware AV design | Card declares CC BY 4.0; controlled zebra-finch setup differs from phone videos; verify artifacts before use |
| P3: Animal Kingdom [R10] | Behavior pretraining | Behavior labels do not establish sound ownership; access/terms review |
| P3: AP-10K [R11] | Body/head pose experiments | Mammal body keypoints, not detailed mouth anatomy |
| P3: AnimalTrack [R12] | Tracking evaluation | Not a vocalization/source-attribution dataset |
| Research-only comparator: PetFace [R13] | Visual identity/face baseline | Noncommercial research terms for data/code/models; not default shipping model |
| P3: FUSS [R14] | Generic separation pretraining | Synthetic mixture distribution differs from real animal overlap |
| P3: BirdNET [R15] | Bird-specialist adapter | Code MIT; models CC BY-NC-SA 4.0 per repository; no individual identity guarantee |
| P3: CatMeows [R16] | Initial cat call/identity experiments | Small controlled domain; not broad multi-cat AV attribution |

V33DA is an optional research branch, not a Phase 1 dependency. Do not build a
critical milestone around unverified package imports or training scripts; attempt
small artifact/schema inspection first. Generic human active-speaker models may
provide design ideas but cannot be presumed to work on animal faces.

### 6.1 Required custom annotation set

Public resources do not remove the need for our own source-attributed phone videos.
Pilot proposal: 20-30 minutes from multiple sessions and several animals; annotate
all animal events and representative silence/negative intervals. Expand only after
annotation time and model failures are known. A later target of 1,000-3,000 events
is a data-budget proposal, not a guaranteed sufficiency threshold.

For each event annotate category, call type, onset/offset, all true vocalizers,
visibility, candidate boxes/track identity, occlusion and confidence. Use
`unresolvable` if a human cannot establish source; do not force labels. Independently
double-review a subset; report inter-annotator disagreement and boundary variance.
Include near-identical animals, off-screen barks, camera movement, silent mouth
motion, overlap and playback. Enrollment examples need individually verified source.

### 6.2 Leakage-safe splits

- Split by source video/session/household before event cropping or augmentation.
- Never distribute adjacent frames/crops from one event across train and test.
- Separate unseen-individual generalization from known-pet enrollment scenarios.
- In known-pet evaluation, enroll from different sessions/devices where possible.
- Keep video/channel/background identities from trivially predicting animal identity.
- Hash exact and perceptual duplicates across sources; detect shared internet clips.
- Maintain train, validation/calibration and locked final test sets.
- Backtracking can use later events only in an explicitly offline protocol; it is
  forbidden future leakage in a claimed online/causal benchmark.
- A test identity's labels must never train the backbone or threshold selector.
- Report sample counts, individual counts, video counts and confidence intervals.

## 7. Evaluation and promotion policy

### Metrics by stage

| Stage | Required metrics |
|---|---|
| Events | Precision/recall/F1, onset/offset error, false alarms/minute, overlap recall; fixed matching/collar rules |
| Category | Macro F1, mAP for multi-label events, unknown rejection, per-category confusion |
| Visual association | HOTA/IDF1, switches, fragmentation, false merges, visibility coverage; use TrackEval [R17] where appropriate |
| Attribution | Candidate top-1/top-2, multi-animal-only top-1, off-screen precision/recall, multi-source recall |
| Calibration | Reliability plots, Brier/ECE where meaningful, risk-coverage and abstention curves |
| Acoustic identity | EER, known top-1, unknown false accepts, DIR at 1% FAR, enrollment-size curves |
| Separation | SI-SDRi with valid stems; source leakage, missing calls, downstream identity change |
| Backtracking | Suggestion precision, error propagation, rollback completeness, coverage |
| Runtime | Wall time/video minute, per-stage time, event cost, throughput, peak allocated/reserved VRAM, CPU/RAM/disk |

Mandatory ablations: audio-only, visual-only, synchrony-only, AV fusion, no-memory,
trusted memory, with/without separation; 4/8/12 frames; correct/shifted/shuffled
audio; original/enhanced crops; all events versus accepted-only risk/coverage.
Compare identical input detections and datasets. Always report rejected coverage.

### Proposed release gates (owner review, not measured results)

- All deterministic, schema, security and regression tests pass.
- Synchronization fixtures map exact known sample/frame events correctly, including
  VFR and deliberate offsets, with no cumulative drift.
- AV accepted-source precision target >=95% with a statistically adequate held-out
  sample and disclosed coverage; otherwise keep attribution experimental/abstaining.
- Unknown identity FAR target <=1% under specified held-out negative protocol;
  report confidence interval and denominator; never extrapolate a tiny sample.
- No increased false merges versus the selected visual baseline; improve IDF1 or
  document the precision/coverage tradeoff accepted by the owner.
- Backtracked suggestions cannot silently become trusted enrollment; rollback test
  removes all dependent suggestions after anchor revocation.
- Audio-disabled existing app output/API remains compatible.
- Runtime/VRAM improvement verified on the RTX 4090 rather than borrowed paper FPS.

If gates are not met, retain usable event labels with unknown source and publish
failure examples. Do not lower thresholds on final test data merely to pass.

## 8. Compute, storage and dependency strategy

The hardware target is the existing RTX 4090 PC; one owner-controlled experimental
job at a time, no simultaneous training competing with serving without approval.
Start frozen encoders + small heads. Cache original crops, compact embeddings,
PTS and detections with content/version hashes; avoid full-resolution frame caches
unless bounded. Process overlapping windows once and reuse features.

The Phase 0 container is CPU by default, 6 CPUs/12 GiB RAM. `-Gpu` grants CUDA device
access, not additional Linux privilege; it is a larger attack surface. GPU inference
requires compatible PyTorch wheels and driver. The sandbox does not preinstall new
audio models or all existing ML dependencies. Freeze tested dependency locks after
the first reproducible setup; do not upgrade the live Windows environment.

Recommended experiment environment: PyTorch primary. Run original TensorFlow
YAMNet in a separate environment/process if dependency conflicts arise. Compare a
PyTorch PANNs implementation instead of performing an unvalidated model conversion.
Do not load arbitrary pickled checkpoints or model remote code before provenance
review. Keep CPU deterministic fixtures independent of model/network availability.

Planning budgets: begin with <=2 GB approved new downloads, <=20 GB experiment
artifacts and one short <=30 minute GPU experiment. These are stop-and-review
budgets, not capacity/performance predictions. Full datasets can be much larger.
The external E: datasets are NOT mounted into the agent. Import an approved subset
through an owner-run snapshot transfer when needed.

## 9. Implementation layout (proposed, create only when milestone starts)

```text
backend/audio_visual/
  __init__.py
  contracts.py             # dataclasses/validation; explicit ID/time spaces
  media.py                 # ffprobe, PCM extraction, original PTS and clock mapping
  events.py                # proposal/refinement/merging; multi-label intervals
  categories.py            # category map, aggregation and calibration metadata
  candidates.py            # observed-track windows and quality filters
  visual_identity.py       # sparse galleries and constrained association adapter
  synchrony.py             # local motion and audio alignment baselines
  attribution.py           # candidate scoring and unknown/offscreen decisions
  profiles.py              # versioned trusted/provisional profile banks
  backtracking.py          # frozen-pass suggestions, dependencies and rollback
  separation.py            # optional model adapter and quality gates
  behaviors.py             # independent later behavior outputs
  pipeline.py              # bounded staged orchestration, cancellation
  export.py                # JSONL/CSV/stem metadata
configs/audio_visual.json
scripts/benchmark_audio_visual.py
scripts/train_active_vocalizer.py
scripts/train_acoustic_identity.py
scripts/evaluate_audio_visual.py
backend/tests/test_av_*.py
docs/IMPLEMENTATION_STATUS.md
docs/DATASET_REGISTER.md
docs/EXPERIMENTS.md
```

Adapt names to the code discovered at implementation; avoid a second parallel job
manager or API framework. Use argument lists for subprocesses, bounded input and
timeouts, sanitized errors, atomic writes, cancellation propagation and TTL cleanup.

## 10. Milestones and acceptance criteria

### Milestone effort/resource and rollback register

These are initial engineering planning ranges, NOT measured runtime or promised
delivery dates. Annotation/rights review can dominate elapsed time. Each GPU
stage starts with the <=30-minute pilot budget in section 8; revise estimates
from actual memory and throughput. Downloads still require approval.

| Milestone | Proposed effort | Initial resource budget | Rollback / human-review trigger |
|---|---|---|---|
| M0 | 1-2 focused days | CPU; >=20 GB free for image/two project copies/transfer/export; measured source ~4.52 GB | Stop agent, discard work only; clean rebuild/revoke login if compromise suspected |
| M1 | 2-4 days plus labels | <=2 GB new downloads, CPU fixtures; <=4 GB proposed VRAM pilot | Disable audio flag, retain original mux; stop for clock drift or non-reproducible labels |
| M2 | 3-7 days plus labels | <=8 GB proposed VRAM; sparse crops, cached detections; <=5 GB cache | Keep current tracker/unresolved tracklets; no enrollment if false merges increase |
| M3 | 5-10 days plus labels | Frozen encoder/small head; <=12 GB proposed VRAM; <=10 GB crop cache | Event-only/unknown output; stop if shuffled-audio tests reveal shortcuts |
| M4 | 4-8 days plus split audit | <=8 GB proposed VRAM; small local profile matrices | Revoke provisional profiles, keep direct AV; stop if unknown rejection fails |
| M5 | 2-4 days | CPU ledger/profile operations; no new model | Replay prior trusted profile, invalidate dependent suggestions atomically |
| M6 | 5-10+ days, stem-dependent | <=12 GB proposed VRAM; batch one, bounded windows | Disable separation, retain original waveform; stop for identity leakage/call loss |
| M7 | 3-7 days plus phone test | Existing backend/mobile envs; one job; preserve serving budget | Default-off flags/additive API; restore prior deployment config |
| M8 | Scope per species after M7 | New model/data budget reviewed separately | Disable adapter, retain unknown identity; block unclear licenses |

These are per-experiment ceilings, not simultaneous reservations or claims that
any proposed model fits. If minimum measured footprint exceeds them, request a
revised budget. Never silently reduce test coverage or compete with live training.
Per-stage files are in section 9; every milestone adds corresponding
`backend/tests/test_av_*.py` tests and updates the status/experiment/license docs.

### Phase 0 / M0: isolated reproducible agent workspace

**Current deliverables:** `docker/codex/`, host lifecycle scripts, snapshot scanner,
root `AGENTS.md`, this plan, sandbox config example and unit tests.

1. Build pinned Codex CLI image with no repository build context or secrets.
2. Snapshot current working files, not just Git HEAD; include mobile changes.
3. Exclude live config, environments, original history/hooks, native builds,
   runtime/log/output folders, archives, link targets and credential files.
4. Hash included files and reject detected secret patterns/known live token.
5. Create golden volume and disposable work volume; seed fresh sanitized Git.
6. Agent mounts only work/home/Python named volumes; no golden/host/socket mounts.
7. Enforce non-root, dropped capabilities, read-only rootfs, bounded resources,
   no-new-privileges, internal network and allowlisted public HTTPS proxy.
8. Verify host and in-container constraints. Preserve results and real limitations.

Acceptance: snapshot tests + PowerShell parsing + Compose validation + real image
build + manifest/hash verification + isolation smoke + Codex version/login-help
check. GPU check optional and labeled separately. Interactive authentication and
a real Codex conversation require owner login and are not automated proof.

**Do not rotate the live backend token automatically.** Exclude it and recommend
owner-coordinated rotation, because the mobile app must receive the new token.
Current snapshots are sanitized working-state backups, not complete system backups.
Recovery baseline is owner-controlled, not immutable against the host Docker admin.

### Phase 1 / M1: media clocks, contracts and coarse audio baseline

Deliver contracts, media adapter, event/category modules and CPU tests. Create
status/register docs. Inspect ffprobe availability and add versioned command logs.

Tests: synthetic click/bark-like timing fixture; 44.1/48 kHz; mono/stereo; missing
audio; silence; very short/truncated media; clipping; nonzero stream starts; VFR;
offset and resampling; bounds/half-open rules; malformed media; cancellation.
Keep true fixture labels separate from synthetic audio class expectations.

Then install one approved pretrained baseline, compare YAMNet and a PyTorch option
on a small licensed subset. Map actual class IDs from the supplied class map, not
guessed label strings. Preserve top-k categories; avoid routing irreversible errors.
Refine onsets with a separately evaluated event model, not an energy heuristic
presented as strong ground truth.

Acceptance: reproducible CLI emits validated events/sample/video indices, audio-
only/category metrics and timings; no source identities assigned; existing tests pass.

### Phase 2 / M2: visual identity prerequisite

Deliver a cached-detection benchmark, annotation protocol, sparse ReID adapter and
tracklet-to-identity map. Run small crop retrieval verification before full video.
Compare existing association with one permitted embedding model on the same cache.

Tests: simultaneous-identity cannot-link including transitive chains, ambiguous
runner-up, pose change, occlusion, short/long exit, breed mismatch, false object,
tiny crop, duplicate detection and final display-ID remapping.

Acceptance: IDF1/HOTA/error report on held-out manually labeled clips and visual
timeline. If not improved, keep conservative tracklets and disable auto enrollment.

### Phase 3 / M3: active visible-vocalizer attribution

Deliver candidate extraction, eight-frame baseline, synchrony baseline and AV
ranker interface. Label the small owner-data pilot and verify source rights. Train
only small heads first. Include explicit missing/unresolvable/offscreen negatives.

Tests: correct versus wrong dog; time shifts; moving silent animal; single visible
silent dog with offscreen bark; camera motion; occlusion; zero/many candidates;
VFR and padded windows; overlap with two true sources; end-of-video event.

Acceptance: grouped held-out metrics, calibration/risk-coverage, multi-dog subset,
shuffle ablations and per-event diagnostic review. No trusted memory yet.

### Phase 4 / M4: acoustic identity and controlled enrollment

Deliver versioned profile store, call-type prototypes, open-set matching and
enrollment quality policy. Evaluate general embeddings before fine-tuning a
species-specific metric encoder. Train/test identity and session splits explicitly.

Tests: unknown animal rejection; runner-up margin; stale encoder versions; mixture
rejection; duplicate recording rejection; corrupt profile; low-quality anchor;
cross-owner isolation; concurrent writes; deletion; modality conflict.

Acceptance: 1/3/5+ enrollment curves, known accuracy/EER/FAR/DIR, held-out sessions
and in-domain pilot results. Owner opts into persistent storage separately.

### Phase 5 / M5: safe offline backtracking

Deliver dry-run suggestions, frozen-profile second pass, evidence dependency ledger,
profile version revocation and deterministic rollback. Start within one video;
cross-video processing requires explicit profile/persistence consent.

Tests: changing/removing an anchor; rejecting cyclic evidence; pseudo-label cannot
enroll itself; repeated pass idempotence; contradictory AV source; unknown cluster
with no anchor; profile deletion; no future labels in online evaluation.

Acceptance: before/after coverage/precision report and zero residual dependent
labels after rollback. Suggestions remain visibly provisional until approved.

### Phase 6 / M6: overlap and optional extraction

Deliver overlap gating, independent multi-source labels, separation adapter and
reference-aware metrics. Start dog versus noise; do not infer dog identity from
the unordered separator output slot. Synthetic mix stems preserve exact boundaries.

Tests: dog+bird, dog+speech, two dogs, unknown source count, separator permutation,
leakage, no-dog noise, source clipping, alignment and tail preservation.

Acceptance: downstream event/attribution/identity ablations, SI-SDRi only where
stems exist, audible examples and measured added latency; default remains off if
it degrades identity or fails cost-benefit review.

### Phase 7 / M7: call-specific behavior and application integration

Deliver independent behavior heads and additive event/source metadata behind
feature flags. Integrate with existing job lifecycle, status and export API.
Mobile UI shows uncertainty and permits optional correction; do not replace stable
breed statistics or require an APK for server-only experimental output.

Tests: older client compatibility, authenticated export, path traversal, upload
limits, cancellation, expiration cleanup, concurrent profile access, absent audio,
audio-disabled byte/schema regressions, unauthorized profile access and consent.

Acceptance: full backend/mobile test suites plus real GPU/media smoke; manually
test phone upload/playback/download and owner profile deletion. Behavior results
must be evaluated separately; no invented emotion confidence.

### Phase 8 / M8: multi-species adapters and release review

General category recognition is multi-species from M1; full active-source identity
starts with dogs. Add cats, then bird adapters only after dog milestones are stable.
Species-specific sample rate, head ROI, call duration, quality gates and profiles
are configuration/adapter responsibilities. Tiny birds require different visual
resolution and may need a dedicated detector; don't assume the dog detector sees them.

Acceptance: per-species held-out evaluation, license manifest, resource limits,
deployment rollback, privacy/consent and failure-mode documentation. Unknown
species always supported; never force categories into dog/cat/bird.

## 11. Test execution and reporting

From `/workspace/Animal_Vocalization` after dependencies are installed:

```sh
python -m unittest discover -s tests -v
python -m unittest discover -s backend/tests -v
cd mobile
npm ci
npm run typecheck
npm test
```

New CLI modules must support `--help`, fixed seeds, explicit config, explicit
data/output paths and dry-run where destructive output would be possible. Model
download/integration tests are opt-in and must not make ordinary unit tests network-
dependent. Benchmark scripts save version hashes, split IDs, hardware, media hashes,
configuration, wall time, memory and error counts; no silent exception skipping.

For each milestone update status with actual files, commands, exit codes, test
counts/skips, dataset license decisions, metrics, failures and next step. Commit
milestone-sized changes inside the sandbox. Never push automatically.

## 12. Phase 0 operating and security rules

Read `docker/codex/README.md` for actual launch/reset/export commands. The host
scripts are the trusted control plane. Do not run agent-modified copies on Windows
without reviewing them. Codex has no Docker socket; it cannot request new mounts
through the provided environment. Never grant it host shell/IDE tools alongside
the isolated CLI session.

The agent may modify/destroy its work/home/Python volumes and may read its own
Codex auth cache. HTTPS allowlisting is not protection against exfiltration to an
allowed user-content service. DNS and Docker/kernel/GPU vulnerabilities remain
outside the accidental-file-damage threat model. Use a dedicated VM/account if
processing hostile repositories or needing a stronger boundary. Resource limits
do not impose a strict disk quota; monitor Docker Desktop disk use on the host.

Golden volume is absent from agent mounts. Reset work restores project files but
preserves home/auth/Python volumes; after suspected compromise perform an owner-
controlled clean rebuild and revoke credentials rather than trusting a work reset.
Do not copy original Git history into the sandbox or share login-cache files.

Exports are untrusted tar archives. Never extract automatically over the original
tree; inspect paths, symlinks, scripts, dependencies and diffs in a separate review
directory first. Original live app, weights and host environment stay unchanged.

## 13. Stop conditions requiring owner review

- New dependency/framework, ambiguous license, remote model code or model pickle.
- Download beyond the approved budget, paid API, cloud compute or credential request.
- Live host token rotation, service restart, hardware contention or external import.
- Persistent profiles/recordings, cross-video identity or user-data publication.
- Failed security checks, unexpected mount/network, attempted host command.
- Final evaluation leakage, unstable IDs, calibration failure or excessive false merges.
- A stage cannot improve on its simple baseline within the agreed experiment budget.

Do not replace these with blanket confidence thresholds. Explain the blocker,
provide options and keep safe partial output where possible.

## 14. Initial Codex instruction

```text
Read /workspace/Animal_Vocalization/AGENTS.md,
/workspace/Animal_Vocalization/docs/APPROACH_2_AUDIO_VISUAL_PLAN.md and
/workspace/Animal_Vocalization/docker/codex/README.md.
Inspect the actual Phase 0 status, then start the first incomplete milestone.
Work on one milestone at a time, preserve existing functionality, add tests,
run the stated acceptance checks and record real results in
/workspace/Animal_Vocalization/docs/IMPLEMENTATION_STATUS.md.
Stop after that milestone's acceptance report; do not begin the next milestone
without explicit owner instruction.
No large downloads, unclear-license reuse, live service changes or persistent
pet enrollment without owner approval. Keep uncertain attribution unknown.
```

## 15. Primary-source register

Verify availability, revisions and current terms again before acquisition. Source
links are evidence/discovery references, not blanket permission to copy artifacts.

- [R1] UTA AV dog identification, October 14, 2026:
  https://arxiv.org/abs/2610.21011 and https://arxiv.org/html/2610.21011v1
  Repository linked by paper: https://github.com/UTA-ACL2/dog_av_id_tracking
- [R2] Official YAMNet source and class map:
  https://github.com/tensorflow/models/tree/master/research/audioset/yamnet
  Tutorial: https://www.tensorflow.org/hub/tutorials/yamnet
- [R3] PANNs author repository: https://github.com/qiuqiangkong/audioset_tagging_cnn
- [R4] https://huggingface.co/datasets/ArlingtonCL2/Barkopedia-Dog-Vocal-Detection
- [R5] https://huggingface.co/datasets/ArlingtonCL2/DogSpeak_Dataset
- [R6] https://huggingface.co/datasets/ArlingtonCL2/Dog-Vocal-Separation
- [R7] https://huggingface.co/datasets/ArlingtonCL2/Barkopedia_Dog_Act_Env
- [R8] https://github.com/earthspecies/voxaboxen
- [R9] https://huggingface.co/datasets/songbirdini/v33da (optional; verify access/schema)
- [R10] https://github.com/SUTDCV/Animal-Kingdom
- [R11] https://github.com/AlexTheBad/AP-10K
- [R12] https://hengfan2010.github.io/projects/AnimalTrack/
- [R13] https://github.com/mapooon/PetFace
- [R14] https://github.com/google-research/sound-separation/blob/master/datasets/fuss/FUSS_license_doc/README.md
- [R15] https://github.com/birdnet-team/BirdNET-Analyzer
- [R16] https://zenodo.org/records/4008297 (CatMeows; inspect record/current license)
- [R17] https://github.com/JonathonLuiten/TrackEval
- [R18] Codex authentication: https://developers.openai.com/codex/auth
- [R19] Codex external-container security:
  https://learn.chatgpt.com/docs/agent-approvals-security
- [R20] Docker security: https://docs.docker.com/engine/security/

## 16. Definition of done

Primary cards/repositories above were rechecked during Phase 0, not downloaded or
approved for shipping. The previous AnimalTrack GitHub address returned 404 and
has been replaced with the author project site. Voxaboxen is a framework, not a
single permissively licensed dataset. V33DA's public card is available, but no
training script/model availability is implied. See each acquisition gate.

The project is done only when held-out source attribution and unknown rejection
meet reviewed acceptance gates, timing/export is correct, identity memory cannot
self-contaminate, all dependent labels roll back, existing app behavior survives,
runtime is measured, licenses are approved and the owner can reproduce results
and safely export/review code from the sandbox. A rendered box, an attractive
timeline or a lower identity count alone is not evidence of success.