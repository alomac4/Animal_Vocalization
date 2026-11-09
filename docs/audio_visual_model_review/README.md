# Pretrained event-detector review and failure diagnosis — 2026-11-06

## Actual diagnosis, without another test-set tuning pass

Added `scripts/diagnose_audio_visual_scores.py`. It consumes only validation
recordings with complete dog/cat strong labels and cached source/clock/config-bound
native SED scores. It refuses test manifests, inconsistent configurations, source
mismatches, gaps, lost tails, nonfinite scores and traversal IDs. The prior frozen
validation threshold .2 is fixed, not searched. Output is atomic and cannot
replace an existing report. No model, threshold or serving configuration changed.

Reproduce on the existing local artifacts:

```sh
/opt/venv/bin/python scripts/diagnose_audio_visual_scores.py \
  --manifest /workspace/av_m1_artifacts/desed-validation-pilot.json \
  --runs /workspace/av_m1_artifacts/desed-validation-runs/sed \
  --output /path/to/new-diagnosis.json
```

Actual results on 30 validation clips:

| Diagnostic | Dog | Cat |
|---|---:|---:|
| Category-positive clips detected somewhere / positive clips | 11/12 | 8/8 |
| Negative clips with category peak >= .2 | 0/18 | 0/22 |
| Strong events overlapping any supra-threshold bin / events | 36/50 | 31/34 |
| Events without overlap despite category detected elsewhere in clip | 8 | 3 |
| Events in category-undetected clips | 6 | 0 |
| Events shorter than 320 ms native reporting bin | 24 | 2 |
| Union of reference intervals, seconds | 38.574 | 26.918 |
| Supra-threshold bin duration, seconds | 53.360 | 41.440 |
| Supra-threshold duration outside reference intervals, seconds | 23.226 | 16.837 |
| Reference duration below threshold, seconds | 8.440 | 2.315 |

These measurements indicate category recognition is substantially better than
strict event localization on this reused validation pilot. Broad activations and
missed portions both occur. Overlap hits are NOT event matches: one broad interval
can overlap many calls while failing all boundary collars. Short events suggest a
need to examine temporal resolution, but do not mathematically prove that a 320 ms
grid cannot satisfy a 200 ms collar. No new event F1 or confidence calibration is
claimed. Validation has already been used for postprocessing and small-head
training; this is descriptive failure analysis, not independent validation.
Bird absence remains unlabeled. Raw per-event results and input hashes are in
native-sed-validation-diagnosis.json. Existing test results remain unchanged.

## Primary-source candidate review

| Candidate | What was verified | Remaining issue |
|---|---|---|
| PretrainedSED frame_mn06 | Official strong-label checkpoint listed as 6,636,050 bytes; 447-class ordering contains Dog/Bark/Bow-wow/Cat/Meow/Purr/Bird; 16 kHz frontend; MIT code | Separate checkpoint license scope not explicitly stated in reviewed README/release; exact frontend needs missing torchaudio; no local inference yet |
| EfficientSED fmn10 + transformer256, advanced KD | Official release asset 20,304,913 bytes; small CNN plus sequence model trained for SED | Same weight-license scope issue; execution/parameter compatibility not tested |
| ATST-SED | Official task-specific DESED inference/checkpoint instructions; external-data checkpoint explicitly marked broken upstream | Larger integration; Google Drive size/integrity not verified; avoid broken checkpoint; separate weight terms unresolved |
| DCASE2024 baseline | Official checkpoint archive 133,305,506 bytes with CC BY4.0 record and upstream MD5 | Requires additional embedding model and compatible frontend/CRNN; not self-contained, total acquisition/runtime not yet bounded |

Pinned revisions, exact source hashes, class inventory, release names/sizes and
compatibility notes are in pretrainedsed-review.json and alternatives-review.json.
No checkpoints were downloaded, loaded or executed and no dependencies installed.
Reading/hashing upstream source does not execute remote code. A repository MIT
license was verified; an explicit separate checkpoint grant was not located. This
is an unresolved scope question, not a claim that the weights are prohibited.

Primary sources inspected:

- [PretrainedSED pinned source](https://github.com/fschmid56/PretrainedSED/tree/1aa47e482f7e89904cba2338999345025d8b4e36), [release assets](https://github.com/fschmid56/PretrainedSED/releases/tag/v0.0.1), [MIT license](https://github.com/fschmid56/PretrainedSED/blob/1aa47e482f7e89904cba2338999345025d8b4e36/LICENSE).
- [EfficientSED pinned source](https://github.com/theMoro/EfficientSED/tree/e3449bfd1f4922b81d82410ed842653f462bfca8), [official paper](https://arxiv.org/abs/2503.11373).
- [ATST-SED pinned source](https://github.com/Audio-WestlakeU/ATST-SED/tree/3cc3ccfd57b5808d34ad9ef2e89d562f9c220ff9).
- [Official DCASE2024 baseline instructions](https://github.com/DCASE-REPO/DESED_task/tree/master/recipes/dcase2024_task4_baseline), [checkpoint record](https://zenodo.org/records/11280943).

## Concrete next experiment, conditional on the checkpoint license review

The smallest candidate is frame_mn06. Scope: <=7 MB weights plus <=10 MB source/
matching CPU torchaudio wheel if available; stop if actual dependency resolution
requires more. Existing torch2.7.1+cpu/torchvision0.22.1+cpu stay unchanged; isolate
frontend dependency in a system-site-packages venv under /opt/venv. No upstream
training requirements, new framework, auto-download wrapper or unreviewed module
execution. Review a local-only adapter, retain MIT notices, hash checkpoint and
class map, use torch.load(weights_only=True), require strict state shapes and finite
parameters, preserve original decoded sample clocks, bound each forward to10s.

The upstream wrapper maps sequence features to250 outputs per10s. Those40ms bins
include interpolation/pooling and are not proof of independent40ms acoustic
resolution. Compare the native-feature cadence and output convention explicitly;
never advertise the interpolated grid as precise boundary evidence.

First run local zero/input-shape/tail/cancellation checks, then infer only the30
reused validation clips on CPU (two threads, bounded process runtime/memory), cache
all scores and bind source hashes. Evaluate with the existing original-sample
collars. Use validation to decide whether a larger model or adaptation is justified.
Do not repeatedly unlock the old20-clip test pilot to select candidates. A final
accuracy claim requires fresh locked source-disjoint labels and an overlap audit;
no such final set is currently available.

Plan section13 explicitly lists "New dependency/framework, ambiguous license,
remote model code or model pickle" as stop conditions requiring owner review.
General milestone approval is already granted, but it does not establish missing
checkpoint rights. This specific ambiguity is the acquisition gate for the small
candidates. No permission to contact authors or publish was inferred. The clearly
licensed DCASE archive remains an alternative requiring a complete embedding,
license and resource review before acquisition.

## Verification

Six focused diagnosis tests pass. The actual30-clip diagnostic completed and the
report is retained. Full backend regression:326 tests, successful with4 optional
model skips; no new checkpoint test was skipped and called a success. Root/mobile
sources unchanged. The current model remains default-off and no new detector has
been promoted.
