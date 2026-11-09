# Full DogSpeak audio breed training

Owner explicitly requested all available clips after reviewing the 40-per-dog
pilot. This run removes the sampling cap while retaining the frozen canonical
dog splits, architecture, seed, two-second preprocessing and optimizer settings.
It starts from fresh weights and runs 100 GPU epochs. No model selection uses
test scores. The expanded test set overlaps previously inspected pilot clips;
it is not a blinded new evaluation. Source/session metadata remains unavailable.

Pinned upstream revision: `34c9047dcff6744700ce772d6acb313884ba8b14`.
Dataset: https://huggingface.co/datasets/ArlingtonCL2/DogSpeak_Dataset
License: CC BY-NC-SA 4.0, owner-approved noncommercial research acquisition.
Citation: Lekhak et al. (2025), *DogSpeak: A Canine Vocalization Classification
Dataset*, ACM Multimedia, DOI 10.1145/3746027.3758298.

## Data and resource handling

The pinned inventory contains exactly 77,202 WAV paths and metadata contains the
same 77,202 unique filenames, totaling 3,823,116,884 audio bytes. Five upstream
files are zero bytes and cannot be decoded; their paths, labels and exclusion
reason are recorded. Every remaining metadata clip is selected, subject to
explicit exact decoded-waveform duplicate exclusion. All held-out dogs remain
held out. `dog_7a`/`dog_7b` storage partitions resolve to canonical `dog_7`.

All nonempty WAV lengths and SHA-256 hashes are checked against the public LFS
inventory, including reused pilot downloads. Public Git LFS batch actions reduce
resolver traffic; temporary signed links stay in memory and are not exported.
Network requests use bounded retries. Initial excessive resolver concurrency
closed proxy connections; only this agent's preparer was stopped and restarted.
The shared raw cache is `/workspace/uta_breed_artifacts/audio`.

Waveforms are written into a preallocated disk array. Duplicate exclusions keep
original array indices, avoiding a second full waveform copy. GPU-generated
log-mel features use a disk array and batches stream to GPU, rather than loading
the entire dataset into container or GPU RAM. The isolated CUDA environment and
20% Torch GPU allocation cap are retained; the training-loop budget is 30 minutes.
Existing GPU/serving processes and host/mobile configuration are unchanged.
The pilot report and checkpoint remain separate and unchanged.

These are all usable clips under the documented preprocessing, not all samples
of long clips: the unchanged model view is a centered two-second crop. Duration,
truncation and crop offsets remain in the complete local manifest. There are no
measured size targets and no size head or breed-derived size proxy is trained.

## Reproduce

```sh
/opt/venv/bin/python -u scripts/train_uta_audio_breed.py prepare \
  --root /workspace/uta_breed_full_artifacts --all-clips \
  --audio-root /workspace/uta_breed_artifacts/audio --workers 24 --lfs-batch
```

Once preparation has successfully completed, run in a dedicated PTY:

```sh
set -o pipefail
/opt/venv/uta-gpu/bin/python -u scripts/train_uta_audio_breed.py train \
  --root /workspace/uta_breed_full_artifacts --epochs 100 --max-minutes 30 \
  2>&1 | tee /workspace/uta_breed_full_artifacts/train.log
```

Preparation refuses to overwrite a completed manifest. Use a new output directory
for a rerun; the verified raw audio cache can be shared. Model/PCM/data remain
outside Git. Check the implementation status for actual execution results.

## Completed run — 2026-11-09 UTC

100 epochs completed successfully on the RTX 4090, from 2026-11-08 23:59:47 UTC
through 2026-11-09 00:07:21 UTC. Training loop plus final test evaluation took
**453.668 seconds (7 min 34 s)**, excluding acquisition and GPU frontend caching.
Epochs settled near 4.5 seconds. Peak Torch GPU allocation was **570,264,064 bytes**
(544 MiB). Total current experiment artifacts, including the shared raw cache and
preserved pilot, remain below 20 GB. No serving/GPU process was stopped or changed.

All 77,202 upstream files were accounted for. Five empty files and 255 exact
waveform duplicates were excluded, retaining **76,942 clips**:

| Split | Clips | Dogs |
|---|---:|---:|
| Train | 44,922 | 94 |
| Validation | 23,006 | 31 |
| Test | 9,014 | 31 |

All canonical dog assignments match the pilot. No exact decoded hash crosses
splits. There are **17,480** centered model views cropped from audio longer than
two seconds. The successful final download/decode pass took 474.447 seconds;
that excludes inventory/signing, earlier attempts and model frontend work.

Validation selected **epoch 93**, macro F1 **0.428270**. One final test evaluation:

| Metric | Result |
|---|---:|
| Test accuracy | 48.968% |
| Test macro F1 | 0.474583 |
| Test balanced accuracy | 48.815% |
| Training-majority test accuracy | 32.793% |

| Breed | Test clips | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| chihuahua | 1497 | 0.433 | 0.431 | 0.432 |
| german shepherd | 1475 | 0.467 | 0.428 | 0.447 |
| husky | 2956 | 0.739 | 0.513 | 0.605 |
| pitbull | 1112 | 0.306 | 0.567 | 0.398 |
| shiba inu | 1974 | 0.480 | 0.503 | 0.491 |

These are correlated clip-level metrics from 31 held-out dogs, not 9,014
independent animals. Larger full-data splits have different clip distributions
from the pilot; the two accuracy values are not a controlled improvement estimate.
Results remain insufficient for reliable breed/source assignment. No calibration,
unknown-breed acceptance, size supervision, AV attribution or app activation is
claimed. No additional fitting followed final test evaluation.

Retained reproducibility files: [metrics](results.json), [100-epoch history](history.json),
[split IDs and immutable hashes](run-summary.json), [environment](requirements-lock.txt),
[empty-file exclusions](excluded_unusable.json), [duplicate exclusions](excluded_duplicates.json),
and [artifact checks](verification.json). The complete source/hash manifest,
waveform/features arrays, exact executed trainer snapshot, raw regression logs,
checkpoint `best.pt` and live log `train.log` remain under
`/workspace/uta_breed_full_artifacts`. Raw audio is shared with the preserved pilot.

Validation: seven focused tests, 118 root tests and 485 backend tests (four
optional skips) passed; isolated CUDA pip check and source compilation passed.
The real 100-epoch run exited 0. Artifact checks confirmed all epoch records,
validation checkpoint selection, test confusion totals, dog splits and data counts.
No further training milestone was started.
