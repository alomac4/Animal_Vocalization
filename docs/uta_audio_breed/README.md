# DogSpeak audio breed pilot

Owner approved DogSpeak acquisition and an isolated CUDA environment on 2026-11-08.
This offline milestone trains a small log-mel CNN from scratch for five-way breed
classification. It does not change serving or train a size head. Dataset metadata
has no measured size/weight target; breed-to-size mappings would be proxy labels.

Dataset source: https://huggingface.co/datasets/ArlingtonCL2/DogSpeak_Dataset
Pinned revision: `34c9047dcff6744700ce772d6acb313884ba8b14`.
License: CC BY-NC-SA 4.0, approved for this noncommercial research experiment.
Citation: Lekhak, Wang, Dang, Zhu (2025), *DogSpeak: A Canine Vocalization
Classification Dataset*, ACM Multimedia, DOI 10.1145/3746027.3758298.
Retain attribution and review applicable terms before any future distribution.

## Protocol

A seeded selection uses up to 40 clips per canonical dog (5,209 before exact
waveform duplicate removal). Stratified dog splits use approximately 60% training,
20% validation, 20% test per breed. `dog_7a` and `dog_7b` are one dog. All members
of duplicate decoded-waveform groups are excluded before training. Original
metadata, audio hashes, decoded hashes, split assignments and crop timing are
retained outside Git. Source/session information is unavailable; dog-disjoint
results do not establish channel/session-independent generalization. Test labels
are used once after validation checkpoint selection.

Audio is downmixed and resampled to 16 kHz with existing SciPy. A centered two-second
view is padded or cropped with original duration and crop offset recorded. GPU
STFT and a 64-band triangular mel filter bank produce log-mel inputs standardized
per clip. A three-layer CNN is trained for exactly 100 epochs, class-weighted
cross-entropy, AdamW, seed 20261108. Validation macro F1 selects the checkpoint.
The test report includes the confusion matrix, macro F1 and majority baseline.
No scores are calibrated probabilities; five-way outputs do not cover other breeds.

No new framework: PyTorch remains primary (BSD-style license); its CUDA 12.8 build
matches the existing Torch 2.7.1 API and runs only in `/opt/venv/uta-gpu`.
The serving `/opt/venv` packages stay unchanged. NumPy/SciPy/SoundFile versions
match the existing CPU environment. A per-process GPU allocation cap of 20% and
30-minute training-loop budget bound this experiment. Existing GPU jobs are not
stopped or reconfigured. Full-dataset training is outside this initial pilot.

## Commands

From the repository root:

```sh
/opt/venv/bin/python -u scripts/train_uta_audio_breed.py prepare --root /workspace/uta_breed_artifacts
/opt/venv/uta-gpu/bin/python -u scripts/train_uta_audio_breed.py train --root /workspace/uta_breed_artifacts --epochs 100 --max-minutes 30
/opt/venv/bin/python -m unittest tests.test_uta_audio_breed -v
```

Training must run in a dedicated PTY and tee live output to
`/workspace/uta_breed_artifacts/train.log`. That directory also retains download,
environment and test logs, raw audio, waveforms, manifest, best checkpoint and
metrics. No dataset or weights are committed. Check `IMPLEMENTATION_STATUS.md`
for real execution results; this document describes the protocol, not success.

## Actual result — 2026-11-08

100 GPU epochs completed successfully in **30.362 seconds**, with peak Torch
allocation 819 MiB. Validation selected epoch 96 (macro F1 0.429045).
Held-out test accuracy is **46.452%**, macro F1 **0.458608**, balanced accuracy
**46.367%**, versus training-majority accuracy **27.625%**. This is an exploratory
five-breed pilot; no app model was enabled and no size model was trained.
Full-dataset runtime was not measured. Setup/download time is excluded from the
30.362-second training figure. The provisional 5–30 minute training estimate was
conservative; the small CNN and cached GPU features made the actual run faster.

Final retained data: 5,192 clips after 17 duplicate exclusions; 94/31/31 dogs and
3,120/1,015/1,057 clips in train/validation/test. There are 1,107 clips cropped
from longer recordings; do not generalize these results to arbitrary continuous
audio, unknown breeds, size recognition, vocalizer identity or calibrated scores.

See [results](results.json), [100-epoch history](history.json),
[split IDs and hashes](run-summary.json), and [environment lock](requirements-lock.txt).
Checkpoint: `/workspace/uta_breed_artifacts/best.pt`.
Log: `/workspace/uta_breed_artifacts/train.log`.
The run completed in a dedicated PTY and exited 0. Four focused tests, 115 root
tests and the 485-test backend suite (four optional skips) passed. Isolated CUDA
`pip check` and real GPU forward/backward checks passed. Serving Torch remains
2.7.1+cpu. Stop at this pilot acceptance gate; no further fitting used test results.

## Subsequent full-data run

The owner subsequently requested all clips. The separate [full-dataset report](full_dataset/README.md) records 100 epochs completed on 2026-11-09. This pilot report and its original metrics/checkpoint are preserved.
