# GPU pilot for barking-dog attribution

The larger dataset improved a timing proxy at 960 px. This trial cannot establish a gain in caller accuracy. The average training sound curve alone scored about 0.78 because sound peaks tend to fall near the middle of each excerpt. The models lagged far behind this timing baseline. Do not use the weights to assign verified caller labels.

## Shared holdout results

| Input | Review set | Fitted events | Test correlation | Visual proposal agreement | Mean training time |
|---|---:|---:|---:|---:|---:|
| 240 | 250 | 200 | 0.152 | 11/12 | 3.2 s |
| 240 | 500 | 397 | 0.186 | 9/12 | 6.2 s |
| 960 | 250 | 200 | 0.162 | 11/12 | 5.6 s |
| 960 | 500 | 397 | 0.212 | 10/12 | 10.3 s |

Correlation measures agreement with the normalized log audio RMS across 12 frames, averaged across 103 test events and three seeds. The 960 px increase was +0.050 with a paired 95% bootstrap interval of +0.005 to +0.091. The effect of upscaling on the larger set was +0.025 with an interval of −0.015 to +0.064. Intervals resample the 39 held-out time groups 10,000 times and omit training-seed uncertainty. Training time excludes data preparation.

The test contains 79 two-track events and 24 single-track events. All 12 visually proposed two-track examples were intentionally reserved. For agreement we correlated each dog's predicted curve with the recorded audio, averaged each dog's correlations over seeds, then compared the higher score to the proposal. These 12 examples come from only two scenarios. They are unverified. The remaining paired suggestions came from another model. The split groups events from each recording with consecutive gaps of at most 10 seconds. No clips cross the split. Repeated dogs and backgrounds may occur on both sides.

## What was trained

An RTX 4090 trained a shared frame CNN and temporal convolutional network from random initialization with mixed precision, 12 epochs, AdamW, batch size 12, learning rate 0.0015 decaying to 0.00015. Each dog contributes 12 consecutive grayscale crops, six part masks and motion features. The 252 px crops came from the 640 × 360 clean reel. Bilinear upscaling precedes a stride-16 convolution at 960 px. The 240 px control uses stride 4 to produce the same feature grid, with fewer first-layer weights. Segmentation and landmark preprocessing used existing models. Each dog has its own response curve. Log-sum-exp pools available tracks before correlation loss against the shared audio. The network never sees candidate ID, approval, or proposal status. The candidate selection and timing were already influenced by the earlier pipeline. Sound can originate off-screen and motion can reflect reactions. No calibrated overlap or abstention classifier was trained.

[Results](results.json) · [Scores for review only](review_scores.csv) · [Split and frame IDs](split.json)

Separate [250](motionfull250.pt) and [500](motionfull500.pt) checkpoints use all indexed events with seed 731. They have no independent test within this dataset. The held-out runs have separate weights. Both full checkpoints passed strict reload and dog-order checks on B059, B069 and B021.

## Local research commands

Run from the Approach 2 root with the existing local crop cache and feature arrays in the reviewed sandbox. The training and scoring commands need CUDA. Scores printed by the last command are exploratory and can be in-sample.

```powershell
backend/.audio-venv/Scripts/python.exe -I -B balanced/gpu_data.py
backend/.trt-venv/Scripts/python.exe -I -B balanced/train960.py 250 500 full250 full500
backend/.trt-venv/Scripts/python.exe -I -B balanced/train960.py repeat
backend/.audio-venv/Scripts/python.exe -I -B balanced/evaluate960.py
backend/.trt-venv/Scripts/python.exe -I -B balanced/score960.py B059 B069 B021
```

## Recommended next experiment

Use source-resolution video for tracking, then 224–320 px crops per dog with a separate muzzle crop. Combine a pretrained visual encoder, a temporal head and synchronized audio features over randomly positioned windows. Verify each dog's activity independently, allow simultaneous positives and mask unknowns. Include panting, play, off-screen calls and silent reactions. Collect new sessions with unseen dogs for evaluation. Measure per-dog event precision, recall, F1, overlap recall and abstention coverage. Compare equal training budgets on the same verified holdout.
