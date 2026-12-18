# Multi-dog bark study

[Review 1,500 candidates](review.html) · [Three-model test video](comparison.mp4) · [Scene examples](examples.jpg) · [Index](barks_1500.jsonl) · [Audit](audit.jsonl)

## What the results mean

The evidence for improving caller identity by tripling the 500-event set is inconclusive. A small increase in predicted sound timing did not change agreement with the 12 original two-track visual proposals. Many dogs and locations recur. The 12 proposals include adjacent barks by the same dog. No independently verified caller accuracy is available.

| Nested index | Fitted in comparison | Held-out sound correlation | Agreement with 12 visual proposals | Separate video correlation |
|---|---:|---:|---:|---:|
| 250 | 200 | 0.476 | 9/12 | 0.050 |
| 500 | 397 | 0.510 | 10/12 | 0.099 |
| 1,500 | 1,261 | 0.527 | 10/12 | 0.111 |

For the 500 to 1,500 change, the paired 95% interval for the timing gain is −0.015 to +0.045. Correlation measures how closely predicted motion responses follow the recorded log audio RMS. The average training audio curve scored about 0.775–0.781 on the shared test. Sounds often peak near the window center. A model that exploits timing can score well with little information about the caller. The comparison cannot isolate dataset size from changes in scene mix. More verified callers, reaction negatives and unseen recording sessions are the highest priority.

[Results and intervals](results.json) · [Fixed split](split.json) · [Run settings](pilot/runs.json) · [External scores](external_tracks.csv)

## Collection

The original 500 rows are a byte-for-byte prefix. Their first 250 rows form the smaller set. All original sources, timing and proposal statuses are retained. All 1,000 additions use Dogs Playing for 7 Hours.mp4. They were screened for sustained distinct tracks and sampled visually using the peak and five-frame strips. Every indexed frame of each new interval has two distinct detector boxes. Each track required detector scores of at least 0.36 per frame, mean 0.55, and mutual box IoU below 0.32. These are detection checks, with unavoidable mistakes or partial visibility. Peak selection used the local bark model and activity gate, visual availability, region coverage and diversity. A 250 ms exclusion and a spectral similarity check reduce duplicates. Adjacent calls may still be from the same burst. The tighter test-video silence gate is specific to the test recording.

The daycare subset retains 112 head-only tracks. Another dog was visually screened at interval endpoints in the previous review, with no second identity track. Each of the other 1,388 rows has two tracks. Additional visible dogs beyond those two are unlabelled. Scene names for additions summarize local combinations of dog group, activity and setting. Many share one shelter yard and camera. These scene names are finer than the original eight broad shelter categories. The previous broad 100-per-setting cap is not guaranteed across the expansion.

[Coverage by size](coverage.json) reports peak dog counts estimated with a detection threshold of 0.5 and a minimum count of two when a screened pair exists. Five includes five or more. The 112 uncounted rows are daycare. View uses horizontal displacement of the estimated head relative to the dog's outline. Axial can include a front or rear view. A missing head is obscured. These are orientation proxies, with no camera pose measurements. Soft, mid and sharp are bins of within-mask Laplacian variance at 125 and 330, affected by texture and fur. The set has 481 soft, 579 mid and 440 sharp examples. It has 508 left, 452 right, 293 axial and 247 obscured views on track A.

### Near-neighbor review

346 rows (23.1%) are **candidates for silent-neighbor review**. The selection intentionally enriched for them. Box edge separation must be at most one mean square-root box area. In the five frames around the peak, relative head, muzzle or neck flow must point in similar directions in at least two frames with adequate speed and comparable magnitudes, or relative head speed must correlate above 0.7 with sufficient variation. This can capture play, camera movement, occlusion, tracking error or two actual callers. [Tentative visual notes](visual_notes.json) are separate. No silent-neighbor pair has human confirmation. No agent suggestion is a supervised target.

Review at quarter speed with sound. Select **Similar motion**, mark A and B independently, and mark reacting and silent only with evidence of both. Use unknown for occlusion. Mark both barking when appropriate. The boxes appear during the proposed audio interval. Letters reset for each event. Export decisions before closing. The reviewed training branch reads verified per-dog labels. The sound field and free text are metadata, so incorrect events should be excluded in a separate curation pass before the next experiment. In particular, an off-screen sound does not automatically label every visible dog silent.

## Features and training

The clean reel is 640 × 360, 25 fps, 34,670 frames. Frame ranges are half-open. Each added clip has 25 frames. Source timestamps use centiseconds. The 30 feature shards in features/ each contain 50 rows in index order. For each row, the model uses a centered 12-frame excerpt with room for two dogs. Long calls retain their entire box sequence in the index. Each feature frame has original reel coordinates and a square crop origin and side in box_crop. For the 128-square masks use numpy.unpackbits(masks, axis=-1, count=128). The five regions are dog, head, mouth, lower jaw and neck. Jaw and neck are experimental proxies for jaw and throat movement. The jaw mask was present on 1,912 of 34,656 dog frames. Missing regions have zero pixels. The original 500 back, rear-leg and tail masks remain in the previous parts/ dataset. This experiment uses whole-body context plus facial and neck regions.

SAM 3 estimates these regions at three anchors for every track, with up to two frames of optical flow propagation. Pixels outside the estimated dog are zeroed before model input and motion estimation. Overlapping dogs can still contaminate a mask. The five input crops are each 64 × 64 grayscale. A grouped visual encoder keeps regions separate before temporal fusion with optical flow. The older 960 px checkpoints were not mixed into this comparison. Each dog has its own response. The audio objective pools responses, compares with synchronized sound, and adds a synthetic two-frame delayed-response penalty. The penalty alone cannot teach actual silent reactions. Verified per-dog labels enable an additional binary loss. Missing labels stay masked. No verified labels were supplied for these runs.

All sizes use 220 optimizer updates with batches of 24, three initializations and the same 103-event holdout. The largest fit excludes 136 additional neighbors within ten seconds of held-out peaks. The intervals resample 39 time groups 10,000 times and omit seed uncertainty. The split cannot guarantee separation of individual dogs. Separate full fits in pilot/full use all rows at each size. The 85.68-second half-speed preview uses these fits on the same gate-passing sounds from the separate test video. One of 65 windows had no track. External timing is averaged over 64 windows with tracks. Highlighting requires per-dog alignment above 0.48 on average, at least two seeds above 0.30, and visible facial motion. Multiple highlights and abstentions are allowed. Highlight counts are not accuracy.

## Local research commands

Run from the Approach 2 root in the reviewed isolated environment. No model was deployed. The packaged feature shards are sufficient for the fitting commands. The other build scripts use cached media and intermediate files under balanced/work.

```powershell
backend/.trt-venv/Scripts/python.exe -I -B balanced/isolated_train.py
backend/.trt-venv/Scripts/python.exe -I -B balanced/isolated_train.py --full
backend/.audio-venv/Scripts/python.exe -I -B balanced/expand_eval.py
backend/.trt-venv/Scripts/python.exe -I -B balanced/external_compare.py
```

With an exported review file, pass its path as the final argument to isolated_train.py. The reviewed runs go to reviewed_runs/. Keep all weights, source footage and generated datasets local and review licensing before reuse.
