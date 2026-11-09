# Offline diagnostic video demos

2026-11-07. Rendered with `scripts/render_dog_pilot_demo.py`, existing OpenCV and
ffmpeg only. No model training, new dependencies, publication or serving changes.

Local files (original source pixels are not committed):

- `/workspace/av_m3_artifacts/zenodo-23806945/sample-p01-demo-v2/diagnostic-with-audio.mp4`
- `/workspace/av_m3_artifacts/sparse-only-demo-v2/diagnostic-with-audio.mp4`

Each contains48adjacent original frames,1.6016s video at30000/1001fps, one selected
source-audio stream re-encoded to AAC (69decoded audio frames,1.600998s reported
audio duration). ffprobe frame count, cadence, audio stream count and duration
checks passed. Exact output-frame to original-frame/PTS mapping and original file
hashes are in each accompanying report. Sample rounding and AAC padding are
explicitly recorded. CFR encoding rejects variable cadence and skipped frames.

Dog boxes are green; predicted heads cyan; provisional mouth regions yellow.
Unavailable regions are labeled with their failure reason. Source is explicitly
unknown; temporary tracks are not persistent identities. Original audio is trimmed
using selected stream1 and native-sample indices. Container alignment is not proof
of physical synchronization. Neither clip is an attribution-accuracy result.

The ZenodoP01 run provides only3available motion pairs, with8fresh predictions,
8inconsistent-head-motion cases,29missing-region cases and3flow proposals.
This poor coverage is material; successful encoding or pipeline execution does
not validate mouth tracking. Its source is already a composite multi-view video.
The owner clip has122available motion pairs across its temporary tracklets.
No cross-view identity mapping or visible-dog source shortcut is introduced.

Focused verification: `python -m unittest backend.tests.test_av_demo_renderer -v`
passed5tests (native nonzero origin, VFR rejection, missing-frame rejection,
inconsistent duration, bounded count). A rendered Zenodo preview was visually
inspected for box/caption placement. Renderer wall times are encoding diagnostics,
not inference throughput. Historical v1 demos remain local; v2 adds explicit
unavailable-ROI labels and validates the audio stream.

Reproduce with a new output directory:

```sh
/opt/venv/bin/python scripts/render_dog_pilot_demo.py \
  --pilot /path/to/completed/sparse-pilot \
  --source /path/to/hash-matching/original.mp4 \
  --output /path/to/new-demo-directory
```

Omit `--source` for an explicitly labeled silent diagnostic. Source/analysis binding,
frame hashes, bounded numeric frame type/shape and native timeline are checked.

## Single-view preparation

`scripts/prepare_dog_view_excerpt.py` derives a manual rectangular view from an
explicit original frame interval, without resizing or assigning an animal identity.
It requires a matching parent SHA256, an explicit source audio stream, a new
output directory, even crop coordinates, at most20s output and a512MiB parent.
Probes and frame counts are bounded. It rejects nonadjacent/VFR selected frames.
The mapping report records exact parent frame indices/PTS and independently
verified derived frame indices/native PTS, plus parent audio sample indices and
nearest-sample rounding errors. The derived source has its own content hash and
frame numbering; downstream pipeline IDs refer to that derived source, not the
full composite parent. Audio and video are both reset to zero origin. AAC padding
and unmeasured physical alignment remain limitations.

Example (caller must choose the rectangle and frame span by visual inspection):

```sh
/opt/venv/bin/python scripts/prepare_dog_view_excerpt.py \
  --source /path/to/composite.mp4 --source-sha256 VERIFIED_SHA256 \
  --audio-stream-index 1 --first-frame 100 --end-frame 400 \
  --rectangle 0 0 1280 720 --output /path/to/new-view
```

Six focused tests passed (`backend.tests.test_av_view_excerpt`). Actual synthetic
ffmpeg smoke passed:60frames at30000/1001fps,320x360crop from640x360parent,
parent interval[1001/3000,7007/3000), selected audio preserved. Its mapping report
is local at `/workspace/av_m3_artifacts/view-excerpt-synthetic/excerpt-v2/view-mapping.json`.
Synthetic test material is not an animal dataset or accuracy evidence.


## Actual P03 top-camera excerpt

Prepared parent frames1500..1799 from SHA256
`edc7b80cec984963cf096a6449946bf89d2145b55e3cc29842fc1f8659ed4c1b`,
manual rectangle[480,0,1440,540], explicit audio stream1. Verified300derived
frames at30fps,960x540, parent[50,60)s and derived[0,10)s. Source audio48kHz
sample range2400000..2880000 with zero rounding error. Derived video hash
`ef357f2ce8ead5f02cd24722bb90a861bc99b37029c4afb56f19580241849fda`.
This selects one composite camera view; no cross-view dog identity is inferred.

Sparse experiment completed all4stages in9.1566sCPU including startup, searching
10s audio and analyzing48adjacent frames. Two sparse model crops and only3usable
motion pairs;41missing-region,2fresh-prediction and5flow-proposal cases. The
selected derived frame interval[124/15,148/15)s maps to parent[58.2667,59.8667)s.
Two1s audio windows were bark candidates, starting8.5s(score.60969) and9s(.48293)
in the derived excerpt. Scores are uncalibrated; this is not source accuracy.

Rendered `/workspace/av_m3_artifacts/zenodo-23806945/p03-topview-demo/diagnostic-with-audio.mp4`
passes native cadence/frame count and audio checks:48frames,30fps,1.6s video.
Low visual evidence coverage is an observed limitation. The root workflow holds
separate session-to-soundtrack offset evidence; it is not physical camera/audio
synchronization or visible-source ground truth. Preparation/report JSON summaries
are adjacent; the full300frame mapping remains in the local artifact report.

### Same-window camera control

Ran the bottom view rectangle[480,540,1440,1080] on the same parent1500..1799
frames and source stream1. Both top/bottom excerpts decoded to identical audio
hashes and selected exactly derived248..295 / parent1748..1795, so their camera
comparison uses the same parent interval[58.2667,59.8667)s. Top emitted21raw
boxes on18/48frames(37.5%),7tracked boxes on7/48frames(14.58%),2model crops and
3usable motion pairs. Bottom emitted6raw boxes on5/48frames(10.42%),0tracked
boxes,0model crops and0motion pairs; its face stage was correctly skipped.
Full bottom pipeline6.2919s including startup versus top9.1566s. Neither provides
validated attribution. Box coverage does not establish whether a dog is visible:
visual inspection of the top preview finds a small dog even where no box exists.

Latest clips:

- `/workspace/av_m3_artifacts/zenodo-23806945/p03-topview-demo-v3/diagnostic-with-audio.mp4`
- `/workspace/av_m3_artifacts/zenodo-23806945/p03-bottomview-demo/diagnostic-with-audio.mp4`

Both verify48frames at30fps and1.6s video with one audio stream. Renderer optional
`--view-mapping /path/to/view-mapping.json` validates the derived source hash and
native PTS, labels derived and parent frame numbers distinctly, and records the
corresponding parent-frame map. Unavailable ROI captions say "no tracked box or
prior ROI"; frames without boxes say visibility is not established. Original
machine reason codes remain in JSON. This is an exploratory camera-visibility
comparison, not selection on held-out attribution accuracy.


The subsequent fixed-source [detector-resolution control](p03-detector-resolution-comparison.md)
increases provisional prediction coverage with explicit `--detector-imgsz 960`.
Latest diagnostic: `/workspace/av_m3_artifacts/zenodo-23806945/p03-topview-demo-imgsz960/diagnostic-with-audio.mp4`.
Its ffprobe/native mapping report is `p03-detector-resolution-960-render.json`.
Mouth/source visibility remains unverified; actual lip geometry/audio controls
are recorded separately in `../predicted_lip_geometry/README.md`.
