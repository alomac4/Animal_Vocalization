# Motion and segmentation review

[Open the interactive viewer](review.html) or [watch the annotated reel](preview.mp4). Start with B059. Use the frame buttons to inspect movement. Yellow and blue outline tracks A and B. Green marks the head, red the muzzle, orange the estimated back, violet the hind legs and pink the tail. White dots show estimated facial landmarks. The moving marker on the timeline crosses the yellow bar during the proposed sound interval. Nearby events can appear during the context frames. Check the event ID in the video.

Both indexes reference [features.npz](features.npz) and [clean.mp4](../clean.mp4). The first [250 events](index_250.jsonl) are a subset of the [500](index_500.jsonl). [Coverage](coverage.json) counts estimates during the indexed sound only. Missing masks and missing measurements mean unknown. All caller labels remain unapproved. A is a candidate. B may also be vocalizing. The 112 daycare examples have only one head track. The 388 shelter examples include A and B. No overlapping call has two verified speakers. Keep the source limitations in the [original notes](../README.md) in mind.

## Read an example

```python
import json, numpy as np
from pathlib import Path
folder = Path("balanced/parts")
events = list(map(json.loads, (folder / "index_500.jsonl").read_text().splitlines()))
with np.load(folder / "features.npz", allow_pickle=False) as f:
    data = dict(f)
event = events[58]   # B059
a, b = event["feature_rows"]["A"]
frames = data["frame"][a:b]
during = data["phase"][a:b] == 0
masks = np.unpackbits(data["masks"][a:b], axis=-1, count=126)
motion = data["motion"][a:b]
available = masks.any(axis=(-2, -1))
```

Each span is zero-based with an exclusive end. The feature array follows reel time, so select events via the indexes. Taking the first half of the array mixes subsets. Event-local roles and proposal status must stay out of training inputs to avoid leaking the suggested answer. Randomize candidate order, mask unknown labels, and independently review timing and identity before any supervised comparison. Keep related clips and repeated dogs together when splitting.

| Array | Definition |
|---|---|
| event, role, frame | Event ID, track A or B, absolute clean reel frame at 25 fps |
| phase | −1 before, 0 during, 1 after. Up to five extra frames on each side within the same clip. Context boxes follow template matching and may drift. |
| box, crop | xyxy box and square crop x, y, side in clean pixels. Mask column u and row v map approximately to x + u × side / 126 and y + v × side / 126. Clip to the image. |
| masks | Six binary masks in order of outline, head, muzzle, upper back, hind legs and tail. Each is 126 × 126 after unpacking. Regions can overlap. The outline is head-only in daycare when a head mask is available. |
| anchor_offset | Signed offset in frames to the semantic estimate. Zero is direct. Other masks use optical flow from an anchor up to three frames away. The outline uses a separate per-frame prompt. |
| motion | For each mask, median horizontal and vertical motion from the previous frame plus mean speed relative to median outline motion. Units are clean pixels per frame. Forward/backward inconsistent flow is dropped. NaN means unavailable. |
| landmarks | 46 estimated DogFLW points in clean pixels, gated against the head mask. No point confidence is supplied. |
| lower_face_residual | RMS change of points 35–45 after similarity alignment on 0–34, divided by face diagonal. This is an experimental proxy. It cannot measure jaw opening directly. |
| audio_rms | Shared mono RMS for the corresponding 640 samples at 16 kHz. It cannot separate callers. |

## Method and limits

SAM 3 segments the prompted dog crop independently per frame. Text prompts on sampled crops estimate head, mouth region, legs and tail. Geometric filtering restricts hind legs to the rear when orientation is usable. The upper back is a band along the top of the estimated torso in side views. Direct back predictions proved unreliable and are discarded. A muzzle mask may include the nose. Motion can reflect camera movement, play, breathing, swimming or tracking errors. Check for swapped dogs, cropped tails, occlusion and small faces. None of the coverage figures measures accuracy.

Local offline build order from the parent folder uses prepare_parts.py, outlines.py, anatomy.py with and without --small, faces.py, flow_parts.py, pack_parts.py, preview_parts.py and audit_parts.py. Use the local CUDA environment for the two SAM scripts, TensorFlow for faces, and the audio environment for the others. The SAM scripts include inference-only layer equivalents for missing timm. The semantic script uses the local CLIP vocabulary for its fixed prompt words. Intermediate files under work depend on exact crop order. Use a fresh work cache for changed source rows. Review the applicable source video and model licenses before redistribution or commercial use.
