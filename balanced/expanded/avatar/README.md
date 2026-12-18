# Dog attribution frame index

This is a local extension inspired by [AVATAR](https://huggingface.co/datasets/mipal/AVATAR). It does not import AVATAR media or claim compatibility with its scoring scripts. No AVISM model was installed. The current trainer and event viewer have not been switched to these frame labels.

[Sample record](example.json) · [Frame index](frames.jsonl) · [Video](../clean.mp4)

There are 18,000 event-frame records from the 12-frame model windows on the 25 fps clean reel. Nearby windows can share footage. The key is (event_id, frame_number), with zero-based absolute frame numbers. The phase is relative to one proposed event. Before and after do not guarantee silence. The split refers to the 1,500-event experiment.

- tracks contains all available candidate tracks, currently one or two per event. IDs are event-local. Additional visible dogs can be missing. Boxes use left, top, width, height in 640 × 360 coordinates.
- annotations contains only verified visible bark sources. An empty list with reviewed=false provides no negative supervision. A missing individual state remains unknown with loss_mask=false.
- segmentation_ref points to the masks array in a feature shard. Use numpy.unpackbits(data['masks'][tuple(ref['index'])],axis=-1,count=128). Map pixel (u,v) to (x+u*side/128,y+v*side/128) with crop [x,y,side]. A null reference means unavailable.
- Human reviewers can mark each track barking, silent, reaction_silent or unknown independently. Only use reaction_silent if silence is supported. offscreen_bark is independently true, false or null for unknown.
- Single-sound and Multi-entity distinguish one visible barking dog alone or among other dogs. Mixed-sound covers multiple barking dogs or a visible and off-screen combination. Off-screen means only a hidden source is barking. no_bark and unknown extend the benchmark. These categories concern dog vocalizations only.

## Review import

Pass a separate JSON Lines file to balanced/avatar_index.py to build reviewed_frames.jsonl. Each line requires verified=true, event_id, frame_number, labels keyed by track ID, offscreen_bark and all_dogs_reviewed. Only set all_dogs_reviewed when all visible dogs are present in the tracks and assessed. A known off-screen bark can coexist with an unknown visible dog's state. No frame labels are propagated automatically. This format is separate from the event-level viewer export.

Run from the workspace root using the local reviewed environment.

```powershell
backend/.audio-venv/Scripts/python.exe -I -B balanced/avatar_index.py
backend/.audio-venv/Scripts/python.exe -I -B balanced/avatar_checks.py
```

The checks use synthetic cases for overlap, reactions, off-screen barking, absence of barking and incomplete labels. They also verify the unreviewed index.
