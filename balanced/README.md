# Multi-dog bark review

**Updated dataset** · [Motion and segmentation viewer](parts/review.html) · [Feature guide](parts/README.md) · [Coverage report](parts/coverage.json). The original box-only review below remains available.

[Open the viewer](review.html) beside [preview.mp4](preview.mp4). It starts on B069, where the small black dog faces another dog by a table. B071 shows a play bow near the blue tub. Use the scenario, evidence and dataset menus to browse. The viewer can export and import review decisions. Its notes do not change the original files.

## What the counts mean

The [250 rows](barks_250.jsonl) are exactly the first half of the [500 rows](barks_500.jsonl). They share a [clean reel](clean.mp4) of 405 excerpts. Use only the indexed intervals for a subset. The reel also contains unlabelled context. The sets are for review before training. No model comparison has been performed.

| Scenario | 250 | 500 |
|---|---:|---:|
| Daycare swimming | 50 | 100 |
| Daycare field | 4 | 7 |
| Daycare tree | 1 | 2 |
| Daycare trail | 1 | 3 |
| Shelter gate | 45 | 90 |
| Shelter table | 35 | 71 |
| Shelter wading pool | 33 | 67 |
| Shelter close play | 25 | 49 |
| Shelter open yard | 17 | 33 |
| Shelter handler | 16 | 32 |
| Shelter wall | 14 | 28 |
| Shelter fence | 9 | 18 |

Scenarios group setting or activity. The eight shelter categories share the same yard and some dogs recur. The small wading tub differs from the daycare swimming pool.

## Evidence and limitations

- **Visual proposals** cover 112 retained Doggy Daycare TV events and 12 events from Dogs Playing for 7 Hours.mp4. The original daycare head tracks were checked again for another dog at both ends of the interval. A separate track for that dog is unavailable in the daycare footage.
- **Unresolved** covers 376 shelter events. The local v2b audio model identified possible barks. A local dog detector and an experimental audiovisual sync model proposed a caller. The highest scoring track can belong to a passing dog, and a sound may come from outside the frame. These suggestions include distant and mixed voices. Some detections could be other sounds. Scores are uncalibrated.
- Every shelter event has two distinct tracked boxes in each labeled reel frame. Blue means another visible dog with unknown vocal activity. Unmarked dogs also have unknown activity. Yellow means a candidate, never an assertion of exclusive identity. No overlap has two independently confirmed callers.
- All rows carry `training_approved=false`. Check the caller, visibility and boundaries before promoting a row. For staggered overlaps annotate each dog with its own start and end. Keep unknowns masked. Separate recurring dogs, recording sessions and adjacent footage from evaluation data. The review sets share excerpts and are unsuitable as train/test splits.

## Coordinates and timing

The original sources are the downloaded [daycare video](https://www.youtube.com/watch?v=416BgA1OqrI) and Dogs Playing for 7 Hours.mp4. Both audio clocks use 44,100 Hz. Sample ranges and frame ranges are zero-based with exclusive ends. Fields ending in `_cs` are hundredths of a second on the original timeline. Energy near the audio peak estimates onset and offset.

The clean reel is 640 × 360 at 25 fps. `box_xyxy[k]` locates the proposed caller on frame `reel_first_frame + k` through the frame before `reel_end_frame`. Coordinates are left, top, right, bottom. Multiply by three for the original 1920 × 1080 image. `region` distinguishes head and body boxes. `second_xyxy` is available for the shelter footage. Track IDs are event-local. The preview footer is outside the clean image. No segmentation masks are included.

## Local build

The selected inputs are prior.json and play.json. The scan, extraction, detection, scoring and frame checks use local research environments and cached media. The cached shortlists a.json and b.json under work/ correspond to the manual screen in choices.json. assemble.py produces play.json. render.py writes both indexes and videos. viewer.py embeds the index in the viewer. audit.py checks the subset, box coverage and decoded audio against the assembled waveform. check_source.py compares sampled shelter frames to the original. Keep local media and caches outside Git.
