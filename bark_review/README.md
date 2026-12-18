# Bark source review

Open [the 33-second reel](sample.local.mp4) or [the interactive review](preview.html) locally. Keep review.js and cache/ beside the HTML. No server is needed. Select Multiple dogs first, or choose All 517 events and filter by Doggy Daycare TV. The unknown queue is separate from the 500. The sample includes one unknown.

## Interpretation

The two JSONL files contain **AI proposals for review**. The first 250 lines of barks_500.jsonl equal barks_250.jsonl. The second half adds 250. Each row is one audio peak, even if two dogs are marked. Some peaks may be false alarms, dubbed sounds, short yips or fragments of a longer call. Only positive proposals are marked. Unmarked dogs are not verified negatives.

| Source | First 250 | All 500 | File |
|---|---:|---:|---|
| v1 | 235 | 469 | BEST Videos of DOGS BARKING REALLY LOUD compilation |
| v2 | 2 | 5 | few dogs - barking only.mp4 |
| room | 7 | 14 | backend/runtime/validation/dog-bark-smoke.mp4 |
| yard | 5 | 9 | test_video/Dogs playing outside… |
| pool | 1 | 3 | Doggy Daycare TV… in Downloads |

The pool clip has 12 more unresolved examples. We sampled the long recording after a full audio pass. Many peaks correspond to panting, camera cuts or distant sounds. The compilation supplies most of the visible candidates. The separate single dog video reuses compilation footage and was excluded. Source hashes in sources.json refer to originals. Local MP4 previews are lower resolution. The pool preview begins 8,950 seconds into the original. Media stays out of Git. Rights for training or redistribution have not been verified.

The 250 and 500 sets have 25 and 52 events respectively tagged as multi-dog scenes. These are scene tags, not an exhaustive census of visible dogs. The only two-marker proposal is at 70.62 seconds in the yard video. Both dogs show muzzle movement during a rapid burst. The exact degree of simultaneity is uncertain. Unknown overlap means unassessed or inconclusive, never a verified single source.

## Annotation details

- Times are on the original 44.1 kHz clock. The half-open sample ranges are fixed context from 60 ms before to 120 ms after a peak. They are not manually measured onset or offset labels. Preview time is relative to the local proxy.
- Marker coordinates are fractions of frame width and height from the upper left at the peak. Use them to locate the dog, not as a tracked bounding box. Names are local visual references. There is no cross-video identity assertion.
- The v2b audio model proposed times. Peak scores measure detector response only. Compilation and few-dog candidates were reviewed using audio excerpts and frame sheets, with closer motion inspection on selected sequences. Most single-dog assignments rely on the visible dog and sound. They are weak supervision. For yard, room and pool the selected moments were inspected separately.
- build.py uses anchors.json and locally cached scores and WAVs, rejects highly correlated snippets and closely spaced peaks within a file, prioritizes multi-dog scenes, then pairs nearby examples by sorted source and dog for seeded assignment. This heuristic cannot exclude every repeated shot or dubbed bark. check.py checks nesting, decoding and timing, and writes contact sheets. No project service or training path reads these files automatically.
- Correct markers at the peak. Export reviews writes a separate local JSON with original proposals and decisions. New markers are event-local. Reconcile them across shots before using identity labels. A review does not automatically promote anything to human_verified.

## Pipeline and comparison

The existing external labeler records overlap as O without identifying each dog. backend/audio_visual/bark_pulses.py selects one dog per pulse or abstains. backend/audio_visual/annotations.py already permits multiple manual IDs for a resolved event and requires human verification. Preserve that gate. For staggered overlapping barks use separate intersecting intervals per speaker. For unresolved calls keep IDs empty. For training, score each visible dog independently and mask unknowns.

Neither set is a test split. Before fitting models, adjudicate the labels, replace rejected rows with new reviewed events to restore the target counts, and freeze a separate test set from other dogs and sessions. Keep all clips of repeated footage together. Use identical training settings and paired seeds, then measure per-dog precision and recall, exact source-set accuracy, coverage and wrong assignments when the source is unknown. Report multi-dog and overlap results separately. One possible overlap cannot establish an overlap benefit.
