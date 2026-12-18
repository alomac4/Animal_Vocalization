# Multi-dog bark study

Open [review.html](review.html) beside [clips.mp4](clips.mp4) in a local browser. The [short preview](preview.mp4) shows the visually proposed callers with the original audio. A clip lasts 1.24 seconds, with its peak at 0.60 seconds. Clips can overlap in source time. The full reel is ordered by source and time. The preview has its own [index](preview_index.json).

The catalogue has 2,919 candidate events across 10 recordings. Of these, 49 have visually proposed callers, 730 have model-only suggestions, 40 have silent-dog observations without an identified caller and 2,100 have no assigned caller or specific silent observation during the event. The guard-dog recording was excluded because the apparent second dog was a shadow. All 11 recordings were scanned. Three test seeks on video 2 were excluded before scoring.

The full collection is intentionally uneven. Use the 177-event balanced index for comparison. The four longest recordings supply 22 entries each. The [matched motion selection](motion_balanced.json) preserves every source count and includes 44 potential distractor events. Motion alone cannot establish which dog stayed silent. [Holdout groups](holdout_groups.json) identify related sources for later testing.

## How to review

Filter by source or evidence, loop the clip or step through it, select the barking and silent dogs and choose the outcome. Select multiple callers only when their barks overlap. Choose “Unresolved” when the source is unclear. Set the first and last frames for the decision, counting from 1. Save each edit, then export JSON before closing the tab. The original overlays stay unchanged. An edit applies to the selected interval. For two different onset times, use separate events if available or keep the overlap unresolved.

Gold marks likely callers, cyan marks likely silence and gray marks unknown. Numbers are local to the clip. The adjacent longer identifiers link high-overlap tracks across neighboring excerpts. A different ID after a gap does not imply a different animal.

## Files

- [Coverage](coverage.json) reports raw peak counts, video checks, proposed labels and balanced counts per file. The [audit](audit.json) summarizes integrity checks.
- [Events](events.jsonl) contains the full review catalogue. Source start, peak and end are integer centiseconds. The end is exclusive. Source image timestamps are in seconds. Reel offsets are zero-based frames at 25 fps. Boxes use x1,y1,x2,y2 coordinates on 640 by 360 frames. The original videos stay in Downloads/dogs.
- [Frames](frames.jsonl) records tracked boxes before, during and after the candidate interval. Frame states distinguish barking, silent and unknown. A visible dog with no evidence of vocalization is left unknown. The quiet pre-bark rule labels only complete frames in the last 240 ms before onset when level and bark activity are both low. An adjacent visual caller can be marked during an overlap if the track IDs match. The label applies to the estimated interval and can extend past the true bark.
- [Visual proposals](visual.jsonl) contain evidence notes. These are AI reviews with estimated boundaries. [All caller proposals](proposals.jsonl) also include automated audiovisual rankings. A silent-only observation or unresolved event has no assigned caller. In those rows the ranked tracks are review aids only.
- [Balanced selection](balanced.json) and [balanced visual selection](visual_balanced.json) contain event IDs. Each of the four long recordings gets at most one quarter of the number of shorter-source proposals in that selection. The long recordings therefore supply at most half collectively. The larger catalogue preserves extra views and can be sampled with the included inverse-frequency weights. Exclude unreviewed labels when evaluating accuracy.
- [Motion review](motion_review.json) flags close dogs whose tracked box centers move in similar directions near a caller proposal. Shared camera motion can produce this signal. Verify silence and inspect mouths before using these as hard negatives.

## Limitations and training

All original proposals have training_approved false and loss_mask false. The local review utility in ../diverse_accept.py validates exported decisions and writes a separate user_reviewed.jsonl. It rejects stale tracks, invalid intervals and missing callers. Only explicit decisions can enable loss on a dog. Unreviewed neighbors keep loss disabled. It does not train a model or activate a service.

Keep the same location group in one train, validation or test partition. The fenced gravel-yard group is inferred from visual similarity. Other groups are recording-level proxies. Camera changes, edits and syndication can recur across sources. Keep overlapping excerpts together. This collection is separate from the older 1,500-event study. One recording is reused, and the new search avoids previously indexed times in that file. Do not append the collections without a leakage audit.

Two audio models screen the material. The bark peak model estimates timing from 16 kHz mono audio. The separate Cnn6 model scores a one-second window for Bark or Bow-wow, Dog and Speech. Its scores are uncalibrated. The automated caller ranking uses a local audiovisual synchrony network with tracked and fixed crops, compared with earlier and later offsets. The four sync values are the central score, contrast with offsets, tracked-crop score and fixed-crop score. A positive model proposal requires evidence in both crops, timing contrast, a margin over other dogs and audio support. These are heuristic thresholds. Offscreen sources, simultaneous barks, panting, toys, speech and distant dogs remain important failure modes.

The tracker samples 16 frames per clip, more densely near the peak, and interpolates short gaps. At least two distinct tracks must persist across each estimated interval. Misses, duplicate boxes and identity switches are possible. No reliable breed label, individual identity across cuts or anatomical segmentation is claimed for this batch. The video clips are for review. Use source timestamps for high-resolution training crops.

