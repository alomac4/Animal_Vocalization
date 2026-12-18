# Doggy Daycare caller review

[Open the review](review.html) or [play the annotated reel](preview.mp4). For varied examples, try D000 in the pool, D109 on the grass, D114 near the tree and D249 on the trail. [Ten frames from the actual reel](examples.jpg) give a quick overview.

## What is in this set

The 250 rows in [events.jsonl](events.jsonl) cover 136 excerpts of [one recording](https://www.youtube.com/watch?v=416BgA1OqrI). The source file in Downloads has SHA-256 `1e0e600e65c6b2fd8fb506437f4d6fdaf3bb3e9a912c77c27491e8fdaca8fc80`. All selected scenes were screened for another visible dog, including dogs on the deck or in the background. Some dogs are small or partly obscured. Screening used sampled full frames around each event and sequences of head crops. A second dog has no continuous annotated track.

The v2b detector supplied candidate peaks. Visual review looked for muzzle opening, head lift and recoil around the sound. A local band-limited energy envelope estimates each onset and offset on a 10 ms grid. Short-range image matching tracks a selected head in pool scenes. Land scenes use interpolated head positions. These are proposals. Timing can include another voice or miss a quiet tail. No event has two independently confirmed callers. Other dogs and sounds remain unknown, including during overlaps. No body masks or persistent dog identities are supplied.

## Using the files

- [clean.mp4](clean.mp4) contains the unmarked footage with sound. The preview has the same frames and a footer. Both run at 30 fps for 177.2 seconds. Context outside yellow intervals may contain unlabeled sounds. Never train on the overlay.
- Each row identifies one event-local caller by `track_id` and `head_xyxy`. Coordinates are left, top, right, bottom in the 768 × 432 clean frame, measured from the upper left. Multiply by 2.5 for the 1920 × 1080 original. The boxes are regions around heads, with padding.
- All ranges start at zero and exclude the end. `start_sample` and `end_sample` use the original 44,100 Hz clock. `peak_cs` is in hundredths of a second. `first_frame` and `end_frame` refer to the original. Box k belongs to original frame `first_frame + k` and clean frame `reel_first_frame + k`. Use `clip_start` and `clip_end` for the enclosing excerpt in the reel.
- The viewer loops a short window at half speed. Export decisions before closing the tab. Decisions are separate from the proposals. Preserve the human verification gate in the application.
- Of the 250 events, 238 show swimmers. A model may learn the location, setting or appearance of a recurring dog. A 500-event set and an independent evaluation set are still missing. Keep adjacent clips and recurring dogs together when splitting. Do not count extra frames, augmentations or uncertain voices as new barks.

## Local build and checks

The build uses the existing local `work/audio.wav` at 16 kHz and the 30 fps `work/v*.mp4` proxies. `final.json` is the selected input. Other candidate JSON files are exploratory and excluded from the export. Each input row starts with proxy start seconds and absolute peak centiseconds. Pool rows give center x, y and template radius. Land rows give three centers at offsets of −4, 0 and +4 frames and a radius on a 240 × 135 reference image. An optional trailing object with `start_cs` and `end_cs` overrides estimated boundaries independently on each row. For overlapping sources use a separate row per dog.

Run the reviewed scripts in order in the isolated research environment with NumPy, OpenCV and SciPy available. `build.py` computes tracks, `export.py` renders both videos using the local FFmpeg binary, and `viewer.py` builds the offline review. `verify.py` checks every expected yellow border and compares decoded sound to the assembled waveform. `alignment.py` compares 12 clean frames to their original neighbors. Media and the work cache are local. The viewer requires preview.mp4 beside it.
