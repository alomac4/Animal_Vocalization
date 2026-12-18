# Speed, dense bark counting and barking-dog attribution: options

Prepared November 22, 2026 from the measured November 18 benchmark, the November 22
pack-clip notes and a code review. Nothing in this note was enabled by writing it.
Decision recorded the same day: implement speed items 1–8 first, then decide on the
counting and attribution work.

## Evidence

Job outputs are deleted after the 30-minute retention, so the newest complete timing
is the [November 18 benchmark](INFERENCE_BENCHMARK_20261118.md) (640 input,
bark-interval mode).

| Clip | Video length | Processing time | Ratio to video length |
|---|---:|---:|---:|
| Long multi-dog video | 157.7 s | 116.4 s | 0.74× |
| Short bark clip | 10.0 s | 58.2 s | 5.8× |

- Long clip, 74.1 s visual work: breed classification 27.4 s, CPU Lanczos upscaling
  of breed crops 11.7 s, render decode + draw/encode 15.0 s, dog detection 11.2 s,
  decode 6.4 s, tracking 3.4 s. Audio took 13.5 s. About 29 s is not broken down:
  process start, model loading, media checks and publishing.
- Short clip: the visual work took 8.1 s; about 50 s is fixed per-job cost. Every
  stage starts a fresh process and reloads its models, audio analysis runs a second
  time when matching is enabled, and the DogFLW face step starts one TensorFlow
  process per crop batch.
- The November 22 preset detects at 1280 (about 4× the 640 detector cost), classifies
  breed every 10th frame (removing most of the breed and upscale cost) and scores
  stereo channels separately (audio pass 6.13 s → 11.14 s on a 29.14 s clip). No
  end-to-end timing exists for it yet.
- Warm-cache imports are small (torch about 1.5 s, TensorFlow about 2.5 s). Model
  loading, first-inference warm-up and repeated processes dominate fixed cost.
- Cnn6 scores one 1-second window per forward with two CPU threads on a
  24-thread machine.
- The bundled FFmpeg 7.1 exposes `h264_nvenc`.

## Speed options (target: 1–1.5× video length)

| # | Change | Expected effect |
|---|---|---|
| 0 | Per-stage timing in each job (audio, model load, visual, matching, publish) | Measures where time goes |
| 1 | Reuse the phase-1 audio result for matching instead of re-running Cnn6 | One fewer audio pass (6–13 s) |
| 2 | Batch Cnn6 windows and allow more CPU threads | Audio several times faster (estimate) |
| 3 | One TensorFlow face process per job instead of per batch | Fewer TensorFlow cold starts |
| 4 | Load GPU models while the audio gate runs | Overlaps 5–10 s |
| 5 | GPU (NVENC) encoding of the output video | Most of the render encode cost |
| 6 | Detect at 960 or every second frame (tracker fills gaps); larger batches | Offsets the 1280 cost |
| 7 | Keep models loaded between jobs (opt-in warm workers) | Removes model loading from each job |
| 8 | TensorRT FP16 engines for the YOLO models (separate environment) | About 2× detector speed |

Estimates: items 1–6 bring long videos to about 0.4–0.5× and short clips to about
2–3×. Short clips reach 1.5× only with warm workers, which keep 1–2 GB of GPU memory
reserved.

## Dense bark counting (duration need not be exact)

The 1-second Cnn6 windows merge barks closer than about 1.5 s. Even a perfect
detector with this merge rule turns AudioSet Strong's 6,240 train Bark events into
2,238 intervals (about 36% countable). The research peak model in
`scripts/bark_peaks/` finds 89% of barks on held-out synthetic mixtures (88% in the
densest bouts) versus 56% for the rule baseline, but on the real 157.7 s video
401 of its 489 peaks fall outside detector bark intervals.

- D1. Count peaks only inside detector bark intervals (opt-in). Add pulse count, peak
  times and approximate bounds from median rise 58.9 ms / fall 115.2 ms; keep
  `bark_count` semantics. Under 1 s of CPU per video. Owner ear-check first.
- D2. Retrain with real non-bark audio: speech, music, household and outdoor noise,
  toys, whines, growls, panting, reverberation and phone compression (for example
  ESC-50, MUSAN, a room impulse response set). Downloads need approval.
- D3. Real labelled test data: owner-corrected Audacity labels on 3–5 clips, or
  downloaded AudioSet Strong clips with per-bark labels.
- D4. Fine-tune on real dense barks from AudioSet Strong (1,636 train clips).
- D5. Replace the 1-second gate with a frame-level detector trained on AudioSet
  Strong (about 40 ms resolution). Heavier, GPU, licence review.

Barks from two dogs within about 60 ms remain one counted peak.

## Barking-dog attribution

Current state: attribution judges whole coarse intervals that can contain several
dogs, needs a large visible face for DogFLW landmarks and correlates about 11 frame
pairs with loudness. It suggested no dog for either interval on the 10 s clip and did
not run on the 157.7 s clip (30 s cap). The acoustic signature is the breed
classifier's embedding, not an identity-trained one. Tracking produced 32 visual IDs
from 47 candidate tracks on the long clip.

- A1. Attribute each bark pulse (needs D1) and report per-dog counts plus unknown.
- A2. Use pulse-locked head/body jerk motion in each dog box, with shifted-time
  controls, in addition to mouth landmarks. No training.
- A3. Reduce ID fragmentation with tracklet appearance features and the rule that
  co-visible tracklets are different dogs.
- A4. Identity-trained voice embedding on DogSpeak's 156 dogs (held-out dogs for
  testing); cluster barks per video and name each voice from confident A1/A2 anchors.
  Test first on synthetic multi-dog mixtures, which record each bark's dog.
- A5. Learned dog audio-visual synchrony model from single-dog barking videos, only if
  A1–A4 fall short (large video downloads).
- A6. Real test set: 5–10 multi-dog videos labelled with time plus dog or offscreen.

Unknown, offscreen and multiple-dog outcomes remain valid answers; breed remains a weak
tie-breaker, never identity.

## Order agreed

1. Speed items 0–8, measured before and after — done, see [SPEED_OPTIMIZATIONS.md](SPEED_OPTIMIZATIONS.md).
2. Then decide on D1–D5 and A1–A6.
