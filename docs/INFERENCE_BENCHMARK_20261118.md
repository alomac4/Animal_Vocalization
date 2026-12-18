# Bark-interval inference benchmark — November 18, 2026

This is a measured local run of the opt-in bark-interval server preset. It used
the real CUDA visual detector and breed model, isolated CPU audio model, nested
TensorFlow face worker, renderer and authenticated API job path. Existing runtime
jobs were preserved by replacing the job registry with a temporary directory.
No live service, Tailscale endpoint, token, model weight or Approach 1 file was
changed.

Machine-readable report and processed videos are in the ignored local directory
`../backend/runtime/inference-benchmark-20261118-bark-intervals/`.

## Measured throughput

| Source | Source duration | Wall time | Seconds / source minute | Seconds / decoded frame | Seconds / detected bark interval |
|---|---:|---:|---:|---:|---:|
| Tracked long test video | 157.6575 s | 116.4404 s | 44.3139 | 0.024643 | 6.4689 (18 intervals) |
| Real-model bark smoke | 10.0434 s | 58.2430 s | 347.9493 | 0.193498 | 29.1215 (2 intervals) |
| Aggregate | 167.7009 s | 174.6834 s | 62.4982 | 0.034756 | 8.7342 (20 intervals) |

The short clip is dominated by cold model startup and its second audio/matching
phase. Every video starts fresh visual and isolated audio worker processes. These
figures therefore describe the current job architecture, not warmed continuous
streaming throughput. “Per bark” means per merged model interval, not per audible
vocal pulse; the current one-second windows and half-second hop merge dense barks.

The visual workers alone took 74.0725 s and 8.1487 s respectively. The long clip
analyzed 1,810 of 4,725 frames (38.31%) inside padded bark ranges and drew the
bark interval on 887 frames. The short clip's padded intervals covered all 301
frames. Remaining end-to-end time includes source hashing/inspection, audio
proposal inference, optional matching, publication and job housekeeping.

## Detection and attribution observations

- The long clip produced 18 coarse intervals, all with `source_status: unknown`.
  It reported 32 final visual IDs from 47 candidate tracks, rejected 13 identities
  for insufficient presence and linked only one fragment. Without reviewed
  ground-truth dog tracks, this is not an animal count; it strongly suggests
  fragmentation in this dense multi-dog video.
- Matching was `unavailable` on the long clip because the current experimental
  matcher accepts at most 30 seconds. Therefore no mouth test selected a dog.
  The existing renderer draws every visible candidate box during a bark interval,
  which explains why many dogs appear to “light up.”
- The 10.04-second clip did run matching. Both intervals abstained with
  `mouth_ambiguous_or_unsynchronized`; zero of two intervals received a suggested
  dog. Both visible dogs were still drawn because rendering occurs before matching.
- The long clip's 18 intervals cannot measure recall without audible ground truth.
  The owner's observation that roughly 80% of barks are missed remains the most
  relevant recall evidence and should drive the next annotated evaluation.

## Immediate engineering implications

1. Separate a high-recall audio gate from public bark events. Multi-view audio
   preprocessing or weaker evidence may select frames without being published as
   a verified bark.
2. Replace clipwise merging with frame-level activity plus onset/valley decoding,
   retaining coarse regions for visual gating and individual pulses for the UI.
3. Process mouth attribution in bounded per-event chunks so clips longer than 30
   seconds can still produce event-level suggestions under a total crop/time budget.
4. Do not render every visible dog as though it were the source. Use neutral
   candidate styling, then add a distinct highlight only after a validated match;
   unknown/offscreen must remain explicit.
5. Improve track continuity before treating display IDs as stable candidates.
   The 32-ID result on this video would otherwise multiply false competitors.

This benchmark measures execution and contract behavior only. It is not bark
recall, timing accuracy, breed accuracy or barking-dog attribution accuracy.

## Default-off audio A/B follow-up

The same long source was analyzed again with the unchanged audio baseline and
with the default-off bounded-gain plus hysteresis/valley decoder experiment.
The live audio config was hash-checked unchanged. The local machine-readable
comparison is `../backend/runtime/inference-benchmark-20261118-bark-intervals/bark-recall-ab.json`.

Both conditions produced 18 intervals. The experiment recorded one score-valley
split but also joined/shifted neighboring grid cells, so the final count did not
increase. Total proposed duration changed from 29.0 to 22.0 seconds. Bounded gain
was skipped for all 315 windows as `skipped_no_safe_gain`, meaning the waveform's
existing peaks left no safe headroom under the configured cap. Measured audio-run
times were 13.531 seconds baseline and 10.938 seconds experimental, but single
ordered runs include model/cache variance and do not establish a speedup.

This conservative experiment did **not** recover additional intervals on the
owner's test video and remains disabled. Improving the reported missed-bark rate
therefore needs annotated timestamps plus stronger evidence: per-channel scoring,
a frame-level bark activity/onset model, or a reviewed separation experiment.
