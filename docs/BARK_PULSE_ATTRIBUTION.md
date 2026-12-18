# Bark-to-dog matching: per-pulse motion (opt-in, experimental)

November 23, 2026. Options A1 + A2 from [SPEED_COUNTING_ATTRIBUTION_OPTIONS.md](SPEED_COUNTING_ATTRIBUTION_OPTIONS.md).
Disabled by default; no live configuration was changed.

## Test set with known answers

There is no labelled multi-dog video, so one was built. `single dog.mp4` is a compilation
of 18 single-dog barking clips. Each test video tiles 2 or 4 different clips (960×540
panels) and **mixes all panels' audio** (−6..0 dB each). The v2b bark-peak model
([BARK_PEAK_MODEL_V2.md](BARK_PEAK_MODEL_V2.md)) is run on every clip's own audio and on the
mix. A mixed-audio pulse within 80 ms of exactly one panel's own pulse belongs to that
panel's dog; pulses near several panels are excluded.

- Set A (seed 7): 12 videos, 353 labelled pulses — used to design and choose the rule.
- Set B (seed 11, new clip combinations and offsets): 12 videos, 275 pulses — checked once
  with the rule frozen. Both sets reuse the same 14 source clips.
- Ceiling: the barking dog was tracked at the pulse for only 71–76% of pulses (fences,
  small dogs, detection only inside bark intervals). Choosing at random among tracked dogs
  would be right about 42% of the time.

The composites are harder than a real scene in one way (all dogs bark at once, each
panel has its own camera shake) and easier in another (each panel's dog is the only
barker in its clip). A turn-taking variant keeps, in each 2.5 s window, only one
panel's pulses; the visual features are unchanged because they depend only on time.

## Results

Current matcher (interval mouth landmarks + voice signature + breed), real pipeline:

| Set | Intervals with a suggestion, as share of labelled pulses | Correct |
|---|---:|---:|
| A | 0% (every interval `mouth_ambiguous_or_unsynchronized`) | — |
| B | 10% | 25% (below chance) |

Per-pulse cues (set A, how often the true dog has the highest score among tracked dogs):
box motion z 60–61%, DogFLW lip separation 55–58%, mouth-region pixel motion 61%,
motion/audio-envelope correlation 51%, matched motion 62–65%; random 42%. Across all pulses,
the true dog's motion rises sharply from −80 to +80 ms around the pulse, with a dip about
300 ms before it. Learned
combinations of all cues (leave-one-video-out logistic regression) and voice-similarity
pooling with the breed-audio embedding (same-dog pair AUC 0.74) did not beat the simple rule
below; the face model always returns a face, so lip cues cannot tell when no face is visible.

Chosen rule (no training): z-scored upper-box motion minus surrounding ring, mean over
±90 ms of the pulse; the same dog's value averaged over pulses within ±0.75 s; suggest the top
dog if ≥ 1.0 and ≥ 0.5 above every other visible dog. An interval gets `pulse_motion` when
≥ 2 attributed pulses agree ≥ 80%.

| Evaluation | Pulses attributed | Correct when attributed |
|---|---:|---:|
| Set A offline, turn-taking (tuning) | 30% | 84% |
| Set B offline, turn-taking (held-out) | 24% | 75% |
| Set B offline, all dogs at once | 18% | 57% |
| **Real pipeline, set A, all at once** | **25%** | **65%** |
| **Real pipeline, set B, all at once** | **31%** | **60%** |

Real pipeline interval hints, set B: `pulse_motion` intervals 61% correct (37/61 pulses); the
existing `mouth_motion` hints in the same run 25% (7/28). Matching time grew by 1–6 s per 12
clips. Expect roughly 60–75% precision depending on how much dogs bark over each other;
this is better than the current matcher but not reliable enough to show as fact.

Real owner videos (no labels; behaviour only): pack 29 s — 50 pulses, 14 attributed (dogs 1, 2,
6), 3 of 7 intervals suggested; matching 29 s of the 59 s job (mouth landmarks dominate).
Dogs playing 158 s (30 visual IDs) — 46 pulses, 16 attributed over 7 dogs, 6 of 18 intervals
suggested; matching 8.5 s of 79 s. Few dogs, barking-only cut, 289 s at 1440p60 (26 IDs) —
88 pulses inside the 23 Cnn6 intervals (v2b finds 533 in the whole clip), 3 attributed, no
interval suggested; matching 55 s of 459 s. Crowded, overlapping dogs mostly stay unknown.

## What changed (opt-in)

- `backend/audio_visual/bark_pulses.py`: options (`bark_matching.pulse_motion`, disabled
  by default, pinned peak-model checkpoint), box motion, `MotionCollector`, response, rule,
  interval suggestion.
- `bark_attribution.py`: one shared video decode (`scan_video`, skips decoding unneeded
  frames); pulses only inside proposed bark intervals; per-interval `pulses` and
  `pulse_agreement`; `pulse_motion` interval hints take precedence; with pulse motion
  enabled, clips up to 600 s are matched (mouth/signature still ≤ 30 s, reason
  `mouth_window_exceeded`); audio decode budget sized from the clip. The publisher
  re-validates every pulse (inside its interval, dog visible within 0.1 s, finite response,
  interval hint equals the pulse majority).
- `jobs.py`: matching eligibility uses `matching_duration_limit(config)`; 30 s unless pulse
  motion is explicitly enabled.
- `scripts/benchmark_bark_interval_server.py --keep-evidence`: copies the private per-frame
  boxes of each benchmark job into the (new, local) output.
- Tests: `backend/tests/test_bark_pulses.py`.
- Research scripts and data (outside Git): `Animal_Vocalization_Approach2_data/attribution/`
  (`build_composites.py`, `label_composites.py`, `pulse_eval.py`, `mouth_eval.py`,
  `voice_eval.py`, `rule.py`, `module_check.py`, `e2e_score.py`, runs `run_*`).

## Limits and next steps

- Synthetic composites only; no real multi-dog labels. The 600 s window and thresholds are
  untested on real multi-dog scenes. Unknown remains the default; breed is not used.
- A dog that is not tracked can never be suggested (about 25% of pulses here).
- Next, in order of expected value: (1) label 3–5 real multi-dog clips (time + dog) to
  measure this on real data (A6); (2) consider disabling `mouth_motion` hints when pulse motion
  is on (25% correct here); (3) a learned audio-visual synchrony model (A5) if 60–75% is not
  enough.
