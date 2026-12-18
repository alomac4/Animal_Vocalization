# Experimental quiet/dense bark detection

This note describes two **default-off, unvalidated** experiments. Neither is
enabled in the local server configuration, changes the existing 0.3 absolute
bark onset policy, identifies a dog, or establishes better accuracy.

## What is implemented

`bounded_gain_parallel_view` sends both the unchanged waveform and a bounded
gain copy through the reviewed Cnn6 adapter, then takes the elementwise maximum
of their class scores. Gain is capped by both dB and waveform peak limits. A
simple frame-RMS contrast check refuses to amplify steady low-contrast audio.
This can change classifier scores, but it does not improve physical SNR and can
increase false alarms. It approximately doubles audio model forwards when gain
is applied.

`hysteresis_valley_v1` starts a bark only at the existing absolute threshold,
uses a lower stop threshold to reduce chatter, and splits a long active run only
when two qualifying peaks have a sufficiently deep valley between them. Timing
is still limited by the model score grid. With the current one-second Cnn6
window and half-second hop, it cannot provide exact millisecond boundaries.

An example research-only addition to an existing Cnn6 config is:

```json
{
  "experimental_audio_preprocessing": {
    "enabled": true,
    "mode": "bounded_gain_parallel_view",
    "target_activity_dbfs": -24,
    "max_gain_db": 12,
    "peak_limit": 0.98,
    "min_activity_to_noise_db": 6,
    "frame_milliseconds": 20
  },
  "experimental_bark_decoder": {
    "enabled": true,
    "mode": "hysteresis_valley_v1",
    "onset_threshold": 0.3,
    "offset_threshold": 0.2,
    "split_valley_threshold": 0.28,
    "split_min_drop": 0.2,
    "min_peak_distance_seconds": 0.4
  }
}
```

Do not paste this into the live config before comparing it against the unchanged
baseline on annotated recordings. Freeze parameters on validation recordings,
then report per-bark recall, false alarms per minute, merged/split bark counts,
boundary errors, wall time and memory on a dog/session-disjoint test partition.

For an initial engineering-only comparison on one real video, use the standalone
`scripts/compare_bark_recall_experiment.py` harness with the isolated audio
interpreter. It reads the selected config, removes experimental keys from an
in-memory baseline copy, adds the settings above to a separate in-memory copy,
and refuses to overwrite its report or modify the input config:

```powershell
& 'backend/.audio-venv/Scripts/python.exe' `
  'scripts/compare_bark_recall_experiment.py' `
  --source 'C:/absolute/path/test-video.mp4' `
  --config 'backend/audio-visual.approach2.local.json' `
  --output 'outputs/bark-recall-ab-new.json'
```

The report contains each predicted interval, interval totals, whole-pipeline
wall time, seconds per input minute, seconds per detected interval and seconds
per source video frame. “Per detected interval” is not time per true bark: the
predicted count can contain merged calls, splits and false alarms. Without
annotated timestamps, differences on the current 157.6575-second test video are
engineering observations only; bark recall and the reported 80% miss estimate
cannot be verified by this harness.

### November 18 real-video observation

The [local A/B report](../backend/runtime/inference-benchmark-20261118-bark-intervals/bark-recall-ab.json)
was produced without changing the input config. The container video timeline is
157.6575 seconds; FFmpeg decoded 157.709932 seconds of audio, including its
codec/container tail, and the report normalizes audio inference time by that
decoded duration.

| Run | Predicted intervals | Predicted interval union | Wall time | Seconds / input minute | Seconds / predicted interval | Seconds / source video frame |
|---|---:|---:|---:|---:|---:|---:|
| Unchanged Cnn6 baseline | 18 | 29.0 s | 13.531 s | 5.1478 | 0.7517 | 0.002864 |
| Gain + hysteresis/valley decoder | 18 | 22.0 s | 10.938 s | 4.1613 | 0.6077 | 0.002315 |

The peak limit/activity target allowed no useful gain on this recording: all 315
model windows reported `skipped_no_safe_gain`. Therefore this run did not test
whether an amplified view recovers distant barks. The decoder reported one
valley split, but the overall interval count stayed at 18; it mainly shortened
or shifted coarse window supports. It did not recover additional predicted bark
intervals on this file.

The experimental run executed second and could benefit from operating-system
and model-file caches. Since the gain view was skipped, its lower wall time is
not evidence that experimental preprocessing is faster. Most importantly, the
video has no reviewed bark timestamps: 18 versus 18 says nothing about true
recall, and 22 versus 29 predicted seconds says nothing about precision. Manual
per-bark annotation is still required before selecting either decoder.

## Quiet and distant barks

The gain view is only a bounded diagnostic. Gain raises bark and background
together. The stronger next experiment is a frame-level sound-event detector or
a bark-specific onset head trained/evaluated with real distance, room, device,
speech, wind, television, toy and panting variation. Keep subthreshold evidence
as uncertain/unknown until its false-alarm cost is measured; do not silently
lower the public threshold based on the owner's test clip alone.

Stereo per-channel inference can be useful when one microphone channel has a
cleaner bark, but the current decode path intentionally mixes to mono. Add it
only with bounded extra PCM/model-forward budgets and retain channel provenance.
Do not infer direction unless the device microphone geometry and processing are
known. Mono uploads provide no spatial evidence.

## Cocktail-party/source separation

The repository's separation module is a safe, default-off adapter protocol; it
does not contain a separator checkpoint. A reviewed local separator could be
evaluated only on short overlap candidates, with time/memory/source-count caps.
Separated streams are unordered acoustic slots, never dog identities. Evaluate
signal distortion and bark recall/false alarms against the unchanged mixture,
including single-source controls. Keep the mixture result when separation fails
or times out, and never enroll a dog from a separated slot.

For simultaneous barking, a single bark activity curve can indicate overlap but
cannot determine that two dogs barked. The evaluation set needs separate overlap
and visible-source labels; audiovisual attribution must retain multiple-active,
offscreen and unknown outcomes.

## November 22 pack-clip follow-up

The opt-in serving configuration now retains the mono mixture and scores up to two
original channels independently with the same pinned Cnn6. Window scores are fused
by elementwise maximum. This is a bounded recall experiment, not spatial inference;
channel indices are never dog identities or directions.

A separate private visual gate now accepts generic dog-activity evidence at 0.3.
It can select padded frames for dog detection without adding those regions to the
strict public Bark/Bow-wow timeline. Public bark events, source unknown behavior
and the 0.3 explicit bark threshold remain unchanged.

On the retained AAC-remuxed 29.14-second pack result, mono and channel-fused scoring
both produced three strict bark intervals. Channel fusion widened one interval by
0.5 seconds but did not increase the count. The private dog-activity gate produced
eight regions covering 18.5 seconds before padding. The fused audio pass took 11.14
seconds versus 6.13 seconds for mono on the same bytes. This proves execution and
wider private coverage, not improved bark recall; the original upload was no longer
retained and the clip has no reviewed per-bark timestamps.
