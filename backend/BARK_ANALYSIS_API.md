# Optional bark results on existing jobs

The existing authenticated upload and job-poll flow now includes bark-specific
results when `audio_visual_enabled` is enabled with an explicit local audio model
configuration. The feature remains disabled by default. No network, Tailscale,
renderer, detector/tracker or model checkpoint settings are changed automatically.
Deployment/runtime setup is described in [AUDIO_VISUAL_DEMO.md](AUDIO_VISUAL_DEMO.md).

`GET /jobs/{id}` retains the existing `audio_visual` fields and adds
`audio_visual.bark_analysis` after a successful audio publication:

```json
{
  "status": "ready",
  "audio_status": "present",
  "bark_count": 1,
  "events": [
    {"start_seconds": 2.0, "end_seconds": 3.0, "source_status": "unknown", "seek_seconds": 2.0}
  ],
  "events_truncated": false,
  "analyzed_duration_seconds": 10.0,
  "timeline_duration_seconds": 15.0,
  "audio_stream_index": 1,
  "source_status": "unknown",
  "calibration_status": "uncalibrated",
  "boundary_status": "coarse_model_window",
  "timestamp_reference": "original_video_start",
  "timing_status": "container_clock_only",
  "physical_alignment_verified": false,
  "seek_target": "original_video",
  "seek_status": "available"
}
```

This is a schema example, not a measured recording result. `bark_count` counts
merged coarse candidate intervals, **not individual barks**. At most 128
chronological intervals are included; total count and truncation remain explicit.
No probability, visual dog ID, mouth-open decision or source assignment is exposed.
Only explicit pretrained Bark/Bow-wow evidence passes the shared dog-bark
hierarchy. Generic Dog, howl, growl, yip and other-species scores alone do not.
The fixed routing/bark thresholds remain uncalibrated at 0.2/0.3.

Times use decoded original audio samples, including the audio start timestamp,
minus the first original video presentation timestamp. Padding and intervals
outside the original video are clamped. `analyzed_duration_seconds` is decoded
audio duration; `timeline_duration_seconds` bounds original-video elapsed times.
These durations can differ when audio starts late. Audio-only test fixtures use
`timestamp_reference: "selected_audio_start"` instead. Native SED results retain
`boundary_status: "sed_native_grid_unvalidated"`; timing remains approximate.

The existing renderer re-encodes video to a constant cadence. Original clip times
must not be used to seek that rendered result: VFR or shifted source clocks may
differ. The app's timestamp action targets the original uploaded video instead.
It requires explicit `seek_target: "original_video"`, `seek_status: "available"`
and a finite event `seek_seconds`. Backend availability requires both the first
original video presentation timestamp and the declared container start time to
equal zero. Unknown, malformed or nonzero origins and audio-only inputs return
`seek_status: "unavailable"` and null event `seek_seconds`; their original clip
timestamps remain unchanged. Older results without this explicit contract are
not silently treated as safe seek targets. Seeking a coarse proposal does not
verify exact bark boundaries, physical lip alignment or the vocalizing dog.

For multiple audio streams, a phone's default track may differ from the first
track actually analyzed. Original-video seeking is therefore disabled unless a
separate single-audio playback copy is successfully produced and verified. This
copy stream-copies the selected video and audio without changing original video
presentation intervals or decoded selected-audio PCM. Unsupported codecs, clock
changes, hash mismatches or resource failures leave valid bark proposals and the
processed video available, with seeking disabled.

Successful multi-audio publication uses `seek_target: "analysis_playback"`,
`seek_status: "available"`, and `seek_path: "/jobs/{id}/bark-playback"` on the
authenticated job response. The route requires the existing bearer token and a
ready, source-bound completion marker; it checks the fixed playback file's size
and hash before serving. The phone downloads that verified path rather than
letting a native player choose an unrelated source audio track. The private copy
has uploaded metadata removed, shares the job's expiration/deletion rules and is
never a new vocalizer/source-identification result. Single-audio zero-origin
inputs retain the original-video seek target without this extra copy.

Missing audio returns `status: "missing_audio"`, `audio_status: "missing_audio"`
and a null count. Unsupported/legacy raw outputs or unavailable/discontinuous
audio clocks return `status: "unavailable"` and a null count. An actual ready
zero count means no proposals passed this model policy; it does not prove no dog
barked. Audio failures retain the original parent `audio_visual.status: "failed"`
while the processed video remains available. Older servers and disabled jobs omit
the optional metadata.

JSONL/CSV exports retain their existing generic animal-event contract. They are
not silently converted into bark-only exports. The source-bound completion marker
also retains the bounded bark summary; its maximum size is 64 KiB, while each
existing export remains capped at 8 MiB. Raw scores, internal paths and model
configuration are never included in the public bark summary.

## Dog labels do not identify the bark source

`dog_statistics[].dog_id` is the final visual display ID used by the rendered
video. The renderer maps raw tracker IDs through linked visual identities to
these display numbers. Those spaces are distinct from an audio event or an
acoustic identity. The current serving stage has no validated active-barker
association model and publishes `source_status: "unknown"` for every proposal.

A sole visible dog, temporal overlap, breed, or the existence of several dog
statistics rows does not assign an event. Global proposals must not be copied
under every visible dog, and a dog without an assigned event must not be given a
zero-bark count. Source is unidentified, rather than proved silent or off-screen.
Injected model metadata and raw-score window fields claiming a `dog_id` are not
trusted association evidence and are omitted from the public results.

The offline candidate extractor also abstains on temporal compatibility alone.
The current experimental landmark/lip pipeline has not established useful source
attribution and is not silently enabled in serving. Per-dog barking results
therefore require a separately validated association stage, original source/clock
binding and an explicit mapping to the actual rendered visual IDs. This API does
not provide that stage or claim automatic per-dog results are ready.

Verification uses synthetic scores/media to check MID selection, distinct
nonzero clocks, clipping, unavailable states, preview limits, authenticated poll
integration and preservation of the rendered video on audio failure. These tests
do not establish model accuracy or identify a vocalizing animal.
