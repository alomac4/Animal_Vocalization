# Bark-interval detection mode

Prepared November 17, 2026. Code and synthetic regression checks are complete;
the new mode has not been exercised with real models or on the phone.

The optional `detection_scope: "bark_intervals"` setting runs audio first, detects
dogs around the resulting bark proposals, and draws dog boxes and a **Bark**
badge only on original frames overlapping those proposals. A short context
margin supplies tracking and mouth evidence. This is detection during barking;
every displayed dog remains a candidate, not an identified vocalizer.

## Select the prepared local preset

The private, Git-ignored [bark-interval preset](../backend/server.approach2-bark-intervals.local.json)
copies the existing Approach 2 configuration and changes only:

```json
{
  "detection_scope": "bark_intervals",
  "bark_detection_padding_seconds": 1.0,
  "bark_track_presence_seconds": 0.5
}
```

Audio analysis must already be explicitly enabled. Padding accepts 0.5–5 seconds;
the minimum preserves the matching stage's half-second context. Presence accepts
0–3 seconds and uses the number of analyzed frames, avoiding the full-clip
three-second presence requirement for short bark intervals. Three confirmation
hits are still required. Global defaults remain `full_clip` and audio disabled.

No server was stopped, restarted or reconfigured during this continuation. After
explicitly approving a switch and allowing current jobs to finish, stop only the
Approach 2 instance and select the new configuration with the reviewed launcher:

```powershell
& 'C:\Work\Classes\Animal_Vocalization_Approach2\backend\start-approach2.ps1' -ConfigPath 'C:\Work\Classes\Animal_Vocalization_Approach2\backend\server.approach2-bark-intervals.local.json'
```

The launcher refuses an occupied port. Its default config still selects the
previous mode. The current host rejected direct PowerShell script execution
under its execution policy; no policy was changed. Configuration was instead
validated directly through `Settings.load()` without loading models or starting
a service. Use the owner's approved launch method when switching modes.

The preset keeps the existing Approach 2 token, model paths and runtime settings.
Connection details remain in the private [local start guide](../START_HERE.local.md).
No APK rebuild is required for server-rendered boxes. Phone validation remains
outstanding. `/health` and job responses expose `detection_scope` so the selected
mode can be checked without exposing private configuration.

## Processing and failure behavior

1. Validate and hash the original upload; obtain audio bark proposals with
   matching disabled.
2. Independently check source hash, clocks and event contracts. Map every bark
   interval to FFprobe presentation spans. Variable frame rate, nonzero origins
   and barks shorter than one frame use actual spans, not inferred nominal FPS.
3. Save a private bounded gate. Run dog/breed inference only in its padded ranges.
   Continue decoding and advance the tracker on skipped frames with empty
   observations, preserving sequential frame indices.
4. Render all frames. Draw boxes and the badge only in unpadded bark ranges.
   A decoded-frame-count mismatch suppresses boxes, badges and dog statistics.
5. If matching is enabled and a nonempty bark proposal set is within its
   30-second limit, run the matching phase using visual observations. It currently
   repeats audio analysis. Only results with the same raw proposal windows may
   replace phase-one results. Ordinary matching failure keeps phase-one bark times.
   If both Depth Pro distance and `acoustic_depth_consistency.enabled` are selected,
   private Depth Pro samples are retained only for the unpadded bark frames and are
   used as a reject-only same-video signature consistency check. Padding frames never
   contribute depth, and missing depth forces that optional check to abstain.
6. Publish bounded public results and delete private gates and intermediate data.

| Audio result | Detection | Public interpretation |
|---|---|---|
| Valid scores with positive Bark/Bow-wow evidence | Padded proposal ranges | Coarse bark intervals; source unknown |
| Valid scores with no positive bark evidence | None | Zero proposals, not proof of silence |
| No audio | None | `missing_audio`, unknown count |
| Empty/unsupported model output or unavailable clock | None | `unavailable`, unknown count |
| Audio exception/timeout | None | Audio failure; rendered video retained when rendering succeeds |
| User cancellation | Stop job | Clean up owned job files |

Failure never silently restores full-clip detection. Public bark events remain
capped at 128; the private gate uses the complete bounded interval list.
Ready gates require a valid source digest, a known positive frame count and at
least one bark interval. Breed compatibility never establishes individual identity.

## Validation and limits

Reviewed source/imports before running eight synthetic suites in the existing
Approach 2 API environment. Result: **110 tests, 108 passed, 2 skipped, zero
failures/errors**, revalidated in 35.423 seconds. The skips require Windows symlink privileges.
The workspace diagnostics check reported no errors.

```powershell
# Run after review, with backend/tools/ffmpeg on PATH and BARK_CONFIG,
# BARK_API_TOKEN and PYTHONPATH removed from the test process environment.
& '.\backend\.venv\Scripts\python.exe' -m unittest backend.tests.test_detection_gate backend.tests.test_track_rendering backend.tests.test_api backend.tests.test_av_api backend.tests.test_av_worker_runtime backend.tests.test_bark_matching backend.tests.test_av_bark_results backend.tests.test_av_playback -v
```

Coverage includes frame selection, original timestamps, rendering boundaries,
strict opt-in settings, malformed/source-mismatched gates, no-bark versus missing
output, matching failures/changed proposals, cancellation, isolated child IPC,
authenticated exports and cleanup. Models are replaced by fixtures. The no-bark
fixture now emits negative scores rather than absent output; the settings test
no longer passes a keyword twice. A playback test now simulates a partial mux
failure instead of assuming newer FFmpeg cannot put FFV1/PCM in MP4. Export
allowlist/integrity checks remain separate from the unavailable symlink test.

Docker was unavailable, so no research evaluation, weight loading, download or
training was performed. This is not an accuracy or latency benchmark. Existing
[broad research test limitations](APPROACH_2_VALIDATION.md) remain separately
documented; the entire suite was not rerun.

The current renderer still encodes constant-rate output and muxes audio from the
upload. Although gate selection uses original presentation spans, physical A/V
alignment and rendered-player synchronization for variable-rate/offset footage
are **not verified**. Test those cases before relying on exact audible overlay
timing; seekable event timestamps refer to the verified original/playback stream.
The default OC-SORT/model stack also needs an actual gated smoke run in isolation.

This mode saves detector forwards outside proposals, but still decodes/encodes
the whole video and currently loads visual models even when no frames are
selected. A second audio pass can offset the speed saving. No speedup is claimed.
Quiet barks that the current audio model misses produce no visual detection.
Accuracy improvements are proposed in [the research recommendations](BARK_DETECTION_RECOMMENDATIONS.md).

The current opt-in research preset can use a broader private dog-activity gate for
detector coverage while retaining strict Bark/Bow-wow intervals for display and
publication. `detect_ranges` may therefore cover more regions than `display_ranges`.
The worker reports both `bark_detection_interval_count` and the strict
`bark_interval_count`; visible boxes outside strict intervals remain unrendered.

Mouth attribution now distributes a 512-crop total budget across events, caps each
event to eight visible candidates and selects at most twelve contiguous large-dog
views per candidate. A face-worker failure marks only that event unavailable.
This prevents dense multi-dog clips from aborting the entire matching stage before
DogFLW runs, but does not validate mouth visibility or barking-dog accuracy.
