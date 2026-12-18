# Claude handoff — Approach 2 bark inference

Prepared November 18, 2026 in the separate Approach 2 workspace. This file does
not contain the API token or other live credentials.

## Read before doing anything

1. Read [AGENTS.md](./AGENTS.md) and [WORKSPACE_APPROACH_2.md](./WORKSPACE_APPROACH_2.md).
2. Read the private ignored [START_HERE.local.md](./START_HERE.local.md) locally,
   but never quote, commit or log its token.
3. This is the independent `approach-2` repository at commit `6dc992e`. It is not
   a branch/worktree of Approach 1 and must not be merged as related history.
4. The working tree is intentionally dirty and contains the uncommitted changes
   summarized below. Preserve them. Do not reset, clean, overwrite or import the
   nested Approach 1 mobile repository.
5. Do not install packages, download checkpoints, start/restart services, change
   PowerShell policy, activate experimental configs or modify Tailscale without
   explicit owner approval. Keep unknown/abstention behavior.
6. Important Docker research artifacts remain outside this project. Do not claim
   backup completeness, reproducibility or deployment readiness without reviewing
   the external inventory described in [WORKSPACE_APPROACH_2.md](./WORKSPACE_APPROACH_2.md).

## Current host state

- No process was listening on local port 8002 at final check.
- Direct execution of `backend/start-approach2.ps1` is blocked by the host's
  PowerShell execution policy. No policy was changed.
- Tailscale Serve status could not be read without administrator access. Do not
  assume the prior 8444 route is live.
- Private configs and the local start guide are ignored and untracked.
- The prepared private preset is
  `backend/server.approach2-bark-intervals.local.json`. It was validated without
  printing its token. Compared with the earlier 640/640 demo it changes only:
  `detection_scope=bark_intervals`, one-second padding and 0.5-second gated track
  presence. It retains audio analysis and attribution opt-ins.
- The experimental audio gain/split options described below are **not** enabled
  in the private preset. The live audio config remained byte-identical during A/B.

## What is implemented in the dirty tree

### 1. Audio-first bark-interval visual inference

See [docs/BARK_INTERVAL_MODE.md](./docs/BARK_INTERVAL_MODE.md).

- [backend/detection_gate.py](./backend/detection_gate.py) maps complete source-bound
  bark proposals to original FFprobe presentation spans.
- [backend/jobs.py](./backend/jobs.py), [backend/settings.py](./backend/settings.py),
  [backend/worker.py](./backend/worker.py) and audio application/worker files implement
  a two-phase flow: audio proposals first, GPU detection only in padded ranges,
  drawing only in unpadded bark ranges, then optional matching/publication.
- Failures select no frames; they never silently fall back to full-clip detection.
- Frame-count/source-hash mismatches abstain from boxes and dog claims.
- Public events remain coarse, uncalibrated and source unknown. Breed compatibility
  is not individual identity.

### 2. Real inference benchmark and outputs

Read [docs/INFERENCE_BENCHMARK_20261118.md](./docs/INFERENCE_BENCHMARK_20261118.md).
Machine outputs and processed videos are in the ignored local directory
[backend/runtime/inference-benchmark-20261118-bark-intervals/](./backend/runtime/inference-benchmark-20261118-bark-intervals/).
The reusable harness is
[scripts/benchmark_bark_interval_server.py](./scripts/benchmark_bark_interval_server.py).
It replaces the job runtime with a temporary directory and does not start a live
server or clear existing runtime artifacts.

Measured real-model results:

| Source | Source duration | End-to-end wall | Seconds/source minute | Seconds/frame | Seconds/detected interval |
|---|---:|---:|---:|---:|---:|
| Long tracked test video | 157.6575 s | 116.4404 s | 44.3139 | 0.024643 | 6.4689 (18 intervals) |
| Short bark smoke | 10.0434 s | 58.2430 s | 347.9493 | 0.193498 | 29.1215 (2 intervals) |
| Aggregate | 167.7009 s | 174.6834 s | 62.4982 | 0.034756 | 8.7342 (20 intervals) |

“Per bark” is per merged predicted interval, not per audible vocal pulse. The
short run is cold-start/matching dominated. Do not extrapolate it as steady-state
throughput.

Critical observations:

- Long video: 18 coarse intervals, 1,810/4,725 frames analyzed, 32 final visual
  IDs from 47 candidate tracks, only one linked fragment, zero bark-source
  suggestions. The 32 IDs are not a verified animal count and indicate substantial
  fragmentation in the dense scene.
- Matching was skipped on the long video because the current experimental matcher
  accepts at most 30 seconds/3,600 observations.
- Short video: matching ran, but both events abstained as
  `mouth_ambiguous_or_unsynchronized`; zero suggestions.
- Rendering occurs before matching and currently draws every visible candidate
  during a bark interval. That—not a passed mouth test—is why multiple dogs appear
  to “light up.” A frame inspected around 70 seconds showed all three visible
  candidate boxes under the Bark badge.
- The owner's observed roughly 80% missed-bark rate is currently the strongest
  recall evidence. No reviewed ground-truth bark timestamps have been supplied,
  so repository reports cannot calculate recall yet.

### 3. Default-off quiet/dense-bark experiments

See [docs/EXPERIMENTAL_BARK_RECALL.md](./docs/EXPERIMENTAL_BARK_RECALL.md).

- [backend/audio_visual/audio_preprocessing.py](./backend/audio_visual/audio_preprocessing.py)
  adds a bounded, peak-limited gain view alongside the unchanged waveform.
- [backend/audio_visual/bark_decoding.py](./backend/audio_visual/bark_decoding.py)
  adds threshold hysteresis and score-valley splitting.
- Integration is in [backend/audio_visual/baselines.py](./backend/audio_visual/baselines.py)
  and [backend/audio_visual/bark_results.py](./backend/audio_visual/bark_results.py).
- The real-video A/B harness is
  [scripts/compare_bark_recall_experiment.py](./scripts/compare_bark_recall_experiment.py).

Real long-video A/B:

- Baseline: 18 intervals / 29.0 predicted seconds / 13.531 s wall.
- Experimental: 18 intervals / 22.0 predicted seconds / 10.938 s wall.
- Gain was skipped in all 315 windows (`skipped_no_safe_gain`); no additional
  detections were produced.
- The decoder found one valley split but final interval count stayed 18.
- Experimental timing ran second/warm and is not evidence of a speedup.

Conclusion: keep it disabled. It did not recover additional intervals on this
video. Current audio is downmixed to mono. Next bounded experiments are per-channel
scoring and a frame-level bark activity/onset model. Cocktail-party separation
needs a reviewed checkpoint/license and short-candidate resource limits; separated
slots are never dog identities.

### 4. Visual 130-class to DogSpeak five-family compatibility map

See
[docs/audio_visual_model_review/VISUAL_TO_DOGSPEAK_FAMILIES.md](./docs/audio_visual_model_review/VISUAL_TO_DOGSPEAK_FAMILIES.md).

- Pure validator/resolver:
  [backend/audio_visual/breed_family_mapping.py](./backend/audio_visual/breed_family_mapping.py).
- Versioned 130-class data:
  [configs/visual_to_dogspeak_families.v1.json](./configs/visual_to_dogspeak_families.v1.json).
- Counts: Chihuahua 25, German shepherd 55, Husky 12, Pitbull 27,
  Shiba Inu 11.
- Evidence tiers: four exact, 85 family heuristics, 41 forced fallbacks.
  Fallbacks are withheld by default.
- The mapping is anchored to the reviewed checkpoint hash and normalizes exact
  model spelling/case. It is a compatibility/reporting hint, not taxonomy,
  acoustic similarity, bark-source evidence or identity.
- `public_audio_breed_result()` provides a bounded five-score experimental result,
  but publisher/API integration is not implemented yet.

### 5. Local desktop inference UI

The buildless local UI is in [backend/desktop_ui/](./backend/desktop_ui/) and is
served at `/ui` by [backend/app.py](./backend/app.py). It is local-only; do not
publish it through Sites or a public cloud endpoint.

Implemented behavior:

- session-only bearer token; no token in URLs, source, logs or reports;
- authenticated raw upload, polling and blob-based processed-video playback;
- all public bark intervals displayed as `m:ss.mmm`, with explicit warning that
  display precision is not boundary accuracy;
- click-to-seek; integrity-checked analysis playback for multi-audio jobs;
- processed-video seeking is best-effort for ordinary/VFR sources because the
  renderer outputs constant cadence;
- visible candidate dogs are distinct from suggested barking dogs;
- explicit unknown/abstained states and uncertainty report;
- total `processing_seconds`, per source minute, interval and frame;
- optional audio breed/family fields rendered defensively when a future publisher
  supplies them.

The UI is not yet backed by published audio breed fields. Do not fabricate them
client-side from visual breeds.

## Validation completed

- Bark-interval focused suite: 110 tests, 108 passed, two Windows
  symlink-privilege skips, zero failures (35.423 s).
- Desktop UI + core API + audio-visual API: 42 tests executed, 41 passed and one
  Windows symlink test skipped (21.156 s). JavaScript `node --check` passed.
- Audio preprocessing/decoder/A-B contract + bark result suites: 22/22 passed.
- Breed-family mapping + existing compatibility: 17/17 passed.
- Workspace diagnostics reported no errors in the touched Python files.
- `git -c core.whitespace=cr-at-eol diff --check` passed. The repository tracks
  CRLF in several existing files; use the `cr-at-eol` setting for a meaningful
  whitespace check.
- Non-failing warning: the installed FastAPI TestClient wrapper reports a
  Starlette/httpx deprecation.

Historical broad regression remains intentionally not green and was not rerun:
487 tests, 459 passed, 14 skipped, three failures and 11 errors. Known categories
include Windows symlink privileges, POSIX-only `resource` imports in offline
research scripts, and default-off research fixtures. See
[docs/APPROACH_2_VALIDATION.md](./docs/APPROACH_2_VALIDATION.md); do not disable
those tests merely to report green.

## Recommended next work, in order

1. **Get ground truth.** Ask the owner for the exact test clip/path and reviewed
   bark onset/offset timestamps, including far, dense, simultaneous and offscreen
   barks. Measure per-pulse recall, false alarms/minute and merge/split error.
2. **Improve audio timing/recall.** Evaluate per-channel Cnn6 views first, then a
   reviewed frame-level SED/onset model. Keep a high-recall private visual gate
   separate from stricter public bark events. Do not blindly lower 0.3.
3. **Treat cocktail-party processing as research.** Stereo ICA/spatial clustering
   is only meaningful with distinct channels; beamforming needs microphone geometry.
   Neural separation adds weights/licenses and can create bark-like artifacts.
   Always retain the mixture result and explicit unknown/multiple-source states.
4. **Fix long-clip attribution.** Replace the global 30-second rejection with
   bounded per-event chunks/crop budgets. Add mouth visibility/pose/quality gates,
   compare every dog against competitors and head/camera controls, and keep
   abstention. Track fragmentation must be addressed before source scoring.
5. **Fix rendering semantics.** Current boxes are visible candidates, not barking
   dogs. Prefer neutral candidates and add a distinct post-matching overlay only
   for a validated suggestion. Unknown/offscreen should show no highlighted dog.
6. **Integrate five-family reporting safely.** At `BreedAudio.encode`, sanitize
   the five scores with `public_audio_breed_result()`. Independently validate in
   `validate_matches()` before publishing. Resolve visual dog-statistic breeds
   under a compatibility-specific field. Keep 41 fallbacks off by default.
7. **Browser QA the UI.** Run the server only after owner approval, open `/ui`,
   exercise token connect/upload/result/seek on a real browser and verify phone/VFR
   behavior. Do not weaken PowerShell policy to do this silently.
8. Rerun focused tests and a real-model smoke after each integration. Do not switch
   the private preset or restart production automatically.

## Useful commands (after review)

Configuration-only validation is documented in
[docs/BARK_INTERVAL_MODE.md](./docs/BARK_INTERVAL_MODE.md). Direct `.ps1`
execution is currently policy-blocked; do not bypass it without owner approval.

Focused API/UI tests, with bundled FFmpeg on `PATH` and private environment
overrides removed:

```powershell
& '.\backend\.venv\Scripts\python.exe' -m unittest `
  backend.tests.test_desktop_ui backend.tests.test_api backend.tests.test_av_api -v
```

Audio experiments:

```powershell
& '.\backend\.audio-venv\Scripts\python.exe' -m unittest `
  backend.tests.test_bark_recall_comparison `
  backend.tests.test_av_bark_recall_experiments `
  backend.tests.test_av_bark_results -v
```

Breed mapping:

```powershell
& '.\backend\.audio-venv\Scripts\python.exe' -m unittest `
  backend.tests.test_av_breed_family_mapping `
  backend.tests.test_av_breed_compatibility -v
```

Do not rerun real-model scripts until reviewing their imports/config/output paths.
The benchmark scripts deliberately require a new output path and preserve live
configs. Existing measured outputs should not be overwritten.

## Handoff completion criteria for the next agent

Before claiming improvement, provide an annotated baseline-versus-candidate table
for the owner's problem clip. Before claiming barking-dog detection, report correct
dog, wrong dog, unknown/offscreen and multiple-active outcomes—not just box overlap.
Before activating audio breed/family output, show the exact sanitized API shape and
prove that no breed family can assign an individual or override abstention.
