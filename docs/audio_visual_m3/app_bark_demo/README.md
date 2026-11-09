# Bark analysis in the existing app

2026-11-07. Existing results card now shows a count and bounded list of possible
bark intervals, using current styles and colors. Video, dog statistics, upload/
polling, saved connection/token, Tailscale URL and exports remain in the same flow.
This is audio event detection, not identified barking dogs. No lip/face model is
activated in serving. No new app dependencies, navigation, assets or design.

Backend uses the existing optional audio feature, with a separately configured
CPU audio interpreter for the Windows API environment. Raw scores/intermediates
remain private; bounded uncalibrated bark proposals appear in authenticated
job status. Generic Dog/growl/howl/yip evidence alone cannot create a bark.
Missing audio, unavailable analysis, zero candidates and truncated lists remain
distinct. Source is unknown and timestamps are approximate original-clip times.
Older servers/audio-disabled jobs preserve their existing behavior.

## Actual verification

The real pretrained Cnn6 model executed in the isolated audio subprocess through
FastAPI upload/poll/result/export/delete on the10second Zenodo P03 development
excerpt. It returned2merged candidate intervals:3.5–5.0s and8.5–10.0s. This
includes model loading/IPC and completed in3.539s in this single CPU run.
The visual renderer was explicitly a passthrough fixture; no GPU/render/phone
claim follows. Actual upload source hash, implementation snapshot and cleanup/
auth checks are recorded in `smoke-report.json`; `app-job.json` is a completed
public payload snapshot, not a live server job. It contains no bearer credential.
The actual TypeScript mobile parser accepted that payload and formatted both
time ranges. All job artifacts were removed by the API cleanup checks.

- Root:99tests passed, `/tmp/bark-app-final-root-tests.log`.
- Backend:464tests successful,4optionalmodelskips, `/tmp/bark-app-final-backend-tests.log`.
- Mobile: typecheck and19tests passed.
- Offline Android JavaScript/Hermes export passed(632modules); no native APK,
  cloud build or publication.
- StyleSheet and color definitions match the pre-change commit exactly; hashes
  in `app-verification.json`. No device screenshot/render comparison is claimed.
- Lint was attempted but this project has no lint script/config/dependency.
  Automatic installation/configuration was not performed.
- Native Windows pipe behavior, phone and Tailscale remain unverified here.
  The Windows branch has portable helper tests and a mocked taskkill check.

No new tuning or integration test used the owner's `test_video` benchmark.
Historical exploratory results on that video remain recorded separately;
current app integration uses Zenodo footage.

## Reproduce and activate

```sh
/opt/venv/bin/python scripts/smoke_bark_app.py \
  --source /path/to/short-development-video.mp4 \
  --audio-config /path/to/reviewed-local-panns-config.json \
  --audio-python /path/to/isolated-audio-python \
  --output /path/to/new-smoke-report-directory
```

[Owner PC handoff](../../../backend/AUDIO_VISUAL_DEMO.md) provides an isolated
runtime preflight, explicit audio config and the three additive server settings.
The existing PC server, its credentials/environment, installed app, Tailscale
configuration and serving/training jobs have not been changed or restarted.
The code and bundle are ready for the normal owner-device update workflow;
live demo acceptance still requires loading the updated app/server and testing
the phone's real upload and playback.

Multi-audio inputs are inspected only for the selected first video/audio streams.
A synthetic12-track regression verifies identical selected PCM/native videoPTS
without inspecting the owner's benchmark. All probes share the original16MiB/
30second limits. This avoids multiplying decode/output by unused audio tracks.
