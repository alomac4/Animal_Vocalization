# Timestamp navigation and source-attribution status

2026-11-08. Tapping a supported bark timestamp now scrolls to the preview, seeks
and plays. Requests wait for native player readiness/duration; latest tap wins.
Job/source changes, cancellation and unmount dispose pending requests. Existing
colors/styles are unchanged, and processed MP4 download/share remain unchanged.

Single-audio inputs use the local original clip, only when the server verifies
zero container/first-video origins. Rendered VFR/CFR timestamps are not guessed.
Unsupported clocks retain time labels but disable seeking. For multiple audio
tracks, the backend optionally stream-copies an analysis preview containing only
the analyzed track. It independently proves identical native videoPTS, selected
audio clocks/PCM hash and stripped metadata before exposing its authenticated
job-local URL. Stream-copy/resource/proof failures preserve bark results and
processed video while disabling seeking. Preview retention/deletion and file
leases share the existing job lifetime; byte-range playback is authenticated.

The actual pretrained audio/API smoke used a new Zenodo development derivative:
original bark audio first, unrelated880Hz audio markeddefaultsecond. It produced
2intervals3.5–5.0s and8.5–10.0s and a validatedsingle-audio playback file. Actual
API download,401withoutauth,206range, selectedPCM/nativePTS proof and deletion
checks passed. The real mobile parser accepted this payload and its seek queue
applied3.5and8.5seconds to a ready player adapter. The visualrenderer was a
passthrough fixture; no phone/Tailscale/GPU/nativeWindows claim is made.

Tests: root111passed; backend478successful(4optional modelskips); mobile34passed
andtypecheckpassed. OfflineAndroidJS/Hermesexport passed(634modules), notAPK.
Lint remains unconfigured; no dependencies were auto-installed.

## Per-dog timestamps are not implemented by guessing

Global audio events are explicitly labeled Unassigned. Dog rows say Barksource
notidentified, rather than showing duplicatedglobal events or falsezero counts.
The current serving path has no validatedactive-barker producer; temporal
co-occurrence or one visible dog never supplies a sourceID. APItests reject
forged/unproven source metadata. This part of the owner's request remains open.

A new human-verified source-box dataset and a100epoch nondeployed feasibility
head were tested. Validation was3reference matches/5qualifiedframes, insufficient
for activation; only1/6testframes qualified, giving no crediblegeneralization
claim. See [sourcepilot](../active_barker_feasibility/README.md). No model scores
or arbitrarydogIDs are exposed as confirmed sources.

No livePC/server/app/VPN was modified or restarted. Existing deployment steps
remain in `backend/AUDIO_VISUAL_DEMO.md`; currentcode requires the normalowner
app/server update. Native playback still needs an actual device check.
