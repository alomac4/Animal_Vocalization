# BARK! Android app

Version 1.0.2 (Android version code 3) adds **Dog statistics** beneath the result
video: `Dog #1: beagle`, matching the video's dog-ID-only boxes. The server sends
the final breed vote for each tracked/linked identity; the app does not classify
or vote again. Unknown breeds and older servers without statistics are handled
explicitly. Statistics are temporary, not included in the MP4 or retained in a
history. Install the new APK over the same-signed earlier build to keep your
connection settings. Reprocess older videos to remove their burned-in breed text.

React Native + Expo + TypeScript. Warm Companion cream/orange design, original
beagle artwork centered at 154 px, no additional BARK text beside the logo.
One scrolling page: select video, upload, measured processing stages, rendered
result preview, download to an Android folder, share, and analyze another video.
The server runs the trained dog model first and the trained breed detector only
on the resulting dog crops. Video boxes stay from the dog model; unknown final
breeds show `Breed unknown` in statistics, not on the video. Predictions are
not verified facts.
Phone connection/install instructions:
`C:\Work\Classes\Animal_Vocalization\CONNECT_PHONE.md`.

## Development

```powershell
Set-Location 'C:\Work\Classes\Animal_Vocalization\mobile'
npm.cmd install
npm.cmd run typecheck
npm.cmd test
npx.cmd expo start
```

Use Expo Go compatible with this installed Expo SDK, or a native development
build. Development preview needs Metro connectivity; an installed standalone APK
does not need Metro. Never expose Metro publicly with secrets or untrusted access.
The server URL/API token are entered in the app and saved in SecureStore, not
embedded in source. The app accepts HTTPS only. See the backend README for
Tailscale setup. Android account/VPN sign-in cannot be completed from the editor.

## Build a personal-test APK locally

The locally built APK is ready at:
`C:\Work\Classes\Animal_Vocalization\mobile\dist\bark-preview.apk`
(ARM64, minimum Android API 24). Package ID:
`com.animalvocalization.bark`. It contains the app bundle and does not require Metro.
Copy it to the phone and install it as a personal test; no phone was attached for
installation or interactive native checks. Current build verification is saved
beside the APK in `mobile\dist\BUILD_INFO.json`.

```powershell
Set-Location 'C:\Work\Classes\Animal_Vocalization'
& '.\backend\.venv\Scripts\python.exe' '.\mobile\tools\setup_android.py'
powershell.exe -ExecutionPolicy Bypass -File '.\mobile\build-android.ps1'
```

The helper installs Google's command-line SDK into `%LOCALAPPDATA%\Android\Sdk`
and accepts Android SDK license prompts for the requested components. It uses
the existing `C:\Program Files\Java\jdk-23`. The build script targets ARM64,
and creates `C:\Work\AndroidSdk` as a junction to that SDK so native compiler
paths do not contain spaces. It does not duplicate the SDK. The script limits
Gradle parallelism and writes `mobile\dist\bark-preview.apk`. It uses
Expo's generated debug signing for this private test APK. It is **not a
production-signed Play Store release**. Generate a private release signing key
and appropriate production configuration before public distribution.

Alternatively, `npx.cmd eas-cli build --platform android --profile preview`
uses the included APK configuration but requires your Expo account and cloud
build setup. No cloud build/account action has been performed automatically.

## File and result behavior

- System document picker selects one video and copies it to app cache for upload.
- Upload/download run via native file tasks rather than loading video into JS RAM.
- Preview downloads the same processed MP4 into private app cache.
- Result preview is requested automatically on completion; failed downloads have
  a retry button and do not rerun inference.
- Download asks for an Android folder and copies that MP4 using native file I/O.
  Android can restrict selecting the root Downloads folder; choose a subfolder
  or another writable folder. “Share video” is an alternative export action.
- Only user-exported videos remain in the chosen folder. There is no history.
  App-owned result cache is cleared when starting over/on next launch.
- Server copies expire after 30 minutes or on explicit removal/shutdown.
- Keep the app open for the first version. Process recovery after app termination,
  background notifications, automatic reconnection history and resume are not
  implemented. Orphan server jobs expire automatically.

## Validation boundaries

TypeScript/tests and an Android bundle/prebuild can run without an attached phone.
Native picker, folder permission, SecureStore, playback and mobile VPN behavior
must also be checked on the actual device. A successful JS export is not an APK
or proof that all phone interactions work. The server uses both completed best
checkpoints with CUDA inference. This APK's connection check requires the new
crop-only pipeline and both model files; an outdated PC service needs a restart.

Dependency audit output is retained in `backend\runtime\npm-audit.json`.
Safe `npm audit fix` was attempted; do not use `--force` if it proposes downgrading
Expo/React Native to incompatible releases. Review unresolved advisories before
distribution. No database, result history or MCP layer is included.

Current local checks: TypeScript passes, four API/flow logic tests pass, all
21 Expo Doctor checks pass, and Expo reports SDK dependencies compatible.
The audit still reports 23 dependency advisories (8 moderate, 15 high; no critical).
These warnings are not equivalent to a clean security audit; this is a private
development preview, not a production release.

## Bark analysis in the existing result screen

The optional server audio stage can now add a **Bark analysis** summary to the
existing sound-results card. The app keeps the current screen, colors, typography,
video controls, dog statistics and Tailscale connection flow. No native dependency
or navigation change is required. Older servers without bark metadata keep their
existing behavior and receive no additional requests.

The card shows the number of possible bark intervals and up to the first12 time
ranges. These are merged proposal intervals, not a count of individual barks.
Times refer to the original uploaded clip and are approximate. On supported
results, tapping a time scrolls to the existing player and plays the matching
point in the original clip or a validated analysis preview. The processed MP4
can have different timing, so timestamp playback does not guess a conversion. The animal making a sound remains unknown. No raw model score is displayed as a probability.
Missing audio, unavailable analysis and zero proposals have different messages.
Sound-export buttons still share the general animal-sound files, not a separate
complete bark-only list.

The PC must provide the optional `audio_visual.bark_analysis` job metadata with
the reviewed bark adapter enabled. This UI addition does not modify or restart
the PC service, accept credentials, build an APK, or enable server features.
Backend enablement and the existing private HTTPS/Tailscale setup are configured
separately. No model checkpoint or credentials belong in the app bundle.

Sandbox verification on2026-11-07: `npm run typecheck` and all19 logic tests pass.
The tests cover older servers, bounded timelines, malformed metadata, unknown
source, approximate times, missing audio and delayed audio origins. `npm run lint`
was attempted but the project has no lint script, ESLint configuration or ESLint
dependency. Expo57's lint bootstrap would install/configure those automatically;
no dependency changes were made for this display-only addition. Physical-phone
playback and VPN verification remain required for a device demo.

The matching [Expo57 documentation](https://docs.expo.dev/versions/v57.0.0/)
was checked before modifying the existing React Native screen; no Expo API changed.


### Timestamp playback and unassigned sources

Timestamp buttons require an explicit supported server `seek_target`,
`seek_status: available`, and per-event `seek_seconds` equal to its displayed
start time. Single-audio clips use `original_video` and the retained local file.
Multi-audio clips use `analysis_playback` with an exact active-job
`seek_path: /jobs/{job_id}/bark-playback` after server validation. Missing/unsupported seek metadata leaves readable times without
interactive jumps; nonzero or unavailable source origins are not guessed. The
server currently enables this only for supported zero-origin original-video
clocks. Older servers show an update message rather than getting new requests.

The timestamp preview is labeled **Original video** or **Analysis preview** and
provides a **Show processed video** button using the existing button style. Download and Share
continue to export the processed MP4. Player loading keeps the latest tap pending;
metadata and ready events retry it, and loaded duration clamps the seek. Consumed
taps do not replay after rebuffering. New jobs/sources and cleanup discard pending
seeks, and late result downloads cannot replace a newer job's preview.

The global list is **Unassigned bark intervals**. Dog statistics explicitly say
**Bark source not identified** when bark analysis is available. No global bark
list is copied onto each dog, and no per-dog source assignment is invented.
Automatic active-barker matching is a separate missing capability.

The [Expo57 video API](https://docs.expo.dev/versions/v57.0.0/sdk/video/)
provides `currentTime`, `duration`, `play`, `sourceLoad` and `statusChange`;
the [React Native0.86 ScrollView](https://reactnative.dev/docs/0.86/scrollview)
provides the existing screen's `scrollTo` behavior. No dependency, stylesheet or
navigation change was introduced. The analysis preview has only the analyzed
audio track, avoiding ambiguous native audio-track selection. Its server proof
binds the source, video clock and selected audio samples before exposing it.

Sandbox checks for this follow-up: typecheck and34 logic tests passed, including
pending/latest seeks, idempotence, job/source isolation, cancellation, duration
clamping, sanitized player errors, explicit seek-clock contracts, exact preview
routes, authenticated downloads, failed-file cleanup and late completion after
cancellation. Physical phone seeking, playback precision and VPN remain
unverified. This is a tested JS integration, not a new APK or device test.


Analysis previews are downloaded only after tapping a supported time, through
native file tasks carrying the current PC connection's bearer token. The app
accepts only the exact active-job route; it does not send credentials to a
server-supplied external URL. Files remain in the private session cache and use
unique attempt filenames so late completion of a cancelled request cannot delete
a newer preview. Failed/aborted partial files are removed. New jobs and cleanup
cancel loading; repeated taps during one download keep only the latest time.
A cached successful preview is reused for later taps in the same job. The
existing Download video and Share video actions still use the processed MP4.
The API's source/selected-audio validation is documented in
`backend/BARK_ANALYSIS_API.md`; a successful JS check does not establish phone
codec support or physical lip synchronization.
