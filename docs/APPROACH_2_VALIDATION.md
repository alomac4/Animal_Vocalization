# Approach 2 verification and remaining gates

Workspace: `C:\Work\Classes\Animal_Vocalization_Approach2`.
This report distinguishes executable deployment checks from research claims.

## November 17: bark-interval continuation

The opt-in bark-interval mode passed 110 focused synthetic tests: 108 passed,
2 skipped for Windows symlink privileges, zero failures/errors (35.423 s on the
final revalidation).
The prepared private preset passed configuration/path validation. No real-model
gated smoke, phone check, service switch or research evaluation was performed;
Docker was unavailable. See [the exact scope, command and remaining limits](BARK_INTERVAL_MODE.md).
The broad run below is historical and was not rerun by this continuation.

## Passed

- ARM64 release assembly, separate package `com.animalvocalization.bark.approach2`,
  display name BARK! Approach 2, version 1.0.3/code 4, min SDK 24, target SDK 36.
- APK signature checked with Android apksigner: Android Debug personal-test
  certificate, v2 signature valid. Not production/store signing.
- Embedded Hermes/JavaScript bundle present: 1,300,688 bytes.
- TypeScript `tsc --noEmit`; all 36 mobile tests.
- APK size 30,574,935 bytes. SHA-256:
  `e6b6af57847d385c0b487c9822c40a2440698e87840f80f9cfbb625ebf9ad926`.
- API's 9 core tests; matching suite's 12 tests after Windows compatibility fixes.
- All 21 media tests passed within the broad run, including explicit modern
  FFprobe duration regression, timestamp/sample alignment, truncation checks and
  bounded threaded Windows subprocess IO. The skew fixture now checks a positive
  1â€“3 ms accumulated drift rather than one FFmpeg version's packet partition.
- PANNs CPU preflight: actual checkpoint loaded, hash verified, 527 classes,
  FFmpeg and FFprobe available. TF Lite face localizer allocated successfully.
- All four transferred audio/face model hashes match the pinned research values.
  Inventory hashes all 61 local weight files; six are active; the upscaler is optional. Fourteen external
  weight entries, including inactive numeric event/active-barker heads, are listed
  separately without falsely claiming locally verified external hashes.
- Authenticated real-model ephemeral Windows API smoke using actual CUDA
  dog/breed inference, isolated CPU audio and nested isolated TF: 56.937 seconds,
  two visual dogs, two bark intervals, zero individual suggestions. Video/event
  downloads, authentication and deletion cleanup passed. No attribution accuracy
  conclusion follows from this clip. This smoke used 640 visual inputs and did
  not select the neural crop upscaler; it is not the full configured 1536 preset.
  Report: `C:\Work\Classes\Animal_Vocalization_Approach2\docs\approach2-windows-real-model-smoke.json`.
- Separate configured server health and unauthenticated 401 rejection on local
  port 8002. This health endpoint reports visual availability, not proof all
  audio stages succeeded; use preflight and the actual job reports too.
- Approach 1 root and nested mobile repositories remained clean during checks;
  live server configuration/token, existing Tailscale 8443 proxy and Docker work
  volume were not changed. Model copying used a stopped container, not execution.

## Broad regression run: NOT fully green

Command from `C:\Work\Classes\Animal_Vocalization_Approach2`, with local tools on PATH:

```powershell
& 'C:\Work\Classes\Animal_Vocalization_Approach2\backend\.audio-venv\Scripts\python.exe' -m unittest discover -s backend/tests -v
```

Observed **487 tests, 459 passed, 14 skipped, 3 failures, 11 errors** (131.389 s).
This is a useful research portability inventory, not a claim the entire Windows
project is approved. Raw logs are retained:
`C:\Work\Classes\Animal_Vocalization_Approach2\all-backend-tests.err.log` and
`C:\Work\Classes\Animal_Vocalization_Approach2\all-backend-tests.out.log`.

Outstanding categories:

- Two symlink fixture errors: Windows privilege error 1314 prevents those tests
  from constructing links. Rejection is not validated by those fixtures here.
- Nine errors and one CLI-help failure involve research scripts importing the
  POSIX-only `resource` module. These offline pilot/evaluation scripts are not the
  selected mobile serving path; they still need Windows adaptation or Linux runs.
- One playback fixture assumes a codec cannot be stream-copied to MP4; newer
  FFmpeg supports it, so its expected rejection no longer holds. Do not infer
  Android playback support merely from muxer success; phone testing remains needed.
- One default-off separation adapter timing fixture did not raise its expected
  deadline error. Separation has no deployed model and is not activated here;
  its cooperative deadline behavior needs follow-up before any activation.

These broad-test issues were preserved/reported rather than disabled to obtain a
misleading green result. The live configured-path smoke has its own report/logs.

## Important fixes and limits

`C:\Work\Classes\Animal_Vocalization_Approach2\backend\audio_visual\media.py`
now accepts explicit FFprobe `duration` as well as legacy `pkt_duration`. It also
uses Windows birth time for stat/fstat fingerprint comparison, avoiding CPython
3.12 ctime semantic differences while retaining inode/size/mtime and full-content
digest checks. POSIX retains ctime. No nominal-frame-rate guessing was introduced.

The APK is not phone-tested: `adb devices` showed no connected device. No HTTPS
8444 endpoint was activated, and no Tailscale/phone, playback/share/lifecycle,
sustained performance, identity accuracy or commercial licensing validation is
claimed. Model training results in imported reports were not retrained here.

Model acquisition notices and dependency freezes are under
`C:\Work\Classes\Animal_Vocalization_Approach2\docs`.
See `C:\Work\Classes\Animal_Vocalization_Approach2\docs\APPROACH_2_PIPELINE.md`
for startup, exact model/config roles and limitations.
## Full-resolution result and selected demo preset

The actual 1536/960 preset with Real-ESRGAN also produced a ready visual result,
two dog statistics, two bark intervals and three category events on the same clip.
Range requests, JSONL/CSV download and deletion were verified. Visual worker time
was 26.7933 s for a 10.0434 s clip. However, `matching_status` was `unavailable`;
the public result deliberately does not expose internal failure detail. This is
not a successful individual-matching validation. The preserved report is
`C:\Work\Classes\Animal_Vocalization_Approach2\docs\approach2-production-smoke.json`.

The default config was subsequently switched to the already smoke-tested 640/640,
batch-4, no-neural-upscaler demo. The high-resolution config remains separate as
`C:\Work\Classes\Animal_Vocalization_Approach2\backend\server.approach2-highres.local.json`.
Six weights are active in the selected demo; Real-ESRGAN is optional. Final
actual-server validation is recorded in `approach2-demo-smoke.json` beside this
document. The standalone final media suite also passed 21/21 in 29.496 s.

### Final configured server: passed

The selected 640/640 configuration passed the actual localhost:8002 API path in
**62.297 seconds**: CUDA video/breed inference, isolated PANNs and TF children,
two dogs, two bark intervals, `matching_status=experimental_suggestions`, zero
suggested individuals, video byte ranges, JSONL/CSV exports and deletion cleanup.
No jobs remain. The server was left running at 127.0.0.1:8002 (observed PID 7828).
Report: `C:\Work\Classes\Animal_Vocalization_Approach2\docs\approach2-demo-smoke.json`.

That PID and running-state statement records the historical smoke only. During
the final bark-interval continuation, no process was listening on port 8002; no
service was started, stopped or switched. The private bark-interval preset passed
configuration/path validation but still needs a deliberate real-model smoke.

The initial standalone API environment omitted NumPy, which publisher-side
matching validation imports even though inference itself is isolated. Installing
NumPy 1.26.4 in the separate Approach 2 API environment resolved the unavailable
matching status in the final demo check. This requirement is captured in
`C:\Work\Classes\Animal_Vocalization_Approach2\backend\approach2-server.requirements.txt`.
The 12 matching tests also passed directly in the API environment (12.450 s).
All three Approach 2 environments passed `pip check`.

The earlier high-resolution run predates that publisher dependency fix. Its
failure is therefore **not evidence that high-resolution matching itself is
incompatible**; that preset has not been revalidated with the corrected publisher.
It remains separately preserved and unselected. The final demo is the validated
default; the record of the earlier failed check is intentionally retained.
