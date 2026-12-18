# BARK! Approach 2

## Bark-only detection follow-up

The new opt-in mode detects around audio bark intervals and draws boxes only
during them. Its separate private preset is prepared and configuration-validated;
the running server has not been switched. See [mode, startup and validation](docs/BARK_INTERVAL_MODE.md)
and [recommendations for quieter/dense barks and the barking dog](docs/BARK_DETECTION_RECOMMENDATIONS.md).
The default launcher command below still selects the earlier full-clip preset.

## Desktop inference workbench

After deliberately starting the reviewed server, open `http://127.0.0.1:8002/ui`
on this PC and enter the private token from `START_HERE.local.md`. The buildless
workbench supports server/model readiness checks, local source preview, authenticated
inference, cancellation, processed-video review, bark/depth evidence, timing reports,
JSONL/CSV/report downloads, explicit result deletion and an in-memory run comparison
table. See [desktop workbench behavior and safety](docs/DESKTOP_INFERENCE_WORKBENCH.md).
Opening this tracked guide does not start or switch the server.

## APK

`C:\Work\Classes\Animal_Vocalization_Approach2\mobile\dist\bark-approach2.apk`

ARM64, Android 7+, version 1.0.3/code 4, debug/personal-test signing.
Distinct app ID: `com.animalvocalization.bark.approach2`; installs beside Approach 1.
No device was connected for phone testing. Models run on the PC, not in the APK.

## Server

Run in PowerShell and keep the window open:

```powershell
& 'C:\Work\Classes\Animal_Vocalization_Approach2\backend\start-approach2.ps1'
```

Uses localhost:8002. A validation instance may already be running; the launcher
refuses an occupied port. Use the separate Approach 2 token from
`C:\Work\Classes\Animal_Vocalization_Approach2\backend\server.approach2.local.json`.

For a copy-ready token and connection details, open the private local Start Here file:
`C:\Work\Classes\Animal_Vocalization_Approach2\START_HERE.local.md`.
That file is ignored by Git; keep it private. Do not paste the token into this
tracked guide.

For phone access, with Tailscale connected on both devices, run separately:

```powershell
& 'C:\Program Files\Tailscale\tailscale.exe' serve --https=8444 http://127.0.0.1:8002
```

Paste Tailscale's printed HTTPS URL (port 8444) and the Approach 2 token into
**BARK! Approach 2**. The existing Approach 1 HTTPS port 8443 remains unchanged.
On November 17, 2026, a separate foreground-mode Serve session on port 8444
was started and authenticated HTTPS health was verified from this PC. This
session is not configured to survive reboot; actual phone access remains
untested. The exact app HTTPS address is in the private local Start Here file
above. Do not enter the localhost HTTP address in the app; it requires HTTPS.

## Documentation

- Pipeline, functionality, setup and limitations:
  `C:\Work\Classes\Animal_Vocalization_Approach2\docs\APPROACH_2_PIPELINE.md`
- All 61 local weight files, SHA-256/size/path, six active weights and optional/
  Docker-only research weights:
  `C:\Work\Classes\Animal_Vocalization_Approach2\docs\APPROACH_2_MODEL_WEIGHTS.md`
  and `C:\Work\Classes\Animal_Vocalization_Approach2\docs\APPROACH_2_MODEL_WEIGHTS.json`
- Verification and known failed/skipped broad research tests:
  `C:\Work\Classes\Animal_Vocalization_Approach2\docs\APPROACH_2_VALIDATION.md`

The default is the tested 640-input matching demo, with neural upscaling disabled.
The high-resolution upscaled preset is preserved separately; its individual
matching was unavailable on the smoke clip even though video/events succeeded.
Matching is experimental, often abstains, and is not verified dog identity.
Noncommercial model/data restrictions apply. Approach 1 and Docker artifacts were
preserved; do not delete the Docker work volume.
