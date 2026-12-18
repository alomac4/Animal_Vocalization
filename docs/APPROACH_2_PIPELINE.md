# Approach 2: Windows APK, server, models and pipeline

## Scope and quick start

November 17 update: [bark-interval mode](BARK_INTERVAL_MODE.md) adds opt-in
audio-first frame selection and a separately prepared private preset. It has
synthetic regression coverage but is not active on the running server. The
full-clip pipeline and default startup below describe the earlier preset.
See [research recommendations](BARK_DETECTION_RECOMMENDATIONS.md) for accuracy work.

Workspace: `C:\Work\Classes\Animal_Vocalization_Approach2`.
Approach 1 remains at `C:\Work\Classes\Animal_Vocalization`; its APK, configuration
and credentials are not overwritten. The histories are independent.

Install `C:\Work\Classes\Animal_Vocalization_Approach2\mobile\dist\bark-approach2.apk`
on an ARM64 Android 7.0+ device. This is **BARK! Approach 2**, application ID
`com.animalvocalization.bark.approach2`, version 1.0.3/code 4. It can coexist with
Approach 1. It is a debug-signed personal-test release build, not a store release.
No token or model weights are embedded in the APK. All inference runs on the PC.

### Start the PC server

In a PowerShell window:

```powershell
& 'C:\Work\Classes\Animal_Vocalization_Approach2\backend\start-approach2.ps1'
```

The launcher binds **127.0.0.1:8002**, one worker, no reload. Keep the window open;
Ctrl+C stops that instance. If the port is occupied, it refuses to stop anything.
Configuration-only verification:

```powershell
& 'C:\Work\Classes\Animal_Vocalization_Approach2\backend\start-approach2.ps1' -CheckOnly
```

An Approach 2 instance was started during this task for verification. If it is
still running, do not start a duplicate. Inspect with:

```powershell
Get-NetTCPConnection -LocalPort 8002 -State Listen | Select-Object OwningProcess
```

### Connect the phone securely

The app requires HTTPS; do not enable cleartext HTTP. Connect PC and phone to the
same private Tailscale network. The existing Approach 1 HTTPS port **8443 is left
unchanged**. In a second PowerShell window, explicitly start a separate foreground
Serve endpoint (not enabled automatically by this task):

```powershell
& 'C:\Program Files\Tailscale\tailscale.exe' serve --https=8444 http://127.0.0.1:8002
```

Use the HTTPS URL printed by Tailscale, including `:8444`, in the Approach 2 app's
connection settings. Keep that terminal open too. Do not use Funnel, reset all
Serve configuration, or redirect the existing 8443 endpoint. Availability depends
on the tailnet's Serve/HTTPS permissions. Tailscale/phone access was not tested.

Copy the **new Approach 2 token**, privately, from:
`C:\Work\Classes\Animal_Vocalization_Approach2\backend\server.approach2.local.json`.
Its `token` property is different from Approach 1's. Do not publish the file or
paste the token into source control. App settings are isolated by package ID.

An authenticated local check without printing the secret:

```powershell
$c = Get-Content 'C:\Work\Classes\Animal_Vocalization_Approach2\backend\server.approach2.local.json' -Raw | ConvertFrom-Json
Invoke-RestMethod 'http://127.0.0.1:8002/health' -Headers @{Authorization="Bearer $($c.token)"}
```

## Runtime separation and installed dependencies

| Responsibility | Interpreter |
|---|---|
| Approach 2 FastAPI/Uvicorn | `C:\Work\Classes\Animal_Vocalization_Approach2\backend\.venv\Scripts\python.exe` |
| CPU PANNs, signatures, NumPy/SciPy/OpenCV | `C:\Work\Classes\Animal_Vocalization_Approach2\backend\.audio-venv\Scripts\python.exe` |
| CPU DogFLW TensorFlow Lite only | `C:\Work\Classes\Animal_Vocalization_Approach2\backend\.tf-venv\Scripts\python.exe` |
| Existing CUDA visual runtime, reused read-only | `C:\Work\Classes\Animal_Vocalization\.venv\Scripts\python.exe` |

The visual interpreter is a deliberate remaining dependency on the existing PC
toolchain, not a copied live server. No packages were installed into it. It has
Torch 2.7.1+cu128, torchvision 0.22.1+cu128, Ultralytics 8.4.173 and CUDA support.
Keep that environment until an independently reproduced visual environment is
available. The server code, weights, token, jobs and audio environments are all
selected from Approach 2. Both approaches contend for the same GPU if run together.

Audio uses Torch 2.7.1+cpu, NumPy 1.26.4, SciPy 1.16.3, librosa 0.11.0,
torchlibrosa 0.1.0, Pillow 11.3.0 and OpenCV-headless 4.11.0.86. TensorFlow 2.20.0
and NumPy 1.26.4 are installed separately. TensorFlow Lite loaded and executed the
DogFLW pair in the real smoke; its interpreter emits an upstream deprecation warning.
The API dependencies (including NumPy for publisher-side matching validation) are in
`C:\Work\Classes\Animal_Vocalization_Approach2\backend\approach2-server.requirements.txt`;
audio dependencies are in
`C:\Work\Classes\Animal_Vocalization_Approach2\backend\audio-visual.windows.requirements.txt`.
Observed dependency snapshots are alongside this guide as `approach2-*.freeze.txt`.

FFmpeg/FFprobe 9.0.2 are local under
`C:\Work\Classes\Animal_Vocalization_Approach2\backend\tools\ffmpeg`.
The publisher's GitHub release asset SHA-256 was verified before extraction;
`acquisition.json` there records URL, archive digest and executable digests.
The launcher adds this directory only to its process PATH. No runtime download is
needed. GPL notice is retained with these binaries; review redistribution terms.

## Configuration and operating limits

Private server config:
`C:\Work\Classes\Animal_Vocalization_Approach2\backend\server.approach2.local.json`.
Private audio config:
`C:\Work\Classes\Animal_Vocalization_Approach2\backend\audio-visual.approach2.local.json`.
Both are Git-ignored. Do not run the imported `configure.py` to overwrite them.

Both `audio_visual_enabled` and `bark_attribution_enabled` are explicitly true in
the separate config. Baseline code defaults remain off. The audio worker and TF
child use explicit interpreter paths, CPU execution and bounded local IPC.

Limits: 250 MiB upload, 300-second visual clip limit, 2 reserved jobs but one
processing executor, 1,200-second processing-stage timeout, 1,800-second finished
job retention. The experimental matching stage only supports **30 seconds**, at
most 512 mouth crops / 256 MiB temporary crop pixels and bounded complete event
lists (128 matching events). Use short clips first. Over-budget matching abstains;
the original visual result and bark proposals can remain available. Restarting
the server loses the in-memory registry. Closing/deleting a job removes its media.

### Selected demo versus high-resolution preset

`C:\Work\Classes\Animal_Vocalization_Approach2\backend\server.approach2.local.json`
selects the 640/640 demo with detector batch 4, breed batch 4, no neural upscaler.
This matches the successful real-model matching smoke. The original 1536/960
upscaled preset is preserved privately at
`C:\Work\Classes\Animal_Vocalization_Approach2\backend\server.approach2-highres.local.json`.
Its video/breed/event path passed, but matching was unavailable on the same clip;
that run preceded a missing NumPy publisher-dependency fix and has not been
retested after the fix. It is not the validated matching-demo preset. To deliberately select it later,
stop the Approach 2 server and pass that absolute path to the launcher's
`-ConfigPath` parameter. Both presets share only the Approach 2 token, not Approach 1's.

## End-to-end pipeline

1. **Phone upload.** Select a video from the system picker, preview it, and send
   raw bytes over authenticated HTTPS. URL/token are saved using SecureStore.
   No camera/audio capture, on-phone ML, cloud model or background training runs.
2. **Private job intake.** FastAPI checks Bearer authentication, MIME, byte and
   capacity limits; assigns a random job ID; hashes the uploaded source. Only
   self-contained allowed media formats are accepted; no playlist URLs are fetched.
3. **GPU visual pass.** Fine-tuned dog detector proposes full-frame dog boxes at
   input size 640 in the selected demo; crop breed size is also 640. The preserved
   high-resolution preset uses 1536/960 and Real-ESRGAN (up to 4x). The selected
   matching demo disables neural upscaling, retaining ordinary crop interpolation. The breed model never
   substitutes its boxes for the full-frame dog's location.
4. **Tracking and consensus.** Confirmed OC-SORT/Kalman tracks require three hits;
   confidence gates are 0.25 detection / 0.5 high / 0.6 new track. Conservative
   motion/color linking and appearance-gallery reconnection produce final display
   IDs. Clip-majority known breed votes yield statistics; unknown stays unknown.
   These IDs are not established cross-video animal identities.
5. **Render pass.** Re-decode/render an H.264 video using final dog IDs and return
   dog/breed statistics. Distance is **disabled** in this deployment. A private,
   source-hash-bound observation sidecar preserves raw tracklets, final display
   IDs and original frame indices for the matching stage; it is not public export.
6. **Canonical audio/clocks.** FFprobe reads actual stream PTS, frame durations,
   sample counts, offsets/discontinuities. FFmpeg decodes original PCM and a
   32-kHz model view. Nominal FPS is not substituted for missing clocks. Physical
   microphone/video alignment remains unverified. The Windows stat/fstat and
   modern FFprobe duration compatibility fixes preserve these explicit checks.
7. **PANNs proposals.** Frozen Cnn6 scores 527 AudioSet labels using 1-second
   windows / 0.5-second hop. Selected dog/cat/bird categories use 0.3 proposal
   thresholds. Bark-specific intervals come from the Bark class, not every dog
   sound. These are coarse, uncalibrated proposals, not exact annotated boundaries.
8. **Mouth evidence.** Reuse actual original dog crops and visual ID mapping;
   sample roughly 20 Hz around bark intervals. DogFLW localizes a face and predicts
   46 landmarks. Lip separation at documented indices 38/41 is normalized with
   nonmouth geometry. Motion is compared with source-clock audio RMS at fixed zero
   lag and against head motion, shuffle and +/-0.5-second controls. No best lag is
   fitted. Predicted landmarks do not prove mouth visibility or causal barking.
9. **Acoustic signature.** A frozen five-breed DogSpeak CNN processes a centered,
   padded two-second 16-kHz log-mel view. Its normalized 256-dimensional features
   are exploratory acoustic descriptors, not a trained dog-ID encoder. The class
   order is chihuahua, German shepherd, husky, pitbull, shiba inu.
10. **Two-pass hypotheses.** Only sufficient mouth-motion hypotheses seed a
    provisional within-job feature bank. Exact waveform hashes and nonoverlapping
    source-sample contexts prevent repeated views from counting as new anchors.
    At least two anchors are required for the frozen signature fallback. Fallback
    also needs actual visible tracks and supported nonexact breed compatibility.
    Signature matches cannot update their own bank. Conflicts/ambiguity abstain.
11. **Publish and cleanup.** Publisher rechecks source hash, clocks, visual run/ID
    bindings and allowed fields. Phone displays experimental bark times, optional
    suggestions, unknown source status, playback jumps when a verified playback
    file exists, processed video, and shareable JSONL/CSV events. Optional audio
    failure must not discard the rendered video. Temporary profiles/crops/sidecars
    are cleaned; there is no automatic persistent identity enrollment.

### Untuned matching gates

Mouth score >=0.65, control margin >=0.15, candidate margin >=0.10, coverage >=0.5,
at least 6 motion pairs; signature cosine >=0.98, competitor margin >=0.02, at
least 2 anchors; breed compatibility >=0.5, supported pair mass >=0.2, at least
3 visible frames for fallback. These are explicit demo gates, **not calibrated
probabilities or proven identity thresholds**. The breed family table's 0.65
relationships are hand-curated priors, not learned acoustic similarity.

## Weights and artifact completeness

The complete machine-readable inventories are:

- `C:\Work\Classes\Animal_Vocalization_Approach2\docs\APPROACH_2_MODEL_WEIGHTS.json`:
  every local model-weight file discovered outside dependency/generated folders,
  with absolute path, bytes and SHA-256; active/optional roles; referenced configs;
  and Docker-only model entries with sizes and explicitly unverified local hashes.
- `C:\Work\Classes\Animal_Vocalization_Approach2\docs\APPROACH_2_MODEL_WEIGHTS.md`:
  readable inventory and per-weight digests.

The selected 640-input matching demo uses **six** weights. A seventh weight is retained for the optional high-resolution preset:

| Weight | Role | Availability / scope |
|---|---|---|
| `dog-openimages-aug-best.pt` | Fine-tuned visual dog detector | Local; active CUDA |
| `breed-full-best.pt` | Crop breed detector | Local; active CUDA |
| `realesr-general-x4v3.pth` | Real-ESRGAN crop enhancement | Local; optional high-resolution preset only |
| `Cnn6.pth` | Frozen PANNs 527-class audio model | Copied from preserved Docker delivery; active CPU |
| `dogspeak-full-best.pt` | Full-data five-breed CNN + exploratory signature | Copied/hash-verified; active CPU |
| `dog_face_localizer.tflite` | DogFLW face box | Copied/hash-verified; isolated TF CPU |
| `dog_face_landmarks_full.tflite` | DogFLW 46-point landmarks | Copied/hash-verified; isolated TF CPU |

Visual weights are under
`C:\Work\Classes\Animal_Vocalization_Approach2\backend\assets`;
audio weights under
`C:\Work\Classes\Animal_Vocalization_Approach2\backend\assets\audio`;
DogFLW under that audio folder's `dogflw` subdirectory. The APK contains none of them.
`baseline-yolo12s.pt` and `depth_pro.pt` are local but not selected; depth's ~1.9 GB
checkpoint must not be mistaken for an active feature. Other original base and
experiment checkpoints are inventoried, not automatically loaded.

Research alternatives include PANNs Cnn14 DecisionLevelMax, YAMNet,
MobileNetV3-small pooled visual descriptors, earlier DogSpeak pilot weights and
numeric event-head and active-barker heads (`weights.npz`, `head.npz`) recorded in
the external inventory. Those heads are not selected by this serving pipeline.
Their Docker paths are not
valid Windows deployment paths. The six active files and optional upscaler are now local, but **all
Docker training datasets, arrays, environments and artifacts have not been backed
up or reproduced**. Preserve the work volume. No model was retrained here.

### Licensing, provenance and scientific limitations

Notices copied beside this guide:
`C:\Work\Classes\Animal_Vocalization_Approach2\docs\model_notices`.
PANNs source is MIT; its acquisition report records checkpoint CC BY 4.0. DogFLW
weights are CC BY-NC 4.0 (Hugo Cornellier / DogFLW attribution). DogSpeak's recorded
dataset license is CC BY-NC-SA 4.0; treat the trained research checkpoint as
noncommercial and retain the report/attribution. Do not assume source-code
licenses license datasets or every checkpoint. Visual detector/breed dataset,
Ultralytics, upscaler and depth redistribution terms need their own review before
commercial use or shipping weights. No commercial deployment approval is claimed.

The imported DogSpeak report records 76,942 retained clips, 100 epochs, test
accuracy **48.968%**, macro-F1 **0.47458**, best epoch 93. These are Docker-reported
results, not independently retrained metrics. It used dog-disjoint splits, but
source/session grouping was unavailable and expanded test clips overlap earlier
pilot inspection. It is not a blinded identity benchmark, size model, or evidence
that barking identifies an individual. Unknown/offscreen and overlapping sources
remain unresolved.

## Functionality versus research scaffolding

Available in this APK/server: picker/upload/progress/cancel; video playback/sharing;
dog IDs and breed statistics; authenticated expiring jobs; experimental category
event JSONL/CSV; bark timestamps and playback navigation; opt-in within-video
mouth/signature/breed hypotheses. These remain research outputs even when ready.

Not a deployed capability: persistent household identity, automatic trusted
profiles, verified mouth visibility, calibrated attribution, audio separation,
animal vocalization translation, size prediction, or on-device/offline ML. Profile
ledgers, retrieval/backtracking, CVAT annotation, synchrony evaluation, event-head,
visual embeddings and separation contracts in the source tree are research tools;
the default server does not activate them. Separation currently has no separator
model implementation or weights. YAMNet/Cnn14/MobileNet alternatives are not loaded
by the selected matching configuration. Distance remains off.

## Build and verification

Build launcher:
`C:\Work\Classes\Animal_Vocalization_Approach2\mobile\build-approach2.ps1`.
It uses `C:\Program Files\Java\jdk-23`, `C:\Work\AndroidSdk`, local Expo, typecheck,
mobile tests, Android prebuild and Gradle ARM64 release assembly. The existing
Approach 1 node_modules were copied, not linked; package-lock hashes were identical.
No npm install/lifecycle scripts from the imported project were run. Rebuilding
requires these installed dependencies and the Android toolchain/cache. Native
prebuild is generated/ignored, so the app identity lives in app.json.

APK digest, embedded bundle size, ABI and build details:
`C:\Work\Classes\Animal_Vocalization_Approach2\mobile\dist\BUILD_INFO.json`.
Build logs:
`C:\Work\Classes\Animal_Vocalization_Approach2\apk-build.out.log` and
`C:\Work\Classes\Animal_Vocalization_Approach2\apk-build.err.log`.
See `C:\Work\Classes\Animal_Vocalization_Approach2\docs\APPROACH_2_VALIDATION.md`
for exact test coverage and caveats. No connected Android device was available;
installation, video seeking/sharing, Tailscale and phone lifecycle still need
on-device validation. An inference smoke is not an accuracy evaluation.
