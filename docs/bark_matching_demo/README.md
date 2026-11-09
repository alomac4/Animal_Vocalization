# Experimental within-video bark matching demo — 2026-11-09

The owner requested an updated demo server and Android app that attempt individual
bark matching using mouth evidence, bark signatures and nonexact breed support.
The source implementation is complete and tested in the Docker workspace. It is
**not deployed to the Windows/Tailscale server**, and **no native APK has been
built**. The owner subsequently approved downloading local build tools and SDK
terms. JDK21.0.13+9 and Gradle9.3.1 are now installed and SHA-256 verified. Android
SDK/NDK and dependency acquisition remain blocked by the network proxy's403
responses. The actual native build attempt fails at required Gradle plugin
resolution; it has not compiled the app. This supersedes the earlier missing-Java
and approval gate. No further approval is pending for the same tooling.

Generated Android native source and an Android JavaScript/Hermes export are
available; neither is an installable APK. No live Windows config, service, launch
script, credentials or phone was accessed or changed. Completion requires network
access to SDK/Maven/plugin repositories, or an owner build with the existing
Windows toolchain after reviewing the source patch. Details and exact logs are in
[Android acquisition/build status](android_build/download-status.json).

## What actually exists

Mouth landmark extraction already existed; verified mouth visibility and causal
barking confirmation did not. This change connects existing DogFLW predictions to
an explicit experimental heuristic. The five-breed DogSpeak CNN is the completed
full-data checkpoint (test accuracy 48.968%); its 256-dimensional penultimate
features are an exploratory signature, not a trained or validated dog-ID encoder.
No new model training or threshold tuning against the owner benchmark occurred.

The opt-in pipeline:

1. Reuse the actual detector/tracker and final display-ID mapping. Keep raw
   tracklets, final display IDs, source SHA-256 and original decoded frame indices
   separate in a bounded private sidecar. Do not rerun the detector or infer mouths
   from a full-body box. The default visual path remains unchanged.
2. Reuse pretrained Bark proposals. Decode original frames and PCM, retain real
   PTS/sample clocks, and sample original crops at a fixed roughly 20 Hz cadence.
   The demo matching stage currently supports at most 30 seconds, 512 mouth crops,
   256 MiB temporary crop pixels and complete, untruncated bark proposal lists.
   Exceeding that budget leaves existing bark/video results available.
3. Run the existing isolated CPU DogFLW model on original crops. Measure changes
   in the documented 38/41 predicted lip separation normalized by nonmouth geometry.
   Correlate with source-clock audio RMS at fixed zero container lag, with
   head-motion, shuffled and +/-0.5-second audio controls. No winning lag is fitted.
   Visibility/physical alignment remain unverified; a landmark prediction is not
   confirmation that the mouth is visible or producing a bark.
4. The first pass can emit a **mouth-motion hypothesis** only with sufficient
   measured motion pairs/coverage, score/control advantage and candidate margin.
   These are explicit **untuned demo gates**, not calibrated thresholds or proof.
   Missing evidence, ambiguity and mouth/signature conflicts abstain.
5. Only first-pass mouth hypotheses seed a **provisional within-job feature bank**.
   Exact waveform hash and nonoverlapping original-sample context checks prevent
   those repeated views from counting as separate anchors. Two anchors are the
   minimum for fallback; their source count/cleanliness/independence remain
   unverified, so they are never promoted to trusted profiles. The second pass
   uses the frozen bank: signature matches cannot seed, update or recursively
   reinforce it. No persistent or cross-video memory is created.
6. When mouth measurements are unavailable, fallback additionally requires a
   currently observed visual dog, sufficient observations, a high raw signature
   cosine/margin, and supported audio/visual breed compatibility. Breed alone,
   the sole visible dog, same-breed identity, off-screen guesses and forced animal
   counts cannot create a match. Competing profile signatures cause abstention.

`configs/audio_visual.breed_family_demo.json` is a versioned **unvalidated curated
prior**. Exact labels score 1; listed related family pairs score 0.65; supported
cross-family pairs score 0. Unknown, mixed and unmapped labels retain unresolved
coverage. These numbers/groupings are design choices, not acoustic measurements,
size recognition, genetic distance or calibrated identity probabilities. Coarse
Husky and Siberian husky are distinct nodes with family support, not aliases.
Softmax outputs are used only as uncalibrated evidence weights; final visual vote
labels are supporting metadata, not calibrated visual posteriors. Incomplete
coverage and the five-breed audio vocabulary remain important limitations.

Global `source_status` stays `unknown` and identity/enrollment contracts are not
weakened. A separate bounded `attribution` field contains **suggested** dog IDs
and methods. The publisher independently validates source/run/sidecar hashes,
original clocks, current visibility and rendered dog-statistics mappings. Invalid
optional matches drop back to unassigned without discarding bark/video results.
Only one suggestion is permitted per interval; this does not resolve overlapping
same-species sources. The app shows per-dog **possible** bark times and the method,
plus unassigned intervals and unchanged source-clock playback controls. No score
is displayed as a confidence percentage. Legacy servers remain supported.

All banks, crops and private visual sidecars stay within the existing job/TTL.
Only approved summaries/exports persist until deletion/expiration. Model failure,
cancellation and cleanup retain existing processed-video behavior. TF pipe reads
now use a bounded thread/queue rather than Unix-only `select`, enabling the
existing Windows deployment path without claiming Windows execution was tested.
Child environments exclude API/cloud variables and cancellation is checked while
waiting on the TF worker. Existing OS process-tree shutdown still bounds nested
children in isolated mode.

## Actual verification

- 12 focused policy/namespace/API tests pass, including opt-in publication,
  forged-ID rejection, global source abstention, independence checks, signature
  feedback prevention, same-family nonexact support and retention cleanup.
- Root suite: 118 pass. Backend suite: 497 tests successful, 4 optional skips.
- Mobile: 36 pass; typecheck passes. Android offline Hermes export passes.
- Expo 57 native project generation succeeds with `--no-install`.
- The first native attempt stopped at missing Java. After approved bootstrap,
  JDK21.0.13+9 and Gradle9.3.1 execute, but `assembleRelease` fails required plugin
  resolution because artifact repositories are blocked. SDK/NDK are not installed;
  native APK not produced.
- `npm run lint` was attempted and fails because no lint script is configured;
  no linter package was automatically installed.
- Frozen serving/frontend embedding versus the training feature cache cosine:
  0.9999999404. This proves preprocessing/weight plumbing, not identity accuracy.

A real 10-second, 300-frame Zenodo development excerpt (SHA-256
`ef357f2ce8ead5f02cd24722bb90a861bc99b37029c4afb56f19580241849fda`)
ran through the **real CUDA detector/crop-breed worker**, real PANNs model,
full-data DogSpeak model, isolated TF landmarks and authenticated API. Final
tracker output had one display dog and two Bark proposals, 3.5–5.0 and 8.5–10.0s.
Both stayed **unassigned** because mouth synchrony gates failed. No owner benchmark
was used. This is successful execution and abstention, **not successful vocalizer
recognition**, mouth visibility validation or measured attribution accuracy.

The inline-diagnostic run took 19.036s. A separate production-path smoke using
isolated audio plus nested isolated TF children took **16.301s**. These single
startup-inclusive API runs are not sustained FPS measurements. Both verified
API authentication, processed video/export availability and deletion/retention
cleanup. No phone/Tailscale/Windows result is claimed. See retained reports.

## Reviewed activation on the owner's PC

Review/apply source changes before editing host files. Do not run exported host
scripts automatically. Preserve the current server token, URLs, TLS/Tailscale
settings, job limits and existing visual checkpoint paths. No `configure.py` run
is needed.

1. Put the supplied full-data `dogspeak-full-best.pt`, existing PANNs Cnn6 and
   licensed DogFLW pair in explicit local model folders. Keep their attribution
   notices and noncommercial research scope. The full model SHA-256 is
   `bf5634a94f9f6ca6707cdae608e2a2f4627f32de464b4dcb0c96669d0d9a3fff`.
2. Copy/adapt `backend/audio-visual.matching.example.json`. Replace model, family
   table and existing isolated TF interpreter placeholders; retain checkpoint
   hashes. Use the existing isolated CPU audio interpreter with Torch 2.7.1,
   NumPy/SciPy/Pillow/OpenCV/torchlibrosa available. TF remains separate.
3. Merge only these opt-in fields into the reviewed server configuration:

   ```json
   {
     "audio_visual_enabled": true,
     "bark_attribution_enabled": true,
     "audio_visual_config": "C:/YOUR_CONFIG/audio-visual.matching.json",
     "audio_visual_python": "C:/YOUR_ISOLATED_AUDIO_ENV/Scripts/python.exe"
   }
   ```

   Both flags are required for this demo. Defaults remain off. Keep the current
   detector/tracker, authentication and serving environment. Server activation/
   restart is an owner action outside the container; it was not performed here.
4. With an already installed compatible Windows Java/Android toolchain, use the
   existing reviewed `mobile/build-android.ps1` to produce the personal-test ARM64
   APK at `mobile/dist/bark-preview.apk`. The source app is now version **1.0.3**,
   Android versionCode **4**, same package ID and styling. This is an instruction,
   not a claim that that APK currently exists or was installed.

Generated local tooling requirements are Android API/build-tools **36**, NDK
**27.1.12297006** and Gradle **9.3.1**, plus a compatible JDK/CMake/native dependencies.
The owner approved the local downloads and SDK terms. Verified JDK/Gradle archive
downloads total344,896,237bytes. Google SDK and Maven/plugin acquisition is blocked
by the proxy, so no SDK license command ran. No paid/cloud build was used. The
remaining requirement is repository access or the existing Windows build tools;
do not request the same owner approval again.

For the sandbox real-model smoke, CUDA torchvision 0.22.1+cu128 (8.7MB,
BSD-style upstream torchvision license) matches existing Torch 2.7.1+cu128.
The GPU research interpreter reuses already installed CPU-side research packages
through a local `.pth`; its own CUDA torch/torchvision take precedence. No host
or original CPU Torch environment was upgraded. This is a sandbox smoke setup,
not an instruction to copy environment files into the PC deployment.

Expo references checked for the installed SDK: [SDK57](https://docs.expo.dev/versions/v57.0.0/),
[video](https://docs.expo.dev/versions/v57.0.0/sdk/video/), and
[app/version configuration](https://docs.expo.dev/versions/v57.0.0/config/app/).
No Expo Router migration or framework/package redesign was introduced.
