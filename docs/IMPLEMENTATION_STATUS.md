# Implementation status

## Current checkpoint — 2026-11-09

### Approved Android tooling acquisition — 2026-11-09

Owner replied `download` to the request for local Android build tooling and SDK
terms. That approval is recorded; **no further general download/license approval
is pending**. Native APK work remains the current unfinished delivery step.

Downloaded and SHA-256 verified official release archives via GitHub:
- Eclipse Adoptium Temurin JDK21.0.13+9:207,858,352bytes.
- Gradle9.3.1:137,037,885bytes.

Both installed only under `/workspace/android_build_toolchain`; actual Java and
Gradle version checks pass. Total verified archive acquisition344,896,237bytes.
No host/system environment, live service or training process was upgraded or
restarted. No credential/signing-key/cloud-account import was used.

**External blocker: network proxy CONNECT403Forbidden** for Google's SDK endpoints
(including official alternate download hosts), Google Maven, Maven Central's two
canonical hosts, Gradle plugin repository and container registries. The official
JDK metadata API was blocked too; publisher GitHub releases were accessible and
provided verified JDK/Gradle archives. No unverified SDK mirror was installed.
A native ARM64 `assembleRelease` attempt with the installed JDK/Gradle and existing
proxy failed in11.391s at required plugin
`org.gradle.toolchains.foojay-resolver-convention:1.0.0` resolution. This is not
an app compilation result. SDK/NDK/build-tools remain unavailable, no SDK license
command could execute, and **no APK was produced**. Do not ask to reapprove the
same acquisition; finishing requires accessible SDK/Maven/plugin repositories or
the existing owner-side Windows build tooling after review.

[Bootstrap manifests, network checks and exact build log](bark_matching_demo/android_build/download-status.json)
record real results. Existing code regression results and model smoke from the
entry below remain unchanged; no app/backend implementation changed this turn.
The review bundle/report are updated with this approval and the network blocker.
No cloud build, proxy-control bypass, host mount or host launch-script execution.


### Opt-in bark-signature/mouth/breed demo integration — 2026-11-09

Owner requested updating demo server/app/APK to attempt per-dog bark tracking.
Implemented source changes and completed local verification; **no live host
activation or installable APK**. See [demo report and reviewed activation steps](bark_matching_demo/README.md).
Mouth-region/landmark extraction existed, but verified mouth visibility and causal
bark confirmation did not. Frozen DogSpeak features remain an exploratory breed
representation, not a validated individual acoustic encoder.

Added private original-frame visual observations preserving source hash, raw
tracklets and final display-ID mapping; opt-in flag defaults off. Actual original
crops feed existing isolated CPU DogFLW models. Fixed-zero-lag lip-change/audio
RMS evidence includes head-motion, shuffle and +/-0.5s controls. Mouth hypotheses
seed only provisional within-video banks; at least two nonidentical/nonoverlapping
context views are required for the no-mouth fallback. A frozen second pass uses
signature cosine/margin, current visual observations and graded breed support.
Signature matches never feed the bank; no persistent/trusted enrollment, sole-dog
shortcut, forced count or breed-only assignment. Missing, ambiguous and conflicting
evidence abstains. All gates and family weights are explicitly unvalidated demo
choices. Current matcher cap is 30s/512 crops; unsupported jobs keep audio/video.

Added a versioned curated family prior (exact=1, listed related pairs=.65,
supported cross-family pairs=0, missing/unknown/mixed unresolved), independent
source/run/clock/display-ID publication validation, and optional per-dog app
hypotheses/timestamps. Global source_status stays unknown. UI preserves styles,
connection/auth/seek/download behavior and legacy server compatibility. App source
version 1.0.3, Android versionCode4, same package ID. TF pipe reads now use a bounded
cross-platform thread/queue and sanitized environment; no Windows execution claim.

Actual real-model development API smoke: 300 source frames, one predicted final
dog, two Bark proposals (3.5–5.0s and 8.5–10.0s). Both unassigned because mouth
synchrony gates failed; no trusted signature profile inferred. Real CUDA visual
worker + real PANNs/DogSpeak + isolated TF ran successfully. Inline diagnostic run
19.036s; production isolated audio/nested TF run16.301s. Authentication, video,
exports and deletion/retention cleanup passed. Real isolated payload passed mobile
parser with both intervals still unassigned. No accuracy, FPS, physical sync,
native-phone or Windows/Tailscale acceptance claimed. Owner benchmark not used.

Verification: 12 focused tests (including authenticated opt-in/forged-ID/fallback
API cases), backend497 tests successful (4 optional skips), root118 pass, mobile36
pass + typecheck, offline Android Hermes export and Expo57 native project generation
pass. Frozen training-cache/serving embedding cosine .9999999404. Native Gradle
assembleRelease attempted but stops at missing Java; SDK also absent. `npm run
lint` attempted; no configured lint script, no package installed. Source compilation
and CRLF-aware git whitespace check pass. CUDA torchvision0.22.1+cu128 (8.7MB,
matching existing Torch2.7.1) installed only in the research GPU interpreter; its
CPU-side research dependencies are reused via a local .pth. Host/original CPU
Torch environment unchanged, no new model training or checkpoint download.

Review bundle is prepared under `/workspace/bark_matching_demo`, containing a
review-only patch, new source/config/tests, model artifacts/notices and actual
reports; no credentials, raw videos, native signing keys, SDK or dataset corpus.
Raw logs/JS export/native failure logs remain there. The existing host launch
scripts/configs were not edited or executed. Remaining APK gate: repository
AGENTS.md forbids automatic large downloads/license acceptance; Java/Android SDK,
NDK/Gradle/native dependencies require owner-approved acquisition and SDK terms,
or an owner build using the already installed Windows toolchain. No cloud build,
publication, host mount/restart, external contact or license acceptance occurred.


### Full DogSpeak GPU breed training completed — 2026-11-09

Owner explicitly requested all available dataset clips after the subset pilot.
Finished the full-dataset milestone: **100 epochs**, RTX 4090, isolated Torch
2.7.1+cu128, fresh CNN weights and unchanged pilot architecture/hyperparameters.
Dedicated PTY with live per-epoch output and local log exited 0. Report:
[full DogSpeak training](uta_audio_breed/full_dataset/README.md).

Pinned revision `34c9047dcff6744700ce772d6acb313884ba8b14`: all **77,202** WAVs
and matching unique metadata names accounted for, **3,823,116,884 audio bytes**.
Five upstream zero-byte files and 255 exact decoded-waveform duplicate clips
excluded with recorded paths/reasons/hashes. **76,942** clips retained:
44,922/94 dogs training; 23,006/31 dogs validation; 9,014/31 dogs test. Canonical
dog assignments match the pilot; dog_7 storage partitions remain one dog and no
exact decoded hash crosses splits. All nonempty downloads, including reused
pilot files, pass upstream LFS SHA-256 and byte-length checks.

Actual 100-epoch training loop plus final test evaluation: **453.668 seconds**
(**7 min 34 s**); epochs settled near 4.5s. GPU frontend work and downloads are
excluded. Peak Torch GPU allocation **570,264,064 bytes (544 MiB)**, within the
20% cap. The 30-minute GPU budget was honored. Final acquisition/decode pass
474.447s excludes inventory/signing and earlier retries. Combined experiment
artifacts including pilot/shared audio remain below the 20 GB cap.

Validation selected epoch **93**, macro F1 **0.428270**. Single final test:
accuracy **0.489683**, macro F1 **0.474583**, balanced accuracy **0.488152**;
training-majority test accuracy **0.327934**. These clip metrics are correlated
within 31 held-out dogs. Expanded test overlaps inspected pilot clips and has
different class/clip distributions; no blinded test or controlled pilot/full
improvement claim. Source/session grouping is unavailable. **17,480** clips use
a centered two-second crop of longer audio, with offsets/durations preserved.
The model is experimental; no calibration, unseen-breed, AV source or app release
acceptance. No measured size labels exist and no size proxy/head was trained.
Stop here at the full-training report/acceptance gate.

Offline tooling now supports all-clip selection, bounded task queues, pinned
inventory verification, shared raw cache, waveform memmap and disk-backed GPU
feature batches. This avoids accumulating full decoded arrays in 12 GiB RAM or
loading all features into GPU memory. Public LFS batch download actions stay
in memory, never exported. Initial excess resolver concurrency closed proxy
connections; only this agent's preparer was stopped/restarted. Later public batch
handling explicitly excluded empty files and retried transient TLS failures.
No host process, live serving job, service config, detector/tracker/mobile path,
existing checkpoint or original Torch 2.7.1+cpu environment was changed.

Checks: **7 focused**, **118 root** tests pass; **485 backend** tests successful
with four optional skips; isolated CUDA pip check, compileall and whitespace
check pass. Actual artifact audit confirms 100 epoch records, validation-selected
checkpoint 93, confusion total 9,014 and frozen dog splits. Metrics, history,
immutable hashes, split IDs, exclusions and dependency lock are in the report.
Complete arrays/manifests, executed trainer snapshot, best checkpoint, PTY log
and test logs remain under `/workspace/uta_breed_full_artifacts`; raw audio is
shared with `/workspace/uta_breed_artifacts/audio`. Pilot artifacts are preserved.
No extra tuning or training followed final test evaluation.

### UTA GPU breed pilot completed — 2026-11-08

Owner explicitly approved DogSpeak acquisition, the proposed noncommercial
research use and isolated CUDA setup. Completed the first breed-training pilot,
not full-dataset training or an app deployment. Report and reproducibility files:
[UTA breed pilot](uta_audio_breed/README.md).

Pinned DogSpeak revision `34c9047dcff6744700ce772d6acb313884ba8b14` (CC BY-NC-SA
4.0), up to 40 clips per canonical dog: 5,209 selected; 17 exact decoded-waveform
duplicates excluded; 5,192 retained. Dog-disjoint stratified splits:
3,120 clips/94 dogs train; 1,015/31 validation; 1,057/31 test. The upstream CSV
uses dog_7 while file storage uses dog_7a/dog_7b; pinned paginated repository
metadata resolves paths and both remain one individual. Source/session grouping
is unavailable. 1,107 clips exceed the centered two-second model view and are
explicitly marked truncated; original durations/crop offsets/hashes are retained.

Actual GPU run: RTX 4090, isolated Torch 2.7.1+cu128 under `/opt/venv/uta-gpu`,
100 epochs in dedicated PTY with live per-epoch output and saved log. Training
loop plus final evaluation took **30.362 seconds** (roughly 0.30 s/epoch), peak
Torch allocated GPU memory **858,708,480 bytes**. This replaces the provisional
5–30 minute estimate for this small cached-feature pilot. It does not measure
full-dataset runtime, acquisition time or larger/pretrained-model training.
Validation selected epoch 96, macro F1 0.429045. Single final test evaluation:
accuracy **0.464522**, macro F1 **0.458608**, balanced accuracy **0.463668**;
training-majority test baseline **0.276254**. Five-way breed prediction is still
experimental and insufficient for reliable source assignment or app activation.
No trained size head: metadata does not supply measured size/weight labels.
No breed-to-size proxy was invented. Stop here at pilot acceptance/report gate.

Added `scripts/train_uta_audio_breed.py` and four split/provenance tests. GPU
log-mel frontend and small three-layer CNN are offline only; serving dependencies,
configurations/checkpoints, host processes and mobile behavior are unchanged.
Original Torch remains 2.7.1+cpu. New CUDA environment `pip check` passes; real CUDA
forward/backward passes. Initial package downloads encountered a blocked NVIDIA
endpoint and truncated cached wheels; official PyTorch wheel plus PyPI runtime
packages succeeded, with replacement cuDNN/Triton wheels verified against PyPI
SHA-256. Exact installed versions are retained in the report directory.

Checks: root 115 tests pass; backend 485 successful, four optional skips; focused
4 tests pass; compileall and git diff whitespace check pass. Training exited 0.
Raw data, manifests, waveform cache, best checkpoint, full PTY log and dependency/
regression logs remain under `/workspace/uta_breed_artifacts`; metrics, 100-epoch
history, split dog IDs, immutable hashes and dependency lock are in the report.
No additional training, calibration, size supervision or full-dataset acquisition
was performed after final test evaluation.

### UTA audio breed/size GPU training preflight — 2026-11-08

Owner requested UTA audio breed/size training and explicitly requested GPU use.
Training has NOT started. `nvidia-smi` detects an RTX 4090 with 24564 MiB total
and 8773 MiB occupied at inspection; existing GPU processes were left alone.
`/opt/venv/bin/python` reports torch 2.7.1+cpu,
`torch.cuda.is_available() == False`, and zero Torch-visible GPUs. A separate
CUDA-capable training environment is required; serving dependencies stay unchanged.
No UTA/DogSpeak training audio was found in the existing experiment artifact roots.

Rechecked the official DogSpeak card and public file metadata (metadata only):
https://huggingface.co/datasets/ArlingtonCL2/DogSpeak_Dataset
The card declares 3.83 GB, CC BY-NC-SA 4.0, 156 dogs and five breeds. Documented
labels are filename, breed, sex and dog_id; measured individual size/weight is
not documented. Breed-derived size categories would be weak proxy targets and
must not be reported as independently supervised physical size recognition.
Normalize dog_7a/dog_7b to the same dog before individual-disjoint splits.

Next proposed acquisition: DogSpeak audio (up to the declared 3.83 GB) and an
isolated CUDA PyTorch environment under /opt/venv, with wheel sizes/dependency
compatibility checked before installation. This exceeds the historical 2 GB
initial acquisition budget and involves dataset terms; repository safety rules
require owner approval before the large download/license acceptance. No audio,
weights or packages were downloaded, and no license was accepted. Once cleared,
prepare dog-disjoint train/validation/test sets and run 100 epochs in a dedicated
PTY with live epoch progress and a local log. Size supervision remains a separate
data gate. Verification here was preflight only; no training/accuracy claim.


### Optional breed compatibility support

Owner requested graded audio/visual breed compatibility rather than exact label
matching. Added offline `backend/audio_visual/breed_compatibility.py` with a
versioned, provenance-bearing semantic table, alias validation, explicit missing
pair coverage, and neutral unknown/mixed evidence. It never assigns a dog or
permits trusted enrollment. Existing local visual checkpoint has 130 labels;
current pretrained audio inference has dog/bark classes, not breed outputs.
No production similarity values or audio breed classifier were invented, trained,
or enabled. Serving/mobile behavior is unchanged. See the
[implementation and validation plan](audio_visual_model_review/BREED_COMPATIBILITY_PLAN.md).

Validation: `/opt/venv/bin/python -m unittest discover -s backend/tests -v`:
485 tests ran successfully, four optional skips. Seven new tests cover synthetic
graded compatibility, aliases, coarse labels, missing mass/cells, same-breed
ambiguity, and invalid inputs. This proves comparison arithmetic/contracts, not
breed or source recognition accuracy. Log: `/tmp/breed-semantic-backend-tests.log`.


The owner authorized progression between milestones without repeated approval and
parallel subagents. General plan approval is not pending.
The owner explicitly prohibited emailing anyone; external contact is cancelled.
No email or Gmail draft has been created or sent. Do not reopen that proposal
unless the owner explicitly requests it. Empirical acceptance,
resource, license, label-trust and isolation requirements remain in force.

The owner narrowed the immediate goal to a dog-only approach-efficiency pilot:
existing dog detector/tracker + pretrained bark recognition + mouth-motion/audio
alignment. Other behavior, additional species, persistent identity/backtracking
and separation are deferred. Existing code is retained, but additional supporting
infrastructure is not the priority. See the [current pilot plan](DOG_VOCALIZER_PILOT_PLAN.md).
The previous milestone table below records broader research progress, not the
remaining deliverables of this narrower pilot.

Any new bark-recognition training must use100epochs and a dedicated terminal/PTY
with live per-epoch progress plus a local log, per the owner's latest instruction.
No training is currently active. Historical200epoch artifacts remain unchanged.

No new model training was needed for the temporal baseline. Actual adjacent-frame
mouth-region motion, head/body controls and sparse ROI propagation now run offline
with the existing detector/audio/face models. A locked-source full experiment
completed; source/visibility labels and physical AV alignment remain unverified.
All sound-source assignments remain null. Next evidence gate is a source-labeled
benchmark. External contact was declined; continue with existing local/public
assets and owner-supplied annotation locations. No contact approval is pending.

| Milestone | Actual state |
|---|---|
| M0 | Historical acceptance recorded in PHASE_0_STATUS.md |
| M1 | CPU baseline, contracts, media adapter, actual SED comparison and strong-label evaluation implemented; localization quality remains insufficient and experimental |
| M2 | Independent cache, generic encoder, conservative association, official IDF1/HOTA evaluation and supplementary animal probes implemented; dog-specific held-out acceptance incomplete |
| M3 | Real dog detector/face/motion/audio-control sequence baseline and sparse-flow efficiency comparison implemented; source-labeled attribution/calibration acceptance absent |
| M4 | Ephemeral scoped profiles, frozen matching and revocation implemented; identity model/real enrollment acceptance absent |
| M5 | Reversible suggestion ledger and M4 dependency bridge implemented; retrospective accuracy unmeasured |
| M6 | Bounded separator protocol and metric harness implemented; no actual separator or quality acceptance |
| M7 | Default-off authenticated backend exports and optional mobile UI implemented; GPU/phone/host validation absent |
| M8 | Release blocked by empirical gates; no deployment or quality claim |

### Clickable timestamps and per-dog attribution request — 2026-11-08

Timestamp taps now scroll to a source-clock preview, wait for native readiness,
seek and play; latest tap wins and stale job/source requests are disposed.
Single-audio original seeking requires zero container/first-video origins. For
multiple audio tracks, an optional authenticated analysis preview preserves all
native video PTS and only the analyzed audio PCM. Its proof, hashes, metadata
stripping, byte-range/file leases and existing TTL are checked before exposure.
Unsupported clocks/codecs keep audio results but disable seeking rather than
guess a rendered-CFR or native audio-track mapping. Existing styles/colors and
processed-video download/share remain unchanged.

Actual pretrained multi-audio API smoke passed with two intervals(3.5–5s,8.5–10s),
validated playbackdownload/selectedPCM/nativePTS/range/auth/cleanup. The real
mobile parser and seek adapter applied both positions. Backend478successful
(4optional skips), root111passed, mobile34+typecheckpassed, AndroidJSexportpassed.
Native phone/Windows playback and installed-app activation remain unverified.
[Seek implementation/results](audio_visual_m3/bark_seek_demo/README.md).

The user's automatic per-dog timestamp requirement is NOT complete. Global
barks remain Unassigned and each dog says source not identified. API invariants
prevent global-event duplication, sole-visible shortcuts and forged DogIDs.

A new AVATAR human-verified source-box subset and complete boundedmetadata
survey yielded314frames across68candidateclips/61YouTube sources; nine sources
have30same-category Multi-Entity Bark referenceframes. A separate nondeployed
feasibility head used existing frozen visual features and ran100epochs in a
separate PTY with a saved per-epoch log. Bestvalidation checkpoint36:3reference
matches/5qualified validationframes, only1/6testframes qualified. This does not
justify source assignments; the earlier12sourcegroup readiness gate is unmet.
No app source model was enabled and no new work used the owner benchmark.
[Protocol/data/training/results](audio_visual_m3/active_barker_feasibility/README.md).

### Existing app/Tailscale bark-results integration

The owner requested bark results in the current app without redesign. The same
result card now displays a candidate interval count and first12approximate clip
time ranges using unchanged styles/colors. Tailscale URL/authentication, upload/
polling/video/stats/export flow and old-server compatibility remain intact.
GenericDog/growl/howl/yip are not bark proposals. No source, confidencepercentage,
face model or lip classifier is activated in serving.

Backend adds bounded128bark proposals to authenticated job metadata and an
optional isolated CPU audio interpreter, preserving default-off/legacy paths.
Media probing skips unused audio/video tracks while preserving first-stream
selection/native clocks and shared16MiB/30slimits; synthetic12-track regression
passed without accessing the owner benchmark. Windows resource imports and pipe
draining have compatible fallbacks; actual
Windows behavior remains unverified. No host environment/config/service changes,
checkpoint downloads, training or native/cloud build occurred.

Actual pretrained API+isolated-worker smoke on Zenodo10s returned2candidate
intervals3.5–5s and8.5–10s in3.539s CPU(single run), with authentication,
export/result download and deletion/retention cleanup verified. Visual rendering
was an explicit passthrough fixture, not GPU validation. The real mobile parser
accepted the payload. Offline Android JS export passed; styles/colors matched
pre-change source hashes. Root99passed/backend464successful(4skips); mobile
19tests+typecheckpassed. Lint attempted but unconfigured; no tool installed.
[Reports](audio_visual_m3/app_bark_demo/README.md),
[PC activation handoff](../backend/AUDIO_VISUAL_DEMO.md).
Live phone/Tailscale/GPU/native acceptance remains an owner-device check.

Owner benchmark correction: `test_video` is reserved for benchmark use going
forward; do not use it for further tuning or routine integration smoke tests.
Historical exploratory runs are not an untouched held-out result. This app
integration used only Zenodo development footage and synthetic fixtures.

### Detector resolution and documented lip geometry follow-up

Added an offline-only detector input-size option; default640 remains unchanged.
On identical P03 source frames/audio,640→960 increases raw-prediction frames
18/48→43/48, tracked frames7→38 and available provisional motion pairs3→20.
Full CPU pipeline9.1566→11.0926s including startup. Counts measure prediction
coverage, not accuracy; source pixels contain no new detail. No thresholds,
serving behavior or checkpoints changed. See
[resolution control](audio_visual_m3/pilot_sequence/diagnostic_demo/p03-detector-resolution-comparison.md).

Primary author-sheet and pinned-loader/export evidence now support documented
upper/lower lip indices38/41. Coarse35–45also includes nose/whiskers/chin/tongue.
[Anatomical schema review](audio_visual_model_review/dogflw-anatomy-followup.md).
The pinned-model algorithm measures predicted2Dlip separation normalized by
nonmouth0..34RMSradius; no mouth-open classifier, visibility or physical-aperture
claim. Actual dense P03cache:38numeric predictions/48slots and35adjacentchanges/
47slots, including missing acoustic-onset frames. Every crop is hash-bound and
checked against original cached pixels; source/clock/track namespaces are checked.

Fixed-lag absolute-change/audio control: container-zero correlation-0.00769,
shuffled-0.05044,54resampledgridpoints(67.5%coverage), not independent frames.
Primary physical alignment remains unverified/null; muted audio unavailable.
No useful synchrony/source-attribution conclusion is established on this clip.
[Full geometry, controls and plot](audio_visual_m3/pilot_sequence/predicted_lip_geometry/README.md).
The new960diagnostic video is local at
`/workspace/av_m3_artifacts/zenodo-23806945/p03-topview-demo-imgsz960/diagnostic-with-audio.mp4`.
No training started: coarse audio proposals are adequate in current checks and
verified visible-mouth/source targets remain absent. New training, if justified,
still requires100epochs with dedicated progressPTY/log per owner instructions.
Final root99passed; backend436successful(4optional model skips), logs
`/tmp/zenodo-lip-final-root-tests.log` and `/tmp/zenodo-lip-final-backend-tests.log`.
Plot generation, mismatched-binding rejection and overwrite refusal passed actual
CLI checks. No GPU/native/mobile/host validation implied.

### Zenodo pre-training dataset check and actual diagnostic demo

Owner supplied record23806945; bounded sample/annotation/member downloads verified.
Thirty expert annotation tables pass endpoint checks:48Bark/yelp and1294Pant events.
Fixed pretrained Cnn6 baseline on6participant-separated sessions:29/29Bark/yelp
labels overlap proposals,61candidate windows all overlap Bark/yelp; three selected
sessions without Bark/yelp have0proposals across77Pant labels. This is exploratory
coarse overlap, not final eventF1/precision or source attribution. Candidate support
44.5s versus17.25841s annotated support exposes broad boundaries. No threshold
fitting or new training; audio retraining is not justified for current coarse proposals.
Full527scores/config/classmap hashes are cached locally for future adaptation.
See [baseline report](audio_visual_model_review/zenodo-audio-baseline-summary.json).

P01 pretrained sparse sample pipeline passed all4stages in13.048sCPU including
startup,8sparse model crops/48frames, but only3usable mouth-motion pairs.
Two real diagnostic MP4s with audio/overlays/explicit missing-ROI reasons were
rendered and ffprobe verified48frames/nativecadence; source remains unknown.
[Demo reports](audio_visual_m3/pilot_sequence/diagnostic_demo/README.md).
Composite cameras repeat the same dog and cannot be counted as separate animals.
P03 embedded soundtrack maps consistently to session1 at+46.35s on10msgrid;
fivefixedqueries and whole209s support the separate agent-reviewed development
assessment. P08 full-session mapping is rejected; partialmatches never become
a globaloffset. Physical camera/lip alignment and visible-source truth remain
unverified. [Mapping audits](audio_visual_model_review/zenodo-session-mapping/README.md).

A real mapped P03 ten-second excerpt was processed as separate camera views.
Identical audio/parentframe interval58.2667..59.8667s verified: top18/48frames
with rawdetections,7trackedframes,3motionpairs; bottom5/48raw,0tracked,0pairs.
These are detector/ROI gaps, not proof of dogabsence/offscreen sound.
[Camera comparison](audio_visual_m3/pilot_sequence/diagnostic_demo/p03-camera-comparison.json).
P13 sample independently matches sessionaudio+47.97s and a labeledBark/yelp
event;10.893sCPU pipeline,7/94usablemotionpairslots on repeatedcamera views.
[Second-dog diagnostic](audio_visual_model_review/zenodo-p13-sample-test.md).
Visual detection/mouthcoverage is the immediate bottleneck; no newtraining
started because these tests support current coarseaudio proposals and do not
supply verified mouth/source training targets.
[Dataset audit](audio_visual_model_review/ZENODO_PLAY_PANT_PREFLIGHT.md).
Checks: root99passed; backend419tests successful,4optional model skips
(`/tmp/zenodo-complete-root-tests.log`, `/tmp/zenodo-complete-backend-tests.log`).

### Provisional landmark-deformation algorithm control

Added original-clock adjacent46point comparison after nonreflecting similarity
alignment on0–34, with normalized deformation in publisher coarse35–45region.
This is not a verified anatomical lip pair, jaw aperture or mouth-open classifier.
Actual cached analysis:187numeric pairs/282slots, .025s geometry/.127s fullcontrol
excluding prior dense inference. Different cues favor different temporarytracks;
no source assignment, confidence calibration, new training or accuracy result.
No sparse jaw movement was interpolated between unobserved keyframes.
Ten geometry tests passed; full backend401tests successful,4optional skips
(`/tmp/av-landmark-proxy-backend.log`). See sequence report landmark_proxy/summary.json.
The owner video is development-only for any later source-group split; no final
held-out independence is claimed for these repeated exploratory measurements.

### Tracker scope hardening

Future pilot runs derive visual run IDs from original source hash, selected native
frame interval and the detector/tracker configuration/runtime/source hashes.
Different windows/configurations cannot silently share a tracker namespace;
identical configurations remain reproducible. Historical prototype run IDs and
all frozen experiment reports remain unchanged. Ten integration tests pass,
including namespace differences; full backend391tests successful,4optional skips
(`/tmp/av-dog-scope-backend.log`). This changes scope metadata only, not detector,
face or motion mathematics, and no new model run/training was needed.

### Independent sparse-only dog pipeline

`run_dog_pilot_experiment.py --mode sparse` now works without dense predictions or
dense-model cost, preserving raw/stabilized mouth/head audio controls through a
shared native-clock helper. Empty detections skip face inference and remain
source-unknown, never automatically off-screen. Sparse selection is checked against
the fixed policy, not chosen using correlations. Conditional diagnostics remain
unverified alignment with null source assignment. Seven signal tests cover clocks,
scopes, missingness and zero-data behavior; actual29primary-correlation parity
check had max difference0.0 versus prior feature builder.

Actual locked-source sparse-only run:16.237s fullCLI,202dog observations/36face
localizations,122usable provisional pairs/6temporary tracks. Dense calls0 and no
dense artifacts/hashes present. Ten seconds audio searched,1.6016s video analyzed;
not warmed/GPU/real-time throughput or source accuracy. Summary and immutable
hashes in [sparse-only run](audio_visual_m3/pilot_sequence/sparse_only_run/experiment-complete.json).
390backend tests successful with4optional skips, log `/tmp/av-sparse-only-backend.log`.
No training, new dependency, dataset download, host/app change or external contact.

### Incoming annotation compatibility and supplied audio links

Built bounded independent CVAT video-box intake plus CLI while awaiting matching
video/source annotations. Original PTS/frame clocks and explicit clip offsets are
preserved; keyframes, exported nonkeyframes, outside and occlusion remain separate.
No FPS fallback, interpolation, missing-box off-screen inference, trusted-label
promotion or enrollment. Declared resized/flipped tasks reject. Imported boxes
start caller-supplied/unreviewed; no real team annotations were present here.
See [CVAT intake](audio_visual_m3/CVAT_INTAKE.md).

Reviewed supplied ActEnv, DogSpeak and IndividualDogRecognition links. They serve
activity/environment, canine representation and audio identity tasks respectively;
matching visual source annotations were not found. Individual recognition actual
CSVs7,137train/709validation labels across60IDs; DogSpeak card77,202sequences from
156dogs. No audio/video download or training. Exact task/license/hash distinctions:
[audio dataset review](audio_visual_model_review/OWNER_LINKED_AUDIO_DATASETS.md).

Verification:11focused CVAT tests passed; synthetic native-PTS CLI import and
atomic overwrite refusal passed. Full backend381tests successful,4optional skips,
exit0; log `/tmp/av-cvat-intake-backend.log`. Existing serving/mobile untouched.
External contact remains explicitly forbidden; no email or external draft exists.

### Actual temporal dog pilot and efficiency experiment

Implemented bounded persistent isolated TFLite batches, original-pixel mouth-region
motion with non-mouth flow compensation, whole-dog controls and sparse keyframe ROI
propagation. No sequential model training, guessed aperture, additional dependency,
source labels, serving change, or trusted enrollment. Exact anatomical index
mapping remains unresolved; modeled hidden points are not observed anatomy.

Actual source: existing owner video, explicitly audio stream1 of12, first10s audio
search and48adjacent original frames158–205 (1.6016s),202dog observations/6temporary
tracklets. Dense202face+landmark predictions yielded119usable provisional mouth
motion pairs and192whole-dog pairs; failed geometry/texture/cadence remain missing.
Primary alignment stays unknown; conditional zero-correction controls never assign
source. One head/audio correlation exceeded its mouth/audio correlation: no
validated vocalizer claim or ranking was invented.

Sparse fixed6frame localization plus at most5flow steps used36crops:82.18%fewer
model calls. Final localization stage23.782s dense vs5.109s sparse+flow (~4.65x),
119vs122usable provisional pairs. ROI IoU.77096 compares two unverified predictions,
not truth. Actual fullCLI experiment36.720s includes both conditions; source hashes
captured before execution verified unchanged. Dense workflow inclshared prep
31.002s; sparse plus dense-output comparator inclshared prep12.003s. Neither is
warmed/GPU/real-time throughput; source accuracy is unmeasured.

Two integration failures were fixed with regression tests: published bbox endpoint
canonicalization and preservation of venv Python symlink identity. Failed runs
are retained and not counted as model failures/successes. Complete reports,
commands, limitations and immutable hashes:
[sequence pilot](audio_visual_m3/pilot_sequence/README.md).

Verification:370backend tests successful with4optional model skips;87root passed;
actual pinned checkpoint sequence/fullCLI experiments executed separately. Model,
geometry, flow, tampering, cadence and cleanup tests passed; no phone/native/GPU
claim. No new download/training/dependency in this continuation. Local M3 artifacts
about464MiB including retained prototype/failed/finalruns, below experiment cap.
Logs: `/tmp/av-dog-pilot-verified-backend.log`, `/tmp/av-dog-pilot-root.log`,
`/tmp/av-dog-pilot-full-experiment-v2.log` and local per-stage logs.

### Dog-specific hierarchy and mouth-model research — 2026-11-07

Owner clarified general animal recognition -> animal-specific specialist, with
only dog-bark refinement needed now. Implemented an offline shared-pretrained-score
hierarchy, preserving separate bark/howl/growl/whimper/yip evidence, low-parent/high-
bark evidence and nonexclusive species. No second model or trained dog specialist
is implied. Inspection of930 cached native SED windows from30 validation clips
produced166 dog-eligible/88 bark-candidate windows; counts are not accuracy metrics.
No source identities, enrollment or serving behavior changed.

Three research agents verified UTA resources, actual anatomical mouth-model
candidates and existing local inputs. Primary acquired two explicitly CC BY-NC4.0
TFLite artifacts (28,817,372bytes) for noncommercial local research, retaining
licenses/attribution/hashes locally. Real one-frame localizer+46-landmark inference
passed in existing isolated TensorFlow2.15.1, no new dependency. Invokes .018084s/
.109096s; total4.022737s includes two process startups. This is compatibility, not
mouth movement/accuracy/attribution or pipeline speed. Private image overlay was
reviewed but not committed; mouth-index semantics still need verification.

Original dog video and detector exist;12 audio streams require explicit selection.
No new source labels were created. UTA Barkopedia strong data is a future adaptation
lead; ready benchmark/model rights/access are not inferred from paper or website
license. Next task: short adjacent-frame mouth-ROI motion/alignment experiment,
including camera/head-motion and silent-mouth/panting negative controls.

See [dog pilot research summary](audio_visual_model_review/DOG_PILOT_RESEARCH_SUMMARY.md)
for primary sources, acquisition and actual smoke reports. Full backend332 tests
successful,4 optional skips;6 focused hierarchy tests passed. Real hierarchy CLI
passed and refused overwrite on repeat. No new training, native/GPU execution,
framework install, host/service change or public release. Logs:
`/tmp/av-dog-research-backend.log`, `/tmp/av-dogflw-smoke.log`.

### Pretrained detector review and measured failure diagnosis

Added validation-only frozen-score diagnostics and ran them on all30 existing
validation clips. At the prior fixed .2 threshold, category clip hits were11/12
dog and8/8 cat with0 negative clip activations. Yet dog/cat supra-threshold time
outside labeled intervals was23.226s/16.837s, and labeled time below threshold was
8.440s/2.315s. Overlap diagnostics are not collar event F1 or calibration. No test
labels were used, thresholds tuned, weights changed, new models acquired, or new
dependencies installed. This supports testing temporally trained pretrained
models before more small-head fitting; it does not establish their performance.

Reviewed pinned primary source for PretrainedSED, EfficientSED and ATST-SED and
an explicit CC BY4.0 DCASE2024 checkpoint record. Smallest proposed candidate:
frame_mn06,6.636MB. Separate checkpoint license scope remains unresolved; plan§13
requires review for ambiguous licenses. This is a specific acquisition gate, not
pending general approval. DCASE2024 is an alternative with verified archive
license but requires additional embedding/code/dependency/resource review.

Full report, reproducible diagnostic command, immutable input hashes, alternatives
and concrete bounded next experiment: [model review](audio_visual_model_review/README.md).
Six focused tests pass; full backend suite326 tests successful,4 optional model
skips, exit0. Log: `/tmp/av-model-review-final-backend.log`. No new pretrained
inference was run or claimed. Existing test metrics and default-off serving remain.

### Human annotation intake continuation

Added a local, bounded annotation validator and CLI for the missing custom
supervision. It validates original-sample bounds, explicit human provenance,
unresolvable/multiple vocalizers, source/session/household/duplicate split groups,
and independent reviewer disagreement. Known-pet protocols permit household
sharing only across separate sessions; unseen-individual protocols do not.
No predictions were converted to truth and no owner annotations were generated.
This is intake tooling, not completion of any model acceptance gate.

Verification: 9 focused tests passed; full backend suite ran 320 tests successfully
with 4 optional model skips (exit 0). Synthetic CLI validation and atomic refusal
to overwrite passed. Log: `/tmp/av-annotation-backend.log`. Root/mobile code was
unchanged; previous results below remain their latest runs. New workflow:
[audio_visual_continuation/ANNOTATION_WORKFLOW.md](audio_visual_continuation/ANNOTATION_WORKFLOW.md).
No additional training can be justified from the currently available identity and
source labels; the failed event head remains disabled.

### Latest completed continuation

Actual CPU event-head training finished (20 train/10 validation, frozen 20 test).
Test F1 .05128 underperformed the earlier .08333 postprocessor; the head stays
disabled. No other valid model training can start from the current unlabeled
identity/source data without inventing supervision. Independent M3–M7 engineering
and regression checks are complete for this checkpoint, not research acceptance.
See [the continuation report](audio_visual_continuation/README.md) for the exact
experiment, audit artifacts, interfaces, limitations and outstanding evidence.

Current verification: backend 311 tests successful (4 optional model skips), root
87 passed, mobile 13 passed and typecheck passed. No mobile lint script exists.
Real CPU audio API smoke passed authentication, both exports and deletion in
3.628 seconds with a synthetic visual renderer. No GPU/native/host claim.

The historical sections below retain their original checkpoint statements; the
current table and continuation report supersede claims that M4–M7 lack any code.

### Measured findings

M1 now uses 20 test and 30 validation DESED recordings with source-disjoint IDs
and audio hashes. Primary strong intervals and original CC uploader grants were
verified. The frozen 45-candidate validation search selected threshold 0.2 and
+320 ms onset correction, with no test-interval fitting. Test strict 200 ms
onset/offset results: Cnn6 F1=0; YAMNet=.075; untuned native SED=0; tuned SED=.08333
(3 TP,20 FP,46 FN). Dog-specific tuned recall is 2/32=.0625. This is inadequate
for trusted precise localization/enrollment. The initial test pilot had already
been examined before postprocessing design; no blinded final-evaluation claim.
Pretrained model/source overlap remains unknown. Full reports/provenance are in
[audio_visual_m1](audio_visual_m1/README.md).

M2 uses a 10.3 MB official MobileNetV3 Small generic comparator, not animal ReID.
A real original owner-frame crop passed encoder plumbing. A supplementary
publisher-labeled Koi retrieval probe (8 IDs,16 queries) produced HSV rank1=.3125
and generic-encoder rank1=.25; the new representation was not promoted. Existing
OC-SORT on manual oracle boxes over 534 valid original Koi frames yielded
IDF1=.67221,HOTA=.72503,AssA=.52992. This measures association with oracle boxes,
not detector or dog performance. Two invalid-reference frames were masked, not
silently clamped. A visual timeline and raw arrays are in
[audio_visual_m2](audio_visual_m2/README.md).

No owner dog identity labels were manufactured. Dog-specific association
improvement and active-vocalizer labels remain unavailable. New visual/audio
paths remain experimental; optional serving/mobile integration defaults off and
automatic enrollment is disabled. No trusted acoustic memory or
source ownership is claimed from these probes.

### Latest continuation

Fixed short-audio SED validation: declared model padding is now reconciled with
real decoded sample bounds instead of rejecting valid100ms inputs. Padding cannot
hide missing long-recording tails. Opt-in chunked config supports300s with128MiB
per PCM view and at most14.08s per model forward; existing pilot limits stay
unchanged. Original/model/native/frame index spaces remain distinct. Cancellation
is checked between forwards, not instantaneously during a forward or weight load.

Actual seeded20s chunk/whole inference had max score difference0.0; actual45s
stereo48kHz CLI preserved all2,160,000 original frames/1,440,000 model frames and
140native bins through45.0s. These are timing/forward-equivalence fixtures, with no
new animal labels or accuracy claims. Existing held-out reports are unchanged.

Independent M3 preparation implements only time/species-compatible original
observations and eight distinct crop references. It always abstains, including for
one visible animal. Unknown alignment is not zero offset; missing mouth/motion
features are not silence; zero candidates is not proof of off-screen sound.
Cross-record/run/clock/observation ownership errors are rejected. No AV model,
source-labeled benchmark or calibration was invented. See audio_visual_m3/README.md.

Latest verification:231backend tests successful with4optional model skips;87root
passed. Explicit real SED tests (including chunk/whole equivalence and short
padding) ran separately:3tests passed. Focused candidate/chunk/refinement tests
also pass. Logs: /tmp/av-{candidates-backend,candidates-root,chunk-actual-tests,
continuation-focused}.log. No new dependencies, models or datasets downloaded.

### Final verification

| Command | Exit | Result |
|---|---:|---|
| `/opt/venv/bin/python -m unittest discover -s tests -v` | 0 | 87 passed |
| `/opt/venv/bin/python -m unittest discover -s backend/tests -v` | 0 | 231 tests successful;4 opt-in model tests skipped |
| Three local model smokes with AV_M1_MODEL_SMOKE/AV_M1_SED_SMOKE/AV_M2_VISUAL_SMOKE enabled | 0 | 3 real checkpoint tests passed |
| `cd mobile && npm run typecheck` | 0 | Passed |
| `cd mobile && npm test` | 0 | 6 passed |
| Primary and isolated YAMNet `python -m pip check` | 0 | No broken requirements |
| Experimental modules/CLIs `compileall` and CLI help | 0 | Passed |
| Actual strong-label inference, tuning, frozen application, event evaluation | 0 | Source/clock-bound reports retained; failures not skipped |
| Actual Koi crop retrieval and oracle-box tracking CLI | 0 | Reports retained; no end-to-end or dog claim |

Logs: /tmp/av-nov6-{root,final-backend,typecheck,mobile,model-smokes}.log.
Actual reports are committed; logs and model/media files remain local. Artifacts
currently occupy about490 MiB(M1) and16 MiB(M2), below the20 GB experiment cap.
Rounded pip logs previously totalled816 MB of downloads; npm cache219 MiB and
model/data acquisitions remain within the2 GB initial acquisition budget. No GPU
experiment/training occurred. A subagent hit its account usage limit; completed
files were inspected and verified by the primary agent rather than rerunning it.

### Unmet gate / next useful work

Reliable event boundaries and a dog-specific, manually/dataset identity-labeled
sequence are still required. The small frozen comparator did not beat its simple
supplementary baseline, so it remains experimental; searching more models against
the same test labels would not establish progress. Current engineering is
reviewable, but M1 precision and M2 dog acceptance are not claimed. M3 training,
trusted enrollment and the later pipeline cannot honestly be validated from
unlabeled owner frames or existing pseudo predictions. This is an evidence/data
limit, not a request to reapprove the plan.

## Historical checkpoint records

Updated 2026-11-05 in the Docker agent workspace.

## Milestone selection

M0 is recorded as accepted in `PHASE_0_STATUS.md`; that document contains the
historical host build/isolation results, not new execution here. Current read-only
inspection confirms UID 1000, zero effective capabilities, NoNewPrivs=1, read-only
root filesystem, writable named-volume paths, workspace READY marker, trusted
checker present, and no Docker socket. Host validation was not rerun.

**M1 is the first incomplete milestone and remains INCOMPLETE. M2 was not started.**

## M1 foundation checkpoint

Inspected the plan, sandbox README, backend worker/tracking/temporal adapter,
frame batching, job/settings/API interfaces, identity/distance research, existing
requirements, and mobile package/instructions before implementation.

Added:

- `backend/audio_visual/contracts.py`: distinct sample clock and original video
  PTS intervals; exact rational conversion, half-open bounds, outward rounding,
  clamp rules, explicit offset, VFR interval intersection, M1 event validation,
  finite scores, matching recording/sample rate, unique IDs and acyclic references.
  The M1 validator deliberately rejects assigned source/profile identities.
- `backend/audio_visual/media.py`: local FFprobe inspection, SHA-256, first
  audio/video stream selection, actual decoded audio sample counts and original
  video PTS table; bounded subprocess spooling with timeout/cancellation and
  sanitized errors. Original-rate/channel float32 PCM plus separately resampled
  mono model view; counts, ratio, preprocessing and full-scale-value diagnostics.
- `backend/tests/test_av_contracts.py`, `test_av_media.py`: generated timing-only
  fixtures. No synthetic fixture has an animal-class ground-truth claim.
- Dataset and experiment registers for provenance, limits and outstanding gates.

No dependencies/models/data downloaded, live config modified, service restarted,
profiles persisted, or backend/mobile behavior connected to these modules.
No new framework or paid service is used. Python standard library and existing
FFmpeg tools suffice for this checkpoint.

## Commands and real results

`python` is absent from the initial PATH (exit 127); used `/opt/venv/bin/python`.
The venv initially lists only pip 23.0.1 and setuptools 66.1.1.

| Command | Exit | Result |
|---|---:|---|
| `ffprobe -version` | 0 | 5.1.9-0+deb12u1 |
| `/opt/venv/bin/python -m unittest backend.tests.test_av_contracts backend.tests.test_av_media -v` | 0 | 14 passed; no skips |
| `/opt/venv/bin/python -m unittest discover -s tests -v` | 1 | 61 tests; 15 errors |
| `/opt/venv/bin/python -m unittest discover -s backend/tests -v` | 1 | 104 tests; 1 error, 15 skips |
| `/opt/venv/bin/python -m backend.audio_visual.media --help` | 0 | Read-only inspection CLI help |
| `git diff --check` | 0 | Clean whitespace |

Root errors report absent PIL, numpy, matplotlib, torch, ultralytics and yaml.
Backend API discovery reports absent fastapi; model tests skip absent ML packages.
These runs do not establish full regression acceptance. Heavy existing dependency
installation was deferred rather than triggering unreviewed large wheel downloads.
Mobile checks were not run; no mobile files changed, and native/phone integration
is outside this checkpoint. Local raw test logs are `/tmp/av-root-tests.log` and
`/tmp/av-backend-tests.log` (ephemeral, not committed).

The generated MKV test decodes original frame PTS 2000, 2100, 2200, 2400, 2600
at a 1/1000 time base. Generated 100 ms stereo click fixtures produce 1600 mono
model sample frames at 16 kHz from both 44.1 and 48 kHz; peak position is within
one model sample of the synthetic 50 ms click. This is a fixture timing assertion,
not animal detection accuracy or real-world synchronization validation.

## Unmet M1 acceptance and next gate

- No approved pretrained model or licensed labeled subset is available. No
  category/event model, class-map adapter, event CLI/export, boundary refinement,
  category metrics, or audio-only benchmark has been completed.
- No real codec-delay/trim calibration, drift evaluation, or broad encoded-media
  compatibility test. FFmpeg decoder defaults are explicitly recorded; stream
  start is not a measured AV offset. Missing stream starts remain unknown.
- PCM is bounded in memory (16 MiB per view by default); subprocess output can
  overshoot its spool budget within the 10 ms polling interval. This is a pilot
  adapter, not a production upload/security boundary. Large files are rejected.
- Partial/truncated media that FFprobe decodes successfully cannot yet be reliably
  distinguished from complete media. Decoder sample counts alone are not proof
  of an uninterrupted canonical waveform. No trusted labels may use this output.
- Full existing tests must pass after approved dependency installation.

Owner review is required by plan section 13 before new framework/model acquisition
or large downloads. Proposed next action: review/pin a PyTorch PANNs baseline and
its checkpoint/class-map license, plus an isolated YAMNet comparison environment
(TensorFlow must not change serving dependencies); identify a rights-cleared small
strongly labeled subset and estimate all dependency/artifact download sizes before
approval. No approval is assumed from this proposal. Once approved, finish **M1**
and report its acceptance gate before considering M2.

## 2026-11-05 continuation after explicit owner approval

**This supersedes the acquisition-permission blocker above.** The owner confirmed
that the complete plan was already approved. Models/dependencies were acquired
inside its M1 budgets; no blanket approval request remains pending.

M1 now includes actual PANNs Cnn6 and isolated YAMNet CPU adapters, reviewed/pinned
source with retained licenses, real class maps, multi-label coarse proposals,
validated sample bounds and supplied-offset video indices, retained top/raw
classes, JSONL/CSV exports, atomic file publication with completion metadata, and
reproducible inference/evaluation CLIs. No source identity is assigned.

Media fixes: VFR frame presentation intervals extend to the next actual PTS;
actual decoded audio origin and timestamp gaps are recorded; supplied video
alignment is rejected for discontinuous/unknown audio clocks. Probe/decode sample
counts must agree. FFmpeg/FFprobe error diagnostics are rejected, even on exit 0.
Encoded AAC, nonzero audio starts, true full-scale PCM and gaps now have fixtures.

See `audio_visual_m1/README.md` for exact commands, compatibility/license decisions,
source revisions, boundaries, configuration and interpretation. Acquisition hashes,
original clip attributions and actual per-clip reports are committed alongside it.
Weights/media remain outside the repo at `/workspace/av_m1_artifacts` (about 54 MiB).
Pip log download sizes total approximately 816 MB (rounded upstream displays;
not exact wire accounting). npm cache is 219 MiB after the existing mobile install.
Artifacts plus these downloads remain below the 2 GB pilot budget; no GPU used.

Both baselines matched 32/32 dominant clip labels on the ESC-10 four-class fold-5
pilot, with zero evaluation errors. PANNs total wall 11.162 s / peak RSS 575632 KiB;
YAMNet 9.815 s / 534568 KiB. These measurements include model startup and 32 clip
decodes in their respective processes. They are smoke results, not proof of
independent held-out generalization; training overlap is unknown. No per-event
metrics or real AV sync calibration are claimed.

Full suites after existing sandbox dependencies were installed: root 87 tests
passed; backend results and final additional codec/adapter coverage are recorded
below. Mobile `npm ci`, typecheck and all six API tests passed. npm reports 13
existing dependency advisories; no package upgrades/audit fixes were applied.
No phone/native/GPU smoke was attempted. Initial old-pip metadata resolution failed;
pip was updated only inside `/opt/venv`. An intermediate dependency install resolved
NumPy 2; final NumPy 1.26.4 pin and both environment dependency checks pass.

**Acceptance decision: M1 remains INCOMPLETE; M2 has not started.** The coarse
category/clock/export baseline works and regressions pass. A rights-cleared strongly
labeled event set, separately evaluated boundary-refinement model, event-boundary
metrics, and real codec/device sync validation are still absent. Barkopedia data
was not downloaded because its public card did not provide an explicit license.
ESC-10 clip labels cannot replace those missing strong labels. The next action is
to obtain such data under the approved plan and finish M1's event evaluation;
no invented labels, automatic license acceptance, or later milestone work occurs.

Final continuation verification:

| Command | Exit | Actual result |
|---|---:|---|
| `/opt/venv/bin/python -m unittest discover -s tests -v` | 0 | 87 passed |
| `/opt/venv/bin/python -m unittest discover -s backend/tests -v` | 0 | 123 tests; successful, 1 opt-in model smoke skipped |
| `AV_M1_MODEL_SMOKE=1 /opt/venv/bin/python -m unittest backend.tests.test_av_baselines.LocalModelSmoke -v` | 0 | 1 actual local PANNs model test passed |
| `cd mobile && npm ci` | 0 | 478 packages installed from existing lock |
| `cd mobile && npm run typecheck` | 0 | TypeScript passed |
| `cd mobile && npm test` | 0 | 6 passed |
| Both interpreters: `python -m pip check` | 0 | No broken requirements |
| `/opt/venv/bin/python -m compileall -q backend/audio_visual scripts/benchmark_audio_visual.py scripts/evaluate_audio_visual.py` | 0 | Compiled |
| Both baseline CLIs on local dog pilot clip after final export/padding changes | 0 | PANNs 2 proposals/9 windows; YAMNet 1 proposal/10 windows; no identity assigned, unknown sync retained |
| `git diff --check` | 0 | Passed |

Intermediate new fixture commands initially used invalid FFmpeg `.25` duration and
an unquoted expression comma; corrected fixture arguments, then the full 123-test
backend suite passed including nonzero-offset, AAC and discontinuous-audio tests.
An export-edit command initially ran from `mobile/` and failed before writing;
rerun from root and export tests/actual CLI outputs verified the final changes.

Final logs are `/tmp/av-root-final.log`, `/tmp/av-backend-verified.log`,
`/tmp/av-mobile-{install,typecheck,test}.log`, and `/tmp/av-model-test.log`.
These are ephemeral local logs; persistent measured pilot results are committed.
