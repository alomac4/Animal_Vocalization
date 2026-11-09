# Audio-visual experiments

## 2026-11-05: M1 CPU timing foundation

Environment: isolated Linux Docker agent; Python 3.11 standard-library venv;
FFprobe/FFmpeg 5.1.9-0+deb12u1. No GPU or model experiment performed.
Commands, counts, limitations and next gate are in IMPLEMENTATION_STATUS.md.

Deterministic generated fixtures (no random seed or external split):
44.1/48 kHz, mono/stereo, 1-sample and 100 ms WAVs, zero-filled intervals with
an integer full-scale click; 16x16 FFV1 VFR clip; malformed/truncated headers.
Explicit tests cover half-open timing, nonzero starts and offset sign,
missing audio/video, cancellation, timeout, output budget, evidence graph errors,
and resampling of a 50 ms click. Peak alignment within one 16 kHz model sample
and 1600 output frames for 100 ms are fixture assertions only.

No category precision/recall, boundary metrics, calibration, FPS, memory benchmark,
identity accuracy or model latency measured. Clipping diagnostics flag float PCM
values at magnitude >=1; integer maximum values alone do not prove true analog
clipping. No scientific accuracy claims follow from these engineering tests.

## 2026-11-05: actual CPU baseline comparison

Owner approval confirmed before acquisition. Both frozen pretrained models were
run on the same 32 ESC-10 fold-5 clips (dog/rooster/rain/clock, eight each). Actual
reports, all source hashes, split/group IDs and confusion counts are in
`audio_visual_m1/*-clip-pilot.json`; acquisition/attribution are adjacent.
Fixed threshold 0.3; max over mapped class scores and model windows; rooster maps
to bird, rain/clock to background for dominant-label comparison. No training or
threshold fitting. Both matched 32/32 clip labels; no errors. Training overlap is
unknown, so this is a category smoke pilot rather than independent generalization.
No class-specific precision, strongly labeled boundary, calibration, or identity
conclusions are supported. Cat/overlapping-source coverage remains absent.

PANNs Cnn6: CPU wall 11.161955469 s (load 1.838527124 s), peak RSS 575632 KiB.
YAMNet: CPU wall 9.815495708 s (load 2.042772797 s), peak RSS 534568 KiB.
Two CPU inference threads per model. These are observed process timings for this
pilot; they include decoding and cannot be interpreted as production throughput.
Additional encoded-silence/AAC/nonzero-start/full-scale/gap fixtures are engineering
checks, with no animal-class expectations or invented real-media timing accuracy.

Final engineering checks: root 87 passed; backend 123 tests successful with one
opt-in model smoke skipped; the opt-in actual PANNs smoke was also executed
separately and passed. Mobile typecheck and six tests passed. Final CPU CLI export
runs on one pilot dog clip emitted 2 PANNs proposals (9 windows) and 1 YAMNet
proposal (10 windows); these counts are predictions, not true call counts.

## Strong interval evaluation and conservative M2 probe, 2026-11-06

M1:50real source-disjoint clips,20test/30validation, frozen PANN nativeSED model,
fixed45candidate validation postprocessor search. Full acquisition/label evidence,
candidate trace and measured results are in audio_visual_m1. At strict200ms
onset+offset collars testF1: Cnn6=0, YAMNet=.075, nativeSED=0, validation-tunedSED=
.08333 (3TP20FP46FN). Tuned dog recall2/32=.0625. This is poor temporal performance,
not superseded by clip accuracy. No test-interval parameter fitting or calibrated
probability claim. Pretraining overlap unknown; testpilot inspection preceded
postprocessing design, so no final blinded-evaluation claim.

M2: official small generic encoder smoke on one actual owner dog crop verified576D
features, not animal count or identity truth. Supplementary32publisher Koi crops
(8IDs,16gallery16query) from sourceannotated video: HSV rank1=.3125/mAP=.41803;
genericencoder rank1=.25/mAP=.35799. No training/tuning, same-video halves only.
No improvement; no promotion to serving or enrollment. ExistingOC-SORT on oracle
manual boxes over534scored frames: IDF1=.67221, HOTA=.72503, AssA=.52992. This
isolates association and does not measure real detection or dog tracking.
Timeline and actual raw official metric arrays are in audio_visual_m2.

## Short padded input and bounded long audio, 2026-11-06

Fixed a real validator/inference mismatch on100ms padded SED input. Added an
opt-in300s recording mode using32-bin core/6-bin context, with128MiB per decoded
PCM view; default pilot configuration stays bounded to30s/16MiB. Actual model
comparison on seeded20s noise: max absolute chunk/whole score difference0.0,
chunk.580316s versus whole.425745s, process peakRSS1,067,264KiB. This tests numerical
forward equivalence, not model temporal accuracy. A45s48kHzstereo fixture CLI
completed in5.41954s, preserving2,160,000 original frames/1,440,000 model frames and
140native bins through45.0s. No animal labels or accuracy metric were fabricated.

Independent M3 preparation adds only observed-time/species candidate extraction,
eight real crop references and mandatory abstention. No learned attribution,
synchrony, human source benchmark, calibration or trusted enrollment is claimed.


## 2026-11-06 trained-head and integration checkpoint

See [the continuation audit](audio_visual_continuation/README.md). Existing licensed
DESED cached features were reused: 20 train, 10 validation, 20 separate test clips;
no new dataset/model acquisition. Actual trained-head test F1 .05128 failed to beat
the prior .08333 postprocessor and remains disabled. No identity/source/separation
ground truth was manufactured. New profile, synchrony, ledger and separation tests
assert synthetic invariants only.


## 2026-11-06 pretrained detector review

[Primary-source review and actual validation diagnosis](audio_visual_model_review/README.md)
records four alternatives, release sizes and source hashes. No new weights/data
were acquired. Validation-only diagnosis at fixed .2 threshold distinguishes clip
category hits from timing failures; overlap hits are not collar matches. Small
PretrainedSED/EfficientSED weight-license scope is unresolved under plan§13;
DCASE2024 archive CC BY4.0 verified, additional embedding/resource review pending.


## 2026-11-07 dog hierarchy and pretrained facial-model smoke

[Detailed report](audio_visual_model_review/DOG_PILOT_RESEARCH_SUMMARY.md): offline
shared-score general->dog-bark hierarchy inspected930 cached validation windows,
166 dog-eligible/88 bark candidates (not accuracy). Real pinned dog-face localizer
and46-point landmark models ran on one existing dog crop in isolated TF2.15.1:
.018084s/.109096s invokes,4.022737s full two-process smoke. No measured aperture,
source identity, temporal sequence or FPS. No new training/dependencies/service
changes.332 backend tests successful with4 optional skips; original image retained
locally and not committed.


## 2026-11-07 actual dog temporal pilot

[Sequence/efficiency report](audio_visual_m3/pilot_sequence/README.md): existing
owner video and checkpoints reused, explicit audio stream1,48original frames,
202observed dog crops. Real pretrained face/landmark batches plus algorithmic
motion and sparse-flow comparisons ran without training/newdependencies/downloads.
Locked source snapshot verified; full experiment36.720s. Localization23.782s dense
vs5.109s sparse+flow; predictions and correlations are not ground truth or source
accuracy. No owner media committed, models remain local/noncommercial, temporary
tracklets are not individual identities. Source benchmark access/license inquiry
is a local unsent draft requiring explicit permission before external email.


2026-11-07 owner correction: external emailing/contact declined. Any earlier
local UTA request proposal is cancelled; no email or Gmail draft was created or
sent. Continue with existing local/public assets and owner-provided annotation
paths. No contact permission remains pending.


## 2026-11-07: Zenodo pre-training audio baseline and real diagnostic video

Owner-linked CC BY4.0record23806945, bounded CRC/size-verified partial archives.
Fixed existing Cnn6 dog-bark route0.2/bark0.3,1swindows/0.5shop,6participants
selected using annotation availability before model outputs. No training/tuning.
29/29combinedBark/yelp events overlap proposals;61candidate windows all overlap
a combinedBark/yelp label. Three selected negative sessions:0proposals/77Pant
labels. Coarse union44.5s, referenceunion17.25841s, intersection16.928471s;
0.329939s referenceuncovered and27.571529s candidates outside references.
These support diagnostics do not establish exact boundaries or eventF1.
P03development/P13P11diagnosticheldout; no finaltestgeneralization claim.
[Actual report](audio_visual_model_review/zenodo-audio-baseline-summary.json).

P01sample48frame sparse pipeline13.048sCPU including startup, only3valid motion
pairs. Real diagnostic MP4s include unknown-source/unverified-ROI captions,
unavailable reasons and selected source audio;48frames/nativecadence verified.
Ownerclip also rendered,122valid motionpairs. No source media committed.
[Reports/reproduction](audio_visual_m3/pilot_sequence/diagnostic_demo/README.md).
P08session/video matching currently fails distributed waveform consistency and
returns unavailableoffset, not zero. Compositeviews duplicate physicaldogs.
Root98passed/backend406successful(4skips); logs in status.

P03followup: independently reproduced fivefixedquery soundtrackoffset+46.35s,
correlations.850..957, whole209s.949966; separateagentreviewdevelopmentonly,
physicalcameraalignmentFalse. P03parent[50,60)sten-second excerpt split into
manualtop/bottomcamerarectangles with exactnativeframe mapping, no resize.
Sharedselectedparentframes1748..1795 and identicalaudio: top18/48rawframes,
7tracked,3motionpairs; bottom5/48rawframes,0tracked,0pairs. P13sample has strong
soundtrackmapping+47.97s andBark/yelpcontext but7/94usablepairslots. Detector/
ROI coverage, not currentcoarseaudio proposals, is immediatefailuremode.
No fixedanimalcount or solevisible sourceassignment. Finalroot99passed,
backend419successful(4skips); no environment/mobile changes or newtraining.


### Resolution and documented-pair lip control

SameP03pixels/audio/nativeframes: detectorinput640→960, rawpredictionframes
18→43/48,tracked7→38,provisionalmotionpairs3→20; fullCPU9.1566→11.0926s.
Default640 retained; no threshold/model/serving change or accuracy claim.
Primary author sheet/pinned model order supports lipindices38/41. Actualdense
cache yields38numeric predicted2Dlip distances/48slots,35adjacentchanges/47,
with onset gaps. Nonmouth0..34RMSnormalization fixed before data inspection.
Primaryalignment null. Explicitcontainerzero-lag absolutechange/audio correlation
-0.00769(shuffled-0.05044;54resampledpoints,not independentframes); mutednull.
No winninglag/source choice. Plot shows gaps and peaks outside Bark/yelp context.
[Reproduction/data/plot](audio_visual_m3/pilot_sequence/predicted_lip_geometry/README.md).
Finalroot99passed/backend436successful(4skips); actualplot-binding/overwrite
failureschecked. No newtraining or physicalmouth/source truth claimed.


## 2026-11-07: existing app bark-results integration

Existing design/Tailscale flow retained; style/color definitions byte-identical.
Actual Cnn6 isolated-worker API upload→poll→exports/result→delete smoke completed
on10s Zenodo development clip in3.539s(singleCPUrun, passthrough visualrenderer).
Two merged barkcandidate intervals3.5–5.0and8.5–10.0s; sourceunknown, no accuracy
or realvisual-rendering claim. Actual mobile TypeScript parser accepted the wire
payload, typecheck+19tests passed, offlineAndroidJSexport632modules succeeded.
Root99/backend464successful(4optional modelskips). NativeWindows/phone/Tailscale
remain unverified. [Results/reproduction](audio_visual_m3/app_bark_demo/README.md).
No test_video benchmark used for this integration or newtuning. No training.


## 2026-11-08: timestamp seeking and nondeployed source pilot

The existing app now taps supported bark intervals to source-clock playback.
Multi-audio remux proof verifies selected PCM/nativePTS, auth/ranges/lifecycle;
unsupported timing retains timestamps without guessing seek values. Actualmodel
API smoke and mobile parser/seekadapter passed on a newdevelopment derivative,
not the owner benchmark. Styles/colors unchanged; backend478successful(4skips),
root111passed, mobile34+typecheckpassed, AndroidJSexportpassed.
[Seekreport](audio_visual_m3/bark_seek_demo/README.md).

Complete AVATARmetadata survey314members/68clips/61sources has30Multi-Entity
Bark referenceframes across9sources. Under a separate preregisteredfeasibility
protocol, frozenvisual temporaldescriptors and a zero-initialized linearhead
trained exactly100epochs in a dedicatedPTY/log. Bestepoch36. Validation3/5
qualifiedreference matches; test1/1qualified out of6frames. Onlyone testsource
has usable supervisedpositive correspondences, so no generalization claim.
The12sourcegroup readiness gate remains unmet; sourceIDs remain unassigned in
serving. [Fullresults/log](audio_visual_m3/active_barker_feasibility/README.md).
