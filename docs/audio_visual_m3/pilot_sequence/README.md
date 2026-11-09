# Actual dog mouth-motion sequence pilot — 2026-11-07

This checkpoint implements an algorithmic temporal baseline using pretrained
per-frame face/landmark models. No sequential classifier was trained. It measures
provisional mouth-region pixel changes, estimates non-mouth motion, and computes
audio alignment controls. It does not yet recognize verified mouth opening or
identify a barking dog reliably. Existing serving/mobile paths remain unchanged.

## Real input and execution

Used the existing owner-provided original dog video and trained dog detector,
not the supplementary Koi data or fabricated dog labels. Source hash in
provenance.json. One explicitly selected original audio stream(index1 of12) was
searched over its first10s using local PANN Cnn6 and the general->dog-bark hierarchy.
The strongest Bark/Bow-wow candidate had score.615 at model window5.5–6.5s; raw
scores are uncalibrated. This selected the first original frame after5.25s, not a
window selected to maximize mouth correlation or match hidden source labels.

Sequentially decoded48 adjacent original1280x720 frames, indices158–205, with
original1/30000 PTS and true presentation durations retained. Interval:
[79079/15000,103103/15000) seconds, duration1.6016s. The existing detector ran on
CPU at imgsz640/conf.25, and existing OC-SORT advanced on every analyzed frame,
including empty detections. Tracking resets at the excerpt start. There were202
observed dog crops and6temporary tracklets; these are not6verified individuals.
Original dog crops are RGB uint8; original frames remain unmodified BGR pixels.
No crop enhancement, frame duplication or fixed animal count.

Both pinned noncommercial DogFLW TFLite models ran in an isolated persistent
TensorFlow2.15.1 process per bounded batch, with2CPUthreads. Dense localization:
202face and202landmark forwards over two batches; all202produced numerical
predictions requiring review. All source IDs, original PTS and crop hashes remain
separate from model outputs. No per-point visibility score is available.

## Adapter failure found and corrected

The first batch adapter rejected all202faces because it incorrectly required
ordered x/y endpoints. A direct raw-output check found reversed xcorners. The
publisher's inference implementation explicitly canonicalizes endpoints with
min/max. The fixed adapter does the same and retains raw values, canonical values
and per-axis reorder flags; out-of-range/nonfinite/tiny/padding-only boxes remain
invalid. A regression test covers this exact failure. Original failed-run reports
and their hashes are retained; they are implementation failures, not model
accuracy measurements or evidence that no dogs were present.

## Motion and controls

Publisher indices35–45 propose a coarse mouth-region envelope only. Exact lip/jaw
index identities remain unverified (see anatomical mapping research); occluded
points may be estimated by the model. The envelope is never an aperture formula
or trusted anatomical label. Measurements below are explicitly prediction-only.

`mouth_motion.py` compares adjacent original pixels. Sparse LK flow, excluding the
mouth, estimates translation; forward/backward consistency and support checks
reject weak/non-translational motion. Report raw mouth/non-mouth differences and
nonnegative residual differences after warping, all in mean absolute grayscale
units[0,1]. Do not substitute local-minus-global for image stabilization. Missing
observations, tiny mouths, dropped frames, conflicting scopes and insufficient
flow remain unavailable rather than zero.

Dense run:119usable provisional mouth-motion pairs;192whole-dog overlap-region
motion pairs. Other outcomes over282tracklet/frame-pair slots:90missing dog/mouth,
36tiny mouth,28inconsistent head motion,9insufficient shared region after warping.
The denominator includes tracklets absent in some frames and is not a source-
attribution recall denominator. True zero image motion remains measurable zero.

Compared raw mouth, stabilized mouth/non-mouth head, and whole-dog motion against
20ms original-rate multichannel RMS audio supports. Original audio/video sample/
frame clocks remain separate. Primary physical alignment is unverified and
therefore produces no attribution evidence. Separate zero-correction/container-
clock diagnostics include fixed lag, shuffled/muted audio and declared shift
controls; no winning lag or best track is selected as source.

A useful negative finding: for temporary track1, stabilized mouth/audio correlation
was.069 while non-mouth head/audio correlation was.455; whole-dog/audio was.325.
Track3's apparent mouth correlation.443 covered only15resampled grid points
(18.5%of the grid), whereas its whole-dog motion correlated.617. These are
conditional, dependent grid measurements, not independent samples, causal proof,
calibrated probabilities or a validated vocalizer ranking. Local head/body motion
can explain correlations. Off-screen sources, playback, speech and overlap remain
unresolved. All source assignments remain null; no mouth-open/source accuracy.

## Efficiency experiment: sparse localization

Fixed before looking at alignment scores: localize every6original frames plus the
first observation of each temporary track, then propagate at most5adjacent frames
using non-mouth LK/RANSAC similarity transforms. Require support/consistency,
bounded rotation/scale/translation, original-image bounds and containment of the
mouth within the currently observed dog box. Missing, occluded or failed flow is
not bridged; wait for fresh localization. No temporal model or new weights.

| Measured condition | Dense | Sparse plus flow |
|---|---:|---:|
| Face/landmark crop invocations | 202 each | 36 each |
| Localization stage wall time | 25.332s | See exact sparse-summary.json (~5.4s) |
| Usable provisional motion pairs | 119 | 122 |

The36-crop model batch took5.287s; propagation about.1s. Model calls fell82.18%.
Observed localization-stage speedup is about4.7x, including different batch/startup
counts. This is not end-to-end speedup, GPU speed or FPS. Mean sparse/dense mouth
ROI IoU was.771 over159paired regions: **dense predictions are not ground truth**.
Similar motion availability and ROI overlap do not establish preserved source
accuracy; accumulated box envelopes and occlusion remain failure risks. No method
was promoted on this comparison.

Preparation including10s audio search/model loads took8.823s; detector forwards
5.564s, tracking.082s, audio forwards.233s. Dense face/landmark invokes themselves
totaled~19.8s. Full experimental cost also includes two TF startups, frame/pixel
I/O and controls over a much shorter video sequence. Do not advertise this as
real-time processing. Exact per-stage times and peak memory scopes are retained
in dense-summary.json and sparse-summary.json; host RTX4090 was not available.

## Reproduction and resource bounds

All commands are offline; use explicit local source and existing weights:

```sh
/opt/venv/bin/python scripts/prepare_dog_vocalizer_pilot.py \
  --source /path/to/original-dog-video.mp4 \
  --weights backend/assets/dog-openimages-aug-best.pt \
  --audio-config configs/audio_visual.m1.panns.json --audio-stream-index 1 \
  --seconds 10 --frames 48 --output /path/to/new-pilot

/opt/venv/bin/python scripts/run_dog_face_batch.py \
  --manifest /path/to/new-pilot/face_batch_00.json \
  --models /workspace/av_m3_artifacts/dogflw \
  --tensorflow-python /opt/venv/yamnet-env/bin/python \
  --output /path/to/new-pilot/face-v2/face_predictions_00.json
```

Run the second generated batch likewise, in sequence. Create the face-v2 directory
before publication. Then:

```sh
/opt/venv/bin/python scripts/analyze_dog_vocalizer_pilot.py \
  --pilot /path/to/new-pilot --face-results /path/to/new-pilot/face-v2 \
  --output /path/to/new-pilot/analysis-v3.json
```

The sparse manifest uses the exact fixed selection rule above and same original
crop IDs/hashes; its actual manifest, predictions and selection record remain in
`/workspace/av_m3_artifacts/sequence-v1/sparse-v1`. `compare_dog_roi_sampling.py`
consumes that manifest/results and the dense report, writes a new comparison and
never alters either input. Preparing sparse selection is made reproducible by
`prepare_dog_roi_sampling.py`. Raw original frames/crops/model bytes are local
only; source/media redistribution rights are not inferred. Total new local M3
artifacts about173MiB at this checkpoint; no additional model/dataset acquisition,
package installation, GPU job, live config or serving restart in this continuation.

Limits: source<=512MiB; audio prefix<=20s;16–96original frames;<=256dog crops;
face batches<=128crops/128MiB,<=1024px crop axes, fixed model sizes/hashes; bounded
worker response/deadline with kill/reap cleanup. Original numeric frame headers,
content hashes and total pixel budgets are checked before allocation. These
scripts are local research tooling, not a production upload boundary. Output
publication refuses existing files. Current source snapshot hashes and early-run
snapshot limitations are explicit in provenance.json.

## Verification and next gate

Focused geometry/motion/flow/provenance tests cover endpoint ordering, exact rounded
letterbox axes, projection, dropped frames, occlusion/textureless abstention,
translation/rotation, localized motion versus camera motion, immutable scopes,
source/hash/clock swaps, large numeric headers and real worker deadline cleanup.
Full backend370tests successful with4optional model skips; root87passed. Actual
TFLite sequence and local detector/audio inference ran separately; those are not
skipped model tests disguised as successes. No mobile/native/GPU claim.

To measure the approach's attribution accuracy next, source-labeled synchronized
examples are required. UTA's46-video benchmark is directly relevant, but the
reviewed public release did not provide its labels/media/checkpoints or clear
repository/dataset terms. The owner is checking for existing annotation files. External contact was
declined; continue with local/public resources and the annotation intake adapter.
No email, researcher contact, upload or publication has occurred.


## Final locked-source full CLI run

`run_dog_pilot_experiment.py` now orchestrates the complete experiment, captures all
implementation hashes before execution, verifies they remain unchanged, and records
actual subprocess wall times including Python imports. No process-start source
snapshot claim is made for the earlier prototype records above. Authoritative
final timing/provenance records are in locked_run/; full source/cache records are
local under /workspace/av_m3_artifacts/sequence-final-v2.

The final run passed all7stages in36.720s, including both dense and sparse tests.
Shared preparation CLI6.297s; dense face CLIs15.152+8.887s; dense analysis.665s;
sparse selection.064s; sparse face CLI5.127s; sparse comparison.515s. Dense workflow
including shared preparation31.002s; sparse workflow including shared preparation
and comparator12.003s. The latter still reads cached dense predictions for this
research comparison and is not a sparse-only deployment timing. Both search10s
audio but analyze1.6016s video; these are not sustained real-time factors.

Final model/localization stage timers23.782s dense vs5.109s sparse+flow (~4.65x).
Counts reproduced:202vs36localizations,119vs122usable provisional motion pairs,
mean sparse/dense predicted ROI IoU.77096 over159regions. No source labels,
annotation accuracy or commercial/GPU claim appeared in this repeat. Repetition
was required to verify the complete orchestration, corrected endpoint handling
and timing scope together, not to tune on correlations.

The first full orchestration attempt exposed a separate integration bug: resolving
a virtualenv Python symlink selected its base interpreter and lost TensorFlow.
The driver now preserves the venv executable path; a regression test covers it.
The failed attempt remains local, and only the completed locked-source run is
reported as successful. No existing environment was upgraded to fix this.

Reproduce the entire locked workflow with a new output directory:

```sh
/opt/venv/bin/python scripts/run_dog_pilot_experiment.py \
  --source /path/to/original-dog-video.mp4 \
  --weights backend/assets/dog-openimages-aug-best.pt \
  --audio-config configs/audio_visual.m1.panns.json \
  --audio-stream-index 1 --seconds 10 --frames 48 \
  --models /workspace/av_m3_artifacts/dogflw \
  --tensorflow-python /opt/venv/yamnet-env/bin/python \
  --output /path/to/new-complete-pilot
```

No email has been sent. The former request proposal is cancelled, as recorded in
UTA_BENCHMARK_REQUEST_DRAFT.md. Do not send it or seek renewed contact approval
unless the owner explicitly reopens the subject.


## Owner direction: no external contact

The owner declined emailing anyone on2026-11-07. The local UTA request proposal
is cancelled; no email or external draft was created/sent. Contact is not the
next step and no such approval is pending. Continue local/public-resource work
and use any annotation locations the owner supplies; do not infer that labels
are accessible or licensed solely because a public paper describes them.


## Static signal diagnostic

[Signal timeline](locked_run/signal-diagnostics.png) plots the actual20ms audioRMS
and per-track mouth/head/body motion against original presentation time. Missing
measurements remain gaps. Orange shading denotes coarse pretrained bark candidates,
not true bark boundaries. This post-experiment visualization contains no source
video pixels, labels, source ranking or accuracy claim. Physical alignment and
ROI visibility remain unverified. Provenance: locked_run/signal-plot-provenance.json.
Reproduce with scripts/plot_dog_pilot_signals.py --pilot LOCAL_RUN --output NEW.png.
Actual chart rendering and visual inspection passed; no regression rerun was
needed for this standalone read-only visualization.


## Independent sparse-only workflow

New `--mode sparse` performs detection/tracking,36selected pretrained face/landmark
localizations, bounded optical-flow propagation and raw/stabilized mouth/head audio
controls without running or reading dense predictions. Compare mode remains
available for controlled method comparisons. Whole-dog control remains in the
dense analysis; sparse-only currently includes mouth/non-mouth-head controls.

The actual independent run completed in16.237s including all CLI imports/startup:
preparation8.309s, sparse selection.064s, face batch7.032s, analysis.816s. This
searches10s audio and analyzes1.6016s video; no warmed/GPU/FPS/general accuracy
claim. It produced122usable provisional motion pairs over6temporary tracklets,
all attribution outputs unknown. Verified no face-v2 directory or analysis-v3.json
existed, dense calls0, dense hashnull and no speedup ratio fabricated without a
comparator. Source snapshots matched before/after execution. Exact records in
sparse_only_run/. Function timers differ from complete CLI timers.

Use the complete command above with `--mode sparse` and a new output directory.
Results are sparse-v1/analysis.json, not a dense report. The plotting CLI accepts
`--analysis PATH` for this report and omits unavailable curve types. No-data cases
produce unknown rather than a selected dog: zero observed crops skip TensorFlow
inference entirely, with explicit skipped-stage metadata and null comparison
metrics. Missing detector observations do not establish off-screen barking.

Audio/motion feature building is now shared in pilot_signals.py. Known origins,
original PTS/supports, scopes/order and missingness are checked. No-zero fallback
and independent raw/global masks prevent sparse fields becoming made-up silence.
An actual cached equivalence check compared29available primary correlations with
the prior implementation: max absolute difference0.0. Whole-dog region metadata
now names its actual whole-dog pixel overlap instead of a mouth envelope.

Verification:390backend tests successful,4optional skips;7focused signal tests and
9pilot integration tests passed. Empty/nonempty sparse cases succeed without dense
files, missing data stays unknown, source/frame swaps reject, and epoch/model
training was not started. No new dependency/download/email or serving/mobile change.
Local M3 artifacts including retained prototypes/failed/completed runs about609MiB.


### Future-run identity scope

New preparations content-bind the visual run ID to sourceSHA, original frame
interval, detector/tracker settings, versions and adapter source hashes. This
prevents different cuts/configurations from accidentally reusing temporary track
IDs as if they were one run. Older immutable prototype reports retain their
original v1scope and are not rewritten or automatically joined. The frozen actual
experiment's implementation remains reproducible from its recorded source snapshot
and earlier commit; this metadata hardening does not imply a new accuracy result.


## Landmark-relative deformation control

A separate algorithmic control now reuses the existing202dense landmark outputs;
no additional model inference, download or training. Fit a nonreflecting2Dsimilarity
to publisher non-mouth group0–34, then measure RMS coordinate residuals in coarse
region35–45 normalized by the fitted non-mouth RMS radius. The units differ from
pixelMAD and are never presented as jaw aperture, mouth-open probability or
observed anatomy. This least-squares fit is not robust to point jitter, independent
ear motion, yaw, hidden landmarks or wrong model correspondences.

Actual cached analysis:187numeric provisional pairs,90missing-quality pairs and
5transform sanity rejections over282slots; geometry .025s, fullcachedcontrol .127s,
EXCLUDING prior dense inference. It cannot be substituted into sparse mode by
interpolating unseen jaw motion between6frame keyframes. Primary alignment stays
unknown; separate zero-correction diagnostics produce different evidence from
pixelmotion: track2region/audio correlation.431 vsnonregionfitresidual.178; track1
region.022. Track3pixel/body/geometric cues also disagree. No winning track or
method was promoted and no accuracy improvement is inferred without source labels.
Numerical availability is not verified mouth visibility. Exact summary and full
report hash: landmark_proxy/summary.json.

The CLI scripts/analyze_dog_landmark_motion.py requires the existing dense-cache
manifest/clock/model bindings. Ten syntheticgeometry tests cover global similarity
cancellation, retainedlocalchanges, degeneracy/reflections, model/scope/frame
mismatches and unknowns. Full backend401successful tests with4optional skips.
InitialCLI bookkeeping used the wrongunitskey and failed before publication; the
fixedCLI then completed onactualcacheddata. No artifacts were silently overwritten.

All versions of the repeatedly inspected owner video are development material.
If future supplied benchmark data contains this video or re-encoded/cropped
derivatives, keep the entire source group out of a claimed fresh final test.
Additional feature probes here are exploratory development, not independent
validation or justification to tune on any held-out benchmark.
