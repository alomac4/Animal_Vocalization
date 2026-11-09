# Dog-only vocalizer pilot

Updated 2026-11-07 after the owner's scope clarification. This is the current
priority within Approach 2: test whether audio-aligned mouth motion identifies a
barking dog efficiently. General animal expansion and other behavior inference
are deferred. The original plan remains a research reference; its full identity
memory/separation/multi-species program is not the immediate deliverable.

## Question and output

Does mouth-region motion improve visible barking-dog attribution over temporal
co-occurrence alone, at acceptable processing cost?

Input: a short original video with audio. Output: proposed bark intervals, temporary
within-video dog track IDs, candidate synchrony measurements, and an experimental
source suggestion or unknown/ambiguous. Preserve original sample/frame/PTS clocks.
Do not claim stable individual recognition, calibrated probabilities or intent.

## Reuse first

Use the owner's existing dog bounding-box detector and tracker. Do not retrain a
dog detector for this experiment. Reuse the existing visual breed classifier as
an optional supporting cue under the owner's subsequent clarification; breed alone
cannot identify the vocalizer. Keep existing serving behavior unchanged. See
[semantic breed compatibility](audio_visual_model_review/BREED_COMPATIBILITY_PLAN.md).

Reuse local pretrained audio recognition to propose barking windows. Its imperfect
boundaries are acceptable inputs to the pilot, with measured error and context;
do not make a stronger detector a prerequisite for testing mouth/audio alignment.
For diagnostic evaluation, compare against manually marked bark windows as a
separate oracle-timing condition so audio and attribution failures are visible.
No further audio-head training is scheduled before this comparison.

Owner clarification (2026-11-07): use a general-animal -> animal-specific cascade.
For this pilot implement general -> dog-bark only; future birds/cats/other mammals
can have separate trained specialists if justified. The first implementation reuses
one pretrained model's raw multilabel scores for both stages, avoiding a redundant
forward; it is not a newly trained dog specialist. Preserve dog-parent and explicit
bark evidence separately. A low broad Animal/Dog score must not automatically
suppress strong Bark evidence, and simultaneous species stay nonexclusive.
Howl/growl/whimper/yip evidence alone is not called a bark. Barkopedia/UTA resources
are adaptation leads if training becomes necessary, not a prerequisite to the
mouth-motion hypothesis test. See the [UTA research](audio_visual_model_review/uta-dog-audio-research.md).

Research now identifies a concrete DogFLW-derived pretrained face/46-landmark pair
with explicit CC BY-NC4.0 weights. A noncommercial local one-frame compatibility
smoke passed using the existing isolated TensorFlow2.15.1 interpreter; no packages
were added. This does not validate temporal tracking, mouth aperture or source
attribution. Upstream landmark-index descriptions conflict, so anatomical aperture
must wait for verification. See [mouth-model research](audio_visual_model_review/dog-mouth-research.md)
and [actual smoke](audio_visual_model_review/dogflw-one-frame-smoke.json).

Existing dog boxes do not locate mouths. The first visual task is to obtain a
head/mouth region inside each tracked dog's crop. Search for reusable animal
face/landmark models and verify their actual dog mouth landmarks and licensing.
If no suitable model is available, use explicitly manual mouth regions on the
small pilot to test the hypothesis. Manual regions are an oracle/localization
condition, not automatic mouth detection or end-to-end performance. Do not use
the bottom of a full-body box as if it were a verified mouth.

Extract original-frame local motion, control for camera/head motion, and compare
mouth opening/closing sequence with audio activity around bark proposals. Existing
synchrony.py handles clock-bound arrays and negative-control diagnostics, but
actual pixel extraction and provisional face localization now run in the sequence
pilot; verified anatomical mouth-opening and source attribution remain unevaluated.
Missing, tiny, occluded or non-visible mouths are unavailable evidence, not silence.
An open mouth alone is not a bark: include panting, yawning and silent movement.

## Small reviewed evaluation

Start with a bounded set of short, rights-cleared dog videos rather than requiring
a large custom dataset first. Seek reusable audio-visual material before requesting
new collection. A few clips can expose feasibility and failure modes; they cannot
establish generalization or production accuracy. Prioritize:

- Visible single-dog barking, plus silent/panting mouth motion.
- Two or more visible dogs with independently verifiable vocalizer labels.
- Off-screen barking, camera motion and poor mouth visibility.
- Overlap where the correct answer may be multiple sources or unresolvable.

Record bark intervals, manually verified source track(s), visibility/occlusion,
mouth-region provenance and original clocks. Preserve unresolvable cases rather
than forcing a source. Split source videos/sessions before selecting crops;
independently review a subset. Existing audio-only dog datasets help recognition,
but do not supply which visible dog barked in a multi-dog frame. The annotation
intake currently validates audio/source review structure; it does not yet validate
mouth boxes or original video PTS, which need a companion annotation contract.

## Comparisons and efficiency

Compare the same clips/windows with: temporal overlap only; whole-dog crop motion;
mouth-region motion plus audio alignment; shifted/shuffled audio controls.
Report automatically proposed and manually marked bark windows separately. If
mouth localization is manual, report that condition separately from automatic
localization. Do not silently exclude difficult or unresolved clips.

Measure source-set accuracy on resolvable events, wrong-source suggestions,
unknown/ambiguous coverage and correctness versus coverage. Report misses and
spurious bark proposals separately. A sole visible dog is never automatically
assigned a sound. Thresholds, any lag correction and selection rules are chosen
on development clips and frozen before held-out evaluation; no per-event winning
lag is treated as proof. Raw synchrony values remain uncalibrated.

Measure decode, detection/tracking, mouth localization/motion, audio and alignment
wall times separately, plus total wall time, input duration, peak memory, hardware
and model sizes. Real-time factor means processing wall seconds / input seconds;
it must be measured. Cached/manual detections are explicitly marked and cannot
stand in for actual detector runtime. Report startup separately from warmed runs
when measured. CPU results do not establish RTX4090 performance.

## Delivery sequence

1. Inventory usable local dog videos/checkpoints/caches without opening secrets;
   inspect available source rights and annotation needs.
2. Build the smallest original-frame mouth-motion extraction experiment, using a
   reviewed reusable mouth model or explicit manual localization condition.
3. Run aligned/shifted/shuffled and whole-crop controls on reviewed clips; measure
   actual accuracy/abstention and stage costs. Keep inference offline/default-off.
4. Decide from those results whether automatic mouth localization, attribution-head
   training or audio fine-tuning is justified. A negative result is useful evidence.

No acceptance score is invented in advance. This is an approach feasibility and
cost experiment, not a production release. GPU execution requires a genuinely
GPU-enabled sandbox with checkpoints; no host restart or serving contention is
implied. Existing acquisition/license/resource/retention limits remain in force.

Deferred: cats/birds/other species, behavior interpretation, persistent acoustic
identity, cross-video recognition, retrospective identity backtracking, source
separation and production deployment. Existing scaffolding is retained but not
expanded unless this pilot needs it.


## Executed temporal baseline checkpoint

The [actual sequence and efficiency experiment](audio_visual_m3/pilot_sequence/README.md)
has completed with the existing detector/audio/face models and algorithmic motion
measurement. No sequential classifier training yet. Sparse1-per6frame localization
with bounded flow propagation reduced localization cost in this shortCPUrun; equal
attribution quality is unproven. Source/visibility/alignment truth is the next
empirical gate. The owner is checking existing evaluation annotations; external contact was
declined and will not be pursued.


## Owner direction: no external contact

The owner declined emailing anyone on2026-11-07. The local UTA request proposal
is cancelled; no email or external draft was created/sent. Contact is not the
next step and no such approval is pending. Continue local/public-resource work
and use any annotation locations the owner supplies; do not infer that labels
are accessible or licensed solely because a public paper describes them.


## Owner training requirements — 2026-11-07

If a new bark-recognition model is trained, run100epochs and show live progress
in a separate dedicated terminal/PTY. Print and flush each epoch's number out of
100, measured training loss, available validation loss/metrics and elapsed time;
retain the same output in a local progress log. Best-checkpoint selection does not
silently shorten the requested100epoch schedule. Cancellation/resource/safety
interruptions must be recorded as incomplete runs, not called100epochs complete.
Use the existing tool's dedicated PTY rather than installing tmux/screen merely
for progress. No model training is active or required just to run the pretrained
mouth/audio baseline. The earlier frozen200epoch dog/cat temporal-head experiment
predates this instruction; its audit/results must remain unchanged. Its fixed
legacy trainer is not the approved protocol for a new bark-recognition run.


## Zenodo baseline and documented-pair follow-up

The owner-supplied play-pant data now supplies expert timed acoustic events and
measured P03session-to-embedded-soundtrack mapping, not visible-source truth.
Fixed pretrained proposals overlap29/29selectedBark/yelp events; no newaudio
training justified for coarse timing. Same-source detectorinput960 improves
prediction coverage at measured extra CPUcost; default remains640.

The author-linked index sheet plus pinned model schema now supports predicted
upper/lower lip midpoints38/41. An algorithm computes normalized2Dseparation and
adjacent changes from actual dense predictions without inferring visibility or
physical mouth opening. P03fixedzero-offset lipchange/audio correlation is near
zero, with missing onset predictions; the mouth-attribution hypothesis remains
unproven. See [geometry/controls](audio_visual_m3/pilot_sequence/predicted_lip_geometry/README.md).
Preserve these negative/unknown results rather than training on inferred source
labels or claiming an active barker from one visible dog.


## Owner-requested experimental demo integration — 2026-11-09

The owner requested server/app attempts using mouth evidence, provisional bark
signatures and nonexact breed compatibility. The opt-in, within-video demo is
implemented and locally exercised; see [implementation/results](bark_matching_demo/README.md).
This extends the immediate demo scope to ephemeral signature hypotheses, with
no trusted enrollment or cross-video memory. Production/empirical gates are not
claimed passed. The real development smoke abstained on both bark intervals.
Existing landmark extraction is not validated mouth visibility or source
confirmation. Live host activation and native APK completion remain separate;
no host service was restarted. Native build tools/licenses are not approved yet.
