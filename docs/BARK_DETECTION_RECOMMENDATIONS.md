# Better bark timing and identification of the barking dog

Review date: November 17, 2026. This report completes the interrupted review by
checking the current code, recovering Claude's local review findings, and
verifying relevant primary sources. Recommendations below are experiments to
evaluate, not measured improvements. No new weights, training or model evaluation
were run. The [bark-interval implementation](BARK_INTERVAL_MODE.md) changes where
visual inference runs; it does not improve the audio classifier itself.

## Findings in the current pipeline

- [Cnn6 inference](../backend/audio_visual/baselines.py) produces clipwise scores
  from overlapping windows. The selected demo uses one-second windows and a
  half-second hop. [Bark reduction](../backend/audio_visual/bark_results.py) merges
  positive overlapping/touching supports. Consequently an interval can contain
  several individual barks. `bark_count` counts these intervals, not vocal pulses.
- [The bark policy](../backend/audio_visual/dog_bark.py) accepts Bark/Bow-wow at
  a fixed 0.3 score. It does not calibrate for recording level or background noise.
  Simply lowering the threshold may increase false alarms from speech, toys and
  recorded/TV dogs. Quiet level and poor signal-to-noise ratio are distinct problems.
- [Matching](../backend/audio_visual/bark_attribution.py) correlates predicted lip
  changes with an audio energy envelope, with head-motion, shifted and shuffled
  controls. Its landmarks and scores do not establish mouth visibility or
  causation. One merged bark interval can currently receive at most one suggestion.
- The [matching policy](../backend/audio_visual/bark_matching.py) can fall back to
  exploratory DogSpeak features and a curated breed prior after mouth anchors.
  These are not trained individual-dog identifiers. Keep abstention and no automatic
  enrollment. The [recorded Windows smoke](approach2-windows-real-model-smoke.json)
  reported two visual dogs, two intervals and zero suggestions; it is not an
  attribution accuracy benchmark and was not repeated here.
- The renderer finishes before matching. A mask or highlighted box for the
  suggested barker therefore needs rendering after validated attribution, or a
  later overlay pass. Drawing all visible dogs during a bark is not that result.

## Recommended order

| Priority | Work | What it addresses | Evidence required before selecting it |
|---|---|---|---|
| 1 | Annotate representative phone recordings and calibrate timing | Establishes whether errors come from missed audio, broad intervals, tracking, or attribution | Per-bark onsets/offsets, visible dog IDs, offscreen/unknown and overlap labels |
| 2 | Evaluate a frame-level bark activity model with onset-aware decoding | Dense bouts currently merged by clipwise windows | Recall for quiet/dense barks, false alarms per minute, timing error and CPU/memory cost |
| 3 | Add mouth-visibility/quality checks and evaluate per-dog audiovisual fusion | Bad crops, facing-away dogs, panting, overlapping dogs | Wrong-dog rate and coverage at a fixed abstention policy, split by dog/session |
| 4 | Render validated per-event suggestions after matching | Shows the candidate dog during the relevant sub-event | Correct track-to-display mapping, source-clock binding and unknown behavior |
| 5 | Add optional segmentation masks | Cleaner outline when dogs overlap visually | Mask quality/identity consistency; it does not establish the sound source |

### Quiet and dense barking

**Start with frame-level sound event detection.** Evaluate the small `frame_mn06`
and `frame_mn10` models released by PretrainedSED, then a stronger transformer if
the small model fails the quality target. Their authors provide AudioSet Strong
training, frame-level checkpoints and evaluation code. This makes them plausible
candidates for better boundaries; their general benchmarks do not prove quiet-dog
performance. Confirm the class mapping includes the required bark labels, native
output cadence, checkpoint licensing and offline loading before acquisition.
[Primary source: PretrainedSED](https://github.com/fschmid56/PretrainedSED).
The repository already contains a [local model review](audio_visual_model_review/pretrainedsed-review.json).

Decode activity with separately tuned start/stop thresholds and short-gap rules,
and estimate individual onsets within bouts. Keep coarse high-recall regions for
visual gating separate from individual-bark events for attribution. Preserve the
current public interval semantics until backend schema and mobile parser changes
are made together. A smaller Cnn6 hop is a cheap comparison, but cannot recover
information discarded by one-second pooling and increases CPU/IPC load.

**Evaluate level robustness separately.** Compare capped waveform gain on
near-miss windows and per-channel scoring against the unchanged baseline. Gain
raises both bark and noise; it does not improve physical SNR. Require a fixed false
alarm budget on speech, panting, toys, wind, traffic and TV audio. Keep weaker
Dog/Yip evidence as a separate candidate tier rather than silently calling it a bark.

PCEN is another frontend candidate for a retrained bark model or a separate onset
detector. Its original paper demonstrates robustness to loudness variation in
keyword spotting; applying that result to dog barks is a hypothesis. Do not replace
the frozen Cnn6 log-mel frontend with PCEN and assume its weights remain calibrated.
[Primary source: PCEN paper](https://arxiv.org/abs/1607.05666).

If pretrained models remain inadequate, fine-tune a bark activity/onset head on
strongly annotated examples with gain, room, distance and background variation.
Keep real held-out dog/session recordings separate from synthetic mixtures.
Overlapping barks need multilabel or source-aware targets; a single onset curve
cannot identify two simultaneous vocalizers. Do this in the existing research
sandbox after it is available, with a reviewed dataset/weight acquisition plan.

### Which dog is barking

**Raise visual candidate coverage before tuning source scores.** The existing
[fixed-source detector comparison](audio_visual_m3/pilot_sequence/diagnostic_demo/p03-detector-resolution-comparison.md)
changed only detector input size on one 48-frame excerpt. Moving from 640 to 960
increased frames with raw predictions from 18 to 43, tracked-box frames from 7 to
38 and available mouth-motion pairs from 3 to 20; detector CPU time rose from
3.07 to 5.32 seconds. These are prediction-coverage counts without manual boxes,
not recall, precision or attribution accuracy. Evaluate a separate 960-input
bark-interval preset on annotated phone clips before selecting it. Bark gating
may contain its extra cost, but that speed/quality tradeoff has not been measured
on the Windows server and is not a reason to activate the older high-resolution
upscaled preset.

**Improve candidate evidence before relaxing thresholds.** Reject mouth crops
with severe occlusion, ambiguous dog ownership, implausible landmarks or
insufficient resolution. Normalize camera/head motion, retain original timestamps,
and compare each dog's temporal evidence with competing dogs. DogFLW supplies
facial landmarks; the paper does not validate a barking-source classifier.
[Primary source: DogFLW](https://arxiv.org/abs/2405.11501).

Evaluate jaw, head and body motion as separate features. Head motion can accompany
barking but also play, running or camera shake. Removing the current head-motion
control solely because it improves a few examples would be misleading. Compare
mouth-only and fused models on held-out negatives, shuffled/shifted audio and
wrong-dog crops. Measure clip-level A/V offset using independently reviewed timing;
do not search a different favorable lag for each candidate/event.

For a trained audiovisual model, TalkNet provides a useful design precedent:
temporal audio/visual encoders and cross-modal attention for human active-speaker
detection. Adapting the architecture to dogs would require dog-specific labels,
training and evaluation; human speech checkpoints are not demonstrated canine
models. [Primary source: TalkNet paper](https://arxiv.org/abs/2107.06592).

Keep an explicit unknown/offscreen state and allow multiple active dogs in the
future event schema. Acoustic clustering can help group within-clip events, but
cluster labels and breed similarity must not become individual identities.
Stereo direction is a later experiment only when microphone/channel geometry and
recording processing are understood; mono uploads cannot supply stereo direction.

The existing [AVATAR feasibility pilot](audio_visual_m3/active_barker_feasibility/README.md)
is useful negative evidence: its source-disjoint test partition qualified only
one of six sampled frames, with the other five abstaining, and only one test source
had usable supervised positive correspondence. Do not tune the app to turn those
abstentions into assignments. First expand source-disjoint, multi-dog examples and
fix candidate visibility/tracking; then freeze thresholds and measure wrong-dog
rate as well as coverage.

### Bounding boxes versus segmentation

Implement a distinct box highlight first, after source-bound attribution is
validated. Show it as an experimental suggestion with an unknown fallback; never
pick the only visible dog merely because a bark exists. Ensure each sub-event's
time range maps to the same final visual ID used by rendering.

SAM 2 supports prompted image/video segmentation and could provide masks for
already selected dog tracks. A mask answers which pixels belong to a dog, not
which dog vocalized. New dependencies/checkpoints and a bounded GPU pass would
need review; do not modify the shared Approach 1 CUDA environment. It is lower
priority than timing and source attribution.
[Primary source: SAM 2](https://github.com/facebookresearch/sam2).

## Acceptance plan

Create an owner-representative evaluation set spanning quiet/distant calls, dense
bouts, simultaneous dogs, a silent visible dog with an offscreen barker, panting,
speech/TV/toys, camera movement, occlusion and variable-rate phone footage. Define
one bark consistently and allow annotators to mark source identity as unknown.
Use dog- and session-disjoint splits; tune thresholds on validation only.

Report interval coverage and per-bark precision/recall separately, false alarms
per minute, onset/offset error, missed quiet calls, and merged/split calls. For
attribution report correct/wrong dog, unknown rate, overlap performance and
coverage-versus-error curves. Include latency, peak memory and actual detected
frame count. Synthetic tests validate contracts, not these accuracy claims.

Before claiming accurate visible timing, validate the existing renderer's
constant-rate output against the source audio for variable-rate and offset clips,
or preserve original presentation timing in rendering. The current gate uses
original frame spans; it does not establish physical lip sync in the encoded file.

The next research experiment should compare the unchanged Cnn6 baseline with one
reviewed frame-level model on that set, with frozen decoding settings for the
held-out split. Select it only if quiet/dense recall improves at the agreed false
alarm budget. No accuracy percentages or expected speedups are promised here.
