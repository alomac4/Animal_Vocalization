# Nondeployed active-barker feasibility head

The current app request needs a real producer of per-dog source matches. The
[primary-data review](../../audio_visual_model_review/active-barker-app-readiness.md)
found published human-verified AVATARsource boxes. A complete boundedmetadata
survey examined68candidateclips/61YouTube sources,314JSONmembers. Nine sources
have30Multi-Entity Bark referenceframes. Sourcevideos were never redistribut-ed;
localpartialZIPextraction verifies size/CRC/SHA. No ownerbenchmark was used.

The first survey attempt rejected24cachedexamplefiles because the earlier
example export pretty-printed JSON, changing originalbyte CRC. Those examples
were preserved; byte-exactmembers now reside separately in survey-annotations.
The completed secondpass verified314/314members. No full archive downloaded.

[Predeclared protocol](../../audio_visual_model_review/ACTIVE_BARKER_PILOT_PROTOCOL.md):
existing frozen MobileNetV3-small features from8chronological original-frame
crops, audio-conditioned temporaldescriptors, existingdogdetector candidates,
source-disjoint5train/2validation/2test assignment. The explored i86source is
training-only. No targetbox information removes test candidates: ambiguousIoU
labels remainNone and are only excluded from binarytraining loss. Every sampled
referenceframe remains in the source-selection denominator, including missing
detections, tiny/overlapping candidates and unavailable cases.

Labels are correspondence to the publisher's human-verified Barksourcebox under
its Multi-Entity condition. Nonsource correspondence does not independently
verify a silent dog. No sparse sourcebox was interpolated into densebark labels.
Only original pixels/nativeframePTS/nativeaudio samples were used; physical
alignment and candidate identity are not independently humanverified here.
The candidateclassifier remains experimental, not a persistentdogidentity model.

## Actual training and results

Featurepreparation produced53candidate descriptors, including unknownoverlap
labels. Supervisedtrain:20(12matching/8nonmatching); validation:21(7/14);
test:4(2/2), plus ambiguous/unavailable samples retained for frameevaluation.
Two test sources were declared, but only one has usable supervised positive
correspondences. Thus this is not a meaningful broadheld-outaccuracy claim.

A zero-initialized L2linear head ran exactly100epochs on CPU in a dedicatedPTY,
printing and flushing each epoch plus train/validationloss and elapsedtime to
`progress.jsonl`. Best validationBCE checkpoint:epoch36. This tiny head fit in
0.046s on cacheddescriptors; encoder/detector/decode/acquisition cost is separate
in feature-summary.json. This is not100epochs of end-to-endCNN or video training.

- Validation:3reference matches/5qualified frames out of8sampled frames (60%
  correspondence precision;37.5%matchcoverage under the declared diagnostic).
- Test:1match/1qualified frame out of6sampled frames. The remaining5abstain.
  One accepted observation cannot establish reliable precision/generalization.
- No app assignments enabled. The prior12sourcegroup readiness requirement is
  unmet; this separate exploratorypilot does not lower or satisfy that gate.

No testthreshold was tuned and the head was not promoted into serving. The
experiment demonstrates why attaching current globalbarks to dogIDs would be
unjustified. More independent multi-dog source examples, reliablecandidate
visibility/tracking and validated temporalassociation are required. A future
producer must also bind its tracks to final rendered Dog# IDs and validate
intervallevel assignment, not extrapolate these sampledframe labels.

Localartifacts: `/workspace/av_m3_artifacts/avatar-active-barker-features-v2` and
`/workspace/av_m3_artifacts/avatar-active-barker-head-100epochs`. Weights/features
remain local; report/checkpoint hashes and full100epoch log are retained here.
Scripts: `scripts/prepare_avatar_barker_features.py`,
`scripts/train_avatar_barker_pilot.py`, `scripts/survey_avatar_dog_sources.py`.
