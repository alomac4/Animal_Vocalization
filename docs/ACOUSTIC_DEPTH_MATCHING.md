# Acoustic signature and bark-frame depth matching

## Status

This is an opt-in, uncalibrated research gate. It is implemented but disabled in
the example configuration. It has synthetic policy tests, not measured dog-source
accuracy. It does not turn breed compatibility, loudness, visual proximity, or a
single visible dog into an identity.

## Implemented high-precision path

The existing matcher remains the authority:

1. A mouth/audio synchrony hypothesis is the only way to seed a provisional
   same-video dog signature.
2. At least two content-distinct, nonoverlapping anchors are required. A new anchor
   must now agree with every prior anchor, preventing gradual signature drift.
3. Signature fallback still requires a visible dog, sufficient frames, signature
   similarity and margin, and supported visual/audio breed compatibility.
4. When the new gate is enabled, each anchor also needs a stable Depth Pro median
   from at least two unpadded bark frames and a bark level at least twice the local
   background. Clipped, weak, missing, or unstable measurements remain unavailable.
5. The anchor calibration is the median of `event_RMS * visual_depth_metres`. For
   a later bark, `calibration / event_RMS` is a relative acoustic distance estimate.
   Pressure amplitude approximately follows `1/r` only under free-field assumptions;
   this is not an SPL measurement.
6. The signature suggestion survives only when the relative acoustic distance and
   current Depth Pro depth agree within the configured log-ratio gate. This evidence
   can reject a suggestion but can never create one.

Depth samples are private job-side evidence bound to the source hash, original frame
index, source tracklet, final display dog and visual run. They inherit job deletion
and expiration. Only bounded estimates for a surviving suggestion reach the API.

## Why this is deliberately conservative

Absolute distance from one bark is unidentifiable without a calibrated microphone,
known camera audio processing, and the dog's emitted source level. Phone AGC,
compression, wind/noise suppression, bark effort, head direction, walls and ground
reflections all violate a simple inverse-distance model. Depth Pro estimates axial
surface depth, while sound follows a path to the microphone. The paired check is
therefore useful only as weak same-clip contradiction evidence.

## Measured premise check (November 23, 2026)

The premise was tested on real single-source recordings: 248 bark pulses (v2b peak
model) from 12 single-dog scenes of the `single dog.mp4` compilation, each with the
dog's tracked box and an Apple Depth Pro box depth from the source frame. Within a
dog, bark loudness should fall about 6 dB per doubling of distance if the method works.

| Within the same dog | Value |
|---|---:|
| Bark-to-bark loudness spread (robust / sd) | 2.2 / 9.0 dB |
| Same, after the 1/r distance correction | 2.6 / 9.0 dB |
| Correlation, loudness vs −20·log10(depth) | 0.12 |
| Scenes with >2× distance change: near half vs far half | +0.4, +0.4, +0.9 dB (1/r predicts ~6–8 dB) |

The distance correction does not reduce the per-dog loudness spread; it slightly
increases it. Phone/clip loudness processing (AGC, compression), bark effort and
head direction dominate distance. With this noise, choosing between two calibrated
dogs from loudness and depth would need about a 3× distance ratio for 70% accuracy
and 5× for 80%. Depth-based backtracking from confirmed barks was therefore **not**
added, and this gate should stay disabled. Analysis scripts are in
`Animal_Vocalization_Approach2_data/attribution/` (`depth_samples.py`, `depth_run.py`,
`depth_physics.py`, `depth_physics2.py`). Limits: compilation clips, most scenes have
little distance change (only 3 exceed 2×), and the user's own phone videos are untested.

## Opt-in configuration

The server must already select bark-interval detection and Depth Pro distance. The
audio-visual matching configuration additionally accepts:

```json
"acoustic_depth_consistency": {
  "enabled": true,
  "minimum_anchors": 2,
  "minimum_depth_frames": 2,
  "minimum_consistency": 0.5,
  "maximum_depth_dispersion": 0.35,
  "minimum_signal_to_noise": 2.0
}
```

`minimum_consistency: 0.5` corresponds to allowing approximately a factor-of-two
distance disagreement. These are untuned research defaults, not calibrated gates.
Do not activate them in a live configuration without a reviewed annotated A/B run.

## Higher-accuracy work that still needs data

The next improvements should be evaluated in this order:

1. Build dog-source ground truth with bark onset/offset, visible dog identity,
   offscreen/unknown, simultaneous sources, distance references and hard negatives.
2. Measure per-dog verification ROC/PR, false assignment rate, correct/wrong/unknown
   attribution, and coverage. Report abstentions separately; do not optimize only
   the number of assigned intervals.
3. Replace the five-breed classifier embedding with a dog-identity metric encoder
   trained using dog-disjoint splits and multiple bark types. Current features were
   never trained for individual verification.
4. Use multiple event-local views and require consensus across anchors rather than
   relying on one two-second crop. Include household-confusable dogs as hard negatives.
5. Calibrate thresholds per recording condition on held-out dogs. Keep microphone,
   codec and session shifts outside the training folds.
6. Evaluate per-channel bark scoring before source separation. Separation outputs
   are acoustic slots, not dog identities, and artifacts can corrupt signatures.
7. Improve visual track continuity and mouth visibility/pose gates. A fragmented or
   incorrectly merged visual dog ID invalidates otherwise good acoustic evidence.

No accuracy improvement should be claimed until the same annotated clips show a
lower wrong-dog rate at an explicitly reported abstention/coverage point.
