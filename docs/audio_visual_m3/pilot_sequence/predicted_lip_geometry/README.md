# Documented-pair predicted lip geometry

The primary author sheet and pinned model training schema now support zero-based
38=upper middle lip and41=lower middle lip. Evidence and remaining schema caveats
are in `docs/audio_visual_model_review/dogflw-anatomy-followup.md`. Coarse35..45
also includes nose, whisker pads, chin and tongue; it is not a pure mouth group.

Added `backend/audio_visual/lip_geometry.py`, restricted to the exact reviewed
landmark model SHA256. It measures Euclidean38–41distance in original-source
pixels, normalized by the RMSradius of predicted landmarks0..34. The denominator
includes ears/brows/eyes/snouts/nose; it is not a rigid-head model or anatomical
calibration. This fixed normalization was selected before inspecting numeric
results. It is invariant to common2Dtranslation, rotation and scaling, and remains
sensitive to pose, perspective, moving ears, fur and prediction error.

All coordinates are model estimates. Hidden points may be estimated; per-point
visibility is unavailable (`null`). These numbers are not observed physical jaw
aperture, a mouth-open classifier, bark confidence or source identification.
No threshold, model training, sparse-keyframe interpolation or source inference
was introduced.

`analyze_dog_lip_geometry.py` ran on the actual dense P03 top-camera cache at
inputsize960. It validates preparation/manifest/prediction hashes, reviewed model
hash, recording/frame/track identities and native clocks. Every referenced crop
hash is checked and its RGBpixels must equal the corresponding ROI of the hashed
original BGRframe. The dense cache's38predictions produce38numeric per-frame
separations in48frame slots, and35numeric adjacent changes in47pair slots.
Missing derived-source frames248–252,271–272and275–277 remain explicitly
unavailable. This includes the acoustic-event onset region; aggregate counts do
not imply the whole event was observed. These derived-source IDs remain separate
from full-parent-video frame IDs, connected by the view-mapping report.

The output includes exact per-frame PTS/timebase/duration, predicted pixel distance,
normalization radius and normalized separation. Signed and absolute adjacent
changes have distinct units; they are not velocities, separation values or
probabilities. Nonadjacent frames, cadence gaps and unavailable observations do
not produce a change value. The cached-analysis wall time in `summary.json`
excludes all previous decode/detection/dense-landmark inference and is not
end-to-end throughput. Audio association/source scoring is not performed here.

Actual output: `/workspace/av_m3_artifacts/zenodo-23806945/p03-topview-dense-imgsz960/predicted-lip-geometry-final.json`.
Full measurements and a source-hashed summary are retained beside this README.
No source pixels are committed.

Validation:14focused tests passed with
`python -m unittest backend.tests.test_av_lip_geometry -v`.
They cover the pinned model, pair specificity, similarity invariance, degenerate
geometry, unavailable quality/occlusion/tiny/missing predictions, a real numeric
zero without a closed-mouth decision, signed changes, gap preservation and
rejection of alternate recording/frame/track binding.

## Fixed audio controls and native-clock plot

A subsequent cached analysis applies the existing synchrony library to the
absolute adjacent change in normalized predicted lip distance. It preserves
missing values and distinct feature units; the normalization radius is not
subtracted as a global control because its units differ. Primary physical
alignment remains unverified and produces null correlation. A separate explicit
container-zero-offset diagnostic gives correlation-0.00769 on54resampled feature
gridpoints(67.5%coverage), versus-0.05044shuffledaudio; muted audio produces
unavailable correlation, not zero. These54gridpoints are not54independent
frames. Fixed shift diagnostics are retained without selecting a winninglag.
This does not establish useful mouth/audio synchrony or source attribution.
The plot also shows predicted lip-distance peaks outside the labeled bark and
missing onset frames. Pose/panting/model error remain confounders.

`audio-controls.json` binds the subsequent analyzer/module/mapping-review hashes;
the earlier full measurements/summary retain their historical source snapshots.
`predicted-lip-timeline.png` contains numerical plots only, without source pixels.
Its provenance binds geometry, parent/derived source mapping and the separately
mapped expert acoustic context. Orange is Bark/yelp, gray is Pant.

```sh
/opt/venv/bin/python scripts/plot_dog_lip_geometry.py \
  --pilot /path/to/p03-topview-dense-imgsz960 \
  --geometry /path/to/predicted-lip-geometry-controls.json \
  --view-mapping /path/to/view-mapping.json \
  --acoustic-context docs/audio_visual_model_review/zenodo-p03-excerpt-acoustic-context.json \
  --output /path/to/new-plot-directory
```

The actual plot was inspected. Real CLI checks reject a mismatched preparation
hash before writing and refuse to overwrite an existing artifact. Neither
acoustic context nor the numerical model output becomes visible-source truth.
