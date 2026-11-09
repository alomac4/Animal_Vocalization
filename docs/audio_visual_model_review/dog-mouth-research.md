# Dog mouth-motion model research — 2026-11-07

Recommendation: keep the existing dog detector/tracker, evaluate a small released
DogFLW face/landmark model in an isolated process, and initially measure motion in
a manually checked mouth region. Do not train a new detector or infer barking from
an open-mouth image alone. No weights downloaded, software installed, inference
run, or behavior accuracy measured in this research task.

## Closest pretrained anatomical candidate

The publisher's [dog-face-landmarks model card](https://huggingface.co/hugocornellier/dog-face-landmarks/blob/ffe69649279e0c226e7061f917550ca8608abbfe/README.md)
describes two TFLite models: a face localizer and 46-point dog facial landmarks.
Both weights have explicit CC BY-NC4.0 terms; training code is Apache2.0. This
fits noncommercial research subject to those terms, not unrestricted distribution.

Pinned revision: `ffe69649279e0c226e7061f917550ca8608abbfe`. HF tree metadata:

| File | Bytes | SHA-256 / Git LFS object ID |
|---|---:|---|
| dog_face_localizer.tflite | 17,268,364 | bf13f179335cec6046f5f158e218d4f5ef577f04af2896dbe8afbddc1e814b9d |
| dog_face_landmarks_full.tflite | 11,549,008 | 4036cd3d332f75be99e267b414ab74e08d4c3a2d4e123d5df7db543b995dcaca |

Localizer input: RGB float32 `[1,224,224,3]`, `[0,1]`, square letterbox. Output:
normalized xyxy in letterboxed coordinates; invert that transform. Landmark input:
RGB float32 `[1,384,384,3]`, face box with10% margin, resized square. Output:
`[1,92]`, normalized x/y pairs relative to that crop. Scaling to255 is internal.
No per-landmark visibility confidence is advertised by this coordinate interface.

This is TFLite, not a ready PyTorch checkpoint. Existing isolated TensorFlow2.15.1
may supply `tf.lite.Interpreter` without new packages; actual operator compatibility
must be smoke-tested. Do not import TensorFlow into the serving/PyTorch process or
assume the publisher's LiteRT performance applies here. The localizer returns one
face, so run separately within each existing dog's crop; reject cross-dog crops.

The [package's explicit model license](https://github.com/hugocornellier/dog_detection/blob/ba74ebd42cc3f501c55ab7c3078ceed9f1790f5b/assets/models/LICENSE.md)
also covers both localizer and landmarks under CC BY-NC4.0. No new license
acceptance, author contact or commercial clearance is implied here.

## Important landmark-index uncertainty

The [Dart landmark definitions](https://github.com/hugocornellier/dog_detection/blob/ba74ebd42cc3f501c55ab7c3078ceed9f1790f5b/lib/src/types.dart)
call indices32–45 `mouthChin0` through `mouthChin13`, without exact upper/lower lip
semantics. However, the [training inference renderer](https://github.com/hugocornellier/dog-face-landmarks-training/blob/82097b5f5368b137c54c69e7361e1509b3cf6330/scripts/infer_dog_landmarks_tflite.py)
groups32–34 with the nose tip and35–45 with the mouth; some comments contradict
the renderer's groups too. Therefore do not implement a guessed mouth-aperture
formula or treat all32–45 as verified lips. Inspect overlays against the
[DogFLW paper's Figure1 and annotation manual](https://pmc.ncbi.nlm.nih.gov/articles/PMC12218811/)
and manually verify the exact anatomical index mapping before selecting lip pairs.
The paper supports facial-coordinate time series as movement evidence, but its
reported behavior case studies do not establish bark attribution in our videos.

The coordinate envelope of publisher-rendered mouth indices35–45 can propose a
coarse mouth-region rectangle, but only as a provisional ROI requiring manual
overlay review. It does not define upper/lower lips or mouth aperture, and a
wrong face/head pose can place the entire predicted ROI incorrectly. For the first
experiment, a manually reviewed mouth-region rectangle may be used for motion extraction. Clearly label this as manual/localization-oracle evidence.
Facial predictions remain predictions, not human source labels. Occluded anatomy
may still receive predicted coordinates; do not count those as observed mouth
movement. Perspective, muzzle morphology, blur and head rotation need explicit
quality checks and unavailable states.

## PyTorch alternative, with actual jaw landmarks

[DeepLabCut's pinned quadruped schema](https://github.com/DeepLabCut/DeepLabCut/blob/fa5a8c36100c85300b7d4a534deb38d7bd8b2fa8/deeplabcut/modelzoo/project_configs/superanimal_quadruped.yaml)
contains `upper_jaw`, `lower_jaw`, `mouth_end_right`, `mouth_end_left` among39
body parts. Its top-down PyTorch model can conceptually reuse dog crops. This is
more relevant than ordinary AP-10K pose: the [AP-10K keypoint schema](https://github.com/open-mmlab/mmpose/blob/main/configs/_base_/datasets/ap10k.py)
has eyes/nose/body joints and lacks separate jaw/lip aperture points.

The [SuperAnimal official model card](https://huggingface.co/mwmathis/DeepLabCutModelZoo-SuperAnimal-Quadruped/blob/1ad30fb80cd666f1e5c91578d1cf63bccfa84f80/README.md)
limits weights to academic/noncommercial research under modified-MIT terms;
this is not ordinary unrestricted MIT. It also cautions against zero-shot use
where precise keypoints are required. Metadata at that revision lists
`superanimal_quadruped_hrnet_w32.pt`118,094,850bytes and
`superanimal_quadruped_rtmpose_s.pt`24,394,391bytes. Checkpoint-specific jaw
quality is untested here. Full DeepLabCut adds a new toolbox and dependencies;
its code license is LGPLv3. Do not bulk install or invoke its auto-downloader for
this pilot. Prefer the smaller isolated anatomical candidate first, then review a
minimal local-only PyTorch adapter if precision/compatibility warrants it.

## Concrete baseline and controls

1. Preserve original PTS and track ownership from existing boxes. Obtain a checked
   face/mouth region and retain the complete body/face/crop coordinate transforms.
2. Compare tracked mouth-region pixel motion with audio activity around bark
   proposals. Stabilize using non-mouth head features, retaining both local and
   global motion so camera/head movement cannot masquerade as mouth motion.
3. Once lip indices are verified, additionally compare normalized upper/lower-lip
   separation and its temporal changes. A fixed anatomical distance must not be
   compared blindly across breeds, pose or crop scale.
4. Test panting, yawning, eating/licking and silent opening as negatives; use
   shifted/shuffled/muted audio controls and whole-dog-motion comparisons. These
   are confounders to distinguish, not new behavior output classes.
5. Keep unknown/ambiguous for tiny, obscured, unmatched or multiple plausible
   mouths. Evaluate source attribution and processing costs separately. No
   generalization, calibration, biological intent or production-readiness claim.

Documentation-only verification: primary-source URLs and pinned file metadata
inspected; no runtime/dependency/weight changes. Model quality and operator
compatibility remain untested.


## Primary-agent follow-up: actual isolated compatibility smoke

Following the metadata research, the primary agent acquired only the two pinned
TFLite artifacts (28,817,372 bytes total) plus model card/license for noncommercial
local research. No new package, framework upgrade, remote code, training or
serving/mobile integration. See dogflw-acquisition.json for hashes and attribution.
The metadata-only statements above describe the research agent's task; this
follow-up supersedes compatibility being untested.

Both models ran using tf.lite.Interpreter in existing isolated TensorFlow2.15.1,
two CPU threads, on the existing original640x360 benchmark frame and prior dog
detector crop[327,122,594,320]. Localizer output[1,4]; landmark output[1,92], all
finite, zero points outside the normalized crop. First invokes were .018084s and
.109096s; allocations .070160s/.035122s. Total primary-script wall4.022737s includes
two separate TensorFlow process startups and preprocessing; this is not warmed
pipeline latency or FPS. Exact report: dogflw-one-frame-smoke.json. Weights and
private visual overlay remain local under /workspace/av_m3_artifacts/dogflw.

Manual diagnostic-overlay inspection shows predicted coordinates around the
foreground dog's head/mouth, with profile/occluded-point uncertainty. No annotated
landmarks or source labels were available, so no landmark error, mouth-opening
accuracy or vocalizer result was measured. Mouth-index semantics remain unverified;
no aperture formula or trusted enrollment was enabled. Model runs are actual;
accuracy remains unknown. The image was not added to the repository.

Reproduce the smoke using the primary venv and an explicit original image/dog box:

```sh
/opt/venv/bin/python scripts/smoke_dog_face_landmarks.py \
  --image /path/to/existing-original-frame.jpg --dog-box 327 122 594 320 \
  --models /workspace/av_m3_artifacts/dogflw \
  --tensorflow-python /opt/venv/yamnet-env/bin/python \
  --output /path/to/new-smoke-report.json
```

The script verifies fixed artifact hashes/sizes, bounded RGB image/input shapes,
finite outputs and coordinate transforms; enforces isolated process timeouts; and
refuses existing output paths. It is an offline experiment, not a hardened serving
interface. Models remain explicitly noncommercial; no redistribution or commercial
clearance was granted by completing a local research smoke.
