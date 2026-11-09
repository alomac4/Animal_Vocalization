# M2 experimental visual identity checkpoint

2026-11-06. Engineering and supplementary probes only; dog-specific milestone
acceptance remains incomplete. No serving behavior or trusted enrollment changed.

Implemented an original-detection cache contract, replay through existing trackers,
quality-filtered generic embeddings, conservative tracklet association, and official
TrackEval IDF1/HOTA evaluation. The annotation protocol is
`../VISUAL_ANNOTATION_PROTOCOL.md`; metric licensing/compatibility is documented in
`../M2_EVALUATION_COMPATIBILITY.md`. Every original frame, including empty ones,
is retained when replaying. Cache/model/source hashes and recording/run scopes are
checked before any result is accepted. Same-frame cannot-links survive transitive
merges; ambiguous runners-up, unsupported quality, incompatible embeddings and
breed-based identity assumptions cannot authorize an association.

The new code is accessible only through explicit experimental CLIs. It does not
modify worker tracking, rendering, job management, API, mobile flows or settings.
Automatic enrollment is disabled in every benchmark report.

## Frozen visual comparator

The generic comparator uses official torchvision 0.22.1 MobileNetV3 Small
ImageNet1K V1 features, 576 dimensions, normalized after average pooling. Existing
PyTorch/torchvision/Pillow provide the implementation; no new framework is added.
This is a small compatibility comparator before larger ReID models, not an animal
identity model. The 10,306,551-byte checkpoint is hash-pinned; loading is local,
strict and uses `weights_only=True`. No remote Python/model code is executed.
The source implementation has the torchvision BSD license; acquisition/source
license hashes are in visual-acquisition.json. ImageNet training-media rights are
not a blanket permission to redistribute those training images. The checkpoint
is local research material, not a shipping artifact or evaluated dog ReID model.

`owner-frame-encoder-smoke.json` records one actual original dog crop from an
existing owner benchmark frame. It verifies crop/encoder plumbing only; it does
not count all visible animals or supply identity truth/retrieval accuracy.

## Supplementary public animal probes

Primary dataset: https://zenodo.org/records/7322821, *Animal Re-Identification from
Video*, by Ludmila I. Kuncheva, José Luis Garrido-Labrador, Ismael Ramos-Pérez,
Samuel L. Hennessey and Juan J. Rodriguez. Dataset/annotations: CC BY 4.0.
Koi annotations contributed by Lucy Kuncheva. The publisher identifies original
video as Pixabay material under its separate free-use terms; no original video
or crop pixels are redistributed in this Git checkpoint.

Acquisition used bounded ranges from the primary archive, retaining original ZIP
member CRCs and SHA-256 values. About 4.1 MB of native video and 2.9 MB of publisher
crop/ZIP metadata ranges were acquired; no full large archive was downloaded.
The archive's per-member CRC and actual decoded 536-frame count were checked.
Source manifests retain licensing, selection and provenance. The original
annotation frames 1..536 map to original decoded indices 0..535; nominal FPS is
never used to reconstruct labels. Two frames with out-of-bounds annotation boxes
are masked wholesale rather than silently clamping reference truth.

This is **one koi video**, not a dog, cross-session, source-attribution or household
identity benchmark. These probes cannot pass the dog-specific acceptance gate.

### Crop retrieval before full tracking

Eight shared reference individuals, two fixed first-half gallery views and two
fixed second-half query views each: 16 gallery crops and 16 query crops. All crops
are publisher-provided manual-identity examples. No thresholds or encoder weights
were fitted. Exact gallery/query pixel duplication is rejected. Same-video halves
are not independent recording sessions, and no open-set identity result is claimed.

| Comparator | Rank-1 | Mean average precision |
|---|---:|---:|
| Existing HSV descriptor | 0.3125 | 0.41803 |
| Frozen generic visual embedding | 0.2500 | 0.35799 |

The new comparator did not improve this small supplementary baseline. It is not
promoted into serving or automatic enrollment. Full query results and similarities
are in koi-retrieval-report.json; similarities are not identity probabilities.

### Existing tracker with oracle boxes

To verify the evaluator and observe association errors independently of detection,
existing OC-SORT received only the publisher's box geometry, never reference IDs.
These are **oracle boxes**, not real detector predictions or cached detector output.
Constant input score 1 is a tracker weight, not a measured detector confidence.
534 valid original frames were scored, with 1,628 reference observations and
1,618 tracker observations. Two invalid-reference frames were empty tracker
updates and masked during evaluation. Tentative outputs are retained in this
explicit probe; production render filtering is unchanged.

IDF1 = 0.67221; HOTA = 0.72503; association accuracy = 0.52992. These are actual
supplementary results, not dog or end-to-end detector performance. The official
metric arrays, predictions and masked references are preserved. The timeline
`koi-oracle-box-timeline.png` keeps reference IDs and tracker IDs in separate panels.

## Commands

Examples require explicitly acquired local data and new output paths:

```sh
/opt/venv/bin/python scripts/benchmark_visual_identity.py --help
/opt/venv/bin/python scripts/evaluate_visual_identity.py --help

/opt/venv/bin/python scripts/benchmark_visual_retrieval.py \
  --manifest /workspace/av_m2_artifacts/koi-pilot/retrieval-manifest.json \
  --config configs/audio_visual.m2.visual_encoder.json \
  --output /workspace/av_m2_artifacts/new-retrieval.json

/opt/venv/bin/python scripts/benchmark_oracle_box_tracking.py \
  --references docs/audio_visual_m2/koi-oracle-box-references.json \
  --config docs/audio_visual_m2/koi-oracle-box-config.json \
  --output /workspace/av_m2_artifacts/new-oracle-box-report.json
```

The checked-in retrieval manifest uses portable relative paths; restore local
publisher crops and resolve `source` paths before running it elsewhere. Raw
same-detection comparison needs a complete cache plus independently computed
original-crop features, with the exact cache hash. The cached replay report
explicitly withholds IDF1/HOTA until supplied trusted reference labels are scored.

## Unmet gate

No rights-cleared, accessible dog tracking sequence with verified individual IDs
was acquired. Existing owner benchmark images do not provide those identities.
DogReID-1553 metadata is promising for retrieval but its archive was not acquired;
AnimalTrack's separate media terms were not accepted automatically. No private
credentials, host mounts, blocked-domain workaround or large dataset download was
used. Dog-specific association improvement, calibrated margins and held-out visual
identity acceptance remain unproven. Keep original conservative tracklets and
leave automatic enrollment off.
