# M1 CPU baseline checkpoint

The owner explicitly approved the complete plan on 2026-11-05. This checkpoint
uses that authorization within M1's budget; no further general model permission
is pending. M1 acceptance remains incomplete because strong boundary evaluation
and a separately evaluated refinement model are absent. No M2 work is included.

## Compatibility decisions

PyTorch 2.7.1+cpu / torchvision 0.22.1+cpu match the existing framework versions
without downloading CUDA libraries or using live GPUs. PANNs Cnn6 is the small
first comparator: 23,698,321 checkpoint bytes. Its MIT source is reduced to the
Cnn6 dependencies, with original license preserved. Training is explicitly
rejected, and checkpoint loading uses `weights_only=True` with strict tensor keys
and an expected SHA-256. No remote model code is imported at runtime.

Experimental audio dependencies: torchlibrosa 0.1.0, librosa 0.11.0, scipy 1.16.3,
numpy 1.26.4. The existing sandbox visual tests use opencv-python 4.11.0.86 so
newer OpenCV cannot force NumPy 2. These choices do not modify host environments.
Full observed package snapshots are in `configs/audio_visual.m1.*.freeze.txt`.
They are reproducibility records, not a single combined serving requirements file.

YAMNet uses `/opt/venv/yamnet-env`, TensorFlow CPU 2.15.1, and bundled Keras 2.15.0.
This is an isolated comparison because the official code expects Keras 2 and
TensorFlow is not an existing serving dependency. Vendored code changes only the
relative feature import and uses bundled `tensorflow.keras` instead of separately
installing `tf_keras`. No TensorFlow package is installed into the primary venv.
The 15,296,092-byte HDF5 weight file is not a Python pickle and is hash checked.

Sources and licenses:

- PANNs source: MIT, pinned revision in acquisition.json; LICENSE retained.
  Checkpoint: Zenodo record 3987831 declares CC BY 4.0, separately recorded.
- YAMNet source: Apache 2.0, pinned revision and LICENSE retained. Weight URL is
  the official Model Garden release. The accessible official README/card links
  the checkpoint but did not independently expose artifact-specific license text
  in this session; **no shipping/redistribution approval is claimed for weights**.
- ESC-10 fold 5 subset: CC BY 3.0, with original clip-specific attribution in
  ESC10_ATTRIBUTION.md. Audio files are not bundled in Git.
- Barkopedia: metadata/card has no explicit license grant; data not acquired.

## Run

From the repository root, after reproducing the recorded environments and acquiring
hash-matching local artifacts described in acquisition.json:

```sh
/opt/venv/bin/python scripts/benchmark_audio_visual.py \
  --source /path/to/input.mp4 --config configs/audio_visual.m1.panns.json \
  --output /workspace/av_m1_artifacts/runs/new-run --dry-run

/opt/venv/bin/python scripts/benchmark_audio_visual.py \
  --source /path/to/input.mp4 --config configs/audio_visual.m1.panns.json \
  --output /workspace/av_m1_artifacts/runs/new-run

/opt/venv/yamnet-env/bin/python scripts/benchmark_audio_visual.py \
  --source /path/to/input.mp4 --config configs/audio_visual.m1.yamnet.json \
  --output /workspace/av_m1_artifacts/runs/new-yamnet-run
```

Config paths are explicit sandbox examples; edit artifact paths for another
workspace, retaining verified hashes. Model loading and downloads are never
triggered by ordinary tests or `--help`. Output must be a new directory. Export
files publish atomically; require `recording.json` as the run completion marker.
No persistent profiles or job/API behavior is introduced.

The pilot manifest remains `/workspace/av_m1_artifacts/esc10-pilot.json`. Its rows,
upstream revision and source identities can be reconstructed from acquisition.json.
Evaluation command (use the appropriate isolated interpreter and config):

```sh
/opt/venv/bin/python scripts/evaluate_audio_visual.py \
  --manifest /workspace/av_m1_artifacts/esc10-pilot.json \
  --config configs/audio_visual.m1.panns.json \
  --output /workspace/av_m1_artifacts/new-evaluation.json
```

## Interpretation and limits

The fixed exploratory threshold is 0.3 per coarse category. It is uncalibrated.
Parent/child class scores are max-aggregated by actual AudioSet machine IDs,
never by assuming PANNs and YAMNet share output indices. All model windows and
top classes are retained. Dog/cat/bird routing is exploratory; unconfigured animal
classes remain in raw scores/top classes rather than being relabeled as dogs.

PANNs has 1-second windows at 0.5-second hops with right-zero-padding; YAMNet has
0.96-second feature patches, 0.975-second waveform support and 0.48-second hops.
Padding counts are recorded per window. Proposals merge adjacent positive model
windows and clamp to decoded sample bounds. These are **coarse proposals**, not
precisely localized calls. No energy heuristic or call type is promoted to truth.
No event confidence or identity probability is fabricated.

The 32-clip pilot uses official fold 5, eight dog, eight rooster, eight rain and
eight clock clips. Rooster maps to bird; rain/clock to background for this restricted
single-dominant-label task. A/B derivatives share source IDs and remain in the same
fold. No fitting or threshold tuning used this fold. Both models matched 32/32
clip labels; training overlap is unknown and the pilot is too small/easy to prove
independent held-out performance. It has no cat coverage or strong event labels.
This does not establish exhaustive multi-label absence, event precision/recall,
onset/offset error, calibration, active-source attribution or identity accuracy.

Full per-clip results, hashes, timings, confusion counts and errors are preserved
in the adjacent pilot JSON files. CPU timings include decode/resample; cold import
and warm process effects differ. They are not serving latency/FPS guarantees.

Audio gaps are explicitly flagged. A decoded audio origin and contiguous clock
are required before honoring a supplied video offset. Default offset is unknown;
no frame indices are fabricated from nominal FPS or assumed zero synchronization.
AAC decode can include padding beyond the pre-encode fixture length; decoded
bounds are canonical. Missing or ambiguous media clock metadata is rejected or
left unverified. Real device drift and encoder-delay calibration remain untested.

## Strong-label continuation (2026-11-06 checkpoint)

The earlier missing-label blocker is resolved for a small experimental audio
pilot. DESED public evaluation release https://zenodo.org/records/4560759 explicitly
identifies Creative Commons source recordings and CC BY 4.0 dataset terms.
Individual uploader credits/licenses are retained in the adjacent sidecars.
Every selected interval was checked against the official DESED public.tsv.
A pinned mirror provided byte-range WAV payloads with verified hashes/clocks;
the complete primary audio archive was not independently downloaded/compared.

There are 20 test clips (32 dog + 17 cat events) and a separate 30-clip validation
subset (50 dog + 34 cat events), without shared source-video IDs or audio hashes.
That does not establish uploader/session/animal independence or absence from
pretrained AudioSet training. Other species are explicitly unlabeled, not negative.

PANNs DecisionLevelMax's native segment output is exposed before the upstream
32-times frame repetition. Its native reporting grid is 320 ms, not 10 ms accurate
onset evidence. A fixed 45-candidate validation search selected threshold 0.2,
onset shift +320 ms and offset shift zero. The frozen artifact binds source groups,
model/class-map/category-map versions. Holdout application reads source facts and
clock metadata only; annotation fields cannot drive predicted boundaries.

Strict 200 ms onset AND offset collars, one-to-one maximum matching:

| Method | TP | FP | FN | Test micro F1 |
|---|---:|---:|---:|---:|
| Cnn6 coarse windows | 0 | 33 | 49 | 0 |
| YAMNet coarse windows | 3 | 28 | 46 | 0.075 |
| Native SED, untuned | 0 | 25 | 49 | 0 |
| Validation-tuned native SED | 3 | 20 | 46 | 0.08333 |

Dog-specific tuned recall is only 2/32 (0.0625). The 32/32 earlier clip result
must not substitute for these weak boundary results. The test set was already
examined for the initial baseline pilot before postprocessing design; this remains
an exploratory report, not a blinded final evaluation. Candidate parameters were
selected only on validation, never by test labels. No probability calibration or
high-confidence source enrollment is established. Boundary errors are conditional
on matches and exclude the many misses.

The event evaluator rejects pseudo-label truth, mismatched clocks, source split
leakage, duplicate credit, incomplete run sets and unknown-negative coverage.
CLI entry points: evaluate_audio_visual_events.py, run_audio_visual_manifest.py,
tune_audio_visual_refinement.py and apply_audio_visual_refinement.py. Each supports
explicit paths/configuration, dry-run and non-overwrite publication. Source WAVs
and weights remain local; committed manifests use portable relative source paths.

M1 implementation and measurement are now reviewable, including actual SED
comparison. Boundary quality remains insufficient for trusted enrollment or
shipping localization claims, and the refined path stays experimental.

Committed subset TSV sidecars normalize CRLF to LF for portability. Provenance
hashes identify the original upstream files; normalized subsets are not claimed
to be byte-identical copies of the complete upstream tables.

## Bounded long-recording continuation

`audio_visual.m1.sed.chunked.json` explicitly enables up to 300 seconds with a
128 MiB limit per decoded PCM view. Existing SED configuration still uses its
30-second pilot limit and default16 MiB decode budget. Forward windows comprise
32 native core bins with six native context bins per side (at most14.08 seconds).
Only core outputs are emitted, with globally aligned model-sample indices and an
explicit final tail. Cancellation is checked between forwards; an in-flight
forward/checkpoint load is not interrupted immediately.

A real short-input bug was fixed: a legitimate100ms source generates a padded
native320ms score bin, which the refinement validator formerly rejected. It now
checks the declared number of padded model samples against real decoded bounds.
Padding is restricted to the final short-input bin; fabricated padding cannot
hide missing long-recording tails or bins beginning after the audio ends.

On a fixed-seed20second synthetic fixture, context-chunked and whole-window model
scores had maximum absolute difference0.0. Chunk time0.580s versus whole0.426s;
process peakRSS1,067,264KiB includes both operations and is not a per-mode memory
comparison. A45second stereo48kHz CLI fixture preserved2,160,000 original sample
frames,1,440,000 model frames and140native bins through exactly45seconds. These are
engineering timing/equivalence checks, not evidence of better animal detection.
Raw findings are in chunk-equivalence.json and long-recording-smoke.json.

Chunk/context/decode limits are in config hashes. Old frozen refinement artifacts
must not be silently reused with a different fingerprint; regenerate/audit on the
same designated validation sources before interpreting refined chunked output.
No previous held-out metrics or model-accuracy claims were revised by this change.
