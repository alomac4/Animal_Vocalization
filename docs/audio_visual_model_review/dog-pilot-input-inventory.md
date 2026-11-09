# Existing local dog pilot inputs — 2026-11-07

Read-only inventory for the dog-mouth/audio pilot. No model inference, dependency
installation, dataset download, training, serving-config read or host interaction
was performed. Local media names are intentionally omitted from this report.

## Usable original video

A single original dog MP4 is present under `test_video/`. A recursive inventory
including ignored files found it; ordinary Git-aware file searches can omit it.
A restricted local FFprobe inspection succeeded (exit 0):

| Property | Inspected value |
|---|---|
| File size | 54,517,997 bytes |
| SHA-256 | `ef4d869f0bf8c86493f28f0777a4f6d2d9b3d5890aa98839b43ee22865c89c46` |
| Container duration | 157.757 seconds |
| Video | H.264, 1280 × 720 |
| Declared video frames | 4,725; not newly verified by full decode |
| Video duration | 157.657500 seconds |
| Video time base | 1/30000 |
| Declared average/rate | 30000/1001 frames/s; use actual decoded PTS for analysis |
| Video start time | 0 seconds |
| Audio | **12 distinct AAC streams**, indices 1–12; each 44,100 Hz, stereo |
| Audio stream 1 duration | 157.709932 seconds |
| Audio streams 2–12 duration | 157.756372 seconds each |
| Audio start times | 0 seconds; not an independently measured AV correction |

Multiple audio streams are important: explicitly select and record the analyzed
stream. Do not concatenate them, assume they are independent recordings, or
silently change tracks between evaluation conditions. This inspection did not
listen to the streams or establish whether they contain identical/different
material. Equal metadata is not proof of equal samples. No source-attribution,
bark interval, mouth motion or synchronization ground truth was found for this
video in the inspected records.

The existing `backend/PERFORMANCE.md` explicitly records that the original
4,725-frame source became available and was previously used for sequential
tracking comparisons. Older `backend/README.md` text about a deleted upload is
historical and does not mean this current `test_video/` copy is absent. The
previous comparison reports describe fragmented tracker IDs, not verified source
identities. No surviving reusable original-video detection-cache JSON/JSONL was
located in the inspected `outputs/` tree; worker observation spools are documented
as temporary and deleted after processing.

No upstream uploader/media redistribution grant was found in the inspected local
documentation. Existing owner-provided material can be considered for the already
authorized local experiment, but it must not be republished or called a newly
licensed public dataset. Do not infer a license from its title or presence.

## Existing detector and still-image smoke input

The existing trained one-class dog detector is present:

- `backend/assets/dog-openimages-aug-best.pt`, 18,938,522 bytes.
- SHA-256: `6822500a4bf2f503f4c16eb44c7475d7795bfbceb973a7af80d8f00f51ed34c8`.
- Documentation identifies it as the best checkpoint from the completed augmented
  Open Images dog-detector run, not the generic baseline or breed detector.
- It was hashed, not loaded or executed during this inventory. Existing checkpoint
  provenance does not imply that arbitrary new model pickles are safe to load.

There are 300 existing JPEG benchmark frames under `Benchmarks/Dog_recog_model/`:
150 in each of two collections. No adjacent JSON/CSV annotations or original PTS
metadata were found in those collection directories. These sampled images cannot
be treated as an evenly sampled video or a mouth-opening sequence.

An existing original 640 × 360 frame already has a real detector/encoder plumbing
record in `docs/audio_visual_m2/owner-frame-encoder-smoke.json` and its local
artifact counterpart. The foreground dog box is `[327,122,594,320]` (267 × 198
pixels), detector score .9113; this is a model prediction, not trusted ground
truth. Visual inspection confirms that the frame contains a side-view head and
visible open-mouth region inside that foreground crop, with another dog's head
partly overlapped in the background. It is a practical input for one mouth-model
plumbing smoke. An open mouth does not establish barking or distinguish panting.
No mouth landmarks, mouth box or vocalizer label were manufactured by this check.

The generic 576D MobileNet appearance encoder is also available under
`/workspace/av_m2_artifacts/`, but it is neither a mouth-localizer nor a dog identity
model. The licensed Koi video there cannot replace a dog vocalizer experiment.
Existing `/workspace/av_m1_artifacts/` contains audio-only pilot data and pretrained
PANN/YAMNet artifacts; those audio labels do not identify the source dog in this
video.

## Runtime and smallest concrete next experiment

Actual read-only environment check: Torch `2.7.1+cpu`, CUDA unavailable, zero CUDA
devices and no `/dev/nvidia*` nodes. Host RTX4090 timings in historical reports are
not measurements in this container. The serving worker requires CUDA; do not
restart/reconfigure it or present a separate CPU smoke as serving validation.

The smallest usable sequence experiment is a bounded original-video excerpt,
with one explicitly selected audio stream, original PTS retained, and existing
detector observations generated or supplied independently. Avoid forcing a known
animal count or turning detector/tracker hypotheses into source labels. Start
with the existing still for mouth-localizer compatibility, then test temporal
motion only on actual adjacent original frames. A short manual-mouth-region
condition is valid for hypothesis testing if explicitly marked as oracle/local
annotation and independently reviewed; it is not automatic mouth detection.

A 157-second full clip exceeds the default 30-second SED forward pilot. Existing
chunked audio configuration supports recordings up to 300 seconds, but a short
excerpt is the lower-cost initial experiment. Preserve excerpt-to-original sample
and PTS offsets rather than resetting unrelated audio/video clocks to zero.

Remaining blockers for an accuracy claim: reviewed bark/source/mouth annotations,
explicit audio-track selection and AV alignment, validated mouth-localizer or
transparent manual-region condition, and a held-out source/session split. None
requires retraining the already available dog detector merely to begin a local
plumbing experiment.
