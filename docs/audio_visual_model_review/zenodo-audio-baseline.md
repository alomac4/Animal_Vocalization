# Zenodo play-pant: fixed pretrained audio diagnostic

Executed 2026-11-07 before any adaptation. Dataset record
https://zenodo.org/records/23806945, CC BY4.0. Model: existing pinned PANN Cnn6,
one-second windows /0.5s hop, shared existing general-animal→dog-bark hierarchy,
route threshold0.2 and bark threshold0.3. No threshold fitting or training.

## Actual results

| Session | Role | Bark/yelp events hit / annotated | Candidate windows | Pant events overlapped by candidates / annotated |
|---|---|---:|---:|---:|
| P03 session1 | Development |21/21|50|22/54|
| P13 session1 | Exploratory heldout |7/7|10|3/24|
| P11 session1 | Exploratory heldout |1/1|1|1/57|
| P04 session1 | Development negative control |0/0|0|0/16|
| P15 session1 | Exploratory heldout negative control |0/0|0|0/5|
| P08 session1 | Mapping negative control |0/0|0|0/56|

A hit means any positive temporal overlap with a candidate window, not an event
boundary match or collar-based F1. All61candidate windows overlap an annotated
Bark/yelp event; this does not establish calibrated precision under incomplete
labels. Pant-event overlaps on bark-containing sessions can reflect neighboring
or concurrent events and coarse window supports. No extra bark proposals occurred
in the three bark-free sessions containing77pant annotations.

Candidate-window union totals44.5s, annotatedBark/yelp union17.258410s,
intersection16.928471s. Candidate support outside these annotations27.571529s;
annotated support missed0.329939s. These broad supports are unsuitable as precise
onsets/offsets, despite all29event overlap hits. Actual data and per-session
intervals are in `zenodo-audio-baseline-summary.json`.

Participants were chosen by expert annotation presence before scoring: P03 has21
Bark/yelp annotations, P13has7, P11has1. P01was excluded because its compressed
session alone exceeds the60MB partial-download budget and it was already explored
visually. These are exploratory participant-separated diagnostics, not a random
sample or final test. Only48Bark/yelp events occur in the entire expert annotation
layer, and the category combines barking and yelping. No clean bark-only accuracy
or visible-source accuracy is established. No additional audio training is
justified by these initial coarse-proposal results; focus next on original-clock
video mapping and mouth visibility/localization.

## Acquisition, reproduction and limitations

Only44,065,011network bytes were needed for the initial partial audio extraction,
including directory/header overhead. HTTP206and exactContent-Range are required;
ignored or oversized requests fail before body consumption. Every extracted WAV
matches its ZIP member size and CRC, and local SHA256is recorded. Publisher
archive MD5cannot be verified without downloading the full376.7MB archive;
no such full archive download occurred. All six selected WAVs together expand to
108,289,152bytes. Re-runs verify cached member CRC and fetch only the directory.

```sh
/opt/venv/bin/python scripts/evaluate_zenodo_dog_audio.py \
  --root /workspace/av_m3_artifacts/zenodo-23806945
```

Local artifacts include `audio-acquisition.json`, full per-session reports,
`pretrained-audio-baseline.json`, six527score NPZ caches and
`raw-score-provenance.json` with checkpoint config/class map hash. Full raw feature
caches are not committed. Current reports retain original source/session identity;
no dog is assigned a sound merely from visibility or single-dog session metadata.
No serving, environment, host or checkpoint changes occurred.

A first diagnostic attempt failed on existing rational clock string`1/2`; this
was fixed with explicit Fraction parsing and a regression test, then all six
sessions completed. Failed logs remain local. Twelve focused tests cover bounded
range acquisition, ignored/wrong ranges, download cap, member cap, cached CRC,
path handling, truncated directory, annotation expansion/nonfinite endpoints,
native rational clocks and union support counting. Full root99tests passed.
