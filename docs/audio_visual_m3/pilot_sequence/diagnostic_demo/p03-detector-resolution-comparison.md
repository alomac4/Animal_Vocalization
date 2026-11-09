# Fixed-source detector input size comparison

2026-11-07. Exploratory diagnostic on the same P03 top-camera excerpt; counts
measure prediction coverage and cost, not detection accuracy or attribution.
No training, threshold adjustment or serving change. Default offline input size
remains640; explicit options are640,960and1280. Only960was compared with the
existing640run;1280was not run.

Both conditions use the identical960x540derived video, original48frame pixels,
frame indices248..295, native PTS, audio PCM/model PCM and audio-score windows.
All tracking configuration fields except detector input size are equal. The
content-bound tracker run ID correctly changes with input size. Source snapshots
and equality checks are in `p03-detector-resolution-comparison.json`.

| Measurement | Input640 | Input960 |
|---|---:|---:|
| Raw predicted boxes |21|52|
| Frames with raw predictions /48 |18|43|
| Frames with tracked boxes /48 |7|38|
| Sparse face-model crops |2|7|
| Available provisional mouth-motion pairs |3|20|
| Detector inference CPU seconds |3.0667|5.3171|
| Full pipeline seconds including startup |9.1566|11.0926|

The increased input size gives more provisional tracked/motion observations at
higher measured cost on this short clip. There are no manually reviewed boxes,
so these figures do not establish recall, precision or correct dog localization.
The original source pixels are unchanged; larger inference adds no real image
detail and does not prove improved mouth resolution or source attribution.
Source remains unknown. Single CPU timings do not establish warmed or GPU speed.

New run local output:
`/workspace/av_m3_artifacts/zenodo-23806945/p03-topview-pilot-imgsz960`.
Actual completion report retained as `p03-detector-resolution-960-experiment.json`.
Both historical640runs and all their files remain unchanged.

Validation:13tests passed in
`python -m unittest backend.tests.test_av_detector_resolution backend.tests.test_av_dog_pilot -v`.
Tests cover both entrypoint defaults/allowed sizes, rejection of unbounded or
noninteger programmatic inputs, distinct scoped tracker identity and existing
pilot provenance/abstention invariants. The actual run verifies driver forwarding,
reported detector configuration and successful sparse inference/analysis.

Reproduce using the existing command plus `--detector-imgsz 960` and a new output
directory. The option is offline-only and does not alter serving config/checkpoints.
