# P13 sample: audio mapping and visual coverage

2026-11-07. One additional sample only, requested by owner-authorized parent.
Extracted existing local sample ZIP member`P-13_10s-sample.mp4` with bounded
uncompressed size2,126,585bytes and ZIP CRC verification; no network download.
Source SHA256a603e1275f10f28c998e277c6d5660d8b9866d7a1472a524ba4d3d8010d12084.
Video1920x1080,30fps,10s; explicit audio stream1. Dataset CC BY4.0.

## Soundtrack mapping

Using the existing mapping helper's150–3000Hz filtered log-RMS envelope at100Hz,
matched five fixed distributed2s chunks of sample embedded audio against the
existing P13session1 WAV. Every query produced the same mapping:

`session_audio_time = sample_embedded_audio_time +47.97seconds`

Correlations0.95994–0.99508, whole10s correlation0.98589; whole-reference distant
alternative0.55209. Distributed shuffled-control maxima0.58905–0.76119 and
query distant alternatives0.70197–0.91503. Offset span0on10ms grid. These are
strong soundtrack-matching diagnostics, not sample-accurate physical camera/lip
alignment or visible-source labels. No automatic offset acceptance was written.

Full-session expert annotations overlapping that diagnostic interval include
one Bark/yelp at session53.671893–53.988197s, corresponding approximately to
sample5.701893–6.018197s. Human vocalizations occur around sample5.29–5.44s
and8.04–8.77s. No Pant label overlaps this sample. A bark-only interpretation is
not justified because the expert category combines Bark/yelp.

## Existing pipeline test

Existing fixed pretrained sparse pipeline completed all4stages successfully:
10.893sCPU wall including startup;10s audio searched,48adjacent videoframes
analyzed at[79/15,103/15)s (5.2667–6.8667s). Bark peak window5.5–6.5s score0.50236
covers the mapped expert event. Existing detector yielded64observations in two
temporary tracklets,13fresh face/landmark crops;7usable provisional mouth-motion
pairs out of94possible tracklet-pair slots. Unavailable pairs:72missingregions,
9headmotioninconsistent,5insufficientsharedregion,1tinymouth. No newtraining.

Preview inspection confirms the sample is a two-camera composite of the same
interaction, with top and bottom panels and sidebars. Two detected image dogs or
temporary tracks must not become two physical animals. This whole-composite smoke
is a diagnostic failure exposure; sparse usable motion coverage remains low.
Views need explicit independent image-coordinate handling before meaningful
multi-animal attribution analysis. A sole real dog still does not establish the
sound source. No source assignment, visibility truth or calibrated accuracy.

Rendered48-frame diagnostic with selected embedded audio at local path:
`/workspace/av_m3_artifacts/zenodo-23806945/p13-sample-demo/diagnostic-with-audio.mp4`.
The renderer captions sourceunknown and synchronizationunverified. The first-frame
preview was inspected; derived media remain local and were not published.
Machine-readable results: `zenodo-p13-sample-summary.json`. Existing tested code
was reused; no environment, serving or checkpoint changes.
