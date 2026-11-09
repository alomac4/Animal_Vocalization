# Zenodo dog play pant pre-training check

2026-11-07. Owner supplied https://zenodo.org/records/23806945 and authorized tests before training.
Record: Dog play pant, DOI 10.5281/zenodo.23806945, CC BY 4.0.

Downloaded and verified publisher MD5 and byte sizes for sample videos (60,567,585 bytes),
annotations (123,181), metadata (7,555), README (7,855). No raw43.4GB archive or
376.7MB session audio downloaded. Local acquisition/probe reports:
`/workspace/av_m3_artifacts/zenodo-23806945/record.json` and `preflight.json`.

Parsed30 expert annotation tables in memory. All event endpoints finite,
nonnegative and strictly positive duration. Overlaps retained. Expert counts:
Bark/yelp48, Pant1294, Growl198, Grunt163, Moan33, Whine13, Other264,
Sneeze25, Shake7, Cough/woof10 (one label has trailing NBSP), Human581.
These are annotation counts, not model results. Actual second-layer files use
`.Table`, despite README examples ending in `.txt`.

Selected P-01 sample deterministically by sorted filename for compatibility only,
not after inspecting model scores. ffprobe: video stream0 and audio stream1,
both10.010s. Sample origins in full session audio are undocumented; participant
identity cannot substitute for exact clip/session alignment or visible-source truth.
Do not score accuracy by applying full-session timestamps to this sample.
Any later training split must group participant IDs before crops/windows; this
explored participant is development material. Bark/yelp is a combined class,
not clean bark-only ground truth. Panting offers a useful confounder condition.

Existing pretrained offline sparse pipeline completed successfully on this sample.
All4stages exited0; whole experiment13.048s CPU including startup,10s audio
searched and48adjacent video frames analyzed,8sparse model crops and0dense crops.
This is a compatibility/cost smoke, not warmed throughput or attribution accuracy.
See `zenodo-play-pant-sample-result.json` for actual completion results. No training
started, no serving changes, source assignment remains unknown. Training decision
requires correctly mapped labeled audio/video baseline evidence; if warranted,
new bark training must use100epochs with separate live PTY and saved progress log.

Important failure visibility: only3usable sparse mouth-motion pairs were returned
in the48frame P01 excerpt. ROI records:8fresh model predictions,3flow-propagated
proposals,8inconsistent-head-motion failures and29missing dog/previous-region
records. Passing pipeline execution does not establish useful mouth coverage.
This localization/visibility limitation may dominate any audio-model improvement.

Follow-up execution: selected synchronized P08 video was extracted by exact
HTTP206 byte range and member CRC verification; no full raw archive download.
Its two camera views repeat the same physical dog and must be scoped separately.
P08 session-audio to synchronized-video alignment is currently unavailable, not
zero. The initial distributed waveform-match offsets disagree and similarity is
near shuffled controls; the diagnostic median is not accepted as a clock mapping.
P03 soundtrack matching subsequently succeeded:+46.35s on10msgrid acrossfive
fixeddistributedqueries; separately reviewed for development soundtrackmapping
only. See `zenodo-session-mapping/README.md`. Physical mouth/audio alignment and
visible-source ground truth remain unverified.

Actual diagnostic MP4s with selected source audio, original-frame mapping and
explicit unavailable-region reasons now exist for P01 and the original owner
clip. See `../audio_visual_m3/pilot_sequence/diagnostic_demo/README.md`.
No audio or video pixels are added to source control.

Completed positive video controls: P03camera views share identical audio and
selected originalparentframes1748..1795. Topcamera3usablemotionpairs with
18/48rawdetectionframes; bottom0pairs with5/48rawdetectionframes. Dog is visually
present in inspected topframes, so missingpredictions must not imply absence.
P13sample matches its sessionaudio by+47.97s and contains mappedBark/yelp;
only7usablemotionpairs/94trackpairslots. Its two camera views repeat the same
dog. Reports include failures, unknownsource and unverified physicalsync.

Final suites: root99passed, backend419successful with4optional model skips.
No audio training justified by current coarse proposals; mouth/source targets
remain insufficient for supervised mouth/source training.
