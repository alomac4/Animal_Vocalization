# Bounded active-barker feasibility experiment

2026-11-08. This experiment addresses the missing per-dog source producer. It
does not activate dog assignments in the app or qualify a production model.

The completed AVATAR metadata survey contains 30 human-verified Multi-Entity
Bark frames across nine independent YouTube sources. The previously declared
12-source minimum for a release-oriented train/validation/test partition remains
unmet. A separate, explicitly exploratory feasibility experiment can test whether
the existing frozen visual encoder has a useful source signal before acquiring
more data. Its results cannot satisfy that earlier readiness gate.

Use only the nine Multi-Entity clips. At each published annotation frame, run the
existing dog detector, preserving every candidate rather than forcing a dog count.
A candidate is a positive correspondence if its original-coordinate box has
IoU >=0.5 with the published Bark source. IoU <=0.05 is a reference-nonsource
candidate; intermediate overlaps are excluded. These labels describe association
with the publisher's sampled source box, not independently verified silence or
dense source intervals. Do not extrapolate labels between annotated frames.

Use eight chronological original frames at offsets -7,-5,-3,-1,1,3,5,7. Reject
incomplete windows, inconsistent native clocks, overlapping candidate crops and
missing classes. No enhancement, landmarks or generated labels. The reviewed
local MobileNetV3-small encoder remains frozen. Features are its mean, temporal
standard deviation, mean absolute adjacent change and audio-conditioned adjacent
change. Audio RMS uses original samples on native frame supports, with container
alignment explicitly unverified. No new framework or encoder download.

Before inspecting feature values, partition sources with a fixed SHA256 order:
the already explored i86 source is training-only; the remaining eight are ordered
by SHA256('avatar-active-barker-feasibility-v1:' + source_id), first two test,
next two validation and remaining four training. No video/session crosses groups.
Report every reference frame, missed source detection and unavailable case.

Fit one L2-regularized linear binary head on train-only normalized features,
zero-initialized weights, seed0, Adam learning rate0.001, weight decay0.01, two CPU threads, exactly100epochs.
Select the checkpoint with minimum validation BCE; do not shorten training.
Progress must appear in a dedicated PTY and a saved per-epoch log. Evaluate the
fixed test sources once after checkpoint selection. No test threshold fitting.

Report raw top-candidate reference overlap separately from an abstaining policy
(at least two candidates, sigmoid score >=0.5 and margin >=0.1). Scores are not
calibrated probabilities. The latter policy is an experimental diagnostic, not
an app acceptance threshold. Simultaneous-source frames are outside this narrow
one-active-source training condition and must not acquire a forced winner.

No automatic assignment, enrollment or benchmark claim follows from this pilot.
App events remain unassigned until a source producer is independently validated.
The owner's test_video benchmark is never used for this experiment. Acquisition
is limited to the selected ~7MB compressed video members, verified by exact206
ranges, ZIP member size/CRC and local SHA256; no full archive download.
