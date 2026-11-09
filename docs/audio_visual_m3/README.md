# M3 candidate baseline A — historical preparation checkpoint

Current continuation: [actual dog temporal sequence pilot](pilot_sequence/README.md)
adds pretrained face/landmark inference, measured original-pixel motion, controls
and sparse-flow cost comparison. The preparation-only statements below describe
this earlier candidate module; source-labeled attribution acceptance remains absent.

`backend/audio_visual/candidates.py` implements time/species-compatible observed
tracklet windows and distinct original-frame crop references. It does not run a
visible-vocalizer model or assign sound ownership, even if exactly one animal is
visible. Learned AV heads, motion/synchrony, off-screen decisions, calibration,
shuffle ablations and human source-labeled evaluation remain unimplemented.
No M3 acceptance or trusted identity memory is claimed.

Inputs use the existing typed Event, AudioClock, VideoFrame and scoped Tracklet
contracts. Original PTS presentation intervals, not nominal FPS, determine overlap.
The supplied audio/video correction is explicit; missing correction yields an
alignment abstention, never an assumed zero. Different recording/run scopes,
duplicated detection ownership and inconsistent observation/frame clocks are
rejected. Input counts and requested crop views are bounded.

The default eight views are sampled from actual observed frames around the event
with 0.5 s context. Fewer observations yield fewer distinct views and an explicit
missing-view count. There are no fabricated crops or duplicate padding. Tiny,
occluded and overlapping crops keep explicit quality flags. Missing mouth/motion
evidence is declared unavailable; it does not imply silence. Missing candidates
do not prove the source is off-screen.

Candidates are ordered only by the observed fraction of event presentation time.
Attribution scores, unknown-source score and assigned profile remain null;
`attribution_status` stays `abstained`. A visual association ID remains a separate
within-recording hypothesis. Render display IDs and stable profiles cannot replace
source tracklet identity. Original source observations remain the evidence.

Offline tests cover a single visible animal with abstention, unknown alignment,
VFR half-open boundaries, supplied offsets, absent/zero candidates, incompatible
categories, missing motion/mouth evidence, occlusion, known false-object flags,
recording/run/clock ownership and namespace mismatch. These are engineering
contract tests, not measured animal attribution accuracy.
