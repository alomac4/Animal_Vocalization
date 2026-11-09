# Audio-visual continuation — 2026-11-06

## Actual training and evaluation

A small PyTorch temporal head was trained on cached, frozen native PANN scores;
the encoder was not trained. The previously used 30-clip validation pilot was
repartitioned by connected source groups into 20 training and 10 validation clips.
Seed 0, two CPU threads, Adam learning rate .001, 200 epochs; selected epoch 80
and threshold .7 using validation only. The training loop took .491 seconds
(excludes feature extraction/imports), peak process RSS 335700 KiB. Architecture:
527-to-16 temporal convolution (kernel 5), ReLU, 16-to-2 pointwise convolution.
Train-only normalization and positive weights; fractional original-sample targets
and masked variable-length batches. No new downloads or GPU/cloud jobs.

Frozen application to the separate 20-clip test pilot gave 2 TP, 27 FP, 47 FN:
precision .06897, recall .04082, strict 200 ms onset/offset F1 .05128. Dog recall
was 2/32; cat recall 0/17. Validation F1 was .10714. This is worse than the earlier
frozen postprocessor (.08333 test F1): the head remains disabled. Test results
were not used for another training/tuning pass. This pilot had previously been
examined for other experiments and is not a blinded final evaluation. Pretrained
source overlap is unknown; bird coverage remains unlabeled.

`event_head/` retains unchanged audit metadata and evaluation. Original absolute
artifact paths are provenance, not portable configuration. Weights remain local
under `/workspace/av_m1_artifacts/event-head-v1`; SHA-256 is
`b1e440770dab4655a93717448d679231115b99bc6a36c5c660d28474b0bb3e9f`.
The original process-start source hashes were not captured: protocol.json explicitly
records the later source snapshot and that limitation. Future runs capture source
hashes before fitting. Do not rewrite the frozen weights or interpret synthetic
unit tests as improved event accuracy.

## Independent engineering

M3 adds clock-bound audio-envelope/motion synchrony diagnostics with original PTS,
missing/occluded/tiny masks, bounded interpolation, local/global motion compensation,
lag and shuffle/mute controls. It does not decode mouth motion, learn attribution,
select a source, calibrate confidence, or turn one visible animal into an answer.

M4 adds an ephemeral, owner/job/recording-scoped acoustic profile store. Human
anchors alone form prototypes; provisional AV, acoustic, backtracked and separated
observations cannot enroll. Encoder/preprocessing/call-type versions, clean-anchor
quality, source/content/overlap deduplication, frozen snapshots, revocation,
rollback and vector deletion are enforced. Cross-recording use requires explicit
consent. Similarity is not probability; matching only returns experimental
hypotheses and never assigns identity. No actual identity encoder or household
profiles were trained or persisted. Five diverse anchors means eligible for
validation, not trusted.

M5 adds a hash-chained ephemeral suggestion ledger: dry-run default, immutable
human evidence and frozen profile versions, no same/overlapping waveform evidence,
no online future anchors, dependency invalidation, idempotent repeated passes,
conflict blocking, rollback and deletion. Suggestions remain pseudo-labels. The
bridge exercises the actual M4 store; future callers must hold a transaction lock
across profile mutations and ledger reconciliation. There is no durable database
transaction or demonstrated retrospective identity accuracy.

M6 adds a default-off bounded separation adapter and reference-based SI-SDRi
measurement; see ../audio_visual_m6/README.md. Unordered stream IDs are not animal
identities. There is no separator checkpoint or measured separation quality.
Cooperative deadlines do not forcibly terminate arbitrary misbehaving Python
adapters; production adapters would need process isolation.

## Optional backend/mobile integration (M7)

Serving settings default to `audio_visual_enabled: false`. Explicit local
`audio_visual_config` is required when enabled; configure a pinned local PANN or
PANN SED pipeline as documented in ../audio_visual_m1/README.md. The failed head
and later research stages are not activated. No serving config or job was changed.
The normal rendered video is retained if experimental audio analysis fails.

Enabled jobs use the existing executor/cancellation/TTL lifecycle, hash uploads,
re-probe source clocks, sanitize failures and publish only validated public events.
Local media formats are whitelisted; manifest/concat dereferencing is rejected.
Authenticated `/jobs/{id}/audio-visual/jsonl` and `/jobs/{id}/audio-visual/csv`
exports verify the completion marker, fixed filenames and hashes, and use existing
leases/expiry cleanup. Raw features/config/model paths are not public exports.
Existing disabled job payloads and video behavior remain unchanged.

The optional mobile card handles unavailable/processing/failed/ready metadata,
explicitly says source animal is unknown, and allows authenticated export/share on
a user tap. Downloads support cancellation and stale-completion cleanup in the
existing private session cache. No new packages, router, native build or cloud
publication. Expo 57 sharing/legacy file-system and React Native .86 Pressable
documentation was consulted before API edits. Typecheck and 13 tests pass; package
scripts contain no lint command/configuration, so a separate lint result is not
claimed. No physical-phone integration was tested.

A real CPU PANN Cnn6 inference ran through authenticated API upload/export/deletion:
two events, both export formats, unauthenticated requests denied, original visual
fixture preserved. See real-api-audio-smoke.json. The visual renderer was a fixture;
this proves neither GPU detector/tracker execution nor phone/host deployment.

## Remaining acceptance

M1 event quality is insufficient. M2 dog identity sequences and M3 source-labeled
synchronized examples are missing. M4 requires an evaluated identity representation,
open-set/cross-device metrics and consented real anchors. M5 needs real labeled
retrospective coverage/error evaluation; M6 needs licensed reference stems and a
validated separator. M7 still needs GPU/native/host integration. M8 release and
per-species claims remain blocked by those empirical gates. Synthetic invariants
and optional app plumbing do not complete the research plan. No trusted enrollment,
source identity, behavior inference, persistent household retention or release is
claimed.
