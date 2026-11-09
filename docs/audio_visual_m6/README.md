# M6 optional separation: protocol and signal-quality foundation only

M6 is **not accepted or model-implemented** by this checkpoint. There is no
separator/denoiser model, model download, GPU experiment, saved household audio,
source-count estimator or live backend integration. The feature defaults off.
No new dependency was installed: numerical checks use the existing NumPy/SciPy
CPU environment. No pretrained checkpoint or third-party source was copied.

`backend/audio_visual/separation.py` provides explicit original-sample window,
source-stream, clean-reference and adapter-operation contracts; independent
signal-quality diagnostics; and the default-off experiment gate. It does not
pretend that detection/attribution extracts an isolated waveform.

## Invocation and ownership

A future reviewed local adapter object must expose its ID, version, optional
checkpoint SHA-256 and preprocessing mapping. No string-selected remote code,
remote model loading, download, shell command, second job manager or new framework
is introduced. `start` and `cancel` must be nonblocking, and `poll(timeout)` must
return within its supplied bound. The wrapper supplies cancellation/deadline and
rejects late results, invalid output and changed input. It cannot forcibly kill
arbitrary Python adapter code that violates that cooperative contract; a real
model adapter needs an independently tested killable process lifecycle before
production integration.

Input duration defaults to at most ten seconds; total separated output is bounded
to 64 MiB and at most eight slots. Numeric PCM is finite float32/float64 in explicit
`[sample_frames, original_channels]` shape. A broad absolute value ceiling of 1e6
prevents numerical overflow; it is not a quality/calibration threshold. Actual
full-scale sample values and peaks are reported without silent waveform clipping.
Known acoustic source count is optional; unknown count is supported. A supplied
known count is checked independently of any animal/profile identity.

Enabled work is requested only by explicit overlap, noisy or ambiguous context;
single-source status alone does not trigger separation. Categories such as
dog/bird/speech can be supplied as scenario metadata but are not inferred by
these signal routines. No number of visible animals is used as a source count.

Returned source-stream IDs are unordered waveform slots. No `profile_id`, animal,
tracklet, visual identity or display ID may be assigned to a slot. Clock/rate/
channel/start/end/length checks preserve original alignment and the complete tail;
any adapter delay correction must be applied before returning full-length aligned
stems and recorded as an explicit integer sample shift. Applied gain must be
finite/positive. Input and source PCM hashes, adapter version, preprocessing hash,
clock facts and signal diagnostics are returned. A supplied checkpoint hash is
explicitly adapter-declared; this protocol never claims it loaded/verified weights.
Output waveforms are copied and marked read-only; nothing is retained on disk.

## Independent quality assessment

`assess_quality` requires actual aligned clean stems, with explicit clean-stem
provenance (`human_verified`, `dataset_clean_stem` or `synthetic_ground_truth`).
Model/pseudo output is not accepted as clean reference truth. Missing references
return `not_available_missing_clean_references` and null metrics. Paths, mixtures,
scaled mixtures, mismatched clocks/tails, duplicate IDs and nonfinite data are
rejected rather than treated as clean source references.

The SI-SDR calculation follows the target projection/residual ratio discussed in
[Le Roux et al., *SDR – Half-baked or Well Done?*](https://arxiv.org/abs/1811.02508).
This implementation explicitly removes the mean per channel and then uses one
joint multichannel projection scale. SI-SDR improvement is computed against the
original mixture on the same clean stem, never against the mixture as reference.
Silence, zero estimates/target projection and perfect zero-residual projections
have explicit statuses with null dB values rather than fabricated infinities or
an arbitrary epsilon-capped performance number.

Reference-to-slot permutation uses maximum summed squared normalized waveform
correlation through SciPy's assignment solver. Assignment labels refer only to
known reference stems, not individual animals. Unmatched sources/references and
count mismatch are exposed; aggregate SI-SDRi is null unless all references and
slots are matched with finite independent measurements.

Additional diagnostics include projection correlation with other reference stems,
reference-aligned activity energy/correlation, and the final 50 ms tail. These are
measurements, not causal leakage proofs, an animal-call detector, or a guarantee
that separation preserves acoustic identity. Activity intervals require separate
strong timing provenance and must use bounded original sample intervals. Absent
intervals remain absent; no energy heuristic invents trusted activity labels.

**Enrollment eligibility is always false**, even for mathematically ideal synthetic
signals. A future independently validated separation-quality policy and acoustic
identity-fidelity evaluation are needed before reconsidering enrollment.

## Verification and remaining acceptance

```sh
/opt/venv/bin/python -m unittest backend.tests.test_av_separation -v
```

Tests use exact synthesized periodic signals and sums: no animal-class ground
truth or owner-media accuracy claim is attached. They cover default-off gating,
unknown count, unordered permutation, clock/tail/channel/offset validation,
clipping/gain diagnostics, cancellation/deadline rejection, analytic SI-SDRi,
missing/invalid/mixture references, zero/ideal degenerate signals, stereo, count
mismatch, reference activity/tail loss, and permanently disabled enrollment.

Still required for M6 acceptance: an approved real separator adapter/checkpoint,
license/provenance review, reference-backed dog/background and overlap evaluations,
permutation/leakage/call-retention tests on real stems, identity-fidelity ablations,
audible review, measured added latency/resource usage, robust process cancellation,
and evidence that the stage benefits the application. No such result is claimed.

Actual checkpoint verification (2026-11-06): all 11 separation tests passed with
no skips; Python compilation and whitespace checks for these owned files passed.
The analytic 20 dB assertions describe orthogonal synthetic test signals only,
not measured performance of a real separator. No trained separator was run.
