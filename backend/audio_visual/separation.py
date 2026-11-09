"""Default-off separator protocol and independent reference-aware signal metrics.

No model, denoiser, source-count estimator or animal attribution is implemented.
A future reviewed local adapter must provide nonblocking start/cancel and bounded
poll calls. This orchestration enforces input/output budgets and rejects late
results; it cannot forcibly interrupt an adapter that violates that cooperative
protocol. Slots are unordered source streams, never animal/profile identities.
"""
from dataclasses import dataclass, field
import hashlib
import json
import math
import re
import threading
import time
from typing import Protocol

import numpy as np

from .contracts import integer


EPSILON = 1e-12
IDENTITY_FIELDS = frozenset(('profile_id', 'assigned_profile_id', 'animal_id', 'visual_identity_id', 'tracklet_id', 'display_id'))


class SeparationError(ValueError):
    pass


class SeparationCancelled(SeparationError):
    pass


@dataclass(frozen=True)
class SeparationConfig:
    enabled: bool = False
    max_window_seconds: float = 10
    timeout_seconds: float = 30
    poll_seconds: float = .05
    max_sources: int = 8
    max_pcm_bytes: int = 64 * 1024 * 1024
    known_source_count: int | None = None

    def validate(self):
        if type(self.enabled) is not bool:
            raise SeparationError('Separator enabled flag must be explicit boolean')
        for value in (self.max_window_seconds, self.timeout_seconds, self.poll_seconds):
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise SeparationError('Invalid separation time budget')
        if self.poll_seconds > self.timeout_seconds:
            raise SeparationError('Polling interval exceeds operation budget')
        integer(self.max_sources, 'maximum source slots', 1)
        integer(self.max_pcm_bytes, 'maximum PCM bytes', 1)
        if self.known_source_count is not None:
            integer(self.known_source_count, 'known acoustic source count', 1)
            if self.known_source_count > self.max_sources:
                raise SeparationError('Known source count exceeds slot budget')


@dataclass(frozen=True)
class AudioWindow:
    recording_id: str
    event_id: str
    start_sample: int
    end_sample: int
    sample_rate: int
    channels: int
    original_sample_frames: int
    samples: np.ndarray


@dataclass(frozen=True)
class SourceStream:
    source_stream_id: str
    recording_id: str
    event_id: str
    start_sample: int
    end_sample: int
    sample_rate: int
    channels: int
    samples: np.ndarray
    applied_gain: float = 1.0
    alignment_shift_samples: int = 0
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class CleanReference:
    reference_id: str
    start_sample: int
    end_sample: int
    sample_rate: int
    channels: int
    samples: np.ndarray
    provenance: dict
    active_intervals: tuple = ()


class SeparationOperation(Protocol):
    def poll(self, timeout_seconds: float) -> list[SourceStream] | None:
        """Return sources or None within timeout_seconds; must not block longer."""
        ...

    def cancel(self) -> None:
        """Request cancellation without blocking; adapter owns process cleanup."""
        ...


class SeparatorAdapter(Protocol):
    adapter_id: str
    adapter_version: str
    checkpoint_sha256: str | None
    preprocessing: dict

    def start(self, window: AudioWindow, *, cancel_event: threading.Event,
              deadline: float) -> SeparationOperation:
        """Start nonblocking local work; no remote model/code acquisition is allowed."""
        ...


def _name(value, description):
    if not isinstance(value, str) or not value.strip():
        raise SeparationError('Invalid '+description)
    return value


def _pcm(samples, frames, channels):
    if (not isinstance(samples, np.ndarray) or samples.dtype.kind != 'f'
            or samples.dtype.itemsize not in (4, 8) or samples.shape != (frames, channels)
            or not np.isfinite(samples).all() or np.any(np.abs(samples) > 1e6)):
        raise SeparationError('Expected finite normalized floating PCM with original frame/channel shape')
    return samples


def validate_window(window, config=None):
    if not isinstance(window, AudioWindow):
        raise SeparationError('Expected explicit original-sample audio window')
    _name(window.recording_id, 'recording ID')
    _name(window.event_id, 'event ID')
    integer(window.sample_rate, 'original sample rate', 1)
    integer(window.channels, 'original channel count', 1)
    integer(window.original_sample_frames, 'decoded original sample frames')
    integer(window.start_sample, 'window start sample')
    integer(window.end_sample, 'window end sample', 1)
    if not window.start_sample < window.end_sample <= window.original_sample_frames:
        raise SeparationError('Window lies outside decoded original sample bounds')
    _pcm(window.samples, window.end_sample-window.start_sample, window.channels)
    if config is not None:
        config.validate()
        if ((window.end_sample-window.start_sample)/window.sample_rate > config.max_window_seconds
                or window.samples.nbytes > config.max_pcm_bytes):
            raise SeparationError('Separation window exceeds duration/memory budget')


def _sample_hash(samples):
    dtype = '<f4' if samples.dtype.itemsize == 4 else '<f8'
    values = np.ascontiguousarray(samples, dtype=dtype)
    digest = hashlib.sha256()
    digest.update(json.dumps({'shape': values.shape, 'dtype': dtype}, sort_keys=True).encode())
    digest.update(values.tobytes())
    return digest.hexdigest()


def _window_hash(window):
    facts = {'recording_id': window.recording_id, 'event_id': window.event_id,
             'start_sample': window.start_sample, 'end_sample': window.end_sample,
             'sample_rate': window.sample_rate, 'channels': window.channels,
             'pcm_sha256': _sample_hash(window.samples)}
    return hashlib.sha256(json.dumps(facts, sort_keys=True).encode()).hexdigest()


def _signal_diagnostic(samples):
    return {'peak_absolute_value': float(np.max(np.abs(samples))),
            'full_scale_value_count': int(np.count_nonzero(np.abs(samples) >= 1)),
            'sample_value_count': samples.size,
            'full_scale_value_fraction': float(np.mean(np.abs(samples) >= 1)),
            'rms': float(np.sqrt(np.mean(samples.astype(np.float64)**2)))}


def validate_sources(window, sources, config=None):
    config = config or SeparationConfig()
    validate_window(window, config)
    config.validate()
    if not isinstance(sources, list) or not 0 < len(sources) <= config.max_sources:
        raise SeparationError('Invalid/budget-exceeding unordered source slot count')
    if config.known_source_count is not None and len(sources) != config.known_source_count:
        raise SeparationError('Separator output disagrees with explicit known acoustic source count')
    ids, total_bytes = set(), 0
    for source in sources:
        if not isinstance(source, SourceStream):
            raise SeparationError('Adapter output must use explicit source streams')
        _name(source.source_stream_id, 'source stream slot ID')
        if source.source_stream_id in ids:
            raise SeparationError('Duplicate source stream slot ID')
        ids.add(source.source_stream_id)
        if (source.recording_id != window.recording_id or source.event_id != window.event_id
                or type(source.sample_rate) is not int or source.sample_rate != window.sample_rate
                or type(source.channels) is not int or source.channels != window.channels
                or type(source.start_sample) is not int or source.start_sample != window.start_sample
                or type(source.end_sample) is not int or source.end_sample != window.end_sample):
            raise SeparationError('Source slot clock/rate/channels/offset or tail differs from the original window')
        _pcm(source.samples, window.end_sample-window.start_sample, window.channels)
        if type(source.applied_gain) not in (int, float) or not math.isfinite(source.applied_gain) or source.applied_gain <= 0:
            raise SeparationError('Source applied gain must be finite and positive')
        if type(source.alignment_shift_samples) is not int:
            raise SeparationError('Alignment shift provenance must use signed integer original samples')
        if not isinstance(source.metadata, dict) or IDENTITY_FIELDS.intersection(source.metadata):
            raise SeparationError('Unordered source slots must not become animal/profile/tracker IDs')
        json.dumps(source.metadata, allow_nan=False)
        total_bytes += source.samples.nbytes
    if total_bytes > config.max_pcm_bytes:
        raise SeparationError('Combined separated PCM exceeds output memory budget')


def separation_requested(context):
    if not isinstance(context, dict):
        raise SeparationError('Explicit overlap/noise/ambiguity context is required')
    for key in ('noisy', 'ambiguous'):
        if key in context and type(context[key]) is not bool:
            raise SeparationError('Noisy/ambiguous context flags must be booleans')
    status = context.get('overlap_status', 'unknown')
    if status not in ('unknown', 'single_source_candidate', 'overlap_candidate', 'confirmed_overlap'):
        raise SeparationError('Invalid overlap status')
    return status in ('overlap_candidate', 'confirmed_overlap') or context.get('noisy', False) or context.get('ambiguous', False)


def separate_window(window, *, adapter=None, context=None, config=None, cancel_event=None):
    config = config or SeparationConfig()
    validate_window(window, config)
    base = {'implementation_status': 'protocol_only_no_validated_separator_model',
            'enrollment_eligible': False, 'identity_validation_status': 'not_run',
            'source_slot_semantics': 'unordered_acoustic_streams_not_animal_ids',
            'input_sha256': _window_hash(window), 'sources': [], 'quality': None}
    if not config.enabled:
        return {**base, 'status': 'disabled'}
    if not separation_requested(context or {}):
        return {**base, 'status': 'not_requested'}
    if adapter is None:
        return {**base, 'status': 'unavailable_no_adapter'}
    cancel = cancel_event or threading.Event()
    if cancel.is_set():
        raise SeparationCancelled('Separation cancelled')
    adapter_id, version = _name(adapter.adapter_id, 'adapter ID'), _name(adapter.adapter_version, 'adapter version')
    checkpoint = adapter.checkpoint_sha256
    if checkpoint is not None and (not isinstance(checkpoint, str) or re.fullmatch('[0-9a-f]{64}', checkpoint) is None):
        raise SeparationError('Invalid declared checkpoint SHA-256')
    if not isinstance(adapter.preprocessing, dict):
        raise SeparationError('Explicit adapter preprocessing provenance is required')
    preprocess_hash = hashlib.sha256(json.dumps(adapter.preprocessing, sort_keys=True, allow_nan=False).encode()).hexdigest()
    samples = np.array(window.samples, copy=True)
    samples.flags.writeable = False
    owned = AudioWindow(window.recording_id, window.event_id, window.start_sample, window.end_sample,
                        window.sample_rate, window.channels, window.original_sample_frames, samples)
    deadline = time.monotonic()+config.timeout_seconds
    operation = adapter.start(owned, cancel_event=cancel, deadline=deadline)
    completed = False
    try:
        while True:
            if cancel.is_set():
                raise SeparationCancelled('Separation cancelled')
            remaining = deadline-time.monotonic()
            if remaining <= 0:
                raise SeparationError('Separation deadline exceeded; late results are rejected')
            wait_seconds = min(config.poll_seconds, remaining)
            polled_at = time.monotonic()
            sources = operation.poll(wait_seconds)
            if sources is None:
                pause = min(wait_seconds-(time.monotonic()-polled_at), deadline-time.monotonic())
                if pause > 0:
                    cancel.wait(pause)
            if cancel.is_set():
                raise SeparationCancelled('Separation cancelled')
            if time.monotonic() > deadline:
                raise SeparationError('Separation deadline exceeded; late results are rejected')
            if sources is not None:
                break
        if _window_hash(owned) != base['input_sha256']:
            raise SeparationError('Adapter changed the canonical input waveform')
        validate_sources(owned, sources, config)
        completed = True
    finally:
        if not completed:
            operation.cancel()
    # Copy outputs so later adapter/caller mutation cannot change the evidence.
    frozen_sources = []
    slots = []
    for source in sources:
        values = np.array(source.samples, copy=True)
        values.flags.writeable = False
        frozen_sources.append(SourceStream(source.source_stream_id, source.recording_id, source.event_id,
            source.start_sample, source.end_sample, source.sample_rate, source.channels, values,
            source.applied_gain, source.alignment_shift_samples, json.loads(json.dumps(source.metadata, allow_nan=False))))
        slots.append({'source_stream_id': source.source_stream_id, 'pcm_sha256': _sample_hash(values),
                      'start_sample': source.start_sample, 'end_sample': source.end_sample,
                      'sample_rate': source.sample_rate, 'channels': source.channels,
                      'applied_gain': source.applied_gain, 'alignment_shift_samples': source.alignment_shift_samples,
                      'signal': _signal_diagnostic(values), 'enrollment_eligible': False})
    return {**base, 'status': 'completed_experimental_adapter', 'sources': frozen_sources,
            'source_metadata': slots, 'source_count_status': 'unknown' if config.known_source_count is None else 'explicitly_supplied',
            'provenance': {'adapter_id': adapter_id, 'adapter_version': version,
                           'checkpoint_sha256': checkpoint, 'checkpoint_hash_status': 'adapter_declared_not_loaded_by_protocol',
                           'preprocessing': json.loads(json.dumps(adapter.preprocessing, allow_nan=False)), 'preprocessing_sha256': preprocess_hash,
                           'sample_format': 'normalized_float_original_rate_channels'},
            'input_signal': _signal_diagnostic(owned.samples)}


def _center(values):
    samples = values.astype(np.float64)
    return (samples-samples.mean(axis=0, keepdims=True)).ravel()


def _correlation(reference, estimate):
    desired, actual = _center(reference), _center(estimate)
    a, b = float(desired@desired), float(actual@actual)
    if a/len(desired) <= EPSILON or b/len(actual) <= EPSILON:
        return None
    return float(np.clip((desired@actual)**2/(a*b), 0, 1))


def si_sdr(reference, estimate):
    """Per-channel zero mean, then one joint multichannel projection scale.

    Degenerate zero-energy/projection/residual cases are explicit null results,
    never epsilon-capped or fabricated infinite separation improvement.
    """
    if (not isinstance(reference, np.ndarray) or not isinstance(estimate, np.ndarray)
            or reference.ndim != 2 or not reference.shape[0] or not reference.shape[1]
            or reference.shape != estimate.shape):
        raise SeparationError('Aligned reference/estimate arrays with equal shape are required')
    _pcm(reference, reference.shape[0], reference.shape[1] if reference.ndim == 2 else 0)
    _pcm(estimate, reference.shape[0], reference.shape[1])
    desired, actual = _center(reference), _center(estimate)
    desired_energy, actual_energy = float(desired@desired), float(actual@actual)
    if desired_energy/len(desired) <= EPSILON:
        return {'status': 'unavailable_zero_reference_energy', 'value_db': None}
    if actual_energy/len(actual) <= EPSILON:
        return {'status': 'unavailable_zero_estimate_energy', 'value_db': None}
    target = (actual@desired)/desired_energy*desired
    residual = actual-target
    target_energy, residual_energy = float(target@target), float(residual@residual)
    if target_energy/len(target) <= EPSILON:
        return {'status': 'unavailable_zero_target_projection', 'value_db': None}
    if residual_energy/len(residual) <= EPSILON:
        return {'status': 'perfect_projection_zero_residual', 'value_db': None}
    return {'status': 'available', 'value_db': float(10*np.log10(target_energy/residual_energy))}


def _validate_references(window, references):
    if not isinstance(references, list) or not 0 < len(references) <= 8:
        raise SeparationError('Clean references must be an explicit nonempty stem list')
    ids = set()
    for ref in references:
        if not isinstance(ref, CleanReference):
            raise SeparationError('Reference paths/mixtures are not clean aligned reference stems')
        _name(ref.reference_id, 'clean reference ID')
        if ref.reference_id in ids:
            raise SeparationError('Duplicate clean reference ID')
        ids.add(ref.reference_id)
        if (type(ref.sample_rate) is not int or ref.sample_rate != window.sample_rate
                or type(ref.channels) is not int or ref.channels != window.channels
                or type(ref.start_sample) is not int or ref.start_sample != window.start_sample
                or type(ref.end_sample) is not int or ref.end_sample != window.end_sample):
            raise SeparationError('Clean reference rate/channel/alignment/tail differs')
        _pcm(ref.samples, window.end_sample-window.start_sample, window.channels)
        if not isinstance(ref.provenance, dict) or ref.provenance.get('kind') != 'clean_reference_stem':
            raise SeparationError('Reference provenance must explicitly identify a clean stem, never a mixture')
        if ref.provenance.get('label_source') not in ('human_verified', 'dataset_clean_stem', 'synthetic_ground_truth'):
            raise SeparationError('Model/pseudo outputs cannot become trusted clean reference stems')
        if ref.active_intervals and ref.provenance.get('activity_label_source', ref.provenance.get('label_source')) not in ('human_verified', 'dataset_strong', 'synthetic_ground_truth'):
            raise SeparationError('Reference activity intervals require independent strong timing provenance')
        json.dumps(ref.provenance, allow_nan=False)
        correlation = _correlation(ref.samples, window.samples)
        if correlation is not None and correlation >= 1-1e-12:
            raise SeparationError('The mixture or a scaled mixture cannot stand in for an independent clean reference')
        if not isinstance(ref.active_intervals, (tuple, list)):
            raise SeparationError('Reference activity intervals must be explicit original-sample pairs')
        for interval in ref.active_intervals:
            if not isinstance(interval, (tuple, list)) or len(interval) != 2:
                raise SeparationError('Invalid reference activity interval')
            start, end = interval
            integer(start, 'reference activity start')
            integer(end, 'reference activity end', 1)
            if not window.start_sample <= start < end <= window.end_sample:
                raise SeparationError('Reference activity interval lies outside aligned window')


def _retention(window, ref, source):
    if not ref.active_intervals:
        return None
    diagnostics = []
    for start, end in ref.active_intervals:
        a, b = start-window.start_sample, end-window.start_sample
        desired, actual = ref.samples[a:b], source.samples[a:b]
        ref_rms, estimate_rms = (float(np.sqrt(np.mean(values.astype(np.float64)**2))) for values in (desired, actual))
        diagnostics.append({'start_sample': start, 'end_sample': end,
                            'correlation_squared': _correlation(desired, actual),
                            'reference_rms': ref_rms, 'estimate_rms': estimate_rms,
                            'estimate_to_reference_rms_ratio': estimate_rms/ref_rms if ref_rms > math.sqrt(EPSILON) else None})
    return {'status': 'measured_diagnostic_only_not_animal_call_classification', 'intervals': diagnostics}


def assess_quality(window, sources, *, references=None):
    """Independent clean-reference measurements; absent references never use mixture truth."""
    validate_sources(window, sources)
    base = {'enrollment_eligible': False, 'identity_validation_status': 'not_run',
            'input_sha256': _window_hash(window), 'source_permutation_semantics': 'reference_stem_assignment_not_animal_identity',
            'mean_si_sdri_db': None, 'matches': [], 'unmatched_reference_ids': [], 'unmatched_source_stream_ids': [],
            'unavailable_reference_pairs': [],
            'source_metadata': {source.source_stream_id: {'pcm_sha256': _sample_hash(source.samples),
                                                         'signal': _signal_diagnostic(source.samples)} for source in sources}}
    if references is None:
        return {**base, 'status': 'not_available_missing_clean_references'}
    _validate_references(window, references)
    from scipy.optimize import linear_sum_assignment
    similarity = np.zeros((len(references), len(sources)), dtype=np.float64)
    valid = np.zeros_like(similarity, dtype=bool)
    for r, ref in enumerate(references):
        for s, source in enumerate(sources):
            correlation = _correlation(ref.samples, source.samples)
            if correlation is not None and correlation > EPSILON:
                similarity[r, s], valid[r, s] = correlation, True
            else:
                measured = si_sdr(ref.samples, source.samples)
                base['unavailable_reference_pairs'].append({'reference_id': ref.reference_id,
                    'source_stream_id': source.source_stream_id, 'status': measured['status'], 'si_sdr_db': None})
    rows, columns = linear_sum_assignment(-similarity)
    matches, matched_refs, matched_slots, improvements = [], set(), set(), []
    for r, s in zip(rows.tolist(), columns.tolist()):
        if not valid[r, s]:
            continue
        ref, source = references[r], sources[s]
        separated = si_sdr(ref.samples, source.samples)
        baseline = si_sdr(ref.samples, window.samples)
        improvement = (separated['value_db']-baseline['value_db']
                       if separated['value_db'] is not None and baseline['value_db'] is not None else None)
        if improvement is not None:
            improvements.append(improvement)
        leak = {other.reference_id: _correlation(other.samples, source.samples)
                for other in references if other.reference_id != ref.reference_id}
        tail_start = max(window.start_sample, window.end_sample-max(1, round(.05*window.sample_rate)))
        tail_ref = CleanReference(ref.reference_id, ref.start_sample, ref.end_sample, ref.sample_rate, ref.channels,
                                  ref.samples, ref.provenance, ((tail_start, window.end_sample),))
        matches.append({'reference_id': ref.reference_id, 'source_stream_id': source.source_stream_id,
                        'assignment_correlation_squared': similarity[r, s],
                        'si_sdr': separated, 'mixture_si_sdr': baseline, 'si_sdri_db': improvement,
                        'other_reference_projection_fraction': leak,
                        'leakage_diagnostic_semantics': 'correlation_projection_not_causal_source_leakage',
                        'activity_retention': _retention(window, ref, source),
                        'tail_retention': _retention(window, tail_ref, source),
                        'reference_pcm_sha256': _sample_hash(ref.samples),
                        'source_pcm_sha256': _sample_hash(source.samples),
                        'source_signal': _signal_diagnostic(source.samples)})
        matched_refs.add(r)
        matched_slots.add(s)
    complete = len(matched_refs) == len(references) == len(sources)
    base.update(status='measured_reference_diagnostics', matches=matches,
                reference_count=len(references), source_slot_count=len(sources),
                complete_reference_slot_assignment=complete,
                unmatched_reference_ids=[ref.reference_id for i, ref in enumerate(references) if i not in matched_refs],
                unmatched_source_stream_ids=[source.source_stream_id for i, source in enumerate(sources) if i not in matched_slots],
                mean_si_sdri_db=float(np.mean(improvements)) if complete and len(improvements) == len(references) else None,
                reference_provenance={ref.reference_id: ref.provenance for ref in references},
                limitations=['No quality metric implies acoustic identity fidelity or enrollment eligibility.',
                             'Zero-energy/perfect-projection cases have explicit null SI-SDR rather than infinities.',
                             'Unmatched sources and reference-count mismatch prevent an aggregate improvement claim.',
                             'Activity/tail/projection diagnostics require independent review, not inferred animal intent.'])
    return base
