"""Experimental time-aligned envelope/motion features, never source ownership.

Callers supply measured arrays and native clocks. No pixels/audio are decoded,
no anatomical landmark is inferred, and no score is an identity probability.
Positive lag compares audio at t with motion at t+lag. The primary lag is fixed
configuration; diagnostics never select a per-event winning shift.
"""
from bisect import bisect_left
from dataclasses import dataclass
from fractions import Fraction
from itertools import islice
import math
from numbers import Integral, Real
import random
import re


_TIME = re.compile(r'[+-]?(?:[0-9]{1,19}(?:/[0-9]{1,19})?|[0-9]{1,19}\.[0-9]{1,19}|\.[0-9]{1,19})\Z')


@dataclass(frozen=True)
class AudioEnvelope:
    recording_id: str
    sample_rate: int
    sample_frames: int
    start_samples: object
    end_samples: object
    values: object
    stream_start_seconds: object = '0'
    available: object = None
    envelope_kind: str = 'caller_supplied_nonnegative_envelope'


@dataclass(frozen=True)
class MotionSeries:
    recording_id: str
    original_frame_indices: object
    pts: object
    time_base: object
    presentation_durations: object
    local_motion: object
    available: object = None
    global_motion: object = None
    global_available: object = None
    occluded: object = None
    tiny: object = None
    crop_provenance: str = 'original'
    motion_units: str = 'caller_declared_comparable_scalar'
    region_kind: str = 'caller_supplied_region'


@dataclass(frozen=True)
class SynchronyConfig:
    grid_step_seconds: object = '1/50'
    fixed_lag_seconds: object = '0'
    diagnostic_lags_seconds: tuple = ('-1', '-1/2', '-1/4', '0', '1/4', '1/2', '1')
    max_abs_lag_seconds: object = '1'
    max_visual_gap_seconds: object = '1/10'
    max_audio_gap_seconds: object = '1/20'
    minimum_paired_points: int = 8
    max_input_points: int = 20000
    max_grid_points: int = 10000
    shuffle_seed: int = 0


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, Integral) or not minimum <= value < 2**63:
        raise ValueError(f'Invalid {name}')
    return int(value)


def _time(value, name):
    # No float timestamps or scientific-notation exponents enter exact clocks.
    if isinstance(value, Fraction):
        result = value
    elif isinstance(value, Integral) and not isinstance(value, bool):
        result = Fraction(int(value))
    elif isinstance(value, str) and _TIME.fullmatch(value):
        try:
            result = Fraction(value)
        except (ValueError, ZeroDivisionError) as exc:
            raise ValueError(f'Invalid {name}') from exc
    else:
        raise ValueError(f'{name} requires integer, Fraction or decimal/rational string')
    if abs(result.numerator).bit_length() > 127 or result.denominator.bit_length() > 63:
        raise ValueError(f'{name} exceeds clock budget')
    return result


def _bounded(values, maximum, name):
    if isinstance(values, (str, bytes)):
        raise ValueError(f'Invalid {name} sequence')
    try:
        values = tuple(islice(values, maximum + 1))
    except TypeError as exc:
        raise ValueError(f'Invalid {name} sequence') from exc
    if len(values) > maximum:
        raise ValueError(f'{name} exceeds point budget')
    return values


def _mask(mask, values, maximum, name, default=False):
    if mask is None:
        return tuple(default for _ in values)
    mask = _bounded(mask, maximum, name)
    if len(mask) != len(values):
        raise ValueError(f'{name} requires one explicit boolean per value')
    if any(type(value) is not bool for value in mask):
        # NumPy is an existing optional numerical dependency. Import it only for
        # array-native masks, never silently coerce numeric 0/1 to validity flags.
        try:
            from numpy import bool_ as numpy_bool
        except ImportError as exc:
            raise ValueError(f'{name} requires explicit booleans') from exc
        if any(type(value) is not bool and not isinstance(value, numpy_bool) for value in mask):
            raise ValueError(f'{name} requires one explicit boolean per value')
    return tuple(bool(value) for value in mask)


def _values(values, available, maximum, name, nonnegative=False):
    values = _bounded(values, maximum, name)
    mask = tuple(value is not None for value in values) if available is None else _mask(
        available, values, maximum, name + ' availability')
    normalized = []
    for value, usable in zip(values, mask):
        if value is None:
            if usable:
                raise ValueError(f'{name} marks missing data as available')
            normalized.append(None)
        elif (isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value)
              or (nonnegative and value < 0)):
            raise ValueError(f'{name} requires finite measured scalar values')
        else:
            normalized.append(float(value))
    return tuple(normalized), mask


def _configuration(config):
    if not isinstance(config, SynchronyConfig):
        raise ValueError('Expected explicit synchrony configuration')
    step = _time(config.grid_step_seconds, 'feature-grid step')
    primary = _time(config.fixed_lag_seconds, 'fixed primary lag')
    lag_bound = _time(config.max_abs_lag_seconds, 'lag bound')
    visual_gap = _time(config.max_visual_gap_seconds, 'visual interpolation gap')
    audio_gap = _time(config.max_audio_gap_seconds, 'audio interpolation gap')
    if (not Fraction(1, 1000) <= step <= Fraction(1, 10) or not 0 <= lag_bound <= 1
            or not step <= visual_gap <= Fraction(1, 2)
            or not step <= audio_gap <= Fraction(1, 2) or abs(primary) > lag_bound):
        raise ValueError('Synchrony timing exceeds bounded pilot policy')
    lags = tuple(_time(value, 'diagnostic lag') for value in
                 _bounded(config.diagnostic_lags_seconds, 17, 'diagnostic lags'))
    if len(set(lags)) != len(lags) or any(abs(lag) > lag_bound for lag in lags):
        raise ValueError('Diagnostic lags must be unique and bounded')
    for name, low, high in (('minimum_paired_points', 3, 10000),
                            ('max_input_points', 1, 100000), ('max_grid_points', 1, 20000)):
        value = _integer(getattr(config, name), name, low)
        if value > high:
            raise ValueError(f'{name} exceeds pilot budget')
    _integer(config.shuffle_seed, 'shuffle seed')
    return step, primary, tuple(sorted(lags)), visual_gap, audio_gap


def _audio(envelope, maximum, offset):
    if not isinstance(envelope, AudioEnvelope):
        raise ValueError('Expected an original-sample envelope')
    rate = _integer(envelope.sample_rate, 'original sample rate', 1)
    count = _integer(envelope.sample_frames, 'original audio sample count')
    origin = _time(envelope.stream_start_seconds, 'original audio origin')
    values, available = _values(envelope.values, envelope.available, maximum, 'audio envelope', True)
    starts = _bounded(envelope.start_samples, maximum, 'feature start samples')
    ends = _bounded(envelope.end_samples, maximum, 'feature end samples')
    if len(starts) != len(values) or len(ends) != len(values):
        raise ValueError('Audio feature support and values have different lengths')
    times = []
    previous_start, previous_end = None, None
    for start, end in zip(starts, ends):
        start, end = _integer(start, 'feature start sample'), _integer(end, 'feature end sample', 1)
        if (not start < end <= count or (previous_start is not None
                and (start <= previous_start or end < previous_end))):
            raise ValueError('Audio feature intervals must be ordered and inside original decoded bounds')
        current = origin + Fraction(start + end, 2 * rate) + offset
        if times and current <= times[-1]:
            raise ValueError('Audio feature centers must be strictly ordered')
        times.append(current)
        previous_start, previous_end = start, end
    if not isinstance(envelope.envelope_kind, str) or not envelope.envelope_kind:
        raise ValueError('Audio envelope preprocessing must be named')
    return times, values, available, origin, rate, count


def _motion(motion, maximum, visual_gap):
    if not isinstance(motion, MotionSeries) or motion.crop_provenance != 'original':
        raise ValueError('Synchrony requires measured original crops, not fabricated enhanced details')
    if (not isinstance(motion.motion_units, str) or not motion.motion_units
            or not isinstance(motion.region_kind, str) or not motion.region_kind):
        raise ValueError('Motion preprocessing and region provenance must be explicit')
    local, available = _values(motion.local_motion, motion.available, maximum, 'local motion')
    ids = _bounded(motion.original_frame_indices, maximum, 'original frame IDs')
    pts = _bounded(motion.pts, maximum, 'original frame PTS')
    durations = _bounded(motion.presentation_durations, maximum, 'original presentation durations')
    if any(len(seq) != len(local) for seq in (ids, pts, durations)):
        raise ValueError('Motion values and original frame metadata have different lengths')
    base = _time(motion.time_base, 'original video time base')
    if base <= 0:
        raise ValueError('Original video time base must be positive')
    occluded = _mask(motion.occluded, local, maximum, 'occlusion')
    tiny = _mask(motion.tiny, local, maximum, 'tiny crop')
    global_values, global_available = ((None,) * len(local), (False,) * len(local))
    if motion.global_motion is not None:
        global_values, global_available = _values(
            motion.global_motion, motion.global_available, maximum, 'global motion')
        if len(global_values) != len(local):
            raise ValueError('Global estimate must use the same original frame clock and scalar units')
    elif motion.global_available is not None:
        raise ValueError('Global availability without a global estimate is invalid')
    times, normalized_ids, previous_end = [], [], None
    edges = []
    missing_frame_count = 0
    bad_gap_count = 0
    for index, (frame_id, pts_value, duration) in enumerate(zip(ids, pts, durations)):
        frame_id = _integer(frame_id, 'original frame ID')
        if isinstance(pts_value, bool) or not isinstance(pts_value, Integral) or not -(2**63) <= pts_value < 2**63:
            raise ValueError('Native video PTS must be a signed integer')
        timestamp = int(pts_value) * base
        duration = _time(duration, 'original presentation duration')
        if duration <= 0 or (times and (timestamp <= times[-1] or timestamp < previous_end)):
            raise ValueError('Original presentation intervals overlap or are not ordered')
        if normalized_ids and frame_id <= normalized_ids[-1]:
            raise ValueError('Original frame IDs must be ordered, not nominal-FPS aliases')
        if index:
            contiguous = frame_id == normalized_ids[-1] + 1
            gap = timestamp - times[-1]
            edges.append(contiguous and gap <= visual_gap)
            missing_frame_count += frame_id - normalized_ids[-1] - 1
            bad_gap_count += gap > visual_gap
        normalized_ids.append(frame_id)
        times.append(timestamp)
        previous_end = timestamp + duration
    # Isolated low-rate snapshots cannot masquerade as full-cadence motion.
    cadence_supported = [False] * len(local)
    for index, valid_edge in enumerate(edges):
        if valid_edge:
            cadence_supported[index] = cadence_supported[index + 1] = True
    usable = tuple(ok and not hidden and not small and cadence for ok, hidden, small, cadence in
                   zip(available, occluded, tiny, cadence_supported))
    # Global camera motion remains separately available even when a face is occluded.
    global_usable = tuple(ok and cadence for ok, cadence in zip(global_available, cadence_supported))
    return times, local, usable, global_values, global_usable, edges, normalized_ids, {
        'original_motion_frames': len(local), 'occluded_frames': sum(occluded), 'tiny_frames': sum(tiny),
        'unobserved_original_frame_count': missing_frame_count,
        'intervals_exceeding_visual_gap': bad_gap_count,
        'cadence_supported_frames': sum(cadence_supported),
        'insufficient_visual_cadence': sum(cadence_supported) < 3,
        'occlusion_mask_supplied': motion.occluded is not None,
        'tiny_crop_mask_supplied': motion.tiny is not None,
        'global_motion_supplied': motion.global_motion is not None,
        'quality_note': 'Missing or invalid visual evidence is unavailable, never evidence of silence.'}


def _interpolate(times, values, available, targets, maximum_gap, edges=None):
    """Linear interpolation of adjacent valid measurements only; no extrapolation."""
    output = []
    for target in targets:
        right = bisect_left(times, target)
        if right < len(times) and times[right] == target:
            output.append(values[right] if available[right] else None)
        elif (right == 0 or right == len(times) or not available[right - 1]
              or not available[right] or times[right] - times[right - 1] > maximum_gap
              or (edges is not None and not edges[right - 1])):
            output.append(None)
        else:
            fraction = float((target - times[right - 1]) / (times[right] - times[right - 1]))
            # Convex weights avoid overflow from subtracting large opposite signs.
            value = values[right - 1] * (1 - fraction) + values[right] * fraction
            if not math.isfinite(value):
                raise ValueError('Interpolated feature is nonfinite')
            output.append(value)
    return output


def _correlation(audio, motion, minimum):
    pairs = [(a, b) for a, b in zip(audio, motion) if a is not None and b is not None]
    count = len(pairs)
    result = {'correlation': None, 'paired_points': count,
              'coverage_fraction': count / len(audio) if audio else 0.0}
    if count < minimum:
        return {**result, 'status': 'insufficient_paired_evidence'}
    a, b = zip(*pairs)
    scale_a, scale_b = max(abs(value) for value in a), max(abs(value) for value in b)
    if scale_a == 0:
        return {**result, 'status': 'zero_audio_envelope'}
    if scale_b == 0:
        return {**result, 'status': 'zero_motion_signal'}
    a, b = [value / scale_a for value in a], [value / scale_b for value in b]
    mean_a, mean_b = math.fsum(a) / count, math.fsum(b) / count
    a, b = [value - mean_a for value in a], [value - mean_b for value in b]
    var_a, var_b = math.fsum(value * value for value in a), math.fsum(value * value for value in b)
    if var_a <= count * 1e-24:
        return {**result, 'status': 'constant_audio_envelope'}
    if var_b <= count * 1e-24:
        return {**result, 'status': 'constant_motion_signal'}
    value = math.fsum(x * y for x, y in zip(a, b)) / math.sqrt(var_a * var_b)
    return {**result, 'correlation': max(-1.0, min(1.0, value)), 'status': 'available'}


def synchrony_features(envelope, motion, *, window_start_seconds, window_end_seconds,
                       offset_seconds=None, overlap_status='unknown', config=SynchronyConfig()):
    """Return features/missingness only; a high value cannot identify a vocalizer.

    Envelope values are located at ORIGINAL sample-support midpoints. Motion
    values are located at ORIGINAL frame presentation starts. The explicit audio
    correction moves its sample clock onto the video clock. VFR motion is linearly
    sampled onto a separate feature grid without interpolating across missing,
    occluded, tiny, sparse or skipped original-frame observations. Caller-supplied
    local/global arrays must use comparable declared scalar units; subtraction
    is signed and does not infer real camera geometry or reliable mouth motion.
    """
    step, primary, lags, visual_gap, audio_gap = _configuration(config)
    start, end = _time(window_start_seconds, 'analysis start'), _time(window_end_seconds, 'analysis end')
    if not 0 < end - start <= 30:
        raise ValueError('Analysis window must be positive and at most 30 seconds')
    size = math.ceil((end - start) / step)
    if size > config.max_grid_points:
        raise ValueError('Synchrony feature grid exceeds budget')
    if (not isinstance(envelope, AudioEnvelope) or not isinstance(motion, MotionSeries)
            or not isinstance(envelope.recording_id, str) or not envelope.recording_id
            or envelope.recording_id != motion.recording_id):
        raise ValueError('Audio and visual observations must belong to the same recording')
    if overlap_status not in ('unknown', 'single_source_candidate', 'overlap_possible', 'multiple_sources'):
        raise ValueError('Invalid supplied overlap status')
    offset = Fraction(0) if offset_seconds is None else _time(offset_seconds, 'supplied AV offset')
    audio_times, audio_values, audio_available, origin, rate, samples = _audio(
        envelope, config.max_input_points, offset)
    motion_times, local, local_available, global_values, global_available, edges, ids, quality = _motion(
        motion, config.max_input_points, visual_gap)
    grid = [start + index * step for index in range(size)]
    audio = _interpolate(audio_times, audio_values, audio_available, grid, audio_gap)
    quality.update(audio_feature_frames=len(audio_values), available_audio_grid_points=sum(v is not None for v in audio),
                   local_observed_usable_frames=sum(local_available), global_observed_usable_frames=sum(global_available))
    aligned = offset_seconds is not None

    def features(lag, audio_signal):
        targets = [time + lag for time in grid]
        observed = _interpolate(motion_times, local, local_available, targets, visual_gap, edges)
        global_estimate = _interpolate(motion_times, global_values, global_available, targets, visual_gap, edges)
        compensated = []
        for local_value, global_value in zip(observed, global_estimate):
            value = None if local_value is None or global_value is None else local_value - global_value
            if value is not None and not math.isfinite(value):
                raise ValueError('Compensated motion exceeds finite scalar bounds')
            compensated.append(value)
        if sum(local_available) < 3:
            observed = [None] * size
        if sum(global_available) < 3:
            global_estimate = [None] * size
        if sum(a and b for a, b in zip(local_available, global_available)) < 3:
            compensated = [None] * size
        if not aligned:
            observed = global_estimate = compensated = [None] * size
        return {'lag_seconds': str(lag),
                'local': _correlation(audio_signal, observed, config.minimum_paired_points),
                'global': _correlation(audio_signal, global_estimate, config.minimum_paired_points),
                'compensated': _correlation(audio_signal, compensated, config.minimum_paired_points)}

    primary_features = features(primary, audio)
    valid_positions = [index for index, value in enumerate(audio) if value is not None]
    shuffled = list(audio)
    shuffled_values = [audio[index] for index in valid_positions]
    random.Random(int(config.shuffle_seed)).shuffle(shuffled_values)
    for index, value in zip(valid_positions, shuffled_values):
        shuffled[index] = value
    mute = [0.0 if value is not None else None for value in audio]
    shuffle_features, mute_features = features(primary, shuffled), features(primary, mute)
    value, shuffled_value = primary_features['local']['correlation'], shuffle_features['local']['correlation']
    return {'schema_version': '1.0', 'recording_id': envelope.recording_id,
            'feature_kind': 'experimental_envelope_motion_correlation',
            'interpretation': 'Correlation and camera compensation do not establish source ownership, species, intent or identity.',
            'sample_count_interpretation': 'Paired points are resampled feature-grid values, not independent original measurements.',
            'alignment_status': 'supplied_offset' if aligned else 'unverified',
            'overlap_status': overlap_status, 'primary': primary_features,
            'missing': {name: not aligned or primary_features[name]['correlation'] is None
                        for name in ('local', 'global', 'compensated')},
            'signal_quality': quality,
            'timing': {'analysis_start_seconds': str(start), 'analysis_end_seconds': str(end),
                       'grid_step_seconds': str(step), 'grid_points': size,
                       'audio_original_sample_rate': rate, 'audio_original_sample_frames': samples,
                       'audio_stream_start_seconds': str(origin),
                       'audio_offset_seconds': str(offset) if aligned else None,
                       'audio_feature_time_convention': 'original_sample_support_midpoint',
                       'motion_time_convention': 'original_frame_presentation_start',
                       'motion_time_base': str(_time(motion.time_base, 'original video time base')),
                       'original_frame_indices': ids, 'lag_sign_convention': 'audio(t) compared with motion(t+lag)',
                       'interpolation': 'linear between adjacent valid measurements; no extrapolation or missing-frame bridging'},
            'policy': {'fixed_lag_seconds': str(primary), 'lag_selection': 'fixed_configuration_no_event_shift_optimization',
                       'max_abs_lag_seconds': str(_time(config.max_abs_lag_seconds, 'lag bound')),
                       'max_visual_gap_seconds': str(visual_gap), 'max_audio_gap_seconds': str(audio_gap),
                       'minimum_paired_points': int(config.minimum_paired_points),
                       'audio_envelope_kind': envelope.envelope_kind,
                       'motion_units': motion.motion_units, 'region_kind': motion.region_kind,
                       'compensation': 'signed_local_minus_caller_supplied_global_in_same_units'},
            'diagnostic_lags': [features(lag, audio) for lag in lags],
            'ablations': {'shuffle_seed': int(config.shuffle_seed),
                          'shuffle_method': 'deterministic permutation of available feature-grid envelope values',
                          'shuffled_audio': shuffle_features, 'muted_audio': mute_features,
                          'local_shuffle_correlation_delta': None if value is None or shuffled_value is None else value - shuffled_value,
                          'attribution_ablation_status': 'not_evaluated_no_attribution_model'},
            'limitations': ['timing_feature_only_not_vocalizer_probability',
                            'moving_silent_animal_and_global_pan_can_correlate',
                            'speech_playback_or_music_may_drive_the_envelope',
                            'multiple_source_envelopes_are_not_individual_sources',
                            'no_mouth_anatomy_or_acoustic_enrollment_inferred']}
