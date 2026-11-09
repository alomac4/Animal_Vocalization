"""Clock-bound audio/motion controls for the dog pilot, without pixel/model I/O.

Available means a numeric measurement exists; it is not verified mouth visibility
or vocalizer evidence. Primary alignment remains unknown. Zero-correction outputs
are separate diagnostics, never measured physical alignment or a winning track.
"""
from fractions import Fraction
from itertools import islice
import math
import re

from .contracts import VideoFrame, integer, seconds
from .synchrony import AudioEnvelope, MotionSeries, SynchronyConfig, synchrony_features

MAX_FRAMES = 96
MAX_TRACKS = 32
MAX_PAIRS = 3072
MAX_AUDIO_FEATURES = 20000
UNITS = 'mean_absolute_grayscale_difference_0_1'


def _name(value, field):
    if not isinstance(value, str) or not value or len(value) > 256:
        raise ValueError(f'Invalid {field}')
    return value


def _bounded(values, limit, field):
    try:
        rows = tuple(islice(values, limit+1))
    except TypeError as exc:
        raise ValueError(f'Expected bounded {field}') from exc
    if len(rows) > limit:
        raise ValueError(f'{field} budget exceeded')
    return rows


def _scope(row, recording_id, run_id, source_hash=None):
    if not isinstance(row, dict):
        raise ValueError('Expected scoped pilot data objects')
    if 'recording_id' in row and row['recording_id'] != recording_id:
        raise ValueError('Pilot measurement belongs to another recording')
    if 'source_sha256' in row and (source_hash is None or row['source_sha256'] != source_hash):
        raise ValueError('Pilot measurement belongs to another source hash')
    for field in ('run_id','visual_run_id'):
        if field in row and (run_id is None or row[field] != run_id):
            raise ValueError('Pilot measurement belongs to another visual run')


def _flag(row, key):
    value = row.get(key, False)
    if type(value) is not bool:
        raise ValueError('Availability and quality flags must be explicit booleans')
    return value


def _value(row, key, *, normalized=False):
    value = row.get(key)
    if value is None:
        return None
    if type(value) not in (int,float) or not math.isfinite(value) or value < 0 or (normalized and value > 1):
        raise ValueError('Expected finite measured motion/RMS scalar in declared units')
    return float(value)


def pilot_synchrony(preparation, measurements, *, include_whole_dog=True):
    """Return per-track raw/stabilized-mouth and optional whole-dog controls.

    Uses explicit original-sample envelope supports and original presentation
    intervals. Missing measurements remain None with false masks. Current input
    contract is a decoded audio prefix starting at original sample0; nonzero
    excerpt starts require a separate explicit original-sample support contract.
    """
    if not isinstance(preparation, dict) or type(include_whole_dog) is not bool:
        raise ValueError('Expected pilot preparation and explicit whole-dog control flag')
    recording_id = _name(preparation.get('recording_id'), 'recording ID')
    run_id = preparation.get('run_id')
    if run_id is not None:
        _name(run_id, 'visual run ID')
    source_hash = preparation.get('source_sha256')
    if source_hash is not None and (not isinstance(source_hash,str) or not re.fullmatch('[0-9a-f]{64}',source_hash)):
        raise ValueError('Invalid original source hash')
    rows = _bounded(preparation.get('frames', ()), MAX_FRAMES, 'original frame table')
    if not rows:
        raise ValueError('Missing original frame table')
    registry = {}; previous = None; base = None
    for row in rows:
        _scope(row, recording_id, run_id, source_hash)
        index = row.get('original_frame_index')
        integer(index, 'original frame index')
        if not isinstance(row.get('time_base'), str) or not isinstance(row.get('duration'), str):
            raise ValueError('Original time base and duration must be exact strings')
        frame = VideoFrame(index, row.get('pts'), row['time_base'], row['duration'])
        if (index in registry or (previous is not None and
                (index <= previous.index or frame.start < previous.start+previous.duration))):
            raise ValueError('Original frames are duplicate, unordered or overlapping')
        if base is not None and frame.time_base != base:
            raise ValueError('A pilot stream requires one consistent original time base')
        registry[index] = frame; previous = frame; base = frame.time_base
    start = next(iter(registry.values())).start
    end = previous.start+previous.duration
    if not 0 < end-start <= 30:
        raise ValueError('Pilot presentation window must be positive and at most30 seconds')
    audio = preparation.get('audio')
    _scope(audio, recording_id, run_id, source_hash)
    rate = audio.get('sample_rate'); integer(rate, 'original sample rate', 1)
    count = audio.get('decoded_excerpt_sample_frames'); integer(count, 'decoded original sample frames')
    excerpt_start = audio.get('excerpt_start_original_sample', 0)
    if type(excerpt_start) is not int or excerpt_start != 0:
        raise ValueError('Nonzero audio excerpt start requires explicit original-sample support semantics')
    origin = audio.get('stream_start_seconds')
    if not isinstance(origin, (str,int,Fraction)) or isinstance(origin,bool):
        raise ValueError('Known exact original audio stream origin is required; no zero fallback')
    origin = seconds(origin)
    kind = _name(audio.get('envelope_kind'), 'audio envelope preprocessing')
    values = _bounded(audio.get('envelope', ()), MAX_AUDIO_FEATURES, 'original audio features')
    supports, rms, audio_masks = [], [], []
    previous_start = previous_end = None
    for feature in values:
        _scope(feature, recording_id, run_id, source_hash)
        left, right = feature.get('start_sample'), feature.get('end_sample')
        integer(left, 'original audio support start')
        integer(right, 'original audio support end', 1)
        if (not left < right <= count or right-left > math.ceil(Fraction(rate,50))
                or (previous_start is not None and (left <= previous_start or right < previous_end))):
            raise ValueError('Expected ordered bounded20ms original-sample audio supports')
        scalar = _value(feature, 'rms')
        available = (_flag(feature, 'available') if 'available' in feature else scalar is not None)
        supports.append((left,right)); rms.append(scalar); audio_masks.append(available and scalar is not None)
        previous_start, previous_end = left,right
    envelope = AudioEnvelope(recording_id, rate, count,
        [left for left,_ in supports], [right for _,right in supports], rms,
        stream_start_seconds=str(origin), available=audio_masks, envelope_kind=kind)
    # Preparation observations are an optional authoritative track/frame registry.
    observed = None; observed_tracks = None
    if 'observations' in preparation:
        observed = set(); observed_tracks = set()
        for observation in _bounded(preparation['observations'], MAX_PAIRS, 'track observations'):
            _scope(observation, recording_id, run_id, source_hash)
            track = _name(observation.get('tracklet_id'), 'tracklet ID')
            index = observation.get('original_frame_index'); integer(index, 'original observation frame')
            if index not in registry or (track,index) in observed:
                raise ValueError('Unknown or duplicate original track/frame observation')
            observed.add((track,index)); observed_tracks.add(track)
            if len(observed_tracks) > MAX_TRACKS:
                raise ValueError('Pilot track budget exceeded')
    tracks = {}; last_index = {}
    for row in _bounded(measurements, MAX_PAIRS, 'motion pairs'):
        _scope(row, recording_id, run_id, source_hash)
        track = _name(row.get('tracklet_id'), 'tracklet ID')
        before, current = row.get('previous_original_frame_index'), row.get('original_frame_index')
        integer(before, 'previous original motion frame'); integer(current, 'original motion frame')
        if before not in registry or current not in registry or before >= current:
            raise ValueError('Motion pair uses unknown or reversed original frames')
        if track in last_index and current <= last_index[track]:
            raise ValueError('Motion pairs must be strictly ordered per track')
        if observed_tracks is not None and track not in observed_tracks:
            raise ValueError('Motion pair uses a track absent from preparation')
        if track not in tracks and len(tracks) >= MAX_TRACKS:
            raise ValueError('Pilot track budget exceeded')
        first, final = registry[before], registry[current]
        for key, expected in (('presentation_seconds', final.start),
                              ('previous_presentation_seconds', first.start),
                              ('pair_delta_seconds',final.start-first.start)):
            if key in row and (row[key] is None or seconds(row[key]) != expected):
                raise ValueError('Motion measurement clock differs from original frame table')
        for key, expected in (('pts',final.pts),('previous_pts',first.pts)):
            if key in row and (type(row[key]) is not int or row[key] != expected):
                raise ValueError('Motion PTS differs from original frame table')
        for key, expected in (('time_base',final.time_base),('previous_time_base',first.time_base)):
            if key in row and (not isinstance(row[key],str) or seconds(row[key]) != expected):
                raise ValueError('Motion time base differs from original frame table')
        if 'motion_units' in row and row['motion_units'] != UNITS:
            raise ValueError('Motion measurements use incompatible scalar units')
        normalized = dict(row)
        normalized['available'] = _flag(row,'available')
        normalized['whole_dog_motion_available'] = _flag(row,'whole_dog_motion_available')
        for key in ('local_motion','global_motion','compensated_motion','compensated_global_motion','whole_dog_motion'):
            normalized[key] = _value(row,key,normalized=True)
        normalized['available'] = normalized['available'] and any(normalized[key] is not None for key in
            ('local_motion','global_motion','compensated_motion','compensated_global_motion'))
        normalized['whole_dog_motion_available'] = normalized['whole_dog_motion_available'] and normalized['whole_dog_motion'] is not None
        for key in ('occluded','tiny'):
            if key in row:
                _flag(row,key)
        if normalized['available'] or normalized['whole_dog_motion_available']:
            if (current != before+1 or final.start != first.start+first.duration
                    or final.start-first.start > Fraction(1,10)):
                raise ValueError('Available motion cannot bridge missing frames or presentation gaps')
            if observed is not None and ((track,before) not in observed or (track,current) not in observed):
                raise ValueError('Available motion lacks original track observations')
        tracks.setdefault(track,[]).append(normalized); last_index[track] = current
    # Explicit deterministic controls; no parameter/lag selection is performed.
    config = SynchronyConfig(fixed_lag_seconds='0', shuffle_seed=0)
    output = []
    for track in sorted(tracks):
        pairs = tracks[track]
        original = [row['original_frame_index'] for row in pairs]
        conditions = []
        choices = [('raw_mouth_vs_head','local_motion','global_motion'),
                   ('stabilized_mouth_vs_head','compensated_motion','compensated_global_motion')]
        if include_whole_dog:
            choices.append(('whole_dog_motion','whole_dog_motion',None))
        for name, field, global_field in choices:
            availability = 'whole_dog_motion_available' if global_field is None else 'available'
            mask = [row[availability] and row[field] is not None for row in pairs]
            global_mask = None if global_field is None else [row['available'] and row[global_field] is not None for row in pairs]
            series = MotionSeries(recording_id, original, [registry[i].pts for i in original], str(base),
                [str(registry[i].duration) for i in original], [row[field] for row in pairs], available=mask,
                global_motion=None if global_field is None else [row[global_field] for row in pairs],
                global_available=global_mask,
                occluded=None if global_field is None or not any('occluded' in row for row in pairs) else [row.get('occluded',False) for row in pairs],
                tiny=None if global_field is None or not any('tiny' in row for row in pairs) else [row.get('tiny',False) for row in pairs],
                motion_units=UNITS,
                region_kind='whole_dog_original_pixel_overlap' if global_field is None else 'unreviewed_predicted_mouth_envelope')
            unverified = synchrony_features(envelope, series, window_start_seconds=str(start),
                                           window_end_seconds=str(end), offset_seconds=None, config=config)
            conditional = synchrony_features(envelope, series, window_start_seconds=str(start),
                                             window_end_seconds=str(end), offset_seconds='0', config=config)
            conditions.append({'condition':name, 'primary_unverified_alignment':unverified,
                'container_zero_correction_diagnostic_only':conditional,'physical_alignment_verified':False})
        measured = sum(row['available'] and (row['local_motion'] is not None or row['compensated_motion'] is not None) for row in pairs)
        output.append({'tracklet_id':track,'measured_pairs':measured,'possible_pairs':len(pairs),'conditions':conditions})
    return output
