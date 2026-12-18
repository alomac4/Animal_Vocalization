"""Bounded bark-specific results for the existing authenticated job payload.

Only explicit pretrained Bark/Bow-wow evidence produces a proposal. Generic Dog,
growl, howl and yip scores alone never become bark events or source identities.
"""
from functools import lru_cache
from fractions import Fraction
from pathlib import Path

from .categories import class_map
from .contracts import AudioClock, seconds, validate_score
from .dog_bark import dog_bark_hierarchy
from .bark_decoding import decode_activity_bins, decoder_options
from .media import Cancelled

MAX_PUBLIC_BARK_EVENTS = 128
MAX_MODEL_WINDOWS = 10000
_VISUAL_GATE_KEYS = frozenset({'enabled','mode','dog_threshold'})
_VISUAL_GATE_MODE = 'dog_activity_union_v1'


@lru_cache(maxsize=1)
def _panns_classes():
    return class_map(Path(__file__).parent / 'vendor/panns/class_labels_indices.csv')


def bark_analysis(inspected, config, windows, *, cancel=None, limit=MAX_PUBLIC_BARK_EVENTS):
    """Reduce validated source clocks and raw scores to a conservative UI summary.

    Times refer to the original uploaded video's first presentation timestamp,
    rather than assuming the first decoded audio sample starts at video zero.
    The existing renderer may re-time VFR video, so these are original-clip times,
    not an independently verified lip-sync or rendered-player seeking contract.
    ``limit=None`` keeps every interval for server-private frame gating only;
    public payloads always use the bounded default.
    """
    if limit is not None and (type(limit) is not int or limit < 0):
        raise ValueError('Invalid bark event limit')
    audio = inspected['audio']
    result = {'status': 'unavailable', 'audio_status': 'present' if audio else 'missing_audio',
              'bark_count': None, 'events': [], 'events_truncated': False,
              'analyzed_duration_seconds': None, 'timeline_duration_seconds': None,
              'audio_stream_index': audio['stream_index'] if audio else None,
              'source_status': 'unknown', 'calibration_status': 'uncalibrated',
              'boundary_status': None, 'timestamp_reference': 'original_video_start',
              'timing_status': 'container_clock_only', 'physical_alignment_verified': False,
              'seek_target': 'original_video', 'seek_status': 'unavailable'}
    if audio is None:
        result['status'] = 'missing_audio'
        return result
    if audio['clock_status'] != 'available' or audio['decoded_start_pts'] is None:
        return result
    audio_duration = Fraction(audio['decoded_sample_frames'], audio['sample_rate'])
    result['analyzed_duration_seconds'] = float(audio_duration)
    audio_origin = audio['decoded_start_pts'] * seconds(audio['time_base'])
    frames = inspected['video_pts']
    if frames:
        origin = frames[0]['pts'] * seconds(frames[0]['time_base'])
        last = frames[-1]
        timeline_end = last['pts'] * seconds(last['time_base']) + seconds(last['duration']) - origin
    else:
        origin, timeline_end = audio_origin, audio_duration
        result['timestamp_reference'] = 'selected_audio_start'
    if timeline_end <= 0:
        return result
    result['timeline_duration_seconds'] = float(timeline_end)
    # Older injected processors and future unknown adapters must not turn generic
    # events into a misleading zero-bark result.
    if not isinstance(config, dict) or config.get('model') not in ('panns', 'panns_sed'):
        return result
    if not isinstance(windows, list) or len(windows) > MAX_MODEL_WINDOWS:
        raise ValueError('Bark model windows exceed the bounded application contract')
    if not windows:
        return result
    classes = _panns_classes()
    clock = AudioClock(audio['sample_rate'], audio['decoded_sample_frames'], audio['channels'], audio_origin)
    candidates = []
    score_grid = []
    decoder = decoder_options(config.get('experimental_bark_decoder'))
    previous = None
    for window in windows:
        if cancel is not None and cancel.is_set():
            raise Cancelled('Bark analysis cancelled')
        if not isinstance(window, dict):
            raise ValueError('Invalid bark model window')
        start, end = seconds(window['start_seconds']), seconds(window['end_seconds'])
        if start < 0 or end <= start or (previous is not None and start < previous):
            raise ValueError('Bark model windows must be ordered positive supports')
        previous = start
        bounds = clock.bounds(start, end)
        evidence = dog_bark_hierarchy(window['scores'], classes)
        if bounds[0] >= bounds[1]:
            continue
        # Native decoded samples are canonical. Convert to the original video's
        # elapsed presentation clock only after outward-rounded sample clamping.
        a = max(Fraction(0), audio_origin + Fraction(bounds[0], clock.sample_rate) - origin)
        b = min(timeline_end, audio_origin + Fraction(bounds[1], clock.sample_rate) - origin)
        if a >= b:
            continue
        score_grid.append({'start': a, 'end': b,
                           'score': evidence['dog_call_evidence']['bark'],
                           'eligible': evidence['dog_branch_eligible']})
        if not decoder['enabled'] and evidence['bark_candidate']:
            if candidates and a <= candidates[-1][1]:
                candidates[-1][1] = max(candidates[-1][1], b)
            else:
                candidates.append([a, b])
    decoding = None
    if decoder['enabled']:
        decoded, decoding = decode_activity_bins(score_grid, config['experimental_bark_decoder'])
        candidates = [list(span) for span in decoded]
    # Native players normalize container origins differently for offset streams.
    # Seeking is enabled only for the known common zero-origin original-video
    # case; never reinterpret these times as the CFR rendered result's clock.
    container_start = inspected.get('container_start_seconds')
    try:
        seek_available = bool(frames) and origin == 0 and type(container_start) is str and seconds(container_start) == 0
    except ValueError:
        seek_available = False
    kept = candidates if limit is None else candidates[:limit]
    result.update(status='ready', bark_count=len(candidates),
                  events=[{'start_seconds': float(a), 'end_seconds': float(b), 'source_status': 'unknown',
                           'seek_seconds': float(a) if seek_available else None}
                          for a, b in kept],
                  events_truncated=len(kept) < len(candidates),
                  seek_status='available' if seek_available else 'unavailable',
                  boundary_status=('experimental_score_grid_unvalidated' if decoder['enabled'] else
                                   'sed_native_grid_unvalidated' if config['model'] == 'panns_sed' else
                                   'coarse_model_window'))
    if decoding is not None:
        result['experimental_decoding'] = decoding
    return result


def visual_gate_options(value):
    """Validate a private high-recall gate that never changes public bark events."""
    if value is None:
        return {'enabled':False}
    if not isinstance(value,dict) or set(value)-_VISUAL_GATE_KEYS or type(value.get('enabled')) is not bool:
        raise ValueError('Invalid experimental visual gate configuration')
    if not value['enabled']:
        if set(value)!={'enabled'}:
            raise ValueError('Disabled experimental visual gate must not carry parameters')
        return {'enabled':False}
    if value.get('mode')!=_VISUAL_GATE_MODE:
        raise ValueError('Unsupported experimental visual gate mode')
    threshold=value.get('dog_threshold',.3);validate_score(threshold)
    if not .1<=threshold<=.8:
        raise ValueError('Experimental visual gate dog threshold must be 0.1 to 0.8')
    return {'enabled':True,'mode':_VISUAL_GATE_MODE,'dog_threshold':float(threshold)}


def visual_gate_analysis(inspected, config, windows, *, cancel=None):
    """Return private dog-activity regions for detector recall, never publication."""
    strict=bark_analysis(inspected,config,windows,cancel=cancel,limit=None)
    options=visual_gate_options(config.get('experimental_visual_gate') if isinstance(config,dict) else None)
    if not options['enabled'] or strict['status']!='ready':
        return strict
    audio=inspected['audio'];frames=inspected['video_pts']
    audio_origin=audio['decoded_start_pts']*seconds(audio['time_base'])
    origin=frames[0]['pts']*seconds(frames[0]['time_base']) if frames else audio_origin
    timeline_end=seconds(str(strict['timeline_duration_seconds']))
    clock=AudioClock(audio['sample_rate'],audio['decoded_sample_frames'],audio['channels'],audio_origin)
    classes=_panns_classes();candidates=[];previous=None
    for window in windows:
        if cancel is not None and cancel.is_set():raise Cancelled('Visual gate analysis cancelled')
        start,end=seconds(window['start_seconds']),seconds(window['end_seconds'])
        if start<0 or end<=start or (previous is not None and start<previous):
            raise ValueError('Visual gate windows must be ordered positive supports')
        previous=start;bounds=clock.bounds(start,end)
        if bounds[0]>=bounds[1]:continue
        evidence=dog_bark_hierarchy(window['scores'],classes)
        if evidence['general_evidence']['dog']<options['dog_threshold']:continue
        a=max(Fraction(0),audio_origin+Fraction(bounds[0],clock.sample_rate)-origin)
        b=min(timeline_end,audio_origin+Fraction(bounds[1],clock.sample_rate)-origin)
        if a>=b:continue
        if candidates and a<=candidates[-1][1]:candidates[-1][1]=max(candidates[-1][1],b)
        else:candidates.append([a,b])
    seek_available=strict['seek_status']=='available'
    return {**strict,'bark_count':len(candidates),'events':[
        {'start_seconds':float(a),'end_seconds':float(b),'source_status':'unknown',
         'seek_seconds':float(a) if seek_available else None} for a,b in candidates],
        'events_truncated':False,'boundary_status':'private_dog_activity_gate_unvalidated',
        'private_visual_gate':True,'public_bark_count':strict['bark_count']}
