"""Bounded bark-specific results for the existing authenticated job payload.

Only explicit pretrained Bark/Bow-wow evidence produces a proposal. Generic Dog,
growl, howl and yip scores alone never become bark events or source identities.
"""
from functools import lru_cache
from fractions import Fraction
from pathlib import Path

from .categories import class_map
from .contracts import AudioClock, seconds
from .dog_bark import dog_bark_hierarchy
from .media import Cancelled

MAX_PUBLIC_BARK_EVENTS = 128
MAX_MODEL_WINDOWS = 10000


@lru_cache(maxsize=1)
def _panns_classes():
    return class_map(Path(__file__).parent / 'vendor/panns/class_labels_indices.csv')


def bark_analysis(inspected, config, windows, *, cancel=None):
    """Reduce validated source clocks and raw scores to a conservative UI summary.

    Times refer to the original uploaded video's first presentation timestamp,
    rather than assuming the first decoded audio sample starts at video zero.
    The existing renderer may re-time VFR video, so these are original-clip times,
    not an independently verified lip-sync or rendered-player seeking contract.
    """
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
        if not evidence['bark_candidate'] or bounds[0] >= bounds[1]:
            continue
        # Native decoded samples are canonical. Convert to the original video's
        # elapsed presentation clock only after outward-rounded sample clamping.
        a = max(Fraction(0), audio_origin + Fraction(bounds[0], clock.sample_rate) - origin)
        b = min(timeline_end, audio_origin + Fraction(bounds[1], clock.sample_rate) - origin)
        if a >= b:
            continue
        if candidates and a <= candidates[-1][1]:
            candidates[-1][1] = max(candidates[-1][1], b)
        else:
            candidates.append([a, b])
    # Native players normalize container origins differently for offset streams.
    # Seeking is enabled only for the known common zero-origin original-video
    # case; never reinterpret these times as the CFR rendered result's clock.
    container_start = inspected.get('container_start_seconds')
    try:
        seek_available = bool(frames) and origin == 0 and type(container_start) is str and seconds(container_start) == 0
    except ValueError:
        seek_available = False
    result.update(status='ready', bark_count=len(candidates),
                  events=[{'start_seconds': float(a), 'end_seconds': float(b), 'source_status': 'unknown',
                           'seek_seconds': float(a) if seek_available else None}
                          for a, b in candidates[:MAX_PUBLIC_BARK_EVENTS]],
                  events_truncated=len(candidates) > MAX_PUBLIC_BARK_EVENTS,
                  seek_status='available' if seek_available else 'unavailable',
                  boundary_status='sed_native_grid_unvalidated' if config['model'] == 'panns_sed' else 'coarse_model_window')
    return result
