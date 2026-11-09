"""Measure session-to-video soundtrack offsets offline; never accept an AV/source label.

Requires existing NumPy/SciPy/FFmpeg. Fixed distributed queries, distant alternatives
and shuffled controls expose ambiguous/partial matches. Review the report separately;
an embedded soundtrack match is not a physical camera/lip synchronization check.
"""
import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.audio_visual.media import MEDIA_FORMATS, run_tool
from scripts.evaluate_audio_visual_events import write_atomic_new

PCM_RATE = 8000
ENVELOPE_RATE = 100
QUERY_FRACTIONS = (Fraction(1, 10), Fraction(3, 10), Fraction(1, 2),
                   Fraction(7, 10), Fraction(9, 10))
SOURCE_BYTE_LIMIT = 512 * 1024 * 1024


def source_snapshot(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > SOURCE_BYTE_LIMIT:
        raise ValueError('Expected regular local source at most512MiB')
    before = path.stat()
    digest = hashlib.sha256()
    count = 0
    with path.open('rb') as handle:
        while block := handle.read(1024 * 1024):
            count += len(block)
            if count > SOURCE_BYTE_LIMIT:
                raise ValueError('Source grew beyond byte budget')
            digest.update(block)
    after = path.stat()
    stamp = lambda s: (s.st_ino, s.st_size, s.st_mtime_ns)
    if stamp(before) != stamp(after):
        raise ValueError('Source changed during hashing')
    return {'sha256': digest.hexdigest(), 'size_bytes': after.st_size}, stamp(after)


def stream_origin(stream, supplied_origin=None):
    metadata = stream.get('start_time')
    if metadata is None and supplied_origin is None:
        raise ValueError('Missing stream origin requires explicit caller origin')
    origin = Fraction(metadata if metadata is not None else supplied_origin)
    if supplied_origin is not None and metadata is not None and Fraction(supplied_origin) != origin:
        raise ValueError('Caller origin conflicts with source stream metadata')
    return origin, 'stream_metadata' if metadata is not None else 'caller_supplied_missing_stream_origin'


def decode_audio(path, stream_index, max_seconds, *, require_video=False, supplied_origin=None):
    import numpy as np
    if type(stream_index) is not int or stream_index < 0:
        raise ValueError('Audio stream index must be nonnegative integer')
    if type(max_seconds) is not int or not 20 <= max_seconds <= 1800:
        raise ValueError('Decode duration cap must be20..1800seconds')
    snapshot, stamp = source_snapshot(path)
    common = ['-v', 'error', '-protocol_whitelist', 'file,pipe',
              '-format_whitelist', MEDIA_FORMATS]
    probe = json.loads(run_tool(['ffprobe', *common, '-show_format', '-show_streams',
                                '-of', 'json', str(path)], max_bytes=1024 * 1024))
    duration = float(probe['format']['duration'])
    if not math.isfinite(duration) or not 0 < duration <= max_seconds:
        raise ValueError('Whole source duration unavailable or exceeds decode cap')
    selected = [s for s in probe['streams'] if s['index'] == stream_index and s['codec_type'] == 'audio']
    if len(selected) != 1 or (require_video and not any(s['codec_type'] == 'video' for s in probe['streams'])):
        raise ValueError('Explicit audio stream or required video unavailable')
    stream = selected[0]
    if int(stream['channels']) > 8 or int(stream['sample_rate']) > 192000:
        raise ValueError('Audio input exceeds decode limits')
    # Origins are mandatory: an undocumented zero would conflate distinct clocks.
    origin, origin_provenance = stream_origin(stream, supplied_origin)
    raw = run_tool(['ffmpeg', *common, '-nostdin', '-i', str(path), '-map', f'0:{stream_index}',
                    '-t', str(max_seconds), '-vn', '-sn', '-dn', '-ac', '1', '-ar', str(PCM_RATE),
                    '-f', 'f32le', '-'], timeout=90,
                   max_bytes=max_seconds * PCM_RATE * 4 + 4096, reject_stderr=True)
    if not raw or len(raw) % 4 or len(raw) > max_seconds * PCM_RATE * 4:
        raise ValueError('Invalid or over-budget decoded PCM')
    samples = np.frombuffer(raw, dtype='<f4').astype(np.float64)
    if not np.isfinite(samples).all():
        raise ValueError('Nonfinite audio')
    if stamp != (path.stat().st_ino, path.stat().st_size, path.stat().st_mtime_ns):
        raise ValueError('Source changed during decode')
    return samples, {**snapshot, 'file_name': path.name, 'audio_stream_index': stream_index,
                     'stream_start_seconds': str(origin), 'stream_origin_provenance': origin_provenance, 'stream_time_base': stream['time_base'],
                     'declared_duration_seconds': probe['format']['duration'],
                     'decoded_sample_frames_8khz': len(samples), 'mono_pcm_sha256': hashlib.sha256(raw).hexdigest()}, stamp


def log_rms_envelope(samples):
    import numpy as np
    from scipy.signal import butter, sosfiltfilt
    samples = np.asarray(samples, dtype=np.float64)
    if samples.ndim != 1 or len(samples) < PCM_RATE or not np.isfinite(samples).all():
        raise ValueError('Expected finite mono audio of at least1second')
    filtered = sosfiltfilt(butter(4, [150, 3000], btype='bandpass', fs=PCM_RATE, output='sos'), samples)
    count = len(filtered) // (PCM_RATE // ENVELOPE_RATE)
    rms = np.sqrt(np.mean(filtered[:count * 80].reshape(count, 80) ** 2, axis=1))
    return np.log(np.maximum(rms, 1e-8))


def normalized_match(reference, query, *, envelope_rate=ENVELOPE_RATE, exclusion_seconds=2):
    """Return strongest and distant alternative matches; no acceptance decision."""
    import numpy as np
    from scipy.signal import fftconvolve
    x, q = np.asarray(reference, dtype=np.float64), np.asarray(query, dtype=np.float64)
    if (x.ndim != 1 or q.ndim != 1 or len(q) < 2 or len(x) < len(q)
            or not np.isfinite(x).all() or not np.isfinite(q).all()
            or type(envelope_rate) is not int or envelope_rate <= 0
            or not math.isfinite(exclusion_seconds) or exclusion_seconds < 0):
        raise ValueError('Invalid finite correlation supports or exclusion')
    q = q - q.mean()
    energy = float(np.dot(q, q))
    if energy <= 1e-20:
        raise ValueError('Constant/silent query cannot establish timing')
    n = len(q)
    sums = np.r_[0, np.cumsum(x)]
    squares = np.r_[0, np.cumsum(x * x)]
    variance = squares[n:] - squares[:-n] - (sums[n:] - sums[:-n]) ** 2 / n
    valid = variance > 1e-20
    if not valid.any():
        raise ValueError('Constant reference cannot establish timing')
    scores = np.full(len(variance), -np.inf)
    scores[valid] = fftconvolve(x, q[::-1], mode='valid')[valid] / np.sqrt(variance[valid] * energy)
    # Floating-point roundoff can produce tiny excursions outside[-1,1].
    scores[valid] = np.clip(scores[valid], -1, 1)
    index = int(np.argmax(scores))
    alternatives = scores.copy()
    distance = int(math.ceil(exclusion_seconds * envelope_rate))
    alternatives[max(0, index-distance):index+distance+1] = -np.inf
    other = int(np.argmax(alternatives))
    available = math.isfinite(float(alternatives[other]))
    return {'reference_envelope_index': index, 'correlation': float(scores[index]),
            'best_other_peak_excluding_seconds': exclusion_seconds,
            'best_other_correlation': float(alternatives[other]) if available else None,
            'best_other_reference_envelope_index': other if available else None}


def measure_envelopes(reference, session, *, query_seconds=20, seed=23806945):
    import numpy as np
    if type(query_seconds) is not int or not 2 <= query_seconds <= 60:
        raise ValueError('Query duration must be2..60integerseconds')
    n = query_seconds * ENVELOPE_RATE
    if len(session) <= n or len(reference) < len(session):
        raise ValueError('Session must exceed query duration and fit reference for whole-session diagnostic')
    rng = np.random.default_rng(seed)
    rows = []
    for fraction in QUERY_FRACTIONS:
        k = (len(session)-n) * fraction.numerator // fraction.denominator
        query = session[k:k+n]
        row = normalized_match(reference, query)
        # Fixed200ms blocks preserve local amplitudes while disrupting chronology.
        shuffled = query.reshape(-1, 20)
        shuffled = shuffled[rng.permutation(len(shuffled))].reshape(-1)
        control = normalized_match(reference, shuffled)
        row.update({'query_fraction': str(fraction), 'session_envelope_start_index': k,
                    'session_start_seconds': str(Fraction(k, ENVELOPE_RATE)),
                    'relative_offset_seconds': str(Fraction(row['reference_envelope_index']-k, ENVELOPE_RATE)),
                    'shuffled_200ms_blocks_best_correlation': control['correlation']})
        rows.append(row)
    offsets = [Fraction(r['relative_offset_seconds']) for r in rows]
    return {'rows': rows, 'whole_session_match': normalized_match(reference, session),
            'offset_span_seconds': str(max(offsets)-min(offsets)),
            'diagnostic_median_relative_offset_seconds': str(sorted(offsets)[len(offsets)//2]),
            'accepted_offset_seconds': None, 'mapping_status': 'diagnostic_requires_separate_review',
            'physical_camera_alignment_verified': False, 'visible_source_labels_inferred': False}


def run(args):
    import numpy as np
    import scipy
    if args.output.exists():
        raise ValueError('Output already exists')
    started = time.perf_counter()
    video, video_meta, video_stamp = decode_audio(args.source_video, args.video_audio_stream_index,
                                                 args.max_seconds, require_video=True, supplied_origin=args.video_origin_seconds)
    session, session_meta, session_stamp = decode_audio(args.session_audio, args.session_audio_stream_index,
                                                       args.max_seconds, supplied_origin=args.session_origin_seconds)
    report = measure_envelopes(log_rms_envelope(video), log_rms_envelope(session),
                               query_seconds=args.query_seconds, seed=args.seed)
    origins = Fraction(video_meta['stream_start_seconds']) - Fraction(session_meta['stream_start_seconds'])
    for row in report['rows']:
        row['native_clock_offset_video_minus_session_seconds'] = str(Fraction(row['relative_offset_seconds']) + origins)
    for path, stamp in [(args.source_video, video_stamp), (args.session_audio, session_stamp)]:
        if stamp != (path.stat().st_ino, path.stat().st_size, path.stat().st_mtime_ns):
            raise ValueError('Source changed during analysis')
    report.update({'schema_version': 'session_audio_mapping_diagnostic_v1', 'video_source': video_meta,
        'session_source': session_meta, 'policy': {'query_fractions': [str(f) for f in QUERY_FRACTIONS],
        'query_duration_seconds': args.query_seconds, 'query_start_rule': 'floor((session_envelope_count-query_count)*fraction)',
        'query_selection': 'fixed fractions before scoring', 'mono_pcm_rate': PCM_RATE, 'envelope_rate': ENVELOPE_RATE,
        'envelope': 'fourthorder150..3000HzButterworthZeroPhase;10msRMS;naturalLogFloor1e-8',
        'match': 'mean-centered normalized cross-correlation;full reference search',
        'alternative_exclusion_seconds': 2, 'shuffle_block_seconds': '1/5', 'shuffle_seed': args.seed,
        'max_source_bytes_each': SOURCE_BYTE_LIMIT, 'max_source_duration_seconds_each': args.max_seconds},
        'runtime': {'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__},
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'source_snapshots_verified_unchanged': True, 'wall_seconds': time.perf_counter()-started,
        'limitations': ['No threshold or best offset is automatically accepted.',
        'Envelope offsets have10ms grid resolution; not sample-accurate physical AV alignment.',
        'Soundtrack matching does not identify visible vocalizers or validate camera synchronization.',
        'Different/partial recordings may yield inconsistent or ambiguous matches.']})
    write_atomic_new(args.output, report)
    print('Diagnostic written; acceptance and physical camera alignment remain unverified.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-video', required=True, type=Path)
    parser.add_argument('--session-audio', required=True, type=Path)
    parser.add_argument('--video-audio-stream-index', required=True, type=int)
    parser.add_argument('--session-audio-stream-index', required=True, type=int)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--video-origin-seconds', help='Explicit origin only when stream metadata is absent')
    parser.add_argument('--session-origin-seconds', help='Explicit origin only when stream metadata is absent, e.g. WAV sample0')
    parser.add_argument('--max-seconds', default=900, type=int)
    parser.add_argument('--query-seconds', default=20, type=int)
    parser.add_argument('--seed', default=23806945, type=int)
    args = parser.parse_args()
    try:
        run(args)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.exit(2, f'Session audio mapping failed: {exc}\n')


if __name__ == '__main__':
    main()
