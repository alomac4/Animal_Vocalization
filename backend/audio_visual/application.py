"""Default-off, server-only event exports; no identity memory or model downloads.

The caller's single job executor owns this stage. Deadlines/cancellation are
cooperative: model loading and an individual synchronous forward cannot be
interrupted, so this experimental stage is not a hard wall-clock guarantee.
"""
from dataclasses import asdict
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import tempfile

from .contracts import AudioClock, Event, VideoFrame, integer, intersecting_frames, seconds, validate_events, validate_score
from .export import write_json_new
from .media import Cancelled, inspect_media


EXPORT_NAMES = {'jsonl': 'audio_visual.events.jsonl', 'csv': 'audio_visual.events.csv'}
COMPLETION_NAME = 'audio_visual.complete.json'
PLAYBACK_NAME = 'bark-playback.mp4'
RETAINED_FILES = frozenset((*EXPORT_NAMES.values(), COMPLETION_NAME, PLAYBACK_NAME))
MAX_EXPORT_BYTES = 8 * 1024 * 1024
MAX_COMPLETION_BYTES = 64 * 1024
FAILURE_MESSAGE = 'Audio-visual analysis failed. The rendered video remains available.'


def public_status(status, job_id, *, event_count=None, bark_analysis=None):
    payload = {'status': status, 'experimental': True, 'calibration_status': 'uncalibrated',
            'identity_status': 'not_run', 'event_count': event_count,
            'exports': {kind: f'/jobs/{job_id}/audio-visual/{kind}' for kind in EXPORT_NAMES} if status == 'ready' else None,
            'error': FAILURE_MESSAGE if status == 'failed' else None}
    if status == 'ready' and bark_analysis is not None:
        bark = dict(bark_analysis)
        if bark.get('seek_target') == 'analysis_playback' and bark.get('seek_status') == 'available':
            bark['seek_path'] = f'/jobs/{job_id}/bark-playback'
        payload['bark_analysis'] = bark
    return payload


def _cancelled(cancel):
    if cancel is not None and cancel.is_set():
        raise Cancelled('Audio-visual analysis cancelled')


def uploaded_digest(source, *, max_bytes, cancel=None):
    source = Path(source)
    if source.is_symlink() or not source.is_file() or source.stat().st_size > max_bytes:
        raise ValueError('Invalid uploaded source')
    digest, count = hashlib.sha256(), 0
    with source.open('rb') as handle:
        before = os.fstat(handle.fileno())
        while chunk := handle.read(1024 * 1024):
            _cancelled(cancel)
            count += len(chunk)
            if count > max_bytes:
                raise ValueError('Uploaded source exceeds budget')
            digest.update(chunk)
        after = os.fstat(handle.fileno())
    if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
        raise ValueError('Uploaded source changed')
    return digest.hexdigest()


def reuse_prior_result(source, config, prior, cancel=None, *, max_source_bytes=256 * 1024 * 1024):
    """Accept a phase-1 proposal result for matching instead of re-scoring audio.

    The prior must come from the same configuration and the same upload bytes;
    the publisher still revalidates every clock/event contract independently.
    """
    if (not isinstance(prior, (tuple, list)) or len(prior) != 3 or not isinstance(prior[0], dict)
            or not isinstance(prior[1], list) or not isinstance(prior[2], list)):
        raise ValueError('Invalid prior audio result structure')
    metadata, events, windows = prior
    if metadata.get('config') != config:
        raise ValueError('Prior audio result used another configuration')
    digest = uploaded_digest(source, max_bytes=max_source_bytes, cancel=cancel)
    if metadata.get('source_sha256') != digest:
        raise ValueError('Prior audio result describes other source bytes')
    if 'bark_matching' in metadata:
        raise ValueError('Prior audio result already contains matching output')
    return metadata, events, windows


def analyze_upload(source, config_path, cancel, *, matching=True, prior=None, model=None):
    """Explicit local CPU model configuration only; never auto-install/download.

    ``matching=False`` returns bark proposals before any visual evidence exists
    (the bark-interval detection gate); matching then runs in a later call.
    ``prior`` is that phase-1 result: the matching call then reuses its scores
    instead of decoding and scoring the same audio a second time.
    """
    if type(matching) is not bool:
        raise ValueError('Matching selection must be explicit')
    if prior is not None and not matching:
        raise ValueError('A prior audio result is only reused for matching')
    path = Path(config_path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 64 * 1024:
        raise ValueError('Explicit local audio configuration required')
    config = json.loads(path.read_text())
    if config.get('model') not in ('panns', 'panns_sed') or config.get('model_rate') != 32000:
        raise ValueError('Server pilot supports reviewed PyTorch audio adapters only')
    if config['model'] == 'panns' and not (1 <= seconds(config.get('window_seconds')) <= 10
                                           and 0 < seconds(config.get('hop_seconds')) <= seconds(config['window_seconds'])):
        raise ValueError('Category model window exceeds bounded server pilot')
    # TensorFlow/YAMNet stays in its separately managed experiment interpreter.
    if prior is not None:
        result = reuse_prior_result(source, config, prior, cancel)
    else:
        from .pipeline import analyze_source
        # A reused (warm) model must have been built from this exact configuration;
        # analyze_source rejects any mismatch.
        result = analyze_source(source, config, model=model, cancel=cancel)
    options=config.get('bark_matching')
    if matching and isinstance(options,dict) and options.get('enabled') is True:
        metadata, events, windows = result
        try:
            from .bark_results import bark_analysis
            from .bark_attribution import analyze_matches
            metadata['bark_matching']=analyze_matches(source,metadata,bark_analysis(metadata,config,windows,cancel=cancel),options,cancel)
        except Cancelled:raise
        except Exception as exc:
            metadata['bark_matching']={'status':'unavailable','failure_kind':type(exc).__name__}
    return result


_INSPECTION_CACHE = {}
_INSPECTION_LOCK = __import__('threading').Lock()
_INSPECTION_CACHE_SIZE = 4


def inspect_upload(source, *, cancel=None, max_source_bytes):
    """inspect_media once per unchanged upload within this server process.

    The gate builder and the publisher both validate against the same upload.
    A repeat call still re-hashes the file and compares its stat, so a changed
    or replaced upload is always inspected again; only the frame probe is reused.
    """
    from copy import deepcopy
    source = Path(source)
    before = source.stat()
    # The inspector's identity is part of the key, so a substituted inspector
    # (tests, research seams) never receives another inspector's cached result.
    key = (id(inspect_media), str(source.resolve()), before.st_size, before.st_mtime_ns,
           getattr(before, 'st_ino', 0))
    with _INSPECTION_LOCK:
        cached = _INSPECTION_CACHE.get(key)
    if cached is not None:
        digest = uploaded_digest(source, max_bytes=max_source_bytes, cancel=cancel)
        after = source.stat()
        if (digest == cached['source_sha256']
                and (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)):
            return deepcopy(cached)
    inspected = inspect_media(source, cancel=cancel, max_source_bytes=max_source_bytes)
    with _INSPECTION_LOCK:
        _INSPECTION_CACHE[key] = deepcopy(inspected)
        while len(_INSPECTION_CACHE) > _INSPECTION_CACHE_SIZE:
            _INSPECTION_CACHE.pop(next(iter(_INSPECTION_CACHE)))
    return inspected


def _identifier(value):
    return isinstance(value, str) and re.fullmatch(r'[A-Za-z0-9_.:-]{1,128}', value) is not None


def _validated_events(metadata, events, inspected):
    if (not isinstance(metadata, dict) or not isinstance(events, list) or len(events) > 10000
            or metadata.get('source_sha256') != inspected['source_sha256']
            or metadata.get('audio') != inspected['audio']
            or metadata.get('video_pts') != inspected['video_pts']
            or metadata.get('video_frame_count') != inspected['video_frame_count']
            or metadata.get('calibration_status') != 'uncalibrated'):
        raise ValueError('Audio output does not match uploaded source clocks')
    recording_id = 'rec_' + inspected['source_sha256'][:24]
    if metadata.get('recording_id') != recording_id:
        raise ValueError('Audio recording key does not match source content')
    original = inspected['audio']
    if original is None:
        if events or metadata.get('pcm') is not None:
            raise ValueError('Missing audio cannot produce events')
        return [], None
    pcm = metadata.get('pcm')
    if (not isinstance(pcm, dict) or pcm.get('original_sample_rate') != original['sample_rate']
            or pcm.get('original_channels') != original['channels']
            or pcm.get('original_sample_frames') != original['decoded_sample_frames']):
        raise ValueError('Audio sample clock differs from decoded upload')
    for field, minimum in (('original_sample_rate', 1), ('original_channels', 1), ('original_sample_frames', 0)):
        integer(pcm[field], field, minimum)
    clock = AudioClock(original['sample_rate'], original['decoded_sample_frames'], original['channels'],
                       (original['decoded_start_pts'] or 0) * seconds(original['time_base']))
    fields = Event.__dataclass_fields__
    validated, exported = [], []
    config = metadata.get('config')
    if not isinstance(config, dict):
        raise ValueError('Missing explicit audio inference configuration')
    offset = config.get('audio_to_video_offset_seconds')
    if offset is not None and original['clock_status'] != 'available':
        raise ValueError('Discontinuous audio cannot claim aligned video frames')
    frames = [VideoFrame(**row) for row in inspected['video_pts']]
    for row in events:
        if not isinstance(row, dict) or any(name not in row for name in fields):
            raise ValueError('Missing event contract fields')
        event = Event(**{name: row[name] for name in fields})
        if (not _identifier(event.event_id) or event.evidence_ids
                or row.get('source_visibility', 'unknown') != 'unknown'
                or row.get('candidate_scores') or row.get('separated_audio') is not None
                or row.get('behavior_predictions') or row.get('vocalization') is not None
                or row.get('calibration_status') != 'uncalibrated'):
            raise ValueError('Application pilot supports unassigned coarse events only')
        category = row.get('proposal_category')
        if (not isinstance(category, str) or re.fullmatch(r'[a-z][a-z0-9_ -]{0,63}', category) is None
                or category not in event.category_scores):
            raise ValueError('Invalid proposal category')
        for name in event.category_scores:
            if re.fullmatch(r'[a-z][a-z0-9_ -]{0,63}', name) is None:
                raise ValueError('Invalid category score label')
        boundary = row.get('boundary_status')
        if boundary not in ('coarse_model_window', 'sed_native_grid_unvalidated', 'validation_tuned_native_grid'):
            raise ValueError('Unreviewed boundary status')
        expected_indices = None if offset is None else intersecting_frames(clock, event.start_sample, event.end_sample, frames, offset)
        if row.get('original_video_frame_indices') != expected_indices:
            raise ValueError('Event video indices differ from original presentation clock')
        expected_start = expected_indices[0] if expected_indices else None
        expected_end = expected_indices[-1] + 1 if expected_indices else None
        if (row.get('original_video_frame_start') != expected_start
                or row.get('original_video_frame_end_exclusive') != expected_end):
            raise ValueError('Event frame envelope differs from original video indices')
        # Deliberately omit raw features, top-class arrays, config/paths and extras.
        item = asdict(event)
        item.update(proposal_category=category, boundary_status=boundary, calibration_status='uncalibrated',
                    source_visibility='unknown', vocalization=None,
                    original_video_frame_indices=expected_indices, original_video_frame_start=expected_start,
                    original_video_frame_end_exclusive=expected_end)
        validated.append(event)
        exported.append(item)
    validate_events(validated, recording_id, clock)
    return exported, original


def bark_gate_for_result(source, result, *, expected_source_sha256, max_source_bytes, padding_seconds, cancel=None):
    """Bind phase-1 bark proposals to the upload before selecting frames to detect.

    Applies the publisher's own source/clock/event checks, then keeps every bark
    interval (not only the public first 128) for the server-private gate.
    """
    from ..detection_gate import build_gate
    from .bark_results import bark_analysis, visual_gate_analysis
    _cancelled(cancel)
    metadata, events, raw_windows = result
    inspected = inspect_upload(source, cancel=cancel, max_source_bytes=max_source_bytes)
    if inspected['source_sha256'] != expected_source_sha256:
        raise ValueError('Audio source differs from original uploaded bytes')
    _validated_events(metadata, events, inspected)
    bark = bark_analysis(inspected, metadata.get('config'), raw_windows, cancel=cancel, limit=None)
    visual_gate=visual_gate_analysis(inspected,metadata.get('config'),raw_windows,cancel=cancel)
    _cancelled(cancel)
    return build_gate(inspected,visual_gate,padding_seconds=padding_seconds,display_bark=bark),bark


def _write_bytes_new(path, content):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.av-export-', delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def publish_exports(source, directory, result, *, expected_source_sha256, max_source_bytes, cancel=None, attribution_enabled=False, dog_statistics=None):
    """Revalidate upload/contract independently of injected inference code."""
    _cancelled(cancel)
    metadata, events, raw_windows = result
    inspected = inspect_upload(source, cancel=cancel, max_source_bytes=max_source_bytes)
    if inspected['source_sha256'] != expected_source_sha256:
        raise ValueError('Audio source differs from original uploaded bytes')
    rows, original = _validated_events(metadata, events, inspected)
    from .bark_results import bark_analysis
    bark = bark_analysis(inspected, metadata.get('config'), raw_windows, cancel=cancel)
    if attribution_enabled:
        try:
            from .bark_attribution import validate_matches
            from .bark_visual import VISUAL_NAME
            hints=validate_matches(metadata.get('bark_matching'),bark,inspected,Path(directory)/VISUAL_NAME,dog_statistics)
            if hints is None:raise ValueError('Matching output unavailable')
            bark['matching_status']='experimental_suggestions'
            for event,hint in zip(bark['events'],hints):event['attribution']=hint
        except Cancelled:raise
        except Exception:
            bark['matching_status']='unavailable'
        bark.update(profile_scope='this_video_only',automatic_enrollment_enabled=False)
    jsonl = ''.join(json.dumps(row, allow_nan=False) + '\n' for row in rows).encode()
    buffer = io.StringIO(newline='')
    columns = ('event_id', 'start_sample', 'end_sample', 'sample_rate', 'proposal_category',
               'boundary_status', 'attribution_status', 'identity_status')
    writer = csv.DictWriter(buffer, fieldnames=columns)
    writer.writeheader()
    writer.writerows({name: row[name] for name in columns} for row in rows)
    contents = {'jsonl': jsonl, 'csv': buffer.getvalue().encode()}
    if any(len(value) > MAX_EXPORT_BYTES for value in contents.values()):
        raise ValueError('Audio event export exceeds budget')
    directory = Path(directory)
    created = []
    try:
        playback = None
        if inspected.get('audio_stream_count', 0) > 1:
            original_seek_available = bark['seek_status'] == 'available'
            # A native player's default audio need not be the selected first
            # audio stream. Never leave original-video seeking enabled while
            # attempting a source-faithful single-audio remux.
            bark['seek_status'] = 'unavailable'
            for event in bark['events']:
                event['seek_seconds'] = None
            if original_seek_available and bark['events']:
                try:
                    from .playback import prepare_analysis_playback
                    playback = prepare_analysis_playback(source, directory, inspected,
                        max_source_bytes=max_source_bytes, cancel=cancel)
                    if (not isinstance(playback, dict) or playback.get('file_name') != PLAYBACK_NAME
                            or playback.get('source_sha256') != expected_source_sha256
                            or playback.get('video_pts_preserved') is not True
                            or playback.get('single_audio_stream_verified') is not True
                            or playback.get('metadata_stripped') is not True
                            or playback.get('original_audio_stream_index') != original['stream_index']):
                        raise ValueError('Unverified analysis playback publication')
                except Cancelled:
                    raise
                except Exception:
                    # Playback is optional. Its codec/proof/resource failure
                    # must not discard valid audio proposals or processed video.
                    playback = None
                    failed_playback = directory / PLAYBACK_NAME
                    if failed_playback.is_symlink() or failed_playback.is_file():
                        failed_playback.unlink(missing_ok=True)
                if playback is not None:
                    created.append(directory / PLAYBACK_NAME)
                    bark.update(seek_status='available', seek_target='analysis_playback')
                    for event in bark['events']:
                        event['seek_seconds'] = event['start_seconds']
        for kind, content in contents.items():
            _cancelled(cancel)
            path = directory / EXPORT_NAMES[kind]
            _write_bytes_new(path, content)
            created.append(path)
        _cancelled(cancel)
        complete = {'schema_version': '1.0', 'source_sha256': expected_source_sha256,
                    'recording_id': 'rec_' + inspected['source_sha256'][:24], 'event_count': len(rows),
                    'audio_status': 'present' if original else 'missing_audio',
                    'calibration_status': 'uncalibrated', 'identity_status': 'not_run',
                    'bark_analysis': bark,
                    'analysis_playback': playback,
                    'export_sha256': {kind: hashlib.sha256(value).hexdigest() for kind, value in contents.items()}}
        if len(json.dumps(complete, allow_nan=False).encode()) > MAX_COMPLETION_BYTES:
            raise ValueError('Audio completion metadata exceeds budget')
        marker = directory / COMPLETION_NAME
        write_json_new(marker, complete)
        created.append(marker)
        return {'event_count': len(rows), 'bark_analysis': bark}
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise


def approved_export(directory, kind, *, expected_source_sha256=None):
    """Resolve only integrity-checked approved sidecars; never follow symlinks."""
    if kind not in EXPORT_NAMES:
        raise ValueError('Unsupported export format')
    directory = Path(directory)
    path, marker = directory / EXPORT_NAMES[kind], directory / COMPLETION_NAME
    if (directory.is_symlink() or path.is_symlink() or marker.is_symlink()
            or not path.is_file() or not marker.is_file() or path.stat().st_size > MAX_EXPORT_BYTES
            or marker.stat().st_size > MAX_COMPLETION_BYTES):
        raise FileNotFoundError('Audio export unavailable')
    complete = json.loads(marker.read_text())
    if (not isinstance(complete, dict) or not isinstance(complete.get('export_sha256'), dict)
            or (expected_source_sha256 is not None and complete.get('source_sha256') != expected_source_sha256)
            or complete.get('calibration_status') != 'uncalibrated' or complete.get('identity_status') != 'not_run'
            or type(complete.get('event_count')) is not int or complete['event_count'] < 0):
        raise FileNotFoundError('Audio export completion metadata invalid')
    if complete['export_sha256'].get(kind) != hashlib.sha256(path.read_bytes()).hexdigest():
        raise FileNotFoundError('Audio export integrity check failed')
    return path
