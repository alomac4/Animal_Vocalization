"""Verified original-timeline playback containing only the analyzed audio track.

Stream copy is optional. Unsupported remux/clock/PCM cases disable seeking while
leaving bark proposals and the independently rendered result available.
"""
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re
import tempfile
import time

from .contracts import seconds
from .media import Cancelled, MEDIA_FORMATS, MediaError, _source_digest, inspect_media, run_tool

PLAYBACK_NAME = 'bark-playback.mp4'
MAX_PLAYBACK_BYTES = 256 * 1024 * 1024
MAX_REMUX_OVERHEAD_BYTES = 4 * 1024 * 1024


def _audio_clock(audio):
    if audio is None or audio['clock_status'] != 'available' or audio['decoded_start_pts'] is None:
        raise ValueError('A continuous selected audio clock is required')
    return {'sample_rate': audio['sample_rate'], 'channels': audio['channels'],
            'decoded_sample_frames': audio['decoded_sample_frames'],
            'decoded_start_seconds': str(audio['decoded_start_pts'] * seconds(audio['time_base'])),
            'clock_status': audio['clock_status']}


def _video_clock(rows):
    return [(row['index'], row['pts'] * seconds(row['time_base']), seconds(row['duration'])) for row in rows]


def prepare_analysis_playback(source, directory, inspected, *, cancel=None,
                              max_source_bytes, timeout=30):
    if (type(max_source_bytes) is not int or not 0 < max_source_bytes <= MAX_PLAYBACK_BYTES
            or type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0):
        raise ValueError('Invalid playback resource limits')
    if type(inspected.get('audio_stream_count')) is not int or inspected['audio_stream_count'] <= 1:
        raise ValueError('Analysis playback is only needed for multiple audio streams')
    source, directory = Path(source), Path(directory)
    if source.is_symlink() or directory.is_symlink() or not directory.is_dir():
        raise ValueError('Expected local job directory')
    frames = inspected['video_pts']
    if (not frames or frames[0]['pts'] * seconds(frames[0]['time_base']) != 0
            or seconds(inspected['container_start_seconds']) != 0):
        raise ValueError('Unsupported original playback clock')
    original_audio = _audio_clock(inspected['audio'])
    selected_audio_index = inspected['audio']['stream_index']
    if type(selected_audio_index) is not int or selected_audio_index < 0:
        raise ValueError('Invalid selected audio stream')
    target = directory / PLAYBACK_NAME
    if target.exists() or target.is_symlink():
        raise ValueError('Analysis playback must be new')
    deadline = time.monotonic() + timeout

    class Watch:
        def is_set(self):
            return (cancel is not None and cancel.is_set()) or time.monotonic() >= deadline

    watch = Watch()

    def remaining():
        if cancel is not None and cancel.is_set():
            raise Cancelled('Analysis playback cancelled')
        value = deadline - time.monotonic()
        if value <= 0:
            raise MediaError('Analysis playback validation timed out')
        return value

    def digest(path, limit=max_source_bytes):
        return _source_digest(path, cancel=watch, max_bytes=limit)

    common = ['-v', 'error', '-protocol_whitelist', 'file,pipe', '-format_whitelist', MEDIA_FORMATS]

    def pcm_hash(path, stream_index):
        raw = run_tool(['ffmpeg', *common, '-nostdin', '-i', str(path),
            '-map', f'0:{stream_index}', '-vn', '-sn', '-dn', '-c:a', 'pcm_f32le',
            '-f', 'hash', '-hash', 'sha256', '-'], cancel=watch, timeout=remaining(),
            max_bytes=4096, reject_stderr=True)
        match = re.fullmatch(rb'SHA256=([0-9a-fA-F]{64})\s*', raw)
        if match is None:
            raise ValueError('Invalid decoded audio checksum')
        return match.group(1).decode().lower()

    published = False
    try:
        before_hash, before_stat = digest(source)
        if before_hash != inspected['source_sha256']:
            raise ValueError('Playback source differs from analyzed upload')
        source_size = source.stat().st_size
        sidecar_limit = min(max_source_bytes, source_size + MAX_REMUX_OVERHEAD_BYTES)
        # A private new path avoids exposing a partial sidecar. -fs bounds the
        # file-writing tool separately from bounded diagnostic stdout/stderr.
        with tempfile.TemporaryDirectory(prefix='.bark-playback-', dir=directory) as folder:
            temporary = Path(folder)/'playback.mp4'
            run_tool(['ffmpeg', *common, '-nostdin', '-n', '-copyts', '-i', str(source),
                '-map', '0:v:0', '-map', f'0:{selected_audio_index}', '-c', 'copy',
                '-map_metadata', '-1', '-map_metadata:s', '-1', '-map_chapters', '-1',
                '-metadata:s:v:0', 'handler_name=VideoHandler', '-metadata:s:a:0', 'handler_name=SoundHandler',
                '-metadata:s:v:0', 'language=und', '-metadata:s:a:0', 'language=und',
                '-disposition:a:0', 'default', '-fflags', '+bitexact', '-avoid_negative_ts', 'disabled',
                '-movflags', '+faststart', '-fs', str(sidecar_limit), '-f', 'mp4', str(temporary)],
                cancel=watch, timeout=remaining(), max_bytes=4096, reject_stderr=True)
            after = inspect_media(temporary, cancel=watch, timeout=remaining(), max_source_bytes=sidecar_limit)
            if (after.get('audio_stream_count') != 1 or after['video_frame_count'] != inspected['video_frame_count']
                    or _video_clock(after['video_pts']) != _video_clock(frames)
                    or _audio_clock(after['audio']) != original_audio
                    or seconds(after['container_start_seconds']) != 0):
                raise ValueError('Playback remux changed the original clocks')
            original_pcm = pcm_hash(source, selected_audio_index)
            if pcm_hash(temporary, after['audio']['stream_index']) != original_pcm:
                raise ValueError('Playback remux changed the selected audio PCM')
            tags = json.loads(run_tool(['ffprobe', *common[2:], '-v', 'error', '-show_entries',
                'format_tags:stream_tags:chapter', '-of', 'json', str(temporary)],
                cancel=watch, timeout=remaining(), max_bytes=65536, reject_stderr=True))
            # MP4 structural/generated tags are retained, never uploaded titles,
            # descriptions, location, account, device, or chapter metadata.
            if tags.get('chapters'):
                raise ValueError('Playback retained chapter metadata')
            for key, value in tags.get('format', {}).get('tags', {}).items():
                if key in ('major_brand', 'minor_version', 'compatible_brands'):
                    continue
                if key == 'encoder' and isinstance(value, str) and re.fullmatch(r'Lavf[0-9.]+', value):
                    continue
                raise ValueError('Playback retained unsupported format metadata')
            for stream in tags.get('streams', []):
                for key, value in stream.get('tags', {}).items():
                    if ((key == 'language' and value == 'und')
                            or (key == 'handler_name' and value in ('VideoHandler', 'SoundHandler'))
                            or (key == 'vendor_id' and value == '[0][0][0][0]')):
                        continue
                    raise ValueError('Playback retained unsupported stream metadata')
            final_source_hash, final_source_stat = digest(source)
            if final_source_hash != before_hash or final_source_stat != before_stat:
                raise ValueError('Playback source changed during validation')
            sidecar_hash, _ = digest(temporary, sidecar_limit)
            remaining()
            # The job owns this fixed path and publication runs once. Never
            # overwrite another file if the job lifecycle invariant is broken.
            import os
            os.link(temporary, target)
            published = True
            return {'file_name': PLAYBACK_NAME, 'source_sha256': before_hash,
                    'sha256': sidecar_hash, 'size_bytes': target.stat().st_size,
                    'source_size_bytes': source_size, 'max_size_bytes': sidecar_limit,
                    'original_audio_stream_index': selected_audio_index,
                    'playback_audio_stream_index': after['audio']['stream_index'],
                    'video_frame_count': after['video_frame_count'], 'video_pts_preserved': True,
                    'audio_pcm_sha256': original_pcm, 'audio_clock': original_audio,
                    'single_audio_stream_verified': True, 'metadata_stripped': True}
    except Cancelled:
        if cancel is not None and cancel.is_set():
            raise
        raise MediaError('Analysis playback validation timed out') from None
    except BaseException:
        if published:
            target.unlink(missing_ok=True)
        raise


def approved_analysis_playback(directory, *, expected_source_sha256=None):
    from .application import COMPLETION_NAME, MAX_COMPLETION_BYTES
    directory = Path(directory)
    marker, path = directory/COMPLETION_NAME, directory/PLAYBACK_NAME
    if (directory.is_symlink() or marker.is_symlink() or path.is_symlink()
            or not marker.is_file() or not path.is_file()
            or marker.stat().st_size > MAX_COMPLETION_BYTES
            or not 0 < path.stat().st_size <= MAX_PLAYBACK_BYTES):
        raise FileNotFoundError('Analysis playback unavailable')
    complete = json.loads(marker.read_text())
    if not isinstance(complete, dict):
        raise FileNotFoundError('Analysis playback integrity metadata invalid')
    playback = complete.get('analysis_playback')
    bark = complete.get('bark_analysis')
    if (not isinstance(playback, dict) or playback.get('file_name') != PLAYBACK_NAME
            or playback.get('source_sha256') != complete.get('source_sha256')
            or (expected_source_sha256 is not None and complete.get('source_sha256') != expected_source_sha256)
            or complete.get('calibration_status') != 'uncalibrated' or complete.get('identity_status') != 'not_run'
            or not isinstance(bark, dict) or bark.get('status') != 'ready' or bark.get('seek_target') != 'analysis_playback' or bark.get('seek_status') != 'available'
            or type(playback.get('size_bytes')) is not int or playback['size_bytes'] != path.stat().st_size
            or type(playback.get('source_size_bytes')) is not int or not 0 < playback['source_size_bytes'] <= MAX_PLAYBACK_BYTES
            or type(playback.get('max_size_bytes')) is not int
            or not playback['size_bytes'] <= playback['max_size_bytes'] <= min(MAX_PLAYBACK_BYTES, playback['source_size_bytes'] + MAX_REMUX_OVERHEAD_BYTES)
            or playback.get('single_audio_stream_verified') is not True or playback.get('video_pts_preserved') is not True
            or playback.get('metadata_stripped') is not True):
        raise FileNotFoundError('Analysis playback integrity metadata invalid')
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        while block := handle.read(1024*1024):
            digest.update(block)
    if playback.get('sha256') != digest.hexdigest():
        raise FileNotFoundError('Analysis playback integrity check failed')
    return path
