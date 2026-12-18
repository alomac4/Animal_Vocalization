"""Bounded, offline FFmpeg inspection. No downloads, serving integration or models."""
import hashlib
import json
from pathlib import Path
import subprocess
import time
import selectors
import os
import signal
import math
import stat
import struct
import queue
import threading
from fractions import Fraction

from .contracts import VideoFrame, integer, seconds

# Uploaded sources must be self-contained media, not playlists/manifests that
# dereference additional local files or network resources.
MEDIA_FORMATS = "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,wav,flac,ogg,mp3,aac"
MAX_PROBE_BYTES = 16 * 1024 * 1024
# ffprobe decodes single-threaded unless told otherwise. Frame-threaded decoding
# returns byte-identical frame timestamps (checked on H.264 720p/1080p uploads)
# and is about 7x faster for 1080p video, the dominant cost of -show_frames.
PROBE_DECODE_THREADS = str(max(1, min(16, os.cpu_count() or 1)))


class MediaError(RuntimeError):
    pass


class Cancelled(MediaError):
    pass


def run_tool(command, *, cancel=None, timeout=30, max_bytes=16 * 1024 * 1024, reject_stderr=False):
    """Drain both pipes with hard retained-byte budgets; never expose tool stderr.

    Reads are bounded before accumulation, so a fast child cannot fill an
    unbounded disk spool between polls. The child gets its own process group so
    timeout/cancellation can also stop descendants retaining the output pipes.
    """
    if (type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0
            or type(max_bytes) is not int or max_bytes <= 0):
        raise ValueError('Invalid subprocess limits')
    if cancel is not None and cancel.is_set():
        raise Cancelled('Media processing cancelled')
    if os.name == 'nt':
        # Windows selectors cannot monitor subprocess anonymous pipe handles.
        return run_tool_threaded(command, cancel=cancel, timeout=timeout,
                                 max_bytes=max_bytes, reject_stderr=reject_stderr)
    try:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   start_new_session=True)
    except OSError as exc:
        raise MediaError('Media tool unavailable') from exc
    selector = selectors.DefaultSelector()
    output = bytearray()
    counts = {'stdout': 0, 'stderr': 0}
    deadline = time.monotonic() + timeout
    try:
        for name, pipe in (('stdout', process.stdout), ('stderr', process.stderr)):
            os.set_blocking(pipe.fileno(), False)
            selector.register(pipe, selectors.EVENT_READ, name)
        while selector.get_map() or process.poll() is None:
            if cancel is not None and cancel.is_set():
                raise Cancelled('Media processing cancelled')
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise MediaError('Media processing timed out')
            for key, _ in selector.select(min(.05, remaining)):
                name = key.data
                # One excess byte is enough to detect over-budget output, but
                # never append it to retained stdout or retain private stderr.
                block = os.read(key.fileobj.fileno(), min(65536, max_bytes - counts[name] + 1))
                if not block:
                    selector.unregister(key.fileobj)
                    key.fileobj.close()
                    continue
                counts[name] += len(block)
                if counts[name] > max_bytes:
                    raise MediaError('Media tool output exceeds budget')
                if name == 'stdout':
                    output.extend(block)
        if process.returncode or (reject_stderr and counts['stderr']):
            raise MediaError('Media tool rejected input')
        return bytes(output)
    finally:
        selector.close()
        # Always stop the group, even if the original child exited before a
        # descendant that inherited its pipes. Our group is separate from it.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
        for pipe in (process.stdout, process.stderr):
            pipe.close()


def run_tool_threaded(command, *, cancel=None, timeout=30, max_bytes=16 * 1024 * 1024,
                      reject_stderr=False):
    """Bounded Windows-compatible pipe draining, also exercised on Linux.

    Reader queues and retained bytes are bounded. Windows uses taskkill for this
    owned process tree; it cannot guarantee discovery of descendants if the
    original parent already exited. Reader joins are bounded independently.
    """
    from .worker_runtime import stop_process_tree
    if (type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0
            or type(max_bytes) is not int or max_bytes <= 0):
        raise ValueError('Invalid subprocess limits')
    if cancel is not None and cancel.is_set():
        raise Cancelled('Media processing cancelled')
    options = {'creationflags': subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == 'nt' else {'start_new_session': True}
    try:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, **options)
    except OSError as exc:
        raise MediaError('Media tool unavailable') from exc
    messages = queue.Queue(maxsize=16)
    stop = threading.Event()

    def send(item):
        while not stop.is_set():
            try:
                messages.put(item, timeout=.05)
                return
            except queue.Full:
                pass

    def drain(name, pipe):
        count = 0
        try:
            while not stop.is_set():
                chunk = os.read(pipe.fileno(), min(65536, max_bytes - count + 1))
                if not chunk:
                    send((name, b'', None))
                    return
                count += len(chunk)
                if count > max_bytes:
                    send((name, None, 'budget'))
                    return
                send((name, chunk if name == 'stdout' else None, None))
        except OSError:
            send((name, None, 'read'))

    threads = [threading.Thread(target=drain, args=(name, pipe), daemon=True)
               for name, pipe in (('stdout', process.stdout), ('stderr', process.stderr))]
    for thread in threads:
        thread.start()
    deadline = time.monotonic() + timeout
    output, closed, stderr_seen = bytearray(), set(), False
    try:
        while len(closed) < 2 or process.poll() is None:
            if cancel is not None and cancel.is_set():
                raise Cancelled('Media processing cancelled')
            if time.monotonic() >= deadline:
                raise MediaError('Media processing timed out')
            try:
                name, chunk, error = messages.get(timeout=min(.05, max(.001, deadline-time.monotonic())))
            except queue.Empty:
                continue
            if error:
                raise MediaError('Media tool output exceeds budget' if error == 'budget' else 'Media tool pipe failed')
            if chunk == b'':
                closed.add(name)
            elif name == 'stdout':
                output.extend(chunk)
            else:
                stderr_seen = True
        if process.returncode or (reject_stderr and stderr_seen):
            raise MediaError('Media tool rejected input')
        return bytes(output)
    finally:
        stop.set()
        stop_process_tree(process)
        for pipe in (process.stdout, process.stderr):
            pipe.close()
        for thread in threads:
            thread.join(timeout=1)


def _source_digest(source, *, cancel=None, max_bytes=256 * 1024 * 1024):
    """Bind metadata/decodes to one regular-file content and stable stat tuple."""
    integer(max_bytes, 'source byte limit', 1)
    if cancel is not None and cancel.is_set():
        raise Cancelled('Media processing cancelled')
    before = source.stat()
    if not stat.S_ISREG(before.st_mode) or before.st_size > max_bytes:
        raise MediaError('Input exceeds regular-file budget')
    digest = hashlib.sha256()
    count = 0
    with source.open('rb') as handle:
        opened = os.fstat(handle.fileno())
        if (opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino):
            raise MediaError('Input changed during media processing')
        while chunk := handle.read(min(1024 * 1024, max_bytes - count + 1)):
            if cancel is not None and cancel.is_set():
                raise Cancelled('Media processing cancelled')
            count += len(chunk)
            if count > max_bytes:
                raise MediaError('Input exceeds regular-file budget')
            digest.update(chunk)
        after = os.fstat(handle.fileno())
    # CPython 3.12 on Windows reports different ctime semantics in stat/fstat
    # (creation time vs. metadata-change time). Compare creation time there;
    # retain POSIX ctime elsewhere, alongside inode, size, mtime and full hash.
    def fingerprint(st):
        metadata_time = st.st_birthtime_ns if os.name == 'nt' else st.st_ctime_ns
        return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, metadata_time)
    if fingerprint(before) != fingerprint(after) or fingerprint(after) != fingerprint(source.stat()):
        raise MediaError('Input changed during media processing')
    return digest.hexdigest(), fingerprint(after)


def _riff_integrity(source):
    """Reject declared RIFF/WAVE truncation that FFmpeg can silently tolerate."""
    with source.open('rb') as handle:
        header = handle.read(12)
        if len(header) != 12 or header[:4] != b'RIFF' or header[8:] != b'WAVE':
            return {'status': 'decoder_errors_checked', 'declared_pcm_sample_frames': None}
        end = struct.unpack('<I', header[4:8])[0] + 8
        if end < 12 or end > source.stat().st_size:
            raise MediaError('Truncated RIFF media')
        block_align, format_tag, data_bytes = None, None, 0
        while handle.tell() < end:
            if end - handle.tell() < 8:
                raise MediaError('Incomplete RIFF chunk header')
            chunk = handle.read(8)
            if len(chunk) != 8:
                raise MediaError('Truncated RIFF media')
            name, length = chunk[:4], struct.unpack('<I', chunk[4:])[0]
            body = handle.tell()
            if body + length > end:
                raise MediaError('Truncated RIFF media')
            if name == b'fmt ':
                if length < 16:
                    raise MediaError('Incomplete RIFF format')
                fmt = handle.read(16)
                if len(fmt) != 16:
                    raise MediaError('Truncated RIFF media')
                format_tag, block_align = struct.unpack('<H', fmt[:2])[0], struct.unpack('<H', fmt[12:14])[0]
            elif name == b'data':
                data_bytes += length
            # Common WAV writers omit the final odd-byte chunk pad. Accept
            # that layout only at the declared RIFF end; internal chunks pad.
            next_chunk = body + length + (length % 2 if body + length < end else 0)
            if next_chunk > end:
                raise MediaError('Truncated RIFF media')
            handle.seek(next_chunk)
        expected = None
        if format_tag in (1, 3):
            if not block_align or data_bytes % block_align:
                raise MediaError('Incomplete PCM sample frame')
            expected = data_bytes // block_align
        return {'status': 'riff_declared_chunks_checked', 'declared_pcm_sample_frames': expected}


def inspect_media(source, *, ffprobe='ffprobe', cancel=None, timeout=30,
                  max_source_bytes=256 * 1024 * 1024):
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('Invalid subprocess limits')
    source = Path(source).resolve(strict=True)
    source_hash, source_stat = _source_digest(source, cancel=cancel, max_bytes=max_source_bytes)
    integrity = _riff_integrity(source)
    common = [ffprobe, '-v', 'error', '-protocol_whitelist', 'file,pipe',
              '-format_whitelist', MEDIA_FORMATS]
    command = [*common, '-show_streams', '-show_format', '-show_entries',
               'stream=index,codec_type,sample_rate,channels,start_pts,time_base:format=start_time',
               '-of', 'json', str(source)]
    # Inventory first, then decode frames only for the same first audio/video
    # streams used by decode_audio. Extra audio tracks must not multiply decoded
    # frame output. These stages share the original single-probe time/byte caps.
    deadline, probe_bytes = time.monotonic() + timeout, 0
    frame_commands = []

    def probe(arguments):
        nonlocal probe_bytes
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise MediaError('Media processing timed out')
        budget = MAX_PROBE_BYTES - probe_bytes
        if budget <= 0:
            raise MediaError('Media tool output exceeds budget')
        raw = run_tool(arguments, cancel=cancel, timeout=remaining,
                       max_bytes=budget, reject_stderr=True)
        probe_bytes += len(raw)
        if probe_bytes > MAX_PROBE_BYTES:
            raise MediaError('Media tool output exceeds budget')
        return raw

    try:
        data = json.loads(probe(command))
        streams = data['streams']
        audio_stream_count = sum(stream.get('codec_type') == 'audio' for stream in streams)
        container_start = None
        container = data.get('format')
        declared_start = container.get('start_time') if isinstance(container, dict) else None
        if type(declared_start) in (str, int, float):
            try:
                container_start = str(seconds(declared_start))
            except ValueError:
                # Unknown/nonfinite origins cannot enable player seeking. They
                # need not prevent other independently valid sample analysis.
                pass
        audio = next((s for s in streams if s['codec_type'] == 'audio'), None)
        video = next((s for s in streams if s['codec_type'] == 'video'), None)
        if audio is None and video is None:
            raise ValueError('No media streams')
        selected_frames = []
        for stream in (video, audio):
            if stream is None:
                continue
            frames_command = [*common, '-threads', PROBE_DECODE_THREADS,
                '-select_streams', str(stream['index']), '-show_frames',
                '-show_entries', 'frame=media_type,stream_index,pts,best_effort_timestamp,pkt_duration,duration,nb_samples',
                '-of', 'json', str(source)]
            frames = json.loads(probe(frames_command)).get('frames', [])
            if any(frame['stream_index'] != stream['index'] for frame in frames):
                raise ValueError('Frame probe returned an unselected stream')
            selected_frames.extend(frames)
            frame_commands.append(frames_command[:-1] + ['<source>'])
        video_frames = []
        sample_frames = 0
        decoded_start_pts = None
        audio_discontinuities = 0
        expected_audio_time = None
        max_audio_deviation = Fraction(0)
        for frame in selected_frames:
            if audio and frame['stream_index'] == audio['index']:
                count = int(frame['nb_samples'])
                integer(count, 'decoded sample frames')
                pts = int(frame['pts'])
                if decoded_start_pts is None:
                    decoded_start_pts = pts
                audio_time = pts * seconds(audio['time_base'])
                tolerance = max(seconds(audio['time_base']), Fraction(1, int(audio['sample_rate'])))
                if expected_audio_time is not None and abs(audio_time - expected_audio_time) > tolerance:
                    audio_discontinuities += 1
                max_audio_deviation = max(max_audio_deviation, abs(audio_time -
                    (decoded_start_pts * seconds(audio['time_base']) + Fraction(sample_frames, int(audio['sample_rate'])))))
                sample_frames += count
                expected_audio_time = audio_time + Fraction(count, int(audio['sample_rate']))
            if video and frame['stream_index'] == video['index']:
                # Do not silently substitute nominal FPS or best-effort timestamps.
                # Recent FFprobe exposes decoded frame duration as `duration`.
                # Retain the legacy field without guessing a nominal frame rate.
                video_frames.append((int(frame['pts']), frame.get('pkt_duration', frame.get('duration'))))
        table = []
        if video:
            base = seconds(video['time_base'])
            for i, (pts, duration) in enumerate(video_frames):
                if i + 1 < len(video_frames):
                    span = (video_frames[i + 1][0] - pts) * base
                elif duration is not None and int(duration) > 0:
                    span = int(duration) * base
                else:
                    raise ValueError('Last video frame duration unavailable')
                row = VideoFrame(i, pts, base, span)
                if table and row.start < table[-1].start:
                    raise ValueError('Video presentation order is not monotonic')
                table.append(row)
        audio_meta = None
        if audio:
            rate, channels = int(audio['sample_rate']), int(audio['channels'])
            integer(rate, 'sample rate', 1)
            integer(channels, 'channels', 1)
            base = seconds(audio['time_base'])
            if base <= 0:
                raise ValueError('Invalid audio time base')
            start_pts = audio.get('start_pts')
            if integrity['declared_pcm_sample_frames'] is not None and sample_frames != integrity['declared_pcm_sample_frames']:
                raise ValueError('RIFF declared and decoded sample counts disagree')
            audio_meta = {'stream_index': audio['index'], 'sample_rate': rate,
                          'channels': channels, 'decoded_sample_frames': sample_frames,
                          'stream_start_pts': int(start_pts) if start_pts is not None else None,
                          'time_base': str(base),
                          'decoded_start_pts': decoded_start_pts,
                          'discontinuity_count': audio_discontinuities,
                          'max_clock_deviation_seconds': str(max_audio_deviation),
                          'clock_status': ('discontinuous' if audio_discontinuities else
                                           'drifting' if max_audio_deviation > max(base, Fraction(1, rate)) else
                                           'available' if decoded_start_pts is not None else 'unknown'),
                          'decoder_delay_handling': 'decoder-default priming/edit-list handling; decoded PCM canonical; no additional trim/pad; encoded delay not independently calibrated'}
    except (KeyError, ValueError, TypeError, ZeroDivisionError) as exc:
        raise MediaError('Unsupported or incomplete media clock metadata') from exc
    after_hash, after_stat = _source_digest(source, cancel=cancel, max_bytes=max_source_bytes)
    if after_hash != source_hash or after_stat != source_stat:
        raise MediaError('Input changed during media processing')
    return {'schema_version': '1.0', 'source_sha256': source_hash,
            'source_size_bytes': source.stat().st_size, 'integrity': integrity,
            'audio': audio_meta, 'video_frame_count': len(table),
            'audio_stream_count': audio_stream_count,
            'video_stream_index': video['index'] if video else None,
            'container_start_seconds': container_start,
            'video_pts': [{'index': row.index, 'pts': row.pts,
                           'time_base': str(row.time_base), 'duration': str(row.duration)} for row in table],
            'sync': {'offset_seconds': None, 'status': 'unverified'},
            'video_duration_convention': 'next presentation PTS; final frame packet duration',
            'command': command[:-1] + ['<source>'],
            'frame_probe_commands': frame_commands,
            'frame_probe_scope': 'first_video_and_first_audio_only'}


def main():
    """Read-only inspection CLI; output goes to stdout and cannot overwrite media."""
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--timeout', type=float, default=30)
    parser.add_argument('--ffprobe', default='ffprobe')
    args = parser.parse_args()
    try:
        report = inspect_media(args.source, ffprobe=args.ffprobe, timeout=args.timeout)
        version = run_tool([args.ffprobe, '-version']).decode().splitlines()[0]
    except (MediaError, OSError):
        parser.exit(1, 'Media inspection failed; check input, tools and resource limits.\n')
    report['ffprobe_version'] = version
    print(json.dumps(report, indent=2, allow_nan=False))


def decode_audio(source, metadata, *, model_rate=16000, ffmpeg='ffmpeg', cancel=None,
                 timeout=30, max_pcm_bytes=16 * 1024 * 1024):
    """Decode bounded float32 PCM views; original channels/rate remain separate.

    Values are interleaved little-endian IEEE float32, one value per channel.
    Decoder defaults handle encoded priming; exact encoder-delay equivalence to
    source annotations still needs codec-specific evaluation. No energy detector
    or animal category prediction is performed here.
    """
    integer(model_rate, 'model sample rate', 1)
    source = Path(source).resolve(strict=True)
    expected_hash = metadata.get('source_sha256')
    source_hash, source_stat = _source_digest(source, cancel=cancel)
    if source_hash != expected_hash:
        raise MediaError('Input does not match inspected source')
    audio = metadata['audio']
    if audio is None:
        return None
    common = [ffmpeg, '-v', 'error', '-nostdin', '-protocol_whitelist', 'file,pipe',
              '-format_whitelist', MEDIA_FORMATS, '-i', str(source), '-map', f"0:{audio['stream_index']}", '-vn', '-sn', '-dn']
    original = run_tool(common + ['-ar', str(audio['sample_rate']), '-ac', str(audio['channels']),
                                 '-f', 'f32le', '-c:a', 'pcm_f32le', 'pipe:1'],
                        cancel=cancel, timeout=timeout, max_bytes=max_pcm_bytes, reject_stderr=True)
    model = run_tool(common + ['-ar', str(model_rate), '-ac', '1',
                              '-f', 'f32le', '-c:a', 'pcm_f32le', 'pipe:1'],
                     cancel=cancel, timeout=timeout, max_bytes=max_pcm_bytes, reject_stderr=True)
    frame_size = 4 * audio['channels']
    if len(original) // frame_size != audio['decoded_sample_frames']:
        raise MediaError('Probe/decode sample counts disagree')
    if len(original) % frame_size or len(model) % 4:
        raise MediaError('Incomplete decoded PCM sample frame')
    after_hash, after_stat = _source_digest(source, cancel=cancel)
    if after_hash != source_hash or after_stat != source_stat:
        raise MediaError('Input changed during media processing')
    clipped = 0
    for (value,) in struct.iter_unpack('<f', original):
        if not math.isfinite(value):
            raise MediaError('Nonfinite decoded PCM')
        clipped += abs(value) >= 1
    if any(not math.isfinite(value) for (value,) in struct.iter_unpack('<f', model)):
        raise MediaError('Nonfinite model PCM')
    return {'original_pcm': original, 'model_pcm': model,
            'metadata': {'format': 'interleaved_f32le',
                         'original_sample_rate': audio['sample_rate'],
                         'original_channels': audio['channels'],
                         'original_sample_frames': len(original) // frame_size,
                         'model_sample_rate': model_rate, 'model_channels': 1,
                         'model_sample_frames': len(model) // 4,
                         'resampling_ratio': str(Fraction(model_rate, audio['sample_rate'])),
                         'resampler': 'ffmpeg default swresample; mono default channel mix',
                         'explicit_trim_samples': 0, 'explicit_padding_samples': 0,
                         'full_scale_sample_values': clipped,
                         'clipping_status': 'full_scale_values_detected' if clipped else 'not_detected',
                         'encoder_delay_handling': audio['decoder_delay_handling']}}


if __name__ == '__main__':
    main()
