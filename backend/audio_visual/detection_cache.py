"""Bounded raw-detection cache for offline association comparisons.

This module does not run detectors, allocate images, assign tracker identities,
load paths named by cache contents, or integrate with serving. A cache includes
EVERY original decoded video frame, including frames with zero detections.
"""
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import tempfile
from types import MappingProxyType

from .contracts import integer, validate_score


SCHEMA_VERSION = '1.0'
_HEADER_KEYS = {'kind', 'schema_version', 'recording_id', 'run_id', 'source_sha256',
                'detector_weights_sha256', 'detector_config_sha256',
                'detector_class_map_sha256', 'detector_version', 'seed',
                'frame_count', 'width', 'height', 'coordinate_space', 'frame_space',
                'identity_space'}
_FRAME_KEYS = {'kind', 'frame_index', 'pts', 'time_base', 'presentation_duration', 'detections'}
_DETECTION_KEYS = {'detection_id', 'category', 'score', 'box'}
_FOOTER_KEYS = {'kind', 'frame_count', 'detection_count', 'observation_sha256', 'pts_sha256'}
_HASH = re.compile(r'[0-9a-f]{64}\Z')
_ID = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}\Z')
_RATIONAL = re.compile(r'[0-9]{1,19}(?:/[0-9]{1,19})?\Z')


class CacheFormatError(ValueError):
    """Cache provenance, structure, clocks or explicit resource budget is invalid."""


@dataclass(frozen=True)
class CacheLimits:
    max_cache_bytes: int = 128 * 1024 * 1024
    max_line_bytes: int = 256 * 1024
    max_frames: int = 200000
    max_detections_per_frame: int = 256
    max_dimension: int = 16384

    def __post_init__(self):
        for name in self.__dataclass_fields__:
            integer(getattr(self, name), name, 1)


@dataclass(frozen=True)
class CacheSummary:
    recording_id: str
    run_id: str
    source_sha256: str
    frame_count: int
    detection_count: int
    observation_sha256: str
    pts_sha256: str
    cache_sha256: str
    cache_bytes: int


def _keys(value, expected, name):
    if not isinstance(value, dict) or set(value) != expected:
        raise CacheFormatError(f'Invalid {name} fields')


def _hash(value, name):
    if not isinstance(value, str) or not _HASH.fullmatch(value):
        raise CacheFormatError(f'Invalid {name}')
    return value


def _id(value, name):
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise CacheFormatError(f'Invalid {name}')


def _rational(value, name):
    # Native stream time bases and durations must not enter through float clocks.
    if not isinstance(value, str) or not _RATIONAL.fullmatch(value):
        raise CacheFormatError(f'Invalid rational {name}')
    try:
        result = Fraction(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise CacheFormatError(f'Invalid rational {name}') from exc
    if result <= 0 or max(result.numerator, result.denominator) >= 2**63:
        raise CacheFormatError(f'Invalid positive {name}')
    return result


def _canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'),
                       ensure_ascii=True, allow_nan=False) + '\n').encode('utf-8')


def validate_header(header, limits=CacheLimits()):
    """Return a normalized raw-observation-only header; reject other ID spaces."""
    _keys(header, _HEADER_KEYS, 'header')
    if header['kind'] != 'detection_cache_header' or header['schema_version'] != SCHEMA_VERSION:
        raise CacheFormatError('Unsupported detection cache schema')
    for name in ('recording_id', 'run_id', 'detector_version'):
        _id(header[name], name)
    for name in ('source_sha256', 'detector_weights_sha256', 'detector_config_sha256',
                 'detector_class_map_sha256'):
        _hash(header[name], name)
    for name in ('width', 'height', 'frame_count'):
        integer(header[name], name, 1)
    integer(header['seed'], 'seed')
    if header['seed'] >= 2**64:
        raise CacheFormatError('Seed exceeds unsigned 64-bit range')
    if (header['frame_count'] > limits.max_frames or header['width'] > limits.max_dimension
            or header['height'] > limits.max_dimension):
        raise CacheFormatError('Detection cache header exceeds budget')
    if (header['coordinate_space'] != 'original_decoded_video_pixels'
            or header['frame_space'] != 'original_decoded_presentation_order'
            or header['identity_space'] != 'unassigned_detections'):
        raise CacheFormatError('Detection cache uses a different coordinate or identity space')
    return dict(header)


def validate_frame(frame, header, expected_index, limits=CacheLimits()):
    """Validate a single observed frame without retaining prior detection IDs.

    Detection IDs are canonical frame/ordinal keys, scoped to recording/run. They
    are not tracklet IDs. Deterministic keys guarantee uniqueness with bounded
    state; they must not be replaced by renumbered rendered display IDs.
    """
    _keys(frame, _FRAME_KEYS, 'frame')
    integer(frame['frame_index'], 'original frame index')
    if frame['kind'] != 'frame' or frame['frame_index'] != expected_index:
        raise CacheFormatError('Every original frame is required exactly once in order')
    if type(frame['pts']) is not int or not -(2**63) <= frame['pts'] < 2**63:
        raise CacheFormatError('Original PTS must be an integer')
    base = _rational(frame['time_base'], 'time base')
    duration = _rational(frame['presentation_duration'], 'presentation duration')
    detections = frame['detections']
    if not isinstance(detections, list) or len(detections) > limits.max_detections_per_frame:
        raise CacheFormatError('Detection count exceeds per-frame budget')
    normalized = []
    for ordinal, detection in enumerate(detections):
        _keys(detection, _DETECTION_KEYS, 'detection')
        if detection['detection_id'] != f'det_{expected_index}_{ordinal}':
            raise CacheFormatError('Detection ID must be the unique original frame/ordinal key')
        category = detection['category']
        if (not isinstance(category, str) or not 1 <= len(category) <= 128
                or any(ord(char) < 32 for char in category)):
            raise CacheFormatError('Invalid observed category')
        validate_score(detection['score'])
        box = detection['box']
        if (not isinstance(box, (list, tuple)) or len(box) != 4
                or any(type(value) not in (int, float) or not math.isfinite(value) for value in box)):
            raise CacheFormatError('Invalid original detector box')
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= header['width'] and 0 <= y1 < y2 <= header['height']):
            raise CacheFormatError('Detector box is outside original half-open pixel bounds')
        normalized.append({'detection_id': detection['detection_id'], 'category': category,
                           'score': float(detection['score']), 'box': [float(v) for v in box]})
    return {'kind': 'frame', 'frame_index': expected_index, 'pts': frame['pts'],
            'time_base': str(base), 'presentation_duration': str(duration), 'detections': normalized}


class _Sequence:
    """O(one frame) validation state shared by import and export."""
    def __init__(self, header, limits):
        self.header = header
        self.limits = limits
        self.count = 0
        self.detections = 0
        self.previous_start = None
        self.previous_end = None
        self.time_base = None
        self.observations = hashlib.sha256()
        self.clocks = hashlib.sha256()

    def accept(self, frame):
        if self.count >= self.header['frame_count']:
            raise CacheFormatError('More frames than declared')
        row = validate_frame(frame, self.header, self.count, self.limits)
        base = Fraction(row['time_base'])
        if self.time_base is not None and base != self.time_base:
            raise CacheFormatError('One original video stream requires one unchanged time base')
        self.time_base = base
        start = row['pts'] * base
        end = start + Fraction(row['presentation_duration'])
        if (self.previous_start is not None
                and (start <= self.previous_start or start < self.previous_end)):
            raise CacheFormatError('Original presentation intervals overlap or are not ordered')
        self.previous_start, self.previous_end = start, end
        self.count += 1
        self.detections += len(row['detections'])
        self.observations.update(_canonical(row))
        self.clocks.update(_canonical({key: row[key] for key in
                                      ('frame_index', 'pts', 'time_base', 'presentation_duration')}))
        return row

    def footer(self):
        if self.count != self.header['frame_count']:
            raise CacheFormatError('Cache is missing original video frames')
        return {'kind': 'detection_cache_footer', 'frame_count': self.count,
                'detection_count': self.detections,
                'observation_sha256': self.observations.hexdigest(),
                'pts_sha256': self.clocks.hexdigest()}

    def summary(self, file_hash, size):
        footer = self.footer()
        return CacheSummary(self.header['recording_id'], self.header['run_id'],
                            self.header['source_sha256'], self.count, self.detections,
                            footer['observation_sha256'], footer['pts_sha256'], file_hash, size)


def write_detection_cache(path, header, frames, *, limits=CacheLimits()):
    """Atomically publish a new canonical JSONL file; never replace existing data.

    Explicit local output path only. Cache documents contain no file paths or crop
    payloads. The caller owns retention/cleanup and supplies the original PTS table.
    """
    header = validate_header(header, limits)
    destination = Path(path)
    parent = destination.parent.resolve(strict=True)
    destination = parent / destination.name
    if destination.name in ('', '.', '..') or os.path.lexists(destination):
        raise FileExistsError('Cache output already exists')
    state = _Sequence(header, limits)
    digest = hashlib.sha256()
    size = 0
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='wb', dir=parent, prefix='.detection-cache-',
                                         suffix='.tmp', delete=False) as handle:
            temporary = Path(handle.name)

            def append(value):
                nonlocal size
                line = _canonical(value)
                if len(line) > limits.max_line_bytes or size + len(line) > limits.max_cache_bytes:
                    raise CacheFormatError('Detection cache serialization exceeds byte budget')
                handle.write(line)
                digest.update(line)
                size += len(line)

            append(header)
            for frame in frames:
                append(state.accept(frame))
            append(state.footer())
            handle.flush()
            os.fsync(handle.fileno())
        # Same-filesystem hard-link publication is atomic and fails if another
        # writer already created the destination, including a dangling symlink.
        os.link(temporary, destination, follow_symlinks=False)
        return state.summary(digest.hexdigest(), size)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _strict_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise CacheFormatError('Duplicate JSON field')
        result[key] = value
    return result


def _nonfinite(_):
    raise CacheFormatError('Nonfinite JSON value')


class DetectionCacheReader:
    """Context-managed streaming import with full EOF/footer verification.

    Iterated frames are provisional until the context exits successfully. Consumers
    must not publish metrics, tracker results or trusted galleries before `summary`
    is available. Normal context exit drains an early-stopped iterator to validate
    the rest. A failed context leaves no accepted summary.
    """
    def __init__(self, path, *, expected_source_sha256, expected_recording_id,
                 expected_cache_sha256=None, limits=CacheLimits()):
        _hash(expected_source_sha256, 'expected source hash')
        _id(expected_recording_id, 'expected recording ID')
        if expected_cache_sha256 is not None:
            _hash(expected_cache_sha256, 'expected cache hash')
        self.path = Path(path)
        self.expected_source = expected_source_sha256
        self.expected_recording = expected_recording_id
        self.expected_cache = expected_cache_sha256
        self.limits = limits
        self.header = None
        self.summary = None
        self._handle = None
        self._opened = False
        self._iterator = None
        self._digest = hashlib.sha256()
        self._size = 0

    def __enter__(self):
        if self._opened:
            raise RuntimeError('Detection cache reader is single use')
        self._opened = True
        flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0)
        descriptor = os.open(self.path, flags)
        try:
            info = os.fstat(descriptor)
            if not stat.S_ISREG(info.st_mode) or info.st_size > self.limits.max_cache_bytes:
                raise CacheFormatError('Cache input is not a bounded regular file')
            self._handle = os.fdopen(descriptor, 'rb')
            descriptor = None
            header = validate_header(self._line(), self.limits)
            if (header['source_sha256'] != self.expected_source
                    or header['recording_id'] != self.expected_recording):
                raise CacheFormatError('Cache source or recording provenance mismatch')
            self.header = MappingProxyType(header)
            self._state = _Sequence(header, self.limits)
            self._iterator = self._frames()
            return self
        except BaseException:
            if self._handle is not None:
                self._handle.close()
                self._handle = None
            raise
        finally:
            if descriptor is not None:
                os.close(descriptor)

    def _line(self):
        raw = self._handle.readline(self.limits.max_line_bytes + 1)
        self._size += len(raw)
        if (not raw or not raw.endswith(b'\n') or len(raw) > self.limits.max_line_bytes
                or self._size > self.limits.max_cache_bytes):
            raise CacheFormatError('Truncated cache or byte budget exceeded')
        self._digest.update(raw)
        try:
            return json.loads(raw, object_pairs_hook=_strict_object, parse_constant=_nonfinite)
        except (ValueError, UnicodeError, RecursionError) as exc:
            raise CacheFormatError('Invalid detection cache JSON') from exc

    def _frames(self):
        for _ in range(self.header['frame_count']):
            yield self._state.accept(self._line())
        footer = self._line()
        _keys(footer, _FOOTER_KEYS, 'footer')
        integer(footer['frame_count'], 'footer frame count', 1)
        integer(footer['detection_count'], 'footer detection count')
        if footer != self._state.footer():
            raise CacheFormatError('Detection cache count or content checksum mismatch')
        if self._handle.read(1):
            raise CacheFormatError('Unexpected data after cache footer')
        digest = self._digest.hexdigest()
        if self.expected_cache is not None and digest != self.expected_cache:
            raise CacheFormatError('Cache file checksum mismatch')
        self.summary = self._state.summary(digest, self._size)

    def __iter__(self):
        if self._handle is None:
            raise RuntimeError('Open detection cache reader with a context manager')
        return self._iterator

    def __exit__(self, exc_type, exc, traceback):
        try:
            if exc_type is None:
                for _ in self._iterator:
                    pass
                if self.summary is None:
                    raise CacheFormatError('Detection cache validation did not complete')
            else:
                self.summary = None
        finally:
            self._handle.close()
            self._handle = None
        return False
