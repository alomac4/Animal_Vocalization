"""Canonical sample and original presentation clocks for the M1 foundation.

No feature/model frame index, rendered display ID, or nominal FPS is accepted
as a substitute for these clocks. Seconds should enter as decimal strings or
Fractions when exact stream time bases are available.
"""
from dataclasses import dataclass
from fractions import Fraction
import math


def integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"Invalid {name}")


def seconds(value):
    try:
        return Fraction(str(value)) if isinstance(value, float) else Fraction(value)
    except (ValueError, TypeError, ZeroDivisionError, OverflowError) as exc:
        raise ValueError("Invalid finite clock value") from exc


@dataclass(frozen=True)
class AudioClock:
    sample_rate: int
    sample_frames: int
    channels: int
    stream_start: Fraction = Fraction(0)

    def __post_init__(self):
        integer(self.sample_rate, "sample rate", 1)
        integer(self.sample_frames, "sample frames")
        integer(self.channels, "channels", 1)
        object.__setattr__(self, "stream_start", seconds(self.stream_start))

    def bounds(self, start_seconds, end_seconds):
        """Relative decoded-audio seconds -> outward-rounded, clamped samples."""
        start, end = seconds(start_seconds), seconds(end_seconds)
        if end <= start:
            raise ValueError("Expected a positive half-open interval")
        return (max(0, min(self.sample_frames, math.floor(start * self.sample_rate))),
                max(0, min(self.sample_frames, math.ceil(end * self.sample_rate))))


@dataclass(frozen=True)
class VideoFrame:
    index: int
    pts: int
    time_base: Fraction
    duration: Fraction

    def __post_init__(self):
        integer(self.index, "original frame index")
        if type(self.pts) is not int:
            raise ValueError("PTS must be an integer")
        for name in ("time_base", "duration"):
            value = seconds(getattr(self, name))
            if value <= 0:
                raise ValueError(f"Invalid {name}")
            object.__setattr__(self, name, value)

    @property
    def start(self):
        return self.pts * self.time_base


def intersecting_frames(clock, start_sample, end_sample, frames, offset_seconds=0):
    """Return original indices, including gaps, never a nominal-FPS envelope.

    Positive offset moves audio later on the original video presentation clock.
    This is a supplied clock correction, not evidence of measured synchronization.
    """
    validate_samples(clock, start_sample, end_sample)
    offset = seconds(offset_seconds)
    start = clock.stream_start + Fraction(start_sample, clock.sample_rate) + offset
    end = clock.stream_start + Fraction(end_sample, clock.sample_rate) + offset
    previous_start = None
    result = []
    for index, frame in enumerate(frames):
        if frame.index != index or (previous_start is not None and frame.start < previous_start):
            raise ValueError("Expected contiguous decoded indices in presentation order")
        previous_start = frame.start
        if frame.start < end and frame.start + frame.duration > start:
            result.append(frame.index)
    return result


def validate_samples(clock, start, end):
    integer(start, "start sample")
    integer(end, "end sample", 1)
    if not start < end <= clock.sample_frames:
        raise ValueError("Sample interval outside decoded audio")


@dataclass(frozen=True)
class Event:
    """M1 event only: no attribution or individual identity is inferred."""
    recording_id: str
    event_id: str
    start_sample: int
    end_sample: int
    sample_rate: int
    category_scores: dict
    event_score: float | None = None
    evidence_ids: tuple = ()
    attribution_status: str = "not_run"
    identity_status: str = "unknown"
    assigned_profile_id: str | None = None
    schema_version: str = "1.0"


def validate_events(events, recording_id, clock):
    """Validate an entire recording ledger, including forward references/cycles."""
    ids = set()
    dependencies = {}
    for event in events:
        if (event.schema_version != "1.0" or not isinstance(event.event_id, str)
                or not event.event_id or event.event_id in ids
                or event.recording_id != recording_id or not recording_id):
            raise ValueError("Invalid recording/schema/event ID")
        ids.add(event.event_id)
        integer(event.sample_rate, "event sample rate", 1)
        if event.sample_rate != clock.sample_rate:
            raise ValueError("Event uses a different sample clock")
        validate_samples(clock, event.start_sample, event.end_sample)
        if (event.attribution_status != "not_run" or event.identity_status != "unknown"
                or event.assigned_profile_id is not None):
            raise ValueError("M1 must not assign sources or identities")
        if not isinstance(event.category_scores, dict):
            raise ValueError("Expected named category scores")
        for name, score in event.category_scores.items():
            if not isinstance(name, str) or not name:
                raise ValueError("Invalid category name")
            validate_score(score)
        if event.event_score is not None:
            validate_score(event.event_score)
        if (not isinstance(event.evidence_ids, (tuple, list))
                or any(not isinstance(key, str) or not key for key in event.evidence_ids)
                or len(set(event.evidence_ids)) != len(event.evidence_ids)):
            raise ValueError("Invalid evidence IDs")
        dependencies[event.event_id] = event.evidence_ids
    if any(key not in ids for refs in dependencies.values() for key in refs):
        raise ValueError("Dangling evidence reference")
    # Iterative topological removal avoids recursion limits for long ledgers.
    remaining = {key: set(refs) for key, refs in dependencies.items()}
    reverse = {key: [] for key in ids}
    for key, refs in remaining.items():
        for ref in refs:
            reverse[ref].append(key)
    ready = [key for key, refs in remaining.items() if not refs]
    visited = 0
    while ready:
        key = ready.pop()
        visited += 1
        for child in reverse[key]:
            remaining[child].remove(key)
            if not remaining[child]:
                ready.append(child)
    if visited != len(ids):
        raise ValueError("Cyclic evidence references")


def validate_score(value):
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Expected a finite score in [0, 1], not a calibrated probability")
