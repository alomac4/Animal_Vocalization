"""Bark-interval detection gate shared by the API server and the visual worker.

The server maps coarse, uncalibrated audio bark intervals onto original decoded
video frames using each frame's FFprobe presentation span, never nominal FPS.
Padded ranges give the tracker warm-up and the matcher its +/-0.5 s context;
only frames overlapping an actual bark interval are drawn. The gate selects
where to look. It is not evidence that any visible dog produced a bark.

Standard library only: the GPU worker imports this module as a plain script.
"""
from __future__ import annotations

import bisect
import json
import re
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

GATE_NAME = "bark.gate.json"
SCHEMA_VERSION = "bark_gate_v1"
STATUSES = ("ready", "no_barks", "missing_audio", "unavailable")
MAX_GATE_BYTES = 1024 * 1024
MAX_RANGES = 10000


def _fraction(value):
    """Exact decimal parsing for float/str clock values; rejects nonfinite input."""
    if isinstance(value, bool):
        raise ValueError("Invalid clock value")
    try:
        return Fraction(str(value)) if isinstance(value, float) else Fraction(value)
    except (ValueError, TypeError, ZeroDivisionError, OverflowError) as exc:
        raise ValueError("Invalid clock value") from exc


def _merge(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def select_frames(spans, intervals):
    """Half-open frame index ranges whose presentation span overlaps any interval.

    ``spans`` are (start, end) per original frame with monotonic starts.
    Overlap rather than a frame-start test keeps barks shorter than one frame.
    """
    merged = _merge(intervals)
    ranges, cursor = [], 0
    for index, (start, end) in enumerate(spans):
        while cursor < len(merged) and merged[cursor][1] <= start:
            cursor += 1
        if cursor < len(merged) and merged[cursor][0] < end:
            if ranges and ranges[-1][1] == index:
                ranges[-1][1] = index + 1
            else:
                ranges.append([index, index + 1])
    return ranges


def unavailable_gate(status="unavailable", *, frame_count=None, source_sha256=None):
    """A gate that selects no frames, e.g. after a failed or missing audio stage."""
    if status not in STATUSES or status == "ready":
        raise ValueError("Unavailable gates cannot select frames")
    return {"schema_version": SCHEMA_VERSION, "status": status, "source_sha256": source_sha256,
            "frame_count": frame_count, "padding_seconds": None, "bark_interval_count": 0,
            "detection_interval_count": 0,
            "bark_intervals": [], "detect_ranges": [], "display_ranges": []}


def build_gate(inspected, bark, *, padding_seconds, display_bark=None):
    """Select original frames from a validated bark summary of the same upload.

    ``bark`` must come from bark_analysis(..., limit=None) on ``inspected`` so
    its seconds share the original video's first-presentation-time origin.
    """
    padding = _fraction(padding_seconds)
    if padding < 0:
        raise ValueError("Detection padding must be nonnegative")
    frames = inspected["video_pts"]
    count = inspected["video_frame_count"]
    if type(count) is not int or count != len(frames):
        raise ValueError("Inspected frame table is inconsistent")
    status = bark.get("status")
    if status == "missing_audio":
        return unavailable_gate("missing_audio", frame_count=count, source_sha256=inspected["source_sha256"])
    if status != "ready":
        return unavailable_gate("unavailable", frame_count=count, source_sha256=inspected["source_sha256"])
    if bark.get("events_truncated") is not False or bark.get("bark_count") != len(bark["events"]):
        raise ValueError("Detection gate requires every bark interval")
    intervals, previous = [], None
    for event in bark["events"]:
        start, end = _fraction(event["start_seconds"]), _fraction(event["end_seconds"])
        if start < 0 or end <= start or (previous is not None and start < previous):
            raise ValueError("Bark intervals must be ordered positive spans")
        previous = start
        intervals.append((start, end))
    display_summary=bark if display_bark is None else display_bark
    if (display_summary.get('status')!='ready' or display_summary.get('events_truncated') is not False
            or display_summary.get('bark_count')!=len(display_summary.get('events',[]))):
        raise ValueError('Display gate requires every public bark interval')
    display_intervals=[];previous=None
    for event in display_summary['events']:
        start,end=_fraction(event['start_seconds']),_fraction(event['end_seconds'])
        if start<0 or end<=start or (previous is not None and start<previous):
            raise ValueError('Display bark intervals must be ordered positive spans')
        previous=start;display_intervals.append((start,end))
    spans = []
    if frames:
        origin = int(frames[0]["pts"]) * _fraction(frames[0]["time_base"])
        for row in frames:
            start = int(row["pts"]) * _fraction(row["time_base"]) - origin
            duration = _fraction(row["duration"])
            if duration <= 0 or (spans and start < spans[-1][0]):
                raise ValueError("Video presentation spans must be positive and ordered")
            spans.append((start, start + duration))
    detect = select_frames(spans, [(a - padding, b + padding) for a, b in intervals])
    display = select_frames(spans, display_intervals)
    if len(detect) > MAX_RANGES or len(display) > MAX_RANGES:
        raise ValueError("Detection gate exceeds its range budget")
    return {"schema_version": SCHEMA_VERSION, "status": "ready" if intervals else "no_barks",
            "source_sha256": inspected["source_sha256"], "frame_count": count,
            "padding_seconds": str(padding), "bark_interval_count": len(display_intervals),
            "detection_interval_count": len(intervals),
            "bark_intervals": [[float(a), float(b)] for a, b in display_intervals],
            "detect_ranges": detect, "display_ranges": display}


class FrameRanges:
    """Validated sorted, disjoint half-open original frame index ranges."""

    def __init__(self, ranges, frame_count):
        if not isinstance(ranges, list) or len(ranges) > MAX_RANGES:
            raise ValueError("Invalid detection gate ranges")
        if frame_count is None and ranges:
            raise ValueError("Frame ranges require a known frame count")
        previous_end = 0
        parsed = []
        for item in ranges:
            if (not isinstance(item, list) or len(item) != 2
                    or any(type(value) is not int for value in item)):
                raise ValueError("Invalid detection gate range")
            start, end = item
            if start < previous_end or end <= start or (frame_count is not None and end > frame_count):
                raise ValueError("Detection gate ranges must be ordered, disjoint and in bounds")
            parsed.append((start, end))
            previous_end = end
        self.ranges = tuple(parsed)
        self._starts = [start for start, _ in parsed]
        self.frame_total = sum(end - start for start, end in parsed)

    def __contains__(self, index):
        position = bisect.bisect_right(self._starts, index) - 1
        return position >= 0 and index < self.ranges[position][1]

    def __bool__(self):
        return bool(self.ranges)

    def within(self, other):
        return all(any(a <= start and end <= b for a, b in other.ranges) for start, end in self.ranges)


@dataclass(frozen=True)
class DetectionGate:
    status: str
    frame_count: int | None
    interval_count: int
    detection_interval_count: int
    detect: FrameRanges
    display: FrameRanges


def load_gate(path, *, source_sha256=None):
    """Strictly parse a job-private gate; never trust an unbounded sidecar."""
    path = Path(path)
    if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= MAX_GATE_BYTES:
        raise ValueError("Missing bounded detection gate")
    gate = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(gate, dict) or gate.get("schema_version") != SCHEMA_VERSION
            or gate.get("status") not in STATUSES):
        raise ValueError("Unsupported detection gate")
    count = gate.get("frame_count")
    if count is not None and (type(count) is not int or count < 0):
        raise ValueError("Invalid detection gate frame count")
    digest = gate.get("source_sha256")
    if digest is not None and (not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest)):
        raise ValueError("Invalid detection gate source hash")
    if source_sha256 is not None and digest is not None and digest != source_sha256:
        raise ValueError("Detection gate belongs to another upload")
    intervals = gate.get("bark_interval_count")
    if type(intervals) is not int or not 0 <= intervals <= MAX_RANGES:
        raise ValueError("Invalid bark interval count")
    detection_intervals=gate.get('detection_interval_count',intervals)
    if type(detection_intervals) is not int or not 0<=detection_intervals<=MAX_RANGES:
        raise ValueError('Invalid detection interval count')
    if gate["status"] == "ready" and (digest is None or count is None or count == 0 or detection_intervals == 0):
        raise ValueError("Ready gates require source binding, frames and bark intervals")
    detect = FrameRanges(gate.get("detect_ranges"), count)
    display = FrameRanges(gate.get("display_ranges"), count)
    if gate["status"] != "ready" and (detect or display or intervals or detection_intervals):
        raise ValueError("Only a ready gate may select frames")
    if not display.within(detect):
        raise ValueError("Displayed bark frames must also be detected")
    return DetectionGate(gate["status"], count, intervals, detection_intervals, detect, display)
