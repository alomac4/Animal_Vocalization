"""Opt-in per-bark-pulse attribution from pulse-locked body/head motion. Experimental.

Each bark pulse (research peak model, ``scripts/bark_peaks``) is compared with the
pixel motion inside every tracked dog box around that instant. The motion is the
mean absolute frame difference in the upper half of the box minus a surrounding ring
(camera shake), z-scored against the same dog's motion within +/-0.5 s. A dog whose
motion jumps at the pulse (-90..+90 ms) more than every other visible dog is a
*hypothesis*, never a verified source; unknown stays the default answer.

Rule and thresholds were chosen on synthetic multi-dog composites (one barking dog
per panel, mixed audio) and checked once on a held-out composite set:
docs/BARK_PULSE_ATTRIBUTION.md. They are not calibrated on real multi-dog video.
"""
import hashlib
import math
from pathlib import Path

import numpy as np

DEFAULT_PULSE_MOTION = dict(enabled=False, checkpoint=None, checkpoint_sha256=None,
                            peak_threshold=0.5, min_distance_frames=6,
                            response_threshold=1.0, response_margin=0.5, pool_seconds=0.75,
                            analysis_width=480, max_pulses=4096)
NEAR_SECONDS = 0.09       # response window around the pulse (about -2..+2 frames at 25 fps)
CONTEXT_SECONDS = 0.5     # baseline window for the dog's own motion
MIN_CONTEXT_FRACTION = 0.6
METHOD = 'pulse_motion'


def pulse_options(value):
    data = dict(DEFAULT_PULSE_MOTION)
    if value is not None:
        if not isinstance(value, dict) or set(value) - set(data):
            raise ValueError('Unknown pulse-motion option')
        data.update(value)
    if type(data['enabled']) is not bool:
        raise ValueError('Pulse-motion enabled must be boolean')
    if data['enabled']:
        if not isinstance(data['checkpoint'], str) or not isinstance(data['checkpoint_sha256'], str) \
                or len(data['checkpoint_sha256']) != 64:
            raise ValueError('Pulse-motion needs a pinned peak-model checkpoint')
    for name, lower, upper in (('peak_threshold', .05, .95), ('response_threshold', 0., 10.),
                               ('response_margin', 0., 10.), ('pool_seconds', 0., 3.)):
        value = data[name]
        if type(value) not in (int, float) or not math.isfinite(value) or not lower <= value <= upper:
            raise ValueError('Invalid pulse-motion gate')
    for name, lower, upper in (('min_distance_frames', 1, 100), ('analysis_width', 160, 1920),
                               ('max_pulses', 1, 100000)):
        if type(data[name]) is not int or not lower <= data[name] <= upper:
            raise ValueError('Invalid pulse-motion budget')
    return data


_PEAK_MODEL = {}


def load_peak_model(checkpoint, checkpoint_sha256):
    """Process-local reuse; the pinned checkpoint is re-hashed every time."""
    path = Path(checkpoint)
    if path.is_symlink() or not path.is_file():
        raise ValueError('Missing peak-model checkpoint')
    if hashlib.sha256(path.read_bytes()).hexdigest() != checkpoint_sha256:
        raise ValueError('Peak-model checkpoint hash mismatch')
    key = (str(path.resolve()), checkpoint_sha256)
    if key not in _PEAK_MODEL:
        from scripts.bark_peaks.model import load_checkpoint
        _PEAK_MODEL.clear()
        _PEAK_MODEL[key] = load_checkpoint(path, map_location='cpu')[0]
    return _PEAK_MODEL[key]


def detect_pulses(model, mono16k, options):
    """Peak times in seconds from the start of the 16 kHz model PCM."""
    from scripts.bark_peaks.decode import pick_peaks
    from scripts.bark_peaks.model import predict
    peak_prob, _ = predict(model, np.asarray(mono16k, dtype=np.float32), device='cpu')
    frames = pick_peaks(peak_prob, threshold=options['peak_threshold'],
                        min_distance_frames=options['min_distance_frames'])
    return [float(f) * 0.01 for f in frames]


def box_motion(diff, box, scale):
    """Upper-half box motion minus a surrounding ring (box grown by 50%)."""
    a, b, c, d = (int(v // scale) for v in box)
    height, width = diff.shape
    a, b, c, d = max(0, a), max(0, b), min(width, c), min(height, d)
    if c - a < 2 or d - b < 2:
        return None
    region = diff[b:d, a:c]
    w, h = c - a, d - b
    outer = diff[max(0, b - h // 4):min(height, d + h // 4), max(0, a - w // 4):min(width, c + w // 4)]
    ring_size = outer.size - region.size
    ring = (float(outer.sum()) - float(region.sum())) / ring_size if ring_size > 50 else 0.
    return float(region[:max(1, h // 2)].mean()) - ring


class MotionCollector:
    """Accumulates per-dog box motion for frames inside the given absolute-time windows."""

    def __init__(self, observations, frame_seconds, header, windows, width):
        self.observations = observations
        self.scale = header['width'] / width
        self.size = (width, max(16, round(header['height'] / self.scale)))
        self.keep = {i for i, t in enumerate(frame_seconds) if any(a <= t <= b for a, b in windows)}
        self.keep |= {i - 1 for i in self.keep if i > 0}
        self.times = {i: float(frame_seconds[i]) for i in self.keep}
        self.motion = {}
        self.previous = self.previous_index = None

    def needs(self, index):
        return index in self.keep

    def update(self, index, frame_bgr):
        import cv2
        grey = cv2.cvtColor(cv2.resize(frame_bgr, self.size, interpolation=cv2.INTER_AREA),
                            cv2.COLOR_BGR2GRAY).astype(np.float32)
        if self.previous is not None and self.previous_index == index - 1:
            diff = np.abs(grey - self.previous)
            for obs in self.observations[index]['observations']:
                value = box_motion(diff, obs['box'], self.scale)
                if value is not None:
                    self.motion.setdefault(obs['dog_id'], {})[index] = value
        self.previous, self.previous_index = grey, index


def pulse_response(series, times, pulse_time):
    """Robust z of the dog's motion near the pulse; None without enough context.

    ``series`` maps frame index -> motion and ``times`` maps frame index -> seconds.
    """
    context = [(times[f], v) for f, v in series.items() if abs(times[f] - pulse_time) <= CONTEXT_SECONDS]
    if not context:
        return None
    expected = sum(1 for t in times.values() if abs(t - pulse_time) <= CONTEXT_SECONDS)
    near = [v for t, v in context if abs(t - pulse_time) <= NEAR_SECONDS]
    if len(near) < 2 or len(context) < max(6, MIN_CONTEXT_FRACTION * expected):
        return None
    values = np.array([v for _, v in context])
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median))) + 1e-3
    return float((np.mean(near) - median) / mad)


def attribute_pulses(pulse_times, motion, times, options):
    """Per pulse: suggested dog or None. ``motion`` maps dog id -> {frame: value}."""
    responses = []
    for t in pulse_times:
        row = {}
        for dog, series in motion.items():
            value = pulse_response(series, times, t)
            if value is not None:
                row[dog] = value
        responses.append(row)
    window = options['pool_seconds']
    output = []
    for i, t in enumerate(pulse_times):
        own = responses[i]
        pooled = {}
        for dog in own:
            # The same dog's response at nearby pulses; barks come in single-dog bouts more
            # often than not, and averaging suppresses one-frame motion coincidences.
            values = [responses[j][dog] for j, u in enumerate(pulse_times)
                      if abs(u - t) <= window and dog in responses[j]]
            pooled[dog] = float(np.mean(values))
        suggestion = None
        if pooled:
            ranked = sorted(pooled.items(), key=lambda item: item[1], reverse=True)
            top_dog, top = ranked[0]
            second = ranked[1][1] if len(ranked) > 1 else -math.inf
            if top >= options['response_threshold'] and top - second >= options['response_margin']:
                suggestion = top_dog
        output.append(dict(time_seconds=t, suggested_dog_id=suggestion,
                           response=round(pooled[suggestion], 4) if suggestion is not None else None,
                           candidate_count=len(pooled)))
    return output


def interval_suggestion(pulses, minimum_pulses=2, minimum_agreement=.8):
    """Interval-level dog when its attributed pulses agree; otherwise None."""
    votes = {}
    for pulse in pulses:
        if pulse['suggested_dog_id'] is not None:
            votes[pulse['suggested_dog_id']] = votes.get(pulse['suggested_dog_id'], 0) + 1
    if not votes:
        return None, 0.
    dog, count = max(votes.items(), key=lambda item: item[1])
    agreement = count / sum(votes.values())
    if count < minimum_pulses or agreement < minimum_agreement:
        return None, agreement
    return dog, agreement
