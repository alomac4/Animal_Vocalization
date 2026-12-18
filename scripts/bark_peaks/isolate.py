"""Automatic isolated-single-bark finder and rise/fall timing statistics.

RESEARCH CODE ONLY (numpy + standard library).

``find_isolated_barks`` judges regions on the band-limited (300-6000 Hz) dB
envelope of a 16 kHz clip (:func:`scripts.bark_peaks.envelope.band_envelope_db`:
32 ms Hann window, 10 ms frames, 3-frame power average) and keeps a region only
when it looks like ONE complete bark standing alone:

* Seeds are envelope maxima at least ``min_prominence_db`` above the clip's
  noise floor (10th percentile of the clip envelope), visited loudest first.  A
  seed's region is the contiguous run of frames at or above
  ``level = peak_db - drop_db`` around it.
* ``low_snr``: ``peak_db - floor_db < min_snr_db``.
* ``multiple_peaks``: the run reaches an already-judged louder region, contains
  a second local maximum whose (topographic) prominence is at least
  ``min_prominence_db``, or another sound rises above ``level`` less than
  ``min_quiet_s`` before the region or after it.
* ``truncated``: the run touches a clip edge, the quiet stretch before / after
  the region runs into a clip edge before lasting ``min_quiet_s`` (a clip edge
  does NOT count as quiet), or the measured start/end lies less than
  ``edge_margin_s`` from an edge.
* ``too_short`` / ``too_long``: measured ``end - start`` outside
  ``[min_duration_s, max_duration_s]``.
* ``silent``: counted once for a clip with no seed at all.

Reasons are checked in that order (low_snr, louder neighbour, truncated run,
edge-limited quiet, extra prominent peak or close neighbour, edge margin,
duration); each rejected region counts once.

Timing of an accepted region is measured on the UNSMOOTHED envelope (same
32 ms window, no 3-frame average), because a 3-frame box average leaks a third
of a loud frame's power (-4.8 dB) into each neighbour and so moves -20 dB
onsets about one frame early, and shifts the maximum of an asymmetric
(fast-rise, slow-decay) bark toward its slow side.  PEAK is the centre time of
the loudest unsmoothed frame among those averaged into the smoothed maximum
(10 ms resolution, like the model's frame labels; no parabolic refinement,
which is biased the same way).  START and END are the first and last crossings
of ``unsmoothed peak level - drop_db`` around it, with linear sub-frame
interpolation.  rise = peak - start, fall = end - peak.  ``peak_db`` and the
region tests use the smoothed envelope.  The 32 ms window itself still smears
very fast onsets, so rises of a few milliseconds read longer than they are.

Caveats: these are AUTOMATIC labels from isolated DogSpeak barks found by an
envelope rule, not human annotation, and can be wrong; DogSpeak is CC BY-NC-SA
4.0 noncommercial research data; scores on synthetic mixtures built from these
barks are not real-world accuracy; a bark count never identifies which dog
barked.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from scripts.bark_peaks import FRAME_SECONDS, HOP, SAMPLE_RATE
from scripts.bark_peaks.envelope import band_power, noise_floor_db, power_to_db, smooth_power

__all__ = [
    'REASONS',
    'SMOOTH_FRAMES',
    'IsolatedBark',
    'find_isolated_barks',
    'summarize_timings',
    'local_maxima',
    'peak_prominences',
    'raw_peak_frame',
]

REASONS = ('multiple_peaks', 'truncated', 'too_short', 'too_long', 'low_snr', 'silent')
SMOOTH_FRAMES = 3     # power-domain moving average used for region finding (odd)
_EPS = 1e-9


@dataclass(frozen=True)
class IsolatedBark:
    """One automatically isolated bark; all times in seconds from the clip start.

    ``start_s``/``peak_s``/``end_s`` are AUTOMATIC measurements (see the module
    docstring), not human labels.  ``cut_start_s``/``cut_end_s`` bound the audio
    worth keeping (start/end padded by ``pad_s``, clipped to the clip and to the
    neighbouring quiet; always containing [start, end]).  ``peak_db`` is the
    smoothed envelope's maximum of the region and ``floor_db`` the clip's noise
    floor (10th percentile of the smoothed envelope), both in dB re mean-square.
    """

    start_s: float
    peak_s: float
    end_s: float
    cut_start_s: float
    cut_end_s: float
    peak_db: float
    floor_db: float

    @property
    def rise_s(self) -> float:
        return self.peak_s - self.start_s

    @property
    def fall_s(self) -> float:
        return self.end_s - self.peak_s

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


# ----------------------------------------------------------------------------
# Peak helpers (numpy re-implementations; no scipy)
# ----------------------------------------------------------------------------

def local_maxima(x, include_edges: bool = False) -> np.ndarray:
    """Indices of local maxima; a flat top counts once, at its middle (left-rounded).

    With ``include_edges`` a first/last sample (or flat run touching the edge)
    that is higher than its only neighbour also counts.
    """
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    if x.size == 0:
        return np.zeros(0, dtype=np.int64)
    change = np.flatnonzero(np.diff(x) != 0) + 1
    starts = np.concatenate(([0], change)).astype(np.int64)
    ends = np.concatenate((change, [x.size])).astype(np.int64) - 1
    values = x[starts]
    left_lower = np.empty(values.size, dtype=bool)
    right_lower = np.empty(values.size, dtype=bool)
    left_lower[1:] = values[:-1] < values[1:]
    right_lower[:-1] = values[1:] < values[:-1]
    left_lower[0] = bool(include_edges)
    right_lower[-1] = bool(include_edges)
    keep = left_lower & right_lower
    return ((starts + ends) // 2)[keep]


def peak_prominences(x, peaks) -> np.ndarray:
    """Topographic prominence of each peak (same definition as scipy, no ``wlen``).

    For each side, the lowest value between the peak and the nearest STRICTLY
    higher sample (or the edge); prominence = height - the higher of the two.
    """
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    peaks = np.asarray(peaks, dtype=np.int64).reshape(-1)
    n = x.size
    if peaks.size == 0:
        return np.zeros(0, dtype=np.float64)
    if np.any((peaks < 0) | (peaks >= n)):
        raise ValueError('peak index out of range')
    prev_higher = np.full(n, -1, dtype=np.int64)
    next_higher = np.full(n, n, dtype=np.int64)
    stack: list[int] = []
    values = x.tolist()
    for i in range(n):
        while stack and values[stack[-1]] <= values[i]:
            stack.pop()
        if stack:
            prev_higher[i] = stack[-1]
        stack.append(i)
    stack = []
    for i in range(n - 1, -1, -1):
        while stack and values[stack[-1]] <= values[i]:
            stack.pop()
        if stack:
            next_higher[i] = stack[-1]
        stack.append(i)
    out = np.empty(peaks.size, dtype=np.float64)
    for k, p in enumerate(peaks.tolist()):
        left_min = float(np.min(x[prev_higher[p] + 1:p + 1]))
        right_min = float(np.min(x[p:next_higher[p]]))
        out[k] = x[p] - max(left_min, right_min)
    return out


def raw_peak_frame(raw_db: np.ndarray, frame: int, radius: int, lo: int = 0,
                   hi: int | None = None) -> int:
    """Loudest UNSMOOTHED frame within ``radius`` of ``frame`` (and within [lo, hi]).

    A smoothed maximum at ``frame`` averages exactly frames ``frame - radius``
    .. ``frame + radius``; picking the loudest raw frame among them undoes the
    shift that smoothing gives asymmetric (fast-rise, slow-decay) barks.  Ties
    go to the frame closest to ``frame``, then the earlier one.
    """
    raw_db = np.asarray(raw_db, dtype=np.float64).reshape(-1)
    frame, radius = int(frame), int(radius)
    hi = raw_db.size - 1 if hi is None else min(int(hi), raw_db.size - 1)
    first, last = max(int(lo), 0, frame - radius), min(hi, frame + radius)
    if last < first:
        return int(frame)
    candidates = np.arange(first, last + 1)
    values = raw_db[first:last + 1]
    order = np.lexsort((candidates, np.abs(candidates - frame), -values))
    return int(candidates[order[0]])


def _down_crossing(env: np.ndarray, i: int, level: float) -> float:
    """Frame position where env falls from >= level at i to < level at i + 1."""
    a, b = float(env[i]), float(env[i + 1])
    return i + ((a - level) / (a - b) if a != b else 0.0)


def _up_crossing(env: np.ndarray, i: int, level: float) -> float:
    """Frame position where env rises from < level at i to >= level at i + 1."""
    a, b = float(env[i]), float(env[i + 1])
    return i + ((level - a) / (b - a) if a != b else 1.0)


# ----------------------------------------------------------------------------
# Isolation
# ----------------------------------------------------------------------------

def find_isolated_barks(wave16k, *, drop_db: float = 20.0, min_prominence_db: float = 6.0,
                        min_quiet_s: float = 0.05, min_duration_s: float = 0.05,
                        max_duration_s: float = 1.0, min_snr_db: float = 20.0,
                        edge_margin_s: float = 0.02, pad_s: float = 0.05):
    """Find complete single barks with quiet surroundings in a 16 kHz mono clip.

    Returns ``(barks, reasons)``: the accepted :class:`IsolatedBark` list sorted
    by peak time (several separated barks per clip are allowed) and a dict
    counting rejected regions for every key in :data:`REASONS` (zeros included).
    See the module docstring for the exact rule.
    """
    params = dict(drop_db=drop_db, min_prominence_db=min_prominence_db, min_quiet_s=min_quiet_s,
                  min_duration_s=min_duration_s, max_duration_s=max_duration_s,
                  min_snr_db=min_snr_db, edge_margin_s=edge_margin_s, pad_s=pad_s)
    for name, value in params.items():
        if not (math.isfinite(float(value)) and float(value) >= 0.0):
            raise ValueError(f'{name} must be a finite non-negative number, got {value}')
    if drop_db <= 0.0:
        raise ValueError('drop_db must be positive')
    if max_duration_s < min_duration_s:
        raise ValueError('max_duration_s must be >= min_duration_s')

    wave = np.asarray(wave16k, dtype=np.float64)
    if wave.ndim != 1:
        raise ValueError(f'expected a 1-D 16 kHz mono waveform, got shape {wave.shape}')
    reasons = {key: 0 for key in REASONS}
    if wave.size == 0:
        reasons['silent'] += 1
        return [], reasons

    power = band_power(wave)
    raw_db = power_to_db(power)
    env = power_to_db(smooth_power(power, SMOOTH_FRAMES))   # == band_envelope_db(wave)
    n_frames = env.size
    duration = wave.size / SAMPLE_RATE
    last_time = (n_frames - 1) * HOP / SAMPLE_RATE
    floor_db = noise_floor_db(env)

    seeds = local_maxima(env, include_edges=True)
    seeds = seeds[env[seeds] >= floor_db + min_prominence_db - _EPS]
    if seeds.size == 0:
        reasons['silent'] += 1
        return [], reasons
    seeds = seeds[np.lexsort((seeds, -env[seeds]))]          # loudest first, then earlier
    interior = local_maxima(env)                              # ascending frame indices
    prominent = interior[peak_prominences(env, interior) >= min_prominence_db - _EPS]

    radius = SMOOTH_FRAMES // 2
    claimed = np.zeros(n_frames, dtype=bool)
    barks: list[IsolatedBark] = []
    for p in seeds.tolist():
        if claimed[p]:
            continue
        peak_db = float(env[p])
        level = peak_db - drop_db
        above = env >= level
        # Contiguous run [a, b] of frames >= level around the seed.
        below_left = np.flatnonzero(~above[:p])
        a = int(below_left[-1]) + 1 if below_left.size else 0
        below_right = np.flatnonzero(~above[p + 1:])
        b = p + int(below_right[0]) if below_right.size else n_frames - 1
        overlaps = bool(claimed[a:b + 1].any())
        claimed[a:b + 1] = True

        if peak_db - floor_db < min_snr_db:
            reasons['low_snr'] += 1
            continue
        if overlaps:
            reasons['multiple_peaks'] += 1
            continue
        if a == 0 or b == n_frames - 1:
            reasons['truncated'] += 1
            continue
        # Region crossings of the smoothed envelope and the quiet (env < level)
        # stretches before and after them.
        region_start = _up_crossing(env, a - 1, level) * FRAME_SECONDS
        region_end = _down_crossing(env, b, level) * FRAME_SECONDS
        prev_above = np.flatnonzero(above[:a - 1])
        if prev_above.size:
            left_limit = _down_crossing(env, int(prev_above[-1]), level) * FRAME_SECONDS
            left_edge = False
        else:
            left_limit, left_edge = 0.0, True
        next_above = np.flatnonzero(above[b + 2:])
        if next_above.size:
            right_limit = _up_crossing(env, b + 1 + int(next_above[0]), level) * FRAME_SECONDS
            right_edge = False
        else:
            right_limit, right_edge = last_time, True
        left_short = region_start - left_limit < min_quiet_s - _EPS
        right_short = right_limit - region_end < min_quiet_s - _EPS
        if (left_short and left_edge) or (right_short and right_edge):
            reasons['truncated'] += 1
            continue
        inside = prominent[np.searchsorted(prominent, a):np.searchsorted(prominent, b, side='right')]
        if bool(np.any(inside != p)) or left_short or right_short:
            reasons['multiple_peaks'] += 1
            continue

        # Timing on the UNSMOOTHED envelope: loudest raw frame, then the first /
        # last crossing of (raw peak - drop_db) around it.
        q = raw_peak_frame(raw_db, p, radius, a, b)
        raw_level = float(raw_db[q]) - drop_db
        lo, hi = max(1, a - radius), min(n_frames - 2, b + radius)
        # A raw run still above raw_level at the window edge continues outward
        # (contiguously only, so a separate blip is never absorbed); the
        # smoothed quiet checked above bounds this to about one frame.
        while lo > 1 and raw_db[lo] >= raw_level and raw_db[lo - 1] >= raw_level:
            lo -= 1
        while hi < n_frames - 2 and raw_db[hi] >= raw_level and raw_db[hi + 1] >= raw_level:
            hi += 1
        i = lo + int(np.flatnonzero(raw_db[lo:q + 1] >= raw_level)[0])
        start = _up_crossing(raw_db, i - 1, raw_level) if raw_db[i - 1] < raw_level else float(i)
        j = q + int(np.flatnonzero(raw_db[q:hi + 1] >= raw_level)[-1])
        end = _down_crossing(raw_db, j, raw_level) if raw_db[j + 1] < raw_level else float(j)
        start, peak, end = start * FRAME_SECONDS, q * FRAME_SECONDS, end * FRAME_SECONDS
        if start < edge_margin_s - _EPS or end > duration - edge_margin_s + _EPS:
            reasons['truncated'] += 1
            continue
        length = end - start
        if length < min_duration_s - _EPS:
            reasons['too_short'] += 1
            continue
        if length > max_duration_s + _EPS:
            reasons['too_long'] += 1
            continue

        cut_start = min(max(start - pad_s, left_limit, 0.0), start)
        cut_end = max(min(end + pad_s, duration if right_edge else right_limit, duration), end)
        barks.append(IsolatedBark(start_s=float(start), peak_s=float(peak), end_s=float(end),
                                  cut_start_s=float(cut_start), cut_end_s=float(cut_end),
                                  peak_db=peak_db, floor_db=float(floor_db)))
    barks.sort(key=lambda bark: bark.peak_s)
    return barks, reasons


# ----------------------------------------------------------------------------
# Timing statistics
# ----------------------------------------------------------------------------

def _times(bark) -> tuple[float, float, float]:
    if isinstance(bark, dict):
        return float(bark['start_s']), float(bark['peak_s']), float(bark['end_s'])
    return float(bark.start_s), float(bark.peak_s), float(bark.end_s)


def _stats(values: np.ndarray) -> dict:
    if values.size == 0:
        return {'n': 0, 'mean': None, 'median': None, 'p10': None, 'p25': None, 'p75': None,
                'p90': None}
    p10, p25, p50, p75, p90 = np.percentile(values, [10, 25, 50, 75, 90]).tolist()
    return {'n': int(values.size), 'mean': float(np.mean(values)), 'median': float(p50),
            'p10': float(p10), 'p25': float(p25), 'p75': float(p75), 'p90': float(p90)}


def _summary(times: np.ndarray) -> dict:
    start, peak, end = times[:, 0], times[:, 1], times[:, 2]
    return {
        'n': int(times.shape[0]),
        'rise_ms': _stats((peak - start) * 1000.0),
        'fall_ms': _stats((end - peak) * 1000.0),
        'duration_ms': _stats((end - start) * 1000.0),
    }


def summarize_timings(barks: Sequence, groups: Sequence | None = None) -> dict:
    """Rise/fall/duration statistics in milliseconds.

    ``barks`` are :class:`IsolatedBark` objects (or dicts with ``start_s``,
    ``peak_s``, ``end_s``).  Returns ``{'n', 'rise_ms', 'fall_ms',
    'duration_ms'}`` where each timing is ``{n, mean, median, p10, p25, p75,
    p90}`` (``None`` values when empty).  With ``groups`` (one label per bark),
    ``'by_group'`` maps ``str(label)`` to the same summary, sorted by label.
    """
    barks = list(barks)
    times = np.array([_times(b) for b in barks], dtype=np.float64).reshape(-1, 3)
    result = _summary(times)
    if groups is not None:
        groups = [str(g) for g in groups]
        if len(groups) != len(barks):
            raise ValueError('groups must have one label per bark')
        labels = np.array(groups, dtype=object)
        result['by_group'] = {g: _summary(times[labels == g]) for g in sorted(set(groups))}
    return result
