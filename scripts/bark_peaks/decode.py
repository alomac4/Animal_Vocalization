"""Turn per-frame bark probabilities into counted barks; no-training rule baseline.

RESEARCH CODE ONLY (numpy + standard library).

* :func:`pick_peaks` - bark count = number of picked peak-probability maxima.
* :func:`estimate_bounds` - approximate start/end = peak -/+ the TYPICAL rise /
  fall measured on isolated training barks (not measured per bark), clamped so
  neighbouring estimates do not overlap and stay inside the recording.
* :func:`rule_based_peaks` - envelope-peak baseline that needs no training,
  used to judge whether the model adds anything.

Caveats: the typical rise/fall come from AUTOMATIC labels (isolated DogSpeak
barks found by an envelope rule); DogSpeak is CC BY-NC-SA 4.0 noncommercial
research data; synthetic-mixture scores are not real-world accuracy; a bark
count never identifies which dog barked.
"""
from __future__ import annotations

import math

import numpy as np

from scripts.bark_peaks import FRAME_SECONDS
from scripts.bark_peaks.envelope import (band_power, frame_times, noise_floor_db, power_to_db,
                                         smooth_power)
from scripts.bark_peaks.isolate import SMOOTH_FRAMES, local_maxima, peak_prominences, raw_peak_frame

__all__ = [
    'pick_peaks',
    'suppress_close',
    'estimate_bounds',
    'rule_based_peaks',
]


def suppress_close(indices, scores, min_distance: int) -> np.ndarray:
    """Keep the highest-scoring indices so that kept ones are >= ``min_distance`` apart.

    Greedy: visit by descending score (ties: earlier index first) and drop every
    later-visited index closer than ``min_distance``.  Returns sorted int64.
    """
    indices = np.asarray(indices, dtype=np.int64).reshape(-1)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if indices.shape != scores.shape:
        raise ValueError('indices and scores must have the same length')
    min_distance = int(min_distance)
    if indices.size <= 1 or min_distance <= 1:
        return np.sort(indices)
    position = np.argsort(indices, kind='stable')
    ordered, ordered_scores = indices[position], scores[position]
    removed = np.zeros(ordered.size, dtype=bool)
    keep = np.zeros(ordered.size, dtype=bool)
    for k in np.lexsort((ordered, -ordered_scores)).tolist():
        if removed[k]:
            continue
        keep[k] = True
        lo = int(np.searchsorted(ordered, ordered[k] - min_distance + 1, side='left'))
        hi = int(np.searchsorted(ordered, ordered[k] + min_distance - 1, side='right'))
        removed[lo:hi] = True
    return ordered[keep]


def pick_peaks(peak_prob, *, threshold: float = 0.5, min_distance_frames: int = 6,
               activity_prob=None, activity_threshold: float | None = None) -> np.ndarray:
    """Frame indices of counted bark peaks (sorted int64 array).

    Candidates are local maxima of ``peak_prob`` (a flat top counts once, at its
    middle; the first/last frame may qualify) with value >= ``threshold``.
    When ``activity_threshold`` is given, a candidate must also have
    ``activity_prob >= activity_threshold`` at its frame (``activity_prob``
    alone gates nothing).  Finally peaks closer than ``min_distance_frames``
    are thinned, keeping the higher ones; gating happens first, so a gated-out
    peak never suppresses a neighbour.
    """
    prob = np.asarray(peak_prob, dtype=np.float64).reshape(-1)
    if prob.size and not np.all(np.isfinite(prob)):
        raise ValueError('peak_prob contains non-finite values')
    candidates = local_maxima(prob, include_edges=True)
    candidates = candidates[prob[candidates] >= float(threshold)]
    if activity_threshold is not None:
        if activity_prob is None:
            raise ValueError('activity_threshold needs activity_prob')
        activity = np.asarray(activity_prob, dtype=np.float64).reshape(-1)
        if activity.shape != prob.shape:
            raise ValueError('activity_prob must have the same length as peak_prob')
        candidates = candidates[activity[candidates] >= float(activity_threshold)]
    return suppress_close(candidates, prob[candidates], int(min_distance_frames))


def estimate_bounds(peak_times_s, *, rise_s: float, fall_s: float, clamp: bool = True,
                    duration_s: float | None = None) -> list[tuple[float, float, float]]:
    """``(start, peak, end)`` per peak, aligned with the INPUT order.

    start = peak - ``rise_s`` and end = peak + ``fall_s``.  With ``clamp``:
    where neighbouring (time-sorted) estimates overlap they are split at the
    midpoint between their peaks (an end never moves later and a start never
    earlier, so a gap may remain), then all three times are clipped to
    ``[0, duration_s]`` (``[0, inf)`` when ``duration_s`` is None), which keeps
    ``start <= peak <= end``.
    """
    rise, fall = float(rise_s), float(fall_s)
    if not (math.isfinite(rise) and math.isfinite(fall)) or rise < 0 or fall < 0:
        raise ValueError('rise_s and fall_s must be finite and non-negative')
    peaks = np.asarray(peak_times_s, dtype=np.float64).reshape(-1)
    if peaks.size and not np.all(np.isfinite(peaks)):
        raise ValueError('peak times must be finite')
    starts = peaks - rise
    ends = peaks + fall
    if clamp and peaks.size:
        order = np.argsort(peaks, kind='stable')
        p, s, e = peaks[order], starts[order], ends[order]
        for k in range(p.size - 1):
            if e[k] > s[k + 1]:
                middle = 0.5 * (p[k] + p[k + 1])
                e[k] = min(e[k], middle)
                s[k + 1] = max(s[k + 1], middle)
        upper = math.inf if duration_s is None else float(duration_s)
        if not upper >= 0.0:
            raise ValueError('duration_s must be non-negative')
        p, s, e = (np.clip(v, 0.0, upper) for v in (p, s, e))
        peaks, starts, ends = np.empty_like(p), np.empty_like(s), np.empty_like(e)
        peaks[order], starts[order], ends[order] = p, s, e
    return [(float(a), float(b), float(c)) for a, b, c in zip(starts, peaks, ends)]


def rule_based_peaks(wave16k, *, min_prominence_db: float = 6.0, min_distance_s: float = 0.08,
                     floor_offset_db: float = 15.0) -> np.ndarray:
    """No-training baseline: bark peak times (s, sorted float64) from the band envelope.

    Interior maxima of the 3-frame-smoothed band envelope (same as
    :func:`scripts.bark_peaks.envelope.band_envelope_db`) whose prominence is
    >= ``min_prominence_db`` and whose level is >= noise floor (10th percentile
    of the clip envelope) + ``floor_offset_db``, thinned to at least
    ``min_distance_s`` apart keeping the louder peak.  Each peak then moves to
    the loudest unsmoothed frame among those averaged into it, exactly as the
    automatic peak LABELS are defined in ``isolate``.  Times are frame centres
    (10 ms resolution).
    """
    power = band_power(np.asarray(wave16k, dtype=np.float64))
    raw_db = power_to_db(power)
    env = power_to_db(smooth_power(power, SMOOTH_FRAMES))
    floor_db = noise_floor_db(env)
    peaks = local_maxima(env)
    if peaks.size == 0:
        return np.zeros(0, dtype=np.float64)
    keep = (env[peaks] >= floor_db + float(floor_offset_db)) & \
           (peak_prominences(env, peaks) >= float(min_prominence_db))
    peaks = peaks[keep]
    distance = max(1, int(round(float(min_distance_s) / FRAME_SECONDS)))
    peaks = suppress_close(peaks, env[peaks], distance)
    peaks = np.array([raw_peak_frame(raw_db, int(p), SMOOTH_FRAMES // 2) for p in peaks.tolist()],
                     dtype=np.int64)
    return np.sort(frame_times(env.size)[peaks])
