"""Bark event matching, event/count metrics, gap-binned evaluation, Audacity labels.

RESEARCH CODE ONLY (numpy + standard library).

Matching: a reference and an estimate may pair when ``|est - ref| <=
tolerance_s`` (plus 1e-9 s for float rounding).  :func:`match_events` returns
an OPTIMAL one-to-one matching: the maximum number of pairs, and among those
the minimum total ``|est - ref|``.  For points on a line an optimal matching
never needs crossing pairs, so a dynamic programme over the time-sorted events
(run separately on clusters split at gaps larger than the tolerance) is exact.

0/0 conventions (identical to ``scripts/train_bark_peaks.py``):
precision = tp / (tp + fp), or 1.0 when nothing was predicted;
recall = tp / (tp + fn), or 1.0 when there is nothing to find;
F1 = 2 tp / (2 tp + fp + fn), or 1.0 when both sides are empty.  Statistics of
an empty set (no items, no matched pairs) are ``None``.

Caveats: synthetic-mixture references are AUTOMATIC labels derived from
isolated DogSpeak barks (not human annotation); DogSpeak is CC BY-NC-SA 4.0
noncommercial research data; synthetic scores are not real-world accuracy (the
owner's Audacity labels are the real-world check); a bark count never
identifies which dog barked.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

__all__ = [
    'MATCH_EPS_S',
    'match_events',
    'event_metrics',
    'count_metrics',
    'gap_bin_names',
    'gap_bin',
    'evaluate_items',
    'read_audacity_labels',
]

MATCH_EPS_S = 1e-9


def _times(values, name: str) -> np.ndarray:
    array = np.asarray(values if values is not None else [], dtype=np.float64).reshape(-1)
    if array.size and not np.all(np.isfinite(array)):
        raise ValueError(f'{name} contains non-finite times')
    return array


def _match_sorted(ref: list[float], est: list[float], tol: float) -> list[tuple[int, int]]:
    """Order-preserving DP on one cluster: max pairs, then min total |dt|."""
    n, m = len(ref), len(est)
    count = [[0] * (m + 1) for _ in range(n + 1)]
    cost = [[0.0] * (m + 1) for _ in range(n + 1)]
    move = [[0] * (m + 1) for _ in range(n + 1)]   # 1 skip ref, 2 skip est, 3 pair
    for i in range(n + 1):
        for j in range(m + 1):
            if i == 0 and j == 0:
                continue
            best_count, best_cost, best_move = -1, 0.0, 0
            if i > 0:
                best_count, best_cost, best_move = count[i - 1][j], cost[i - 1][j], 1
            if j > 0:
                c, k = count[i][j - 1], cost[i][j - 1]
                if c > best_count or (c == best_count and k < best_cost):
                    best_count, best_cost, best_move = c, k, 2
            if i > 0 and j > 0:
                gap = abs(est[j - 1] - ref[i - 1])
                if gap <= tol:
                    c, k = count[i - 1][j - 1] + 1, cost[i - 1][j - 1] + gap
                    if c > best_count or (c == best_count and k < best_cost):
                        best_count, best_cost, best_move = c, k, 3
            count[i][j], cost[i][j], move[i][j] = best_count, best_cost, best_move
    pairs = []
    i, j = n, m
    while i > 0 or j > 0:
        step = move[i][j]
        if step == 3:
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif step == 1:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs


def match_events(ref_s, est_s, tolerance_s: float = 0.05) -> list[tuple[int, int]]:
    """Optimal one-to-one ``(ref_index, est_index)`` pairs, sorted by ref index.

    Indices refer to the given (possibly unsorted) arrays.  Maximises the number
    of pairs with ``|est - ref| <= tolerance_s``, then minimises the summed
    ``|est - ref|``.
    """
    ref = _times(ref_s, 'ref_s')
    est = _times(est_s, 'est_s')
    tol = float(tolerance_s)
    if not (math.isfinite(tol) and tol >= 0):
        raise ValueError('tolerance_s must be finite and non-negative')
    if ref.size == 0 or est.size == 0:
        return []
    tol += MATCH_EPS_S
    ref_order = np.argsort(ref, kind='stable')
    est_order = np.argsort(est, kind='stable')
    ref_sorted, est_sorted = ref[ref_order], est[est_order]
    # Clusters: split the merged timeline wherever consecutive events are more
    # than the tolerance apart; no admissible pair can span such a gap.
    merged = np.concatenate((ref_sorted, est_sorted))
    is_ref = np.concatenate((np.ones(ref.size, dtype=bool), np.zeros(est.size, dtype=bool)))
    rank = np.concatenate((np.arange(ref.size), np.arange(est.size)))
    order = np.lexsort((~is_ref, merged))
    merged, is_ref, rank = merged[order], is_ref[order], rank[order]
    breaks = np.flatnonzero(np.diff(merged) > tol) + 1
    pairs: list[tuple[int, int]] = []
    for chunk in np.split(np.arange(merged.size), breaks):
        r = rank[chunk][is_ref[chunk]]
        e = rank[chunk][~is_ref[chunk]]
        if r.size == 0 or e.size == 0:
            continue
        local = _match_sorted(ref_sorted[r].tolist(), est_sorted[e].tolist(), tol)
        pairs.extend((int(ref_order[r[i]]), int(est_order[e[j]])) for i, j in local)
    pairs.sort()
    return pairs


def _prf(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    denominator = 2 * tp + fp + fn
    f1 = 2 * tp / denominator if denominator else 1.0
    return {'precision': float(precision), 'recall': float(recall), 'f1': float(f1)}


def event_metrics(ref, est, tolerance_s: float = 0.05) -> dict:
    """``{tp, fp, fn, precision, recall, f1, n_ref, n_est}`` under optimal matching."""
    ref = _times(ref, 'ref')
    est = _times(est, 'est')
    tp = len(match_events(ref, est, tolerance_s))
    fp, fn = int(est.size - tp), int(ref.size - tp)
    return dict(tp=int(tp), fp=fp, fn=fn, **_prf(tp, fp, fn), n_ref=int(ref.size), n_est=int(est.size))


def count_metrics(ref_counts, est_counts) -> dict:
    """Per-item count errors (``est - ref``).

    ``mae`` mean |error|; ``bias`` mean error; ``exact_rate`` share with error 0;
    ``within1_rate`` share with |error| <= 1; ``relative_mae`` = sum |error| /
    sum ref (= mae / mean ref; ``None`` when there are no reference barks).
    All ``None`` when ``n == 0``.
    """
    ref = np.asarray(list(ref_counts), dtype=np.float64).reshape(-1)
    est = np.asarray(list(est_counts), dtype=np.float64).reshape(-1)
    if ref.shape != est.shape:
        raise ValueError('ref_counts and est_counts must have the same length')
    n = int(ref.size)
    if n == 0:
        return {'n': 0, 'mae': None, 'bias': None, 'exact_rate': None, 'within1_rate': None,
                'relative_mae': None}
    error = est - ref
    total_ref = float(ref.sum())
    return {
        'n': n,
        'mae': float(np.mean(np.abs(error))),
        'bias': float(np.mean(error)),
        'exact_rate': float(np.mean(error == 0)),
        'within1_rate': float(np.mean(np.abs(error) <= 1)),
        'relative_mae': float(np.sum(np.abs(error)) / total_ref) if total_ref > 0 else None,
    }


def gap_bin_names(gap_bins: Sequence[float] = (0.2, 0.5)) -> list[str]:
    """Bin labels, e.g. ``['<0.2', '0.2-0.5', '>=0.5', 'single_or_none']``."""
    edges = [float(g) for g in gap_bins]
    if not edges or any(b <= a for a, b in zip(edges, edges[1:])):
        raise ValueError('gap_bins must be a non-empty increasing sequence')
    names = [f'<{gap_bins[0]}']
    names += [f'{a}-{b}' for a, b in zip(gap_bins, gap_bins[1:])]
    names += [f'>={gap_bins[-1]}', 'single_or_none']
    return names


def gap_bin(min_gap_s, gap_bins: Sequence[float] = (0.2, 0.5)) -> str:
    """Bin label of a minimum inter-peak gap (``None`` -> ``'single_or_none'``)."""
    names = gap_bin_names(gap_bins)
    if min_gap_s is None:
        return names[-1]
    value = float(min_gap_s)
    for k, edge in enumerate(gap_bins):
        if value < float(edge):
            return names[k]
    return names[-2]


def _abs_stats(values: list[float]) -> dict:
    if not values:
        return {'n': 0, 'median': None, 'p90': None}
    array = np.abs(np.asarray(values, dtype=np.float64))
    return {'n': int(array.size), 'median': float(np.median(array)),
            'p90': float(np.percentile(array, 90))}


def _optional(item: dict, key: str, size: int):
    value = item.get(key)
    if value is None:
        return None
    array = _times(value, key)
    if array.size != size:
        raise ValueError(f'{key} must align with the corresponding peaks ({array.size} != {size})')
    return array


def _min_gap(times: np.ndarray):
    if times.size < 2:
        return None
    return float(np.min(np.diff(np.sort(times))))


def _group_metrics(rows: list[dict]) -> dict:
    tp = sum(r['tp'] for r in rows)
    fp = sum(r['fp'] for r in rows)
    fn = sum(r['fn'] for r in rows)
    if rows:
        event = dict(tp=tp, fp=fp, fn=fn, **_prf(tp, fp, fn))
    else:
        event = {'tp': 0, 'fp': 0, 'fn': 0, 'precision': None, 'recall': None, 'f1': None}
    return {
        'n_items': len(rows),
        'n_ref': int(sum(r['n_ref'] for r in rows)),
        'n_est': int(sum(r['n_est'] for r in rows)),
        'event': event,
        'count': count_metrics([r['n_ref'] for r in rows], [r['n_est'] for r in rows]),
        'peak_abs_error_s': _abs_stats([v for r in rows for v in r['peak_err']]),
        'start_abs_error_s': _abs_stats([v for r in rows for v in r['start_err']]),
        'end_abs_error_s': _abs_stats([v for r in rows for v in r['end_err']]),
    }


def evaluate_items(items: Iterable[dict], tolerance_s: float = 0.05,
                   gap_bins: Sequence[float] = (0.2, 0.5)) -> dict:
    """Pooled metrics overall and per minimum-inter-peak-gap bin.

    Each item has ``ref_peaks`` and ``est_peaks`` (seconds) and optionally
    ``ref_starts``/``ref_ends`` (aligned with ``ref_peaks``),
    ``est_starts``/``est_ends`` (aligned with ``est_peaks``) and ``min_gap_s``
    (smallest reference peak-to-peak gap; ``None`` = fewer than two peaks; when
    the key is absent it is computed from ``ref_peaks``).  Peaks are matched per
    item with :func:`match_events`; start/end errors use matched pairs of items
    that provide both sides.  Every bin is always present (``n_items`` 0 when
    empty).  Returns ``{'tolerance_s', 'gap_bins', 'overall', 'by_gap_bin'}``.
    """
    names = gap_bin_names(gap_bins)
    rows_by_bin: dict[str, list[dict]] = {name: [] for name in names}
    rows: list[dict] = []
    for item in items:
        ref = _times(item.get('ref_peaks'), 'ref_peaks')
        est = _times(item.get('est_peaks'), 'est_peaks')
        pairs = match_events(ref, est, tolerance_s)
        row = {'n_ref': int(ref.size), 'n_est': int(est.size), 'tp': len(pairs),
               'fp': int(est.size - len(pairs)), 'fn': int(ref.size - len(pairs)),
               'peak_err': [float(est[j] - ref[i]) for i, j in pairs], 'start_err': [], 'end_err': []}
        for side in ('start', 'end'):
            ref_side = _optional(item, f'ref_{side}s', ref.size)
            est_side = _optional(item, f'est_{side}s', est.size)
            if ref_side is not None and est_side is not None:
                row[f'{side}_err'] = [float(est_side[j] - ref_side[i]) for i, j in pairs]
        min_gap = item['min_gap_s'] if 'min_gap_s' in item else _min_gap(ref)
        rows.append(row)
        rows_by_bin[gap_bin(min_gap, gap_bins)].append(row)
    return {
        'tolerance_s': float(tolerance_s),
        'gap_bins': [float(g) for g in gap_bins],
        'overall': _group_metrics(rows),
        'by_gap_bin': {name: _group_metrics(rows_by_bin[name]) for name in names},
    }


def _parse_time(text: str, path: Path, line_no: int) -> float:
    token = text.strip()
    try:
        value = float(token)
    except ValueError:
        if ',' in token and '.' not in token:   # decimal comma from some locales
            try:
                value = float(token.replace(',', '.'))
            except ValueError:
                value = math.nan
        else:
            value = math.nan
    if not math.isfinite(value):
        raise ValueError(f'{path}:{line_no}: invalid time {text!r}')
    return value


def read_audacity_labels(path) -> list[tuple[float, float, str]]:
    """Audacity label track export -> ``[(start_s, end_s, label), ...]`` in file order.

    Lines are ``start<TAB>end<TAB>label`` (whitespace-separated also accepted;
    the label may be empty).  Blank lines and spectral-selection lines (starting
    with a backslash) are skipped.  A point label has ``start == end``.
    """
    path = Path(path)
    labels: list[tuple[float, float, str]] = []
    text = path.read_text(encoding='utf-8-sig')
    for line_no, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.lstrip().startswith('\\'):
            continue
        fields = line.split('\t') if '\t' in line else line.split(None, 2)
        if len(fields) < 2:
            raise ValueError(f'{path}:{line_no}: expected "start<TAB>end[<TAB>label]"')
        start = _parse_time(fields[0], path, line_no)
        end = _parse_time(fields[1], path, line_no)
        if end < start:
            raise ValueError(f'{path}:{line_no}: label ends before it starts')
        label = '\t'.join(fields[2:]).strip() if len(fields) > 2 else ''
        labels.append((start, end, label))
    return labels
