"""Experimental score-grid decoding for dense bark bouts.

The decoder starts events only from the existing absolute bark threshold.  It
uses hysteresis to avoid threshold chatter and may split a long active run at a
deep local score valley.  Its boundaries remain model-grid estimates, not exact
acoustic onsets, and its output never assigns a vocalizer.
"""
import math

from .contracts import seconds, validate_score


_KEYS = frozenset({
    'enabled', 'mode', 'onset_threshold', 'offset_threshold',
    'split_valley_threshold', 'split_min_drop', 'min_peak_distance_seconds',
})
_MODE = 'hysteresis_valley_v1'


def _number(value, name, lower, upper):
    if type(value) not in (int, float) or not math.isfinite(value) or not lower <= value <= upper:
        raise ValueError(f'Invalid experimental bark decoder {name}')
    return float(value)


def decoder_options(value):
    if value is None:
        return {'enabled': False}
    if not isinstance(value, dict) or set(value) - _KEYS or type(value.get('enabled')) is not bool:
        raise ValueError('Invalid experimental bark decoder configuration')
    if not value['enabled']:
        if set(value) != {'enabled'}:
            raise ValueError('Disabled experimental bark decoder must not carry parameters')
        return {'enabled': False}
    if value.get('mode') != _MODE:
        raise ValueError('Unsupported experimental bark decoder mode')
    onset = _number(value.get('onset_threshold', .3), 'onset threshold', .3, 1)
    offset = _number(value.get('offset_threshold', .2), 'offset threshold', 0, onset)
    valley = _number(value.get('split_valley_threshold', .28), 'valley threshold', offset, onset)
    return {
        'enabled': True,
        'mode': _MODE,
        'onset_threshold': onset,
        'offset_threshold': offset,
        'split_valley_threshold': valley,
        'split_min_drop': _number(value.get('split_min_drop', .2), 'minimum split drop', 0, 1),
        'min_peak_distance_seconds': seconds(_number(
            value.get('min_peak_distance_seconds', .4), 'peak distance', .05, 10)),
    }


def _cells(rows):
    centers = [(row['start'] + row['end']) / 2 for row in rows]
    cells = []
    for index, row in enumerate(rows):
        start = row['start'] if index == 0 else (centers[index - 1] + centers[index]) / 2
        end = row['end'] if index == len(rows) - 1 else (centers[index] + centers[index + 1]) / 2
        if end <= start:
            raise ValueError('Bark score grid has invalid cell boundaries')
        cells.append((start, end, centers[index]))
    return cells


def _split_points(rows, cells, first, last, config):
    candidates = []
    for valley in range(first + 1, last):
        score = rows[valley]['score']
        if score > config['split_valley_threshold']:
            continue
        left = max(range(first, valley), key=lambda index: rows[index]['score'])
        right = max(range(valley + 1, last + 1), key=lambda index: rows[index]['score'])
        left_score, right_score = rows[left]['score'], rows[right]['score']
        if (left_score < config['onset_threshold'] or right_score < config['onset_threshold']
                or min(left_score - score, right_score - score) < config['split_min_drop']
                or cells[right][2] - cells[left][2] < config['min_peak_distance_seconds']):
            continue
        candidates.append((score, -min(left_score - score, right_score - score), valley))
    if not candidates:
        return []
    valley = min(candidates)[2]
    return (_split_points(rows, cells, first, valley - 1, config) + [cells[valley][2]]
            + _split_points(rows, cells, valley + 1, last, config))


def decode_activity_bins(rows, options):
    """Decode ordered ``start/end/score/eligible`` rows to nonoverlapping spans."""
    config = decoder_options(options)
    if not config['enabled']:
        raise ValueError('Experimental bark decoder was not explicitly enabled')
    if not isinstance(rows, list):
        raise ValueError('Bark score grid must be a list')
    normalized, previous = [], None
    for row in rows:
        if not isinstance(row, dict) or set(row) != {'start', 'end', 'score', 'eligible'}:
            raise ValueError('Invalid bark score-grid row')
        start, end = seconds(row['start']), seconds(row['end'])
        validate_score(row['score'])
        if (type(row['eligible']) is not bool or start < 0 or end <= start
                or (previous is not None and start < previous)):
            raise ValueError('Bark score grid must contain ordered positive supports')
        previous = start
        normalized.append({'start': start, 'end': end, 'score': float(row['score']),
                           'eligible': row['eligible']})
    if not normalized:
        return [], {'status': 'experimental_hysteresis_valley_v1', 'split_count': 0,
                    'grid_bin_count': 0}
    cells = _cells(normalized)
    runs, first = [], None
    for index, row in enumerate(normalized):
        active_score = row['score'] if row['eligible'] else 0.0
        if first is None:
            if active_score >= config['onset_threshold']:
                first = index
        elif active_score < config['offset_threshold']:
            runs.append((first, index - 1))
            first = None
    if first is not None:
        runs.append((first, len(normalized) - 1))
    spans, split_count = [], 0
    for first, last in runs:
        points = _split_points(normalized, cells, first, last, config)
        split_count += len(points)
        boundaries = [cells[first][0], *points, cells[last][1]]
        spans.extend((boundaries[index], boundaries[index + 1])
                     for index in range(len(boundaries) - 1)
                     if boundaries[index] < boundaries[index + 1])
    return spans, {
        'status': 'experimental_hysteresis_valley_v1',
        'split_count': split_count,
        'grid_bin_count': len(normalized),
        'onset_threshold': config['onset_threshold'],
        'offset_threshold': config['offset_threshold'],
        'split_valley_threshold': config['split_valley_threshold'],
        'calibration_status': 'unvalidated',
    }
