"""Strict event-boundary evaluation using trusted, original-sample annotations.

Reference manifest schema (all intervals zero-based, half-open)::

    {"schema_version": "1.0", "recordings": [{
      "recording_id": "rec_a", "split": "test", "source_group_ids": ["session_a"],
      "sample_rate": 48000, "sample_frames": 480000,
      "coverage_label_source": "dataset_strong",
      "category_coverage": {"dog": "complete", "cat": "unlabeled"},
      "events": [{"event_id": "ref_a", "category": "dog", "sample_rate": 48000,
                  "start_sample": 48000, "end_sample": 96000,
                  "label_source": "dataset_strong"}]}]}

``complete`` asserts exhaustive annotations for that category over the recording:
zero reference events is a known negative. ``unlabeled`` is never a negative;
its predictions are counted separately and excluded from metrics. Source groups
must not cross splits. Trusted label sources are human_verified/dataset_strong;
model output, retrospective matches and clip-only labels cannot be reference truth.

Predictions are ordinary event dictionaries with explicit recording_id, event_id,
category (or proposal_category), sample_rate, start_sample and end_sample.
Evaluation matches only identical recording/category pairs. A match must satisfy
both onset and offset collars, and optional temporal IoU. Maximum-cardinality
bipartite matching prevents duplicate credit and greedy undercounting. Boundary
error summaries are conditional on collar-matched events, never all true calls.
"""
from collections import defaultdict, deque
from fractions import Fraction

from .contracts import integer, seconds


TRUSTED_LABEL_SOURCES = frozenset(('human_verified', 'dataset_strong'))


def _name(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'Invalid {name}')
    return value


def _interval(event, recording):
    for key in ('start_sample', 'end_sample', 'sample_rate'):
        integer(event.get(key), key, 1 if key == 'sample_rate' else 0)
    if event['sample_rate'] != recording['sample_rate']:
        raise ValueError('Event sample rate does not match recording')
    if not 0 <= event['start_sample'] < event['end_sample'] <= recording['sample_frames']:
        raise ValueError('Event bounds outside decoded audio; evaluation never silently clamps')


def validate_manifest(manifest):
    """Return a recording lookup after rejecting unknown truth and split leakage."""
    if not isinstance(manifest, dict) or manifest.get('schema_version') != '1.0':
        raise ValueError('Unsupported reference manifest schema')
    recordings = manifest.get('recordings')
    if not isinstance(recordings, list) or not recordings:
        raise ValueError('A nonempty recording manifest is required')
    lookup, group_splits, hash_splits = {}, {}, {}
    for recording in recordings:
        if not isinstance(recording, dict):
            raise ValueError('Invalid recording')
        rid = _name(recording.get('recording_id'), 'recording ID')
        if rid in lookup:
            raise ValueError('Duplicate recording ID')
        split = _name(recording.get('split'), 'split')
        groups = recording.get('source_group_ids')
        if not isinstance(groups, list) or not groups:
            raise ValueError('Source grouping is required before evaluation')
        if any(not isinstance(group, str) or not group.strip() for group in groups):
            raise ValueError('Invalid source group ID')
        if len(groups) != len(set(groups)):
            raise ValueError('Duplicate source group ID')
        for group in groups:
            if group in group_splits and group_splits[group] != split:
                raise ValueError('Source group leaks across splits')
            group_splits[group] = split
        digest = recording.get('source_sha256')
        if digest is not None:
            if not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
                raise ValueError('Invalid source SHA-256')
            if digest in hash_splits and hash_splits[digest] != split:
                raise ValueError('Identical recording content leaks across splits')
            hash_splits[digest] = split
        if recording.get('coverage_label_source') not in TRUSTED_LABEL_SOURCES:
            raise ValueError('Category coverage requires a trusted strong annotation source')
        integer(recording.get('sample_rate'), 'recording sample rate', 1)
        integer(recording.get('sample_frames'), 'recording sample frames')
        coverage = recording.get('category_coverage')
        if not isinstance(coverage, dict) or not coverage:
            raise ValueError('Explicit complete/unlabeled category coverage is required')
        for category, status in coverage.items():
            _name(category, 'category')
            if status not in ('complete', 'unlabeled'):
                raise ValueError('Unsupported category coverage')
        events = recording.get('events')
        if not isinstance(events, list):
            raise ValueError('Reference events must be explicit, including empty negatives')
        ids, geometry = set(), set()
        for event in events:
            if not isinstance(event, dict):
                raise ValueError('Invalid reference event')
            eid = _name(event.get('event_id'), 'reference event ID')
            if eid in ids:
                raise ValueError('Duplicate reference event ID')
            ids.add(eid)
            if event.get('recording_id', rid) != rid:
                raise ValueError('Reference event belongs to another recording')
            category = _name(event.get('category'), 'reference category')
            if coverage.get(category) != 'complete':
                raise ValueError('Reference event lacks complete trusted category coverage')
            if event.get('label_source') not in TRUSTED_LABEL_SOURCES:
                raise ValueError('Reference event is not a trusted strong annotation')
            _interval(event, recording)
            key = (category, event['start_sample'], event['end_sample'])
            if key in geometry:
                raise ValueError('Duplicate reference annotation geometry')
            geometry.add(key)
        lookup[rid] = recording
    return lookup


def _validate_predictions(predictions, recordings, split):
    if not isinstance(predictions, list):
        raise ValueError('Predictions must be an explicit event list, not missing/null')
    result, ids = [], set()
    for event in predictions:
        if not isinstance(event, dict):
            raise ValueError('Invalid prediction')
        rid = _name(event.get('recording_id'), 'prediction recording ID')
        if rid not in recordings or recordings[rid]['split'] != split:
            raise ValueError('Prediction recording is absent from the selected evaluation split')
        eid = _name(event.get('event_id'), 'prediction event ID')
        if (rid, eid) in ids:
            raise ValueError('Duplicate prediction event ID')
        ids.add((rid, eid))
        category = event.get('category', event.get('proposal_category'))
        _name(category, 'prediction category')
        if 'category' in event and 'proposal_category' in event and event['category'] != event['proposal_category']:
            raise ValueError('Ambiguous prediction category')
        if category not in recordings[rid]['category_coverage']:
            raise ValueError('Prediction category requires explicit complete/unlabeled coverage')
        _interval(event, recordings[rid])
        result.append({**event, 'category': category})
    return result


def maximum_matching(adjacency, right_count):
    """Deterministic maximum-cardinality matching, iterative augmenting paths.

    Returns (left_index, right_index) pairs. This makes no minimum-error claim
    when several maximum matchings exist; errors describe the selected matching.
    """
    integer(right_count, 'right count')
    for neighbors in adjacency:
        if len(neighbors) != len(set(neighbors)):
            raise ValueError('Duplicate matching edge')
        for right in neighbors:
            integer(right, 'matching index')
            if right >= right_count:
                raise ValueError('Matching index outside graph')
    left_match, right_match = {}, {}
    for root in range(len(adjacency)):
        # Search alternating unmatched/matched edges without recursion depth limits.
        queue = deque([root])
        seen_left = {root}
        previous_right = {}
        free_right = None
        while queue and free_right is None:
            left = queue.popleft()
            for right in adjacency[left]:
                if right in previous_right:
                    continue
                previous_right[right] = left
                if right not in right_match:
                    free_right = right
                    break
                successor = right_match[right]
                if successor not in seen_left:
                    seen_left.add(successor)
                    queue.append(successor)
        if free_right is None:
            continue
        right = free_right
        while True:
            left = previous_right[right]
            old_right = left_match.get(left)
            left_match[left], right_match[right] = right, left
            if old_right is None:
                break
            right = old_right
    return sorted(left_match.items())


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _summary(values):
    if not values:
        return {'count': 0, 'mean_absolute_seconds': None, 'mean_signed_seconds': None,
                'max_absolute_seconds': None}
    return {'count': len(values), 'mean_absolute_seconds': float(sum(abs(v) for v in values) / len(values)),
            'mean_signed_seconds': float(sum(values) / len(values)),
            'max_absolute_seconds': float(max(abs(v) for v in values))}


def evaluate_events(manifest, predictions, *, split='test', onset_tolerance_seconds='0.2',
                    offset_tolerance_seconds='0.2', minimum_iou=None):
    """Evaluate explicit strong references; undefined metrics are represented by null."""
    recordings = validate_manifest(manifest)
    _name(split, 'selected split')
    selected = {key: value for key, value in recordings.items() if value['split'] == split}
    if not selected:
        raise ValueError('Selected split has no recordings')
    if type(onset_tolerance_seconds) is bool or type(offset_tolerance_seconds) is bool or type(minimum_iou) is bool:
        raise ValueError('Boolean values are not evaluation criteria')
    onset_collar, offset_collar = seconds(onset_tolerance_seconds), seconds(offset_tolerance_seconds)
    if onset_collar < 0 or offset_collar < 0:
        raise ValueError('Boundary collars must be nonnegative finite seconds')
    iou_threshold = None if minimum_iou is None else seconds(minimum_iou)
    if iou_threshold is not None and not 0 <= iou_threshold <= 1:
        raise ValueError('IoU threshold must be in [0, 1]')
    predicted = _validate_predictions(predictions, recordings, split)
    grouped_refs, grouped_preds = defaultdict(list), defaultdict(list)
    for rid, recording in selected.items():
        for reference in recording['events']:
            grouped_refs[(rid, reference['category'])].append(reference)
    ignored = []
    for prediction in predicted:
        key = (prediction['recording_id'], prediction['category'])
        if selected[key[0]]['category_coverage'][key[1]] == 'unlabeled':
            ignored.append({'recording_id': key[0], 'event_id': prediction['event_id'],
                            'category': key[1], 'reason': 'unlabeled_category'})
        else:
            grouped_preds[key].append(prediction)
    keys = sorted((rid, category) for rid, rec in selected.items()
                  for category, status in rec['category_coverage'].items() if status == 'complete')
    if not keys:
        raise ValueError('Selected split has no complete category coverage')
    counts = {'true_positive': 0, 'false_positive': 0, 'false_negative': 0}
    by_category, matches, misses, false_alarms = {}, [], [], []
    onset_errors, offset_errors = [], []
    for rid, category in keys:
        refs = sorted(grouped_refs[(rid, category)], key=lambda e: (e['start_sample'], e['end_sample'], e['event_id']))
        preds = sorted(grouped_preds[(rid, category)], key=lambda e: (e['start_sample'], e['end_sample'], e['event_id']))
        rate = selected[rid]['sample_rate']
        adjacency = []
        for pred in preds:
            neighbors = []
            for i, ref in enumerate(refs):
                onset = Fraction(pred['start_sample'] - ref['start_sample'], rate)
                offset = Fraction(pred['end_sample'] - ref['end_sample'], rate)
                intersection = max(0, min(pred['end_sample'], ref['end_sample']) - max(pred['start_sample'], ref['start_sample']))
                union = max(pred['end_sample'], ref['end_sample']) - min(pred['start_sample'], ref['start_sample'])
                iou = Fraction(intersection, union)
                if (abs(onset) <= onset_collar and abs(offset) <= offset_collar
                        and (iou_threshold is None or iou >= iou_threshold)):
                    neighbors.append(i)
            adjacency.append(neighbors)
        pairs = maximum_matching(adjacency, len(refs))
        matched_pred = {p for p, _ in pairs}
        matched_ref = {r for _, r in pairs}
        values = {'true_positive': len(pairs), 'false_positive': len(preds)-len(pairs),
                  'false_negative': len(refs)-len(pairs)}
        category_counts = by_category.setdefault(category, {key: 0 for key in counts})
        for key, value in values.items():
            counts[key] += value
            category_counts[key] += value
        for p, r in pairs:
            pred, ref = preds[p], refs[r]
            onset = Fraction(pred['start_sample'] - ref['start_sample'], rate)
            offset = Fraction(pred['end_sample'] - ref['end_sample'], rate)
            onset_errors.append(onset)
            offset_errors.append(offset)
            matches.append({'recording_id': rid, 'category': category,
                            'prediction_event_id': pred['event_id'], 'reference_event_id': ref['event_id'],
                            'onset_error_seconds': float(onset), 'offset_error_seconds': float(offset)})
        misses.extend({'recording_id': rid, 'category': category, 'event_id': ref['event_id']}
                      for i, ref in enumerate(refs) if i not in matched_ref)
        false_alarms.extend({'recording_id': rid, 'category': category, 'event_id': pred['event_id']}
                            for i, pred in enumerate(preds) if i not in matched_pred)
    for values in [counts, *by_category.values()]:
        tp, fp, fn = (values[key] for key in ('true_positive', 'false_positive', 'false_negative'))
        values.update(precision=_ratio(tp, tp+fp), recall=_ratio(tp, tp+fn), f1=_ratio(2*tp, 2*tp+fp+fn))
    return {'schema_version': '1.0', 'split': split,
            'recordings': len(selected), 'evaluated_recording_category_pairs': len(keys),
            'known_negative_recording_category_pairs': sum(not grouped_refs[key] for key in keys),
            'reference_events': sum(len(grouped_refs[key]) for key in keys),
            'evaluated_predictions': sum(len(grouped_preds[key]) for key in keys),
            'ignored_unlabeled_predictions': ignored,
            'criteria': {'onset_tolerance_seconds': str(onset_collar),
                         'offset_tolerance_seconds': str(offset_collar),
                         'minimum_iou': str(iou_threshold) if iou_threshold is not None else None,
                         'matching': 'deterministic_maximum_cardinality',
                         'boundary_error_population': 'collar_matched_events_only'},
            'micro': counts, 'by_category': by_category,
            'onset_error': _summary(onset_errors), 'offset_error': _summary(offset_errors),
            'matches': matches, 'misses': misses, 'false_alarms': false_alarms,
            'limitations': ['Strong interval labels do not identify individual animals.',
                            'Matched-event boundary errors exclude missed events.',
                            'No minimum-error tie-breaking or calibrated probability is claimed.']}
