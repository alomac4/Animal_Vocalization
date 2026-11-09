"""Validate human annotation manifests; never promotes labels or splits data.

Source identities are manually assigned annotation IDs, never detector/profile IDs.
A valid manifest is structurally usable, not proof that a reviewer is correct.
"""
import math
import re
from .contracts import integer


def _text(value, field):
    if not isinstance(value, str) or not value.strip() or len(value) > 256:
        raise ValueError(f'Invalid {field}')
    return value


def _keys(row, required, optional=()):
    if not isinstance(row, dict) or set(row) - set(required) - set(optional) or set(required) - set(row):
        raise ValueError('Missing or unsupported annotation fields')


def validate_annotations(document):
    """Validate explicit source/session/household splits and original-sample reviews.

    No paths, model predictions or pseudo-label provenance are accepted. Exact
    hashes and declared duplicate groups are checked; perceptual duplicate search
    is NOT performed. Known-pet protocols may share individuals across splits.
    """
    _keys(document, ('schema_version', 'protocol', 'recordings', 'reviews'))
    if document['schema_version'] != '1.0' or document['protocol'] not in ('unseen_individual', 'known_pet'):
        raise ValueError('Unsupported annotation protocol')
    recordings, reviews = document['recordings'], document['reviews']
    if not isinstance(recordings, list) or not 1 <= len(recordings) <= 10000:
        raise ValueError('Recording budget exceeded')
    if not isinstance(reviews, list) or len(reviews) > 100000:
        raise ValueError('Review budget exceeded')
    registry, groups = {}, {}
    for row in recordings:
        _keys(row, ('recording_id', 'source_sha256', 'session_id', 'household_id',
                    'duplicate_group_id', 'split', 'sample_rate', 'sample_frames'))
        rid = _text(row['recording_id'], 'recording ID')
        if rid in registry or row['split'] not in ('train', 'validation', 'test'):
            raise ValueError('Duplicate recording or invalid split')
        if not isinstance(row['source_sha256'], str) or not re.fullmatch('[0-9a-f]{64}', row['source_sha256']):
            raise ValueError('Invalid source hash')
        integer(row['sample_rate'], 'original sample rate', 1)
        integer(row['sample_frames'], 'original sample frames', 1)
        for field in ('source_sha256', 'session_id', 'household_id', 'duplicate_group_id'):
            key = field, _text(row[field], field)
            if (key in groups and groups[key] != row['split']
                    and not (field == 'household_id' and document['protocol'] == 'known_pet')):
                raise ValueError('Source/session/household/duplicate leakage across splits')
            groups[key] = row['split']
        registry[rid] = row
    paired, individuals = {}, {}
    for row in reviews:
        _keys(row, ('recording_id', 'event_id', 'reviewer_id', 'label_source',
                    'start_sample', 'end_sample', 'category', 'call_type',
                    'source_status', 'vocalizer_ids', 'visibility', 'occluded', 'confidence'))
        rid = row['recording_id']
        if not isinstance(rid, str) or rid not in registry:
            raise ValueError('Unknown recording')
        rec = registry[rid]
        event = _text(row['event_id'], 'event ID')
        reviewer = _text(row['reviewer_id'], 'reviewer ID')
        if row['label_source'] != 'human_verified':
            raise ValueError('Predictions and pseudo-labels are not annotation truth')
        integer(row['start_sample'], 'start sample')
        integer(row['end_sample'], 'end sample', 1)
        if not row['start_sample'] < row['end_sample'] <= rec['sample_frames']:
            raise ValueError('Annotation outside original audio sample bounds')
        _text(row['category'], 'category')
        _text(row['call_type'], 'call type')
        if row['source_status'] not in ('resolved', 'unresolvable', 'negative'):
            raise ValueError('Invalid source resolution')
        ids = row['vocalizer_ids']
        if not isinstance(ids, list) or len(ids) > 32:
            raise ValueError('Invalid vocalizer list')
        for identity in ids:
            _text(identity, 'manual animal ID')
        if len(set(ids)) != len(ids) or bool(ids) != (row['source_status'] == 'resolved'):
            raise ValueError('Resolved sources require distinct manual IDs; unknowns remain empty')
        if row['visibility'] not in ('visible', 'off_screen', 'mixed', 'unknown') or type(row['occluded']) is not bool:
            raise ValueError('Invalid visibility/occlusion annotation')
        confidence = row['confidence']
        if type(confidence) not in (int, float) or not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError('Invalid reviewer confidence')
        if row['source_status'] == 'negative' and (row['category'] != 'none' or row['call_type'] != 'none'):
            raise ValueError('Negative intervals cannot declare animal calls')
        if row['source_status'] != 'negative' and row['category'] == 'none':
            raise ValueError('Animal events require a category or unknown')
        for identity in ids:
            key = rec['household_id'], identity
            if document['protocol'] == 'unseen_individual' and key in individuals and individuals[key] != rec['split']:
                raise ValueError('Individual leaks into unseen-individual split')
            individuals[key] = rec['split']
        pair = paired.setdefault((rid, event), {})
        if reviewer in pair or len(pair) >= 8:
            raise ValueError('Duplicate reviewer or per-event reviewer budget exceeded')
        pair[reviewer] = row
    comparisons = []
    for (rid, event), pair in sorted(paired.items()):
        rows = sorted(pair.items())
        for i, (reviewer, left) in enumerate(rows):
            for other, right in rows[i + 1:]:
                rate = registry[rid]['sample_rate']
                comparisons.append({'recording_id': rid, 'event_id': event,
                    'reviewer_ids': [reviewer, other],
                    'onset_difference_seconds': abs(left['start_sample'] - right['start_sample']) / rate,
                    'offset_difference_seconds': abs(left['end_sample'] - right['end_sample']) / rate,
                    'category_agrees': left['category'] == right['category'],
                    'call_type_agrees': left['call_type'] == right['call_type'],
                    'source_status_agrees': left['source_status'] == right['source_status'],
                    'vocalizer_set_agrees': set(left['vocalizer_ids']) == set(right['vocalizer_ids']),
                    'visibility_agrees': left['visibility'] == right['visibility']})
    return {'schema_version': '1.0', 'recordings': len(registry), 'reviews': len(reviews),
            'events': len(paired), 'paired_review_comparisons': comparisons,
            'perceptual_duplicates_checked': False, 'trusted_enrollment_enabled': False,
            'validation_scope': 'structure_and_declared_groups_only'}
