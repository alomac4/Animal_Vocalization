"""Bounded validation-only native-grid postprocessor search, never test fitting.

This does not learn sample-accurate onsets or calibrated probabilities. It selects
one shared category threshold and global onset/offset corrections on the fixed
45-candidate grid declared below. No extra candidate may be added after inspecting
held-out results. A frozen artifact binds the model config, actual class map,
category machine IDs and validation source groups before later inference.
"""
import hashlib
import itertools
import json
import math

from .contracts import AudioClock, seconds, validate_events, Event, integer
from .evaluation import evaluate_events, validate_manifest
from .events import propose


THRESHOLDS = ('0.1', '0.2', '0.3', '0.5', '0.7')
CORRECTIONS_SECONDS = ('-0.32', '0', '0.32')


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def _model_fingerprint(config):
    if not isinstance(config, dict) or config.get('model') != 'panns_sed':
        raise ValueError('This bounded postprocessor is restricted to the native PANNs SED baseline')
    if (seconds(config.get('window_seconds')) != seconds('.32')
            or seconds(config.get('hop_seconds')) != seconds('.32')):
        raise ValueError('Expected the declared 320 ms native grid, not interpolated feature frames')
    if config.get('model_rate') != 32000 or type(config.get('model_rate')) is not int:
        raise ValueError('Native PANNs SED preprocessing requires 32 kHz')
    if (not isinstance(config.get('checkpoint_sha256'), str) or len(config['checkpoint_sha256']) != 64
            or any(c not in '0123456789abcdef' for c in config['checkpoint_sha256'])):
        raise ValueError('Expected a hash-pinned model checkpoint')
    # Paths and downstream decisions may change; actual model and preprocessing may not.
    excluded = {'checkpoint', 'proposal_thresholds', 'category_mids', 'audio_to_video_offset_seconds', 'top_k'}
    return canonical_hash({key: value for key, value in config.items() if key not in excluded})


def _source_sets(recordings):
    groups = {group for rec in recordings for group in rec['source_group_ids']}
    digests = {rec['source_sha256'] for rec in recordings if rec.get('source_sha256')}
    ids = {rec['recording_id'] for rec in recordings}
    return groups, digests, ids


def validate_disjoint(validation_manifest, audit_manifest):
    """Audit source groups, recording IDs and available exact-media hashes."""
    validation = validate_manifest(validation_manifest)
    if any(rec['split'] != 'validation' for rec in validation.values()):
        raise ValueError('Tuning references must contain validation recordings only')
    if audit_manifest is None:
        return
    audit = validate_manifest(audit_manifest)
    groups, digests, ids = _source_sets(validation.values())
    other_groups, other_digests, other_ids = _source_sets(audit.values())
    if groups & other_groups or digests & other_digests or ids & other_ids:
        raise ValueError('Validation and audited holdout share sources or recording content')


def _parameter_id(model_hash, classes_hash, categories_hash, selected):
    return 'refine_' + canonical_hash({'model': model_hash, 'classes': classes_hash,
                                       'categories': categories_hash, 'selected': selected})[:24]


def _correct_events(recording, events, selected, postprocessor_id, seen_source=False):
    rate, count = recording['sample_rate'], recording['sample_frames']
    onset_shift = seconds(selected['onset_correction_seconds']) * rate
    offset_shift = seconds(selected['offset_correction_seconds']) * rate
    output, discarded = [], 0
    for coarse in events:
        start = max(0, min(count, math.floor(coarse['start_sample'] + onset_shift)))
        end = max(0, min(count, math.ceil(coarse['end_sample'] + offset_shift)))
        if start >= end:
            discarded += 1
            continue
        key = canonical_hash({'coarse_event_id': coarse['event_id'], 'postprocessor_id': postprocessor_id})
        event = {**coarse, 'event_id': 'evt_' + key[:24],
                 'coarse_event_id': coarse['event_id'],
                 'coarse_start_sample': coarse['start_sample'], 'coarse_end_sample': coarse['end_sample'],
                 'start_sample': start, 'end_sample': end,
                 'postprocessor_id': postprocessor_id,
                 'boundary_status': 'validation_tuned_native_grid',
                 'boundary_correction_seconds': {'onset': selected['onset_correction_seconds'],
                                                 'offset': selected['offset_correction_seconds']},
                 'native_score_grid_seconds': '.32',
                 'postprocessor_validation_source_seen': seen_source,
                 'label_source': 'direct_inference',
                 'original_video_frame_indices': None,
                 'original_video_frame_start': None, 'original_video_frame_end_exclusive': None,
                 'video_alignment_status': 'unverified'}
        output.append(event)
    fields = Event.__dataclass_fields__
    clock = AudioClock(rate, count, recording.get('channels', 1))
    validate_events([Event(**{key: event[key] for key in fields}) for event in output], recording['recording_id'], clock)
    return output, discarded


def _validate_native_windows(recording, windows):
    if not isinstance(windows, list) or (recording['sample_frames'] and not windows):
        raise ValueError('Nonempty audio requires explicit native model windows')
    stride = seconds('.32')
    duration = seconds(recording['sample_frames']) / recording['sample_rate']
    tolerance = max(seconds(1) / recording['sample_rate'], seconds(1) / 32000)
    for i, window in enumerate(windows):
        if not isinstance(window, dict) or seconds(window.get('start_seconds')) != i * stride:
            raise ValueError('Expected native 320 ms bin starts, not interpolated feature frames')
        end = seconds(window.get('end_seconds'))
        if end <= i * stride:
            raise ValueError('Invalid native bin bounds')
        if i < len(windows)-1 and end != (i+1)*stride:
            raise ValueError('Native interior bins must use the declared 320 ms stride')
        padding = window.get('right_padding_model_samples', 0)
        integer(padding, 'native window padding')
        if i * stride >= duration:
            raise ValueError('Native score bin starts after decoded audio')
        if i < len(windows)-1 and padding:
            raise ValueError('Only the final native bin may include model tail padding')
        if padding and (duration >= 1 or end > 1 or seconds(padding) / 32000 >= end - i * stride):
            raise ValueError('Invalid short-audio native padding')
        if i == len(windows)-1 and abs(end - seconds(padding) / 32000 - duration) > tolerance:
            raise ValueError('Final native bin must preserve the decoded audio tail')
        if 'native_segment_index' in window and window['native_segment_index'] != i:
            raise ValueError('Native segment index differs from score bin')
        if 'native_stride_model_samples' in window and window['native_stride_model_samples'] != 10240:
            raise ValueError('Native stride metadata differs from model preprocessing')


def _coarse(recording, windows, classes, category_mids, threshold):
    _validate_native_windows(recording, windows)
    return propose(recording['recording_id'],
                   AudioClock(recording['sample_rate'], recording['sample_frames'], recording.get('channels', 1)),
                   windows, classes, category_mids,
                   {name: float(threshold) for name in category_mids})


def tune_refinement(validation_manifest, windows_by_recording, classes, category_mids,
                    model_provenance, *, audit_manifest=None):
    """Select among the predeclared 45 candidates using validation micro-F1 only.

    Ranking is micro-F1, precision, fewer false alarms, smallest absolute total
    time correction, then higher threshold and canonical candidate ordering.
    A 200 ms onset/offset collar is fixed before searching. Candidate/model grids
    and test labels are not accepted as tunable inputs.
    """
    validate_disjoint(validation_manifest, audit_manifest)
    recordings = validate_manifest(validation_manifest)
    if not isinstance(windows_by_recording, dict) or set(windows_by_recording) != set(recordings):
        raise ValueError('Every validation recording needs explicit precomputed windows')
    if not isinstance(category_mids, dict) or not category_mids:
        raise ValueError('Explicit category machine IDs are required')
    if any(rec['category_coverage'].get(category) != 'complete'
           for rec in recordings.values() for category in category_mids):
        raise ValueError('Tuned categories require complete validation coverage')
    if not any(event['category'] in category_mids for rec in recordings.values() for event in rec['events']):
        raise ValueError('Validation must contain positive strong references for the tuning objective')
    if any(not isinstance(windows_by_recording[rid], list) or (rec['sample_frames'] and not windows_by_recording[rid])
           for rid, rec in recordings.items()):
        raise ValueError('Nonempty audio requires explicit model windows; missing output is not silence')
    model_hash = _model_fingerprint(model_provenance)
    classes_hash, categories_hash = canonical_hash(classes), canonical_hash(category_mids)
    candidates, best_rank, best_selected, best_report = [], None, None, None
    # Threshold-dependent model/category aggregation is cached; corrections do not
    # recompute class scores or load a model.
    for threshold in THRESHOLDS:
        coarse = {rid: _coarse(rec, windows_by_recording[rid], classes, category_mids, threshold)
                  for rid, rec in recordings.items()}
        for onset, offset in itertools.product(CORRECTIONS_SECONDS, repeat=2):
            selected = {'thresholds': {name: threshold for name in category_mids},
                        'onset_correction_seconds': onset, 'offset_correction_seconds': offset}
            identifier = _parameter_id(model_hash, classes_hash, categories_hash, selected)
            predictions, discarded = [], 0
            for rid, recording in recordings.items():
                events, count = _correct_events(recording, coarse[rid], selected, identifier, True)
                predictions.extend(events)
                discarded += count
            report = evaluate_events(validation_manifest, predictions, split='validation',
                                     onset_tolerance_seconds='.2', offset_tolerance_seconds='.2')
            metrics = report['micro']
            correction = abs(seconds(onset)) + abs(seconds(offset))
            rank = (metrics['f1'] if metrics['f1'] is not None else -1,
                    metrics['precision'] if metrics['precision'] is not None else 0,
                    -metrics['false_positive'], -correction, seconds(threshold))
            candidates.append({'selected': selected, 'micro': metrics,
                               'discarded_invalid_after_correction': discarded})
            if best_rank is None or rank > best_rank:
                best_rank, best_selected, best_report = rank, selected, report
    groups, digests, ids = _source_sets(recordings.values())
    output = {'schema_version': '1.0', 'kind': 'validation_frozen_boundary_postprocessor',
              'validation_manifest_sha256': canonical_hash(validation_manifest),
              'validation_recording_ids': sorted(ids), 'validation_source_group_ids': sorted(groups),
              'validation_source_sha256': sorted(digests),
              'audit_manifest_sha256': canonical_hash(audit_manifest) if audit_manifest is not None else None,
              'model_fingerprint_sha256': model_hash, 'class_map_sha256': classes_hash,
              'category_mids_sha256': categories_hash, 'category_mids': category_mids,
              'native_score_grid_seconds': '.32', 'selected': best_selected,
              'postprocessor_id': _parameter_id(model_hash, classes_hash, categories_hash, best_selected),
              'search': {'thresholds': list(THRESHOLDS), 'onset_corrections_seconds': list(CORRECTIONS_SECONDS),
                         'offset_corrections_seconds': list(CORRECTIONS_SECONDS), 'candidate_count': len(candidates),
                         'objective': 'validation_micro_f1',
                         'tie_break': 'precision,fewer_false_alarms,smallest_total_correction,higher_threshold,grid_order'},
              'validation_report': best_report, 'candidates': candidates,
              'boundary_precision_status': 'native_grid_only_not_sample_accurate',
              'calibration_status': 'uncalibrated',
              'limitations': ['Validation optimization is not independent held-out performance.',
                              'Global corrections cannot recover events absent from the model.',
                              '320 ms grid spacing does not imply 10 ms or sample-accurate onset evidence.']}
    return output


def apply_refinement(recording, windows, classes, category_mids, frozen_config,
                     model_provenance, *, holdout=False):
    """Apply frozen decisions without labels; holdout mode rejects validation sources.

    Inference on previously seen validation sources is allowed unless holdout=True;
    every event explicitly records that source membership. No source labels or
    reference intervals are read to produce predictions.
    """
    frozen = frozen_config
    if not isinstance(frozen, dict) or frozen.get('schema_version') != '1.0' or frozen.get('kind') != 'validation_frozen_boundary_postprocessor':
        raise ValueError('Invalid frozen postprocessor schema')
    if (_model_fingerprint(model_provenance) != frozen.get('model_fingerprint_sha256')
            or canonical_hash(classes) != frozen.get('class_map_sha256')
            or canonical_hash(category_mids) != frozen.get('category_mids_sha256')):
        raise ValueError('Frozen postprocessor model/class/category provenance mismatch')
    selected = frozen.get('selected')
    if not isinstance(selected, dict) or set(selected.get('thresholds', {})) != set(category_mids):
        raise ValueError('Invalid frozen threshold categories')
    if (any(value not in THRESHOLDS for value in selected['thresholds'].values())
            or len(set(selected['thresholds'].values())) != 1
            or selected.get('onset_correction_seconds') not in CORRECTIONS_SECONDS
            or selected.get('offset_correction_seconds') not in CORRECTIONS_SECONDS):
        raise ValueError('Frozen parameters are outside the predeclared search grid')
    expected_id = _parameter_id(frozen['model_fingerprint_sha256'], frozen['class_map_sha256'],
                              frozen['category_mids_sha256'], selected)
    if frozen.get('postprocessor_id') != expected_id:
        raise ValueError('Frozen postprocessor parameter ID mismatch')
    seen = (bool(set(recording.get('source_group_ids', ())) & set(frozen['validation_source_group_ids']))
            or recording.get('source_sha256') in frozen['validation_source_sha256']
            or recording['recording_id'] in frozen['validation_recording_ids'])
    if holdout and seen:
        raise ValueError('Requested holdout shares a source with postprocessor validation')
    threshold = next(iter(selected['thresholds'].values()))
    coarse = _coarse(recording, windows, classes, category_mids, threshold)
    output, _ = _correct_events(recording, coarse, selected, expected_id, seen)
    return output
