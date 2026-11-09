"""Original-frame visual identity evaluation using scoped official TrackEval code.

References: {schema_version:'1.0', recordings:[{recording_id, split,
source_group_ids:[...], source_sha256?:..., original_video_frame_count,width,height,
annotated_categories:['dog'], nominal_fps?:null,
frames:[{original_video_frame_index:0,annotation_status:'complete'|'unlabeled',
label_source:'human_verified'|'dataset_identity', observations:[{
ground_truth_identity_id:'animal_a',category:'dog',box_xyxy:[x1,y1,x2,y2]}]}]}]}.
Every original frame, including empty/unlabeled frames, must be explicit in order.
Unlabeled frames must contain no reference observations; they are not negatives.

Predictions: {schema_version:'1.0',run_id:'run_a',identity_space:'tracklet_id'|
'visual_identity_id',recordings:[{recording_id,frames:[{
original_video_frame_index:0,observations:[{tracklet_id:'track_a',
visual_identity_id:null,category:'dog',box_xyxy:[x1,y1,x2,y2]}]}]}]}.
All original frames are required even when empty. ID strings are scoped per
recording. Missing visual identity is scored as a distinct evaluator-local token
for each observation (never a persistent animal/profile ID), so unresolved
observations retain detection errors without invented long-term association.

HOTA's official 19 IoU thresholds and aggregation are unchanged. IDF1 uses its
configured IoU threshold. Scores use unit fractions [0,1], not percentages.
"""
import hashlib
import math
from pathlib import Path

from .contracts import integer


TRACKEVAL_REVISION = '12c8791b303e0a0b50f753af204249e622d0281a'
TRUSTED_ID_LABELS = frozenset(('human_verified', 'dataset_identity'))
MAX_RECORDINGS = 128
MAX_FRAMES_PER_RECORDING = 100000
MAX_OBSERVATIONS_PER_FRAME = 128
MAX_IDENTITIES_PER_RECORDING = 512
MAX_SIMILARITY_ELEMENTS = 5000000


def _name(value, description):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'Invalid {description}')
    return value


def _box(value, width, height):
    if (not isinstance(value, (list, tuple)) or len(value) != 4
            or any(type(x) not in (int, float) or not math.isfinite(x) for x in value)):
        raise ValueError('Expected four finite original-pixel box coordinates')
    x1, y1, x2, y2 = value
    if not 0 <= x1 < x2 <= width or not 0 <= y1 < y2 <= height:
        raise ValueError('Box outside original frame bounds; evaluation does not silently clip')
    return tuple(float(x) for x in value)


def _frames(value, expected_count):
    if not isinstance(value, list) or len(value) != expected_count:
        raise ValueError('Every original frame must be explicit, including empty frames')
    for index, frame in enumerate(value):
        if not isinstance(frame, dict) or type(frame.get('original_video_frame_index')) is not int or frame['original_video_frame_index'] != index:
            raise ValueError('Expected sequential zero-based original frame indices')
        observations = frame.get('observations')
        if not isinstance(observations, list) or len(observations) > MAX_OBSERVATIONS_PER_FRAME:
            raise ValueError('Explicit bounded frame observations are required')
    return value


def validate_visual_references(manifest):
    if not isinstance(manifest, dict) or manifest.get('schema_version') != '1.0':
        raise ValueError('Unsupported visual reference schema')
    recordings = manifest.get('recordings')
    if not isinstance(recordings, list) or not 0 < len(recordings) <= MAX_RECORDINGS:
        raise ValueError('Expected bounded nonempty recording metadata')
    lookup, group_splits, hash_splits = {}, {}, {}
    for record in recordings:
        if not isinstance(record, dict):
            raise ValueError('Invalid visual recording metadata')
        rid = _name(record.get('recording_id'), 'recording ID')
        if rid in lookup:
            raise ValueError('Duplicate visual recording ID')
        split = _name(record.get('split'), 'split')
        groups = record.get('source_group_ids')
        if (not isinstance(groups, list) or not groups
                or any(not isinstance(group, str) or not group.strip() for group in groups)
                or len(set(groups)) != len(groups)):
            raise ValueError('Explicit distinct source groups are required')
        for group in groups:
            if group in group_splits and group_splits[group] != split:
                raise ValueError('Visual source group leaks across splits')
            group_splits[group] = split
        digest = record.get('source_sha256')
        if digest is not None:
            if not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
                raise ValueError('Invalid visual source hash')
            if digest in hash_splits and hash_splits[digest] != split:
                raise ValueError('Identical visual content leaks across splits')
            hash_splits[digest] = split
        for key in ('width', 'height'):
            integer(record.get(key), 'original '+key, 1)
        count = record.get('original_video_frame_count')
        integer(count, 'original frame count')
        if count > MAX_FRAMES_PER_RECORDING:
            raise ValueError('Original frame count exceeds evaluation budget')
        fps = record.get('nominal_fps')
        if fps is not None and (type(fps) not in (int, float) or not math.isfinite(fps) or fps <= 0):
            raise ValueError('Known nominal FPS must be positive; unknown is null')
        categories = record.get('annotated_categories')
        if (not isinstance(categories, list) or not categories
                or any(not isinstance(c, str) or not c.strip() for c in categories)
                or len(set(categories)) != len(categories)):
            raise ValueError('Annotated visual category scope must be explicit')
        identity_categories = {}
        for frame in _frames(record.get('frames'), count):
            status = frame.get('annotation_status')
            if status not in ('complete', 'unlabeled'):
                raise ValueError('Frame coverage must be complete or unlabeled')
            if status == 'unlabeled':
                if frame['observations']:
                    raise ValueError('Unlabeled frame cannot contain evaluation truth')
                continue
            if frame.get('label_source') not in TRUSTED_ID_LABELS:
                raise ValueError('Complete frame coverage requires trusted identity annotations')
            ids = set()
            for observation in frame['observations']:
                if not isinstance(observation, dict):
                    raise ValueError('Invalid visual reference observation')
                identity = _name(observation.get('ground_truth_identity_id'), 'ground-truth identity ID')
                if identity in ids:
                    raise ValueError('Ground-truth animal appears twice in the same frame')
                ids.add(identity)
                category = _name(observation.get('category'), 'ground-truth category')
                if category not in categories:
                    raise ValueError('Reference category lies outside annotated scope')
                if observation.get('label_source', frame['label_source']) not in TRUSTED_ID_LABELS:
                    raise ValueError('Pseudo labels/breed votes are not identity ground truth')
                if identity in identity_categories and identity_categories[identity] != category:
                    raise ValueError('One ground-truth identity cannot change category')
                identity_categories[identity] = category
                _box(observation.get('box_xyxy'), record['width'], record['height'])
        if len(identity_categories) > MAX_IDENTITIES_PER_RECORDING:
            raise ValueError('Reference identity matrix exceeds evaluation budget')
        lookup[rid] = record
    return lookup


def _prediction_records(manifest, references, split, identity_space):
    if (not isinstance(manifest, dict) or manifest.get('schema_version') != '1.0'
            or manifest.get('identity_space') != identity_space):
        raise ValueError('Prediction identity namespace must be explicitly declared')
    _name(manifest.get('run_id'), 'prediction run ID')
    selected = {rid: rec for rid, rec in references.items() if rec['split'] == split}
    records = manifest.get('recordings')
    if not isinstance(records, list) or len(records) != len(selected):
        raise ValueError('Every selected recording requires explicit prediction frames')
    lookup = {}
    for record in records:
        if not isinstance(record, dict):
            raise ValueError('Invalid prediction recording')
        rid = record.get('recording_id')
        if rid not in selected or rid in lookup:
            raise ValueError('Prediction recording absent, wrong split or duplicated')
        expected = selected[rid]
        identities, identity_categories = set(), {}
        for frame in _frames(record.get('frames'), expected['original_video_frame_count']):
            tracks, visuals = set(), set()
            for observation in frame['observations']:
                if not isinstance(observation, dict):
                    raise ValueError('Invalid predicted visual observation')
                track = _name(observation.get('tracklet_id'), 'transient tracklet ID')
                if track in tracks:
                    raise ValueError('Tracklet has duplicate ownership in an original frame')
                tracks.add(track)
                if 'visual_identity_id' not in observation:
                    raise ValueError('Visual identity must be explicit or null, separate from tracklet/display ID')
                visual = observation['visual_identity_id']
                if visual is not None:
                    _name(visual, 'visual identity ID')
                    if visual in visuals:
                        raise ValueError('Visual identity merges simultaneous observations')
                    visuals.add(visual)
                category = _name(observation.get('category'), 'prediction category')
                key = (identity_space, track if identity_space == 'tracklet_id' else visual)
                if key[1] is not None:
                    if key in identity_categories and identity_categories[key] != category:
                        raise ValueError('Predicted identity cannot change category')
                    identity_categories[key] = category
                    identities.add(key)
                _box(observation.get('box_xyxy'), expected['width'], expected['height'])
        if len(identities) > MAX_IDENTITIES_PER_RECORDING:
            raise ValueError('Prediction identity matrix exceeds evaluation budget')
        lookup[rid] = record
    return lookup


def _iou_matrix(gt_boxes, pred_boxes):
    import numpy as np
    gt = np.asarray(gt_boxes, dtype=float).reshape((-1, 4))
    pred = np.asarray(pred_boxes, dtype=float).reshape((-1, 4))
    if not len(gt) or not len(pred):
        return np.zeros((len(gt), len(pred)), dtype=float)
    left = np.maximum(gt[:, None, :2], pred[None, :, :2])
    right = np.minimum(gt[:, None, 2:], pred[None, :, 2:])
    overlap = np.maximum(0, right-left).prod(axis=2)
    gt_area = (gt[:, 2]-gt[:, 0]) * (gt[:, 3]-gt[:, 1])
    pred_area = (pred[:, 2]-pred[:, 0]) * (pred[:, 3]-pred[:, 1])
    return overlap / (gt_area[:, None] + pred_area[None, :] - overlap)


def _sequence(reference, prediction, category, identity_space):
    import numpy as np
    gt_map, pred_map = {}, {}
    data = {'gt_ids': [], 'tracker_ids': [], 'similarity_scores': [],
            'num_gt_dets': 0, 'num_tracker_dets': 0, 'num_timesteps': 0}
    diagnostic = {'complete_original_frames': 0, 'unlabeled_original_frames': 0,
                  'ignored_unlabeled_predictions': 0, 'unresolved_visual_observations': 0,
                  'original_frame_indices_evaluated': []}
    similarity_elements = 0
    for gt_frame, pred_frame in zip(reference['frames'], prediction['frames']):
        if gt_frame['annotation_status'] != 'complete' or category not in reference['annotated_categories']:
            diagnostic['unlabeled_original_frames'] += 1
            diagnostic['ignored_unlabeled_predictions'] += sum(obs['category'] == category for obs in pred_frame['observations'])
            continue
        index = gt_frame['original_video_frame_index']
        diagnostic['complete_original_frames'] += 1
        diagnostic['original_frame_indices_evaluated'].append(index)
        gt_obs = [obs for obs in gt_frame['observations'] if obs['category'] == category]
        pred_obs = [obs for obs in pred_frame['observations'] if obs['category'] == category]
        gt_ids, pred_ids = [], []
        for obs in gt_obs:
            key = obs['ground_truth_identity_id']
            if key not in gt_map:
                gt_map[key] = len(gt_map)
            gt_ids.append(gt_map[key])
        for obs in pred_obs:
            if identity_space == 'tracklet_id':
                key = ('tracklet', obs['tracklet_id'])
            elif obs['visual_identity_id'] is not None:
                key = ('visual', obs['visual_identity_id'])
            else:
                # This token exists only inside this evaluator and cannot become
                # a stable animal/profile ID or enrollment label.
                key = ('unresolved_observation', index, obs['tracklet_id'])
                diagnostic['unresolved_visual_observations'] += 1
            if key not in pred_map:
                pred_map[key] = len(pred_map)
            pred_ids.append(pred_map[key])
        if max(len(gt_map), len(pred_map)) > MAX_IDENTITIES_PER_RECORDING:
            raise ValueError('Scored identity matrix exceeds evaluation budget')
        similarity_elements += len(gt_obs) * len(pred_obs)
        if similarity_elements > MAX_SIMILARITY_ELEMENTS:
            raise ValueError('Similarity matrices exceed evaluation budget')
        data['gt_ids'].append(np.asarray(gt_ids, dtype=int))
        data['tracker_ids'].append(np.asarray(pred_ids, dtype=int))
        data['similarity_scores'].append(_iou_matrix([obs['box_xyxy'] for obs in gt_obs],
                                                     [obs['box_xyxy'] for obs in pred_obs]))
        data['num_gt_dets'] += len(gt_ids)
        data['num_tracker_dets'] += len(pred_ids)
        data['num_timesteps'] += 1
    data['num_gt_ids'], data['num_tracker_ids'] = len(gt_map), len(pred_map)
    diagnostic.update(ground_truth_observations=data['num_gt_dets'], predicted_observations=data['num_tracker_dets'],
                      ground_truth_identities=len(gt_map), evaluated_prediction_identities=len(pred_map))
    return data, diagnostic


def _plain(value):
    import numpy as np
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return [_plain(item) for item in value.tolist()]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError('Metric implementation returned a nonfinite value')
    return value


def _metrics(identity, hota, has_detections):
    import numpy as np
    return {'IDF1': float(identity['IDF1']) if has_detections else None,
            'IDP': float(identity['IDP']) if has_detections else None,
            'IDR': float(identity['IDR']) if has_detections else None,
            'IDTP': int(identity['IDTP']), 'IDFP': int(identity['IDFP']), 'IDFN': int(identity['IDFN']),
            'HOTA': float(np.mean(hota['HOTA'])) if has_detections else None,
            'DetA': float(np.mean(hota['DetA'])) if has_detections else None,
            'AssA': float(np.mean(hota['AssA'])) if has_detections else None,
            'LocA': float(np.mean(hota['LocA'])) if has_detections else None}


def _vendor_provenance():
    root = Path(__file__).parent/'vendor/trackeval'
    files = ['LICENSE', 'metrics/hota.py', 'metrics/identity.py', 'metrics/_base_metric.py', '_timing.py', 'utils.py']
    return {'source': 'https://github.com/JonathonLuiten/TrackEval', 'revision': TRACKEVAL_REVISION,
            'license': 'MIT', 'compatibility_patch': 'np.float/np.int aliases replaced with float/int only',
            'vendored_sha256': {name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in files}}


def evaluate_visual_identity(references, predictions, *, split='test', category='dog',
                             identity_space='visual_identity_id', identity_iou_threshold=.5):
    """Score only explicitly labeled original frames; never infer truth from breed."""
    if identity_space not in ('tracklet_id', 'visual_identity_id'):
        raise ValueError('Unsupported visual identity namespace')
    _name(split, 'evaluation split')
    _name(category, 'evaluation category')
    if (type(identity_iou_threshold) not in (int, float) or not math.isfinite(identity_iou_threshold)
            or not 0 < identity_iou_threshold <= 1):
        raise ValueError('ID metric IoU threshold must lie in (0, 1]')
    lookup = validate_visual_references(references)
    if not any(rec['split'] == split for rec in lookup.values()):
        raise ValueError('Selected visual evaluation split is absent')
    predicted = _prediction_records(predictions, lookup, split, identity_space)
    from .vendor.trackeval.metrics.identity import Identity
    from .vendor.trackeval.metrics.hota import HOTA
    identity_metric = Identity({'THRESHOLD': identity_iou_threshold, 'PRINT_CONFIG': False})
    hota_metric = HOTA()
    identity_results, hota_results, per_recording = {}, {}, {}
    total_gt, total_pred, labeled_frames, ignored_frames = 0, 0, 0, 0
    for rid, pred in predicted.items():
        data, diagnostic = _sequence(lookup[rid], pred, category, identity_space)
        labeled_frames += diagnostic['complete_original_frames']
        ignored_frames += diagnostic['unlabeled_original_frames']
        if not data['num_timesteps']:
            per_recording[rid] = {'status': 'unavailable_no_complete_frames', 'metrics': None, 'diagnostics': diagnostic}
            continue
        identity = identity_metric.eval_sequence(data)
        hota = hota_metric.eval_sequence(data)
        identity_results[rid], hota_results[rid] = identity, hota
        total_gt += data['num_gt_dets']
        total_pred += data['num_tracker_dets']
        has_detections = data['num_gt_dets'] + data['num_tracker_dets'] > 0
        per_recording[rid] = {'status': 'scored' if has_detections else 'no_detection_evidence',
                             'metrics': _metrics(identity, hota, has_detections), 'diagnostics': diagnostic,
                             'official_identity': _plain(identity), 'official_hota': _plain(hota)}
    combined = None
    if identity_results:
        identity = identity_metric.combine_sequences(identity_results)
        hota = hota_metric.combine_sequences(hota_results)
        combined = {'metrics': _metrics(identity, hota, total_gt+total_pred > 0),
                    'official_identity': _plain(identity), 'official_hota': _plain(hota)}
    return {'schema_version': '1.0', 'status': 'scored' if combined is not None else 'unavailable_no_complete_frames',
            'run_id': predictions['run_id'], 'split': split, 'category': category,
            'identity_space': identity_space, 'identity_iou_threshold': identity_iou_threshold,
            'score_units': 'fraction_0_to_1', 'hota_iou_thresholds': hota_metric.array_labels.tolist(),
            'complete_original_frames': labeled_frames, 'unlabeled_original_frames': ignored_frames,
            'ground_truth_observations': total_gt, 'predicted_observations': total_pred,
            'per_recording': per_recording, 'combined': combined, 'metric_provenance': _vendor_provenance(),
            'limitations': ['No metrics are supplied for unlabeled frames or missing identity truth.',
                            'All empty/no-detection evidence uses null wrapper scores; official raw convention is retained.',
                            'Unresolved visual observations get evaluator-local one-observation tokens, never animal IDs.',
                            'Metrics do not establish acoustic identity, enrollment trust or owner-data performance.']}
