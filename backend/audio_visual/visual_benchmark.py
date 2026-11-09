"""Replay identical raw detections through existing trackers and conservative links.

This offline comparison publishes hypotheses only after the complete cache footer
has verified. It neither estimates identity accuracy without labels nor changes
serving behavior. Features are separately supplied original-crop observations.
"""
from collections import defaultdict
from dataclasses import asdict
from fractions import Fraction
import math
import hashlib
import json
from copy import deepcopy

from .detection_cache import DetectionCacheReader
from .visual_identity import AssociationPolicy, EmbeddingSpec, Feature, Observation, Scope, Tracklet, associate_tracklets


def _features(document):
    if (not isinstance(document, dict) or document.get('schema_version') != '1.0'
            or document.get('evidence_kind') != 'original_crop'
            or not isinstance(document.get('observations'), list)):
        raise ValueError('Expected versioned original-crop features')
    if len(document['observations']) > 100000:
        raise ValueError('Sparse feature count exceeds pilot budget')
    lookup = {}
    for row in document['observations']:
        key = row['frame_index'], row['detection_id']
        if key in lookup or any(name in row for name in ('profile_id', 'reference_individual_id', 'breed')):
            raise ValueError('Duplicate features or mixed feature/identity evidence')
        spec = EmbeddingSpec(**row['feature']['spec'])
        feature = Feature(tuple(row['feature']['values']), spec)
        color = row.get('legacy_appearance')
        if color is not None and (len(color) != 144 or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in color)):
            raise ValueError('Legacy appearance must use the existing 144-bin descriptor')
        lookup[key] = (row, feature)
    return lookup


def replay_cache(path, *, expected_source_sha256, expected_recording_id, config, feature_document,
                 tracker_factory=None):
    feature_lookup = _features(feature_document)
    policy = AssociationPolicy(**config['association_policy'])
    if config.get('category') != 'dog':
        raise ValueError('Initial cached tracker comparison is dog-only')
    used_features, seen_raw_features, raw_rows, observed = set(), set(), [], defaultdict(list)
    with DetectionCacheReader(path, expected_source_sha256=expected_source_sha256,
                              expected_recording_id=expected_recording_id,
                              expected_cache_sha256=feature_document['cache_sha256']) as cache:
        header = dict(cache.header)
        if (feature_document.get('recording_id') != header['recording_id']
                or feature_document.get('run_id') != header['run_id']):
            raise ValueError('Feature/cache recording or run scope mismatch')
        options = config['tracker_options']
        backend = config['tracker_backend']
        if tracker_factory is not None:
            tracker = tracker_factory()
        elif backend == 'motion_color':
            from backend.tracking import DogTracker
            tracker = DogTracker(**options)
        elif backend == 'ocsort':
            from backend.temporal_tracking import TemporalDogTracker
            tracker = TemporalDogTracker(config['tracker_fps'], algorithm='ocsort', **options)
        else:
            raise ValueError('Only existing motion_color or image-independent OC-SORT can replay this cache')
        for frame in cache:
            index = frame['frame_index']
            detections = []
            for detection in frame['detections']:
                if detection['category'] != 'dog':
                    continue
                item = {'box': tuple(detection['box']), 'confidence': detection['score'],
                        'detection_id': detection['detection_id']}
                key = index, detection['detection_id']
                if key in feature_lookup:
                    row, _ = feature_lookup[key]
                    seen_raw_features.add(key)
                    if tuple(row['box']) != tuple(detection['box']):
                        raise ValueError('Feature crop and original cached detection bounds differ')
                    if 'legacy_appearance' in row:
                        item['appearance'] = tuple(row['legacy_appearance'])
                detections.append(item)
            # Empty frames are mandatory tracker updates too. OC-SORT has no
            # pixel-dependent GMC; image-dependent trackers are forbidden above.
            tracked = tracker.update(detections, index)
            frame_observations = []
            for detection in tracked:
                tracklet = 'track_' + str(detection['track_id'])
                key = index, detection['detection_id']
                row, feature = feature_lookup.get(key, ({}, None))
                if feature is not None:
                    used_features.add(key)
                    if tuple(row['box']) != tuple(detection['box']):
                        raise ValueError('Feature crop and original cached detection bounds differ')
                observation = Observation(index, frame['pts'] * Fraction(frame['time_base']),
                    detection['detection_id'], tuple(detection['box']), feature,
                    row.get('sharpness'), row.get('occluded'), row.get('overlapping'),
                    row.get('animal_detected'), row.get('original_crop', True), row.get('duplicate_detection', False))
                observed[tracklet].append(observation)
                frame_observations.append({'tracklet_id': tracklet, 'visual_identity_id': None,
                                           'category': 'dog', 'box_xyxy': list(detection['box']),
                                           'source_detection_id': detection['detection_id']})
            raw_rows.append({'original_video_frame_index': index, 'observations': frame_observations})
    # Cache summary is trusted only after its context/footer completes.
    if cache.summary is None:
        raise ValueError('Detection cache did not complete')
    if set(feature_lookup) != seen_raw_features:
        raise ValueError('Features refer to absent or non-dog cached detections')
    run_key = json.dumps({'cache_sha256': cache.summary.cache_sha256, 'config': config,
                          'features': feature_document}, sort_keys=True, allow_nan=False)
    tracker_run_id = 'visual_run_' + hashlib.sha256(run_key.encode()).hexdigest()[:24]
    scope = Scope(header['recording_id'], tracker_run_id)
    tracklets = [Tracklet(scope, key, tuple(values), 'dog') for key, values in sorted(observed.items())]
    association = associate_tracklets(tracklets, policy)
    baseline = {'schema_version': '1.0', 'run_id': tracker_run_id, 'identity_space': 'tracklet_id',
                'recordings': [{'recording_id': header['recording_id'], 'frames': raw_rows}]}
    linked_rows = [{'original_video_frame_index': row['original_video_frame_index'],
                    'observations': [{**obs, 'visual_identity_id': association['tracklet_to_visual_identity'][obs['tracklet_id']]}
                                     for obs in row['observations']]} for row in raw_rows]
    linked = {'schema_version': '1.0', 'run_id': tracker_run_id, 'identity_space': 'visual_identity_id',
              'recordings': [{'recording_id': header['recording_id'], 'frames': linked_rows}]}
    return {'schema_version': '1.0', 'cache': asdict(cache.summary), 'config': deepcopy(config),
            'baseline': baseline, 'associated': linked, 'association': association,
            'feature_coverage': {'supplied': len(feature_lookup), 'used': len(used_features)},
            'metric_status': 'not_evaluated_requires_trusted_visual_identity_annotations',
            'automatic_enrollment_enabled': False,
            'limitations': ['Generic embeddings are not validated animal ReID.',
                            'No IDF1/HOTA is computed without trusted labels.',
                            'Cached replay includes tentative tracker outputs; it does not replace serving render filtering.',
                            'Legacy color appearance is unavailable unless explicitly supplied with original-crop features.']}
