import copy
import hashlib
from pathlib import Path
import tempfile
import unittest

from backend.audio_visual.detection_cache import write_detection_cache
from backend.audio_visual.visual_benchmark import replay_cache


HASH = hashlib.sha256(b'fixture only, no real-video metric').hexdigest()
POLICY = {'min_crop_width': 10, 'min_crop_height': 10, 'min_sharpness': 20,
          'min_gallery_views': 1, 'max_gallery_overlap_iou': .2,
          'min_cosine_similarity': .9, 'runner_up_margin': .05,
          'max_gap_seconds': 10, 'short_gap_seconds': .5, 'max_short_gap_displacement': 2}


class SpyTracker:
    def __init__(self):
        self.calls = []

    def update(self, detections, index):
        self.calls.append((index, len(detections)))
        return [{**d, 'track_id': index+1} for d in detections]


class VisualReplayTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)/'cache.jsonl'
        header = {'kind': 'detection_cache_header', 'schema_version': '1.0',
                  'recording_id': 'rec_fixture', 'run_id': 'cache_run', 'source_sha256': HASH,
                  'detector_weights_sha256': 'a'*64, 'detector_config_sha256': 'b'*64,
                  'detector_class_map_sha256': 'c'*64, 'detector_version': 'fixture.1', 'seed': 0,
                  'frame_count': 3, 'width': 100, 'height': 100,
                  'coordinate_space': 'original_decoded_video_pixels',
                  'frame_space': 'original_decoded_presentation_order', 'identity_space': 'unassigned_detections'}
        self.box = [0, 0, 50, 50]
        frames = [{'kind': 'frame', 'frame_index': i, 'pts': i, 'time_base': '1/10',
                   'presentation_duration': '1/10', 'detections': [] if i==1 else
                   [{'detection_id': f'det_{i}_0', 'category': 'dog', 'score': .8, 'box': self.box}]}
                  for i in range(3)]
        summary = write_detection_cache(self.path, header, frames)
        self.features = {'schema_version': '1.0', 'evidence_kind': 'original_crop',
                         'recording_id': 'rec_fixture', 'run_id': 'cache_run',
                         'cache_sha256': summary.cache_sha256, 'observations': []}
        self.config = {'category': 'dog', 'tracker_backend': 'motion_color',
                       'tracker_options': {'min_hits': 1}, 'association_policy': POLICY}

    def run_replay(self, features=None, tracker=None, config=None):
        return replay_cache(self.path, expected_source_sha256=HASH, expected_recording_id='rec_fixture',
                            config=config or self.config, feature_document=features or self.features,
                            tracker_factory=(lambda: tracker) if tracker else None)

    def feature(self, index=0):
        return {'frame_index': index, 'detection_id': f'det_{index}_0', 'box': self.box,
                'feature': {'values': [1.0, 0.0], 'spec': {'encoder_version': 'fixture',
                             'preprocessing_version': 'original', 'dimension': 2}},
                'sharpness': 100, 'occluded': False, 'overlapping': False, 'animal_detected': True}

    def test_every_frame_and_unchanged_boxes_no_features_no_fake_metrics(self):
        tracker = SpyTracker()
        result = self.run_replay(tracker=tracker)
        self.assertEqual(tracker.calls, [(0, 1), (1, 0), (2, 1)])
        self.assertFalse(result['automatic_enrollment_enabled'])
        self.assertIn('not_evaluated', result['metric_status'])
        frames = result['baseline']['recordings'][0]['frames']
        self.assertEqual(frames[1]['observations'], [])
        self.assertEqual(frames[0]['observations'][0]['box_xyxy'], [float(v) for v in self.box])
        self.assertEqual(len(result['association']['visual_identities']), 2)

    def test_real_existing_tracker_replay_and_algorithm_scope(self):
        result = self.run_replay()
        self.assertEqual(result['cache']['frame_count'], 3)
        altered = copy.deepcopy(self.config)
        altered['tracker_options']['max_gap'] = 10
        changed = self.run_replay(config=altered)
        self.assertNotEqual(result['baseline']['run_id'], changed['baseline']['run_id'])

    def test_dangling_or_shifted_features_rejected(self):
        for item in (self.feature(1), {**self.feature(), 'box': [1, 1, 50, 50]}):
            features = {**self.features, 'observations': [item]}
            with self.assertRaises(ValueError):
                self.run_replay(features, SpyTracker())

    def test_original_cache_checksum_required(self):
        with self.path.open('a') as handle:
            handle.write('untrusted suffix\n')
        with self.assertRaises(ValueError):
            self.run_replay(tracker=SpyTracker())

    def test_feature_pose_links_do_not_change_original_observations(self):
        features = {**self.features, 'observations': [self.feature(0), self.feature(2)]}
        result = self.run_replay(features, SpyTracker())
        self.assertEqual(result['feature_coverage']['used'], 2)
        self.assertEqual(len(result['association']['visual_identities']), 1)
        baseline = result['baseline']['recordings'][0]['frames']
        associated = result['associated']['recordings'][0]['frames']
        for before, after in zip(baseline, associated):
            self.assertEqual([o['box_xyxy'] for o in before['observations']],
                             [o['box_xyxy'] for o in after['observations']])


if __name__ == '__main__':
    unittest.main()
