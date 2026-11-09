import copy
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from backend.audio_visual.visual_evaluation import evaluate_visual_identity, validate_visual_references


ROOT = Path(__file__).resolve().parents[2]
BOX_A = [0, 0, 10, 10]
BOX_B = [20, 20, 30, 30]


def gt(identity='animal', box=BOX_A, category='dog', **kw):
    return {'ground_truth_identity_id': identity, 'box_xyxy': list(box), 'category': category, **kw}


def pred(track='track', visual='visual', box=BOX_A, category='dog', **kw):
    return {'tracklet_id': track, 'visual_identity_id': visual, 'box_xyxy': list(box), 'category': category, **kw}


def references(observations=None, statuses=None, **kw):
    observations = [[gt()] for _ in range(4)] if observations is None else observations
    statuses = ['complete']*len(observations) if statuses is None else statuses
    record = {'recording_id': 'rec', 'split': 'test', 'source_group_ids': ['session'],
              'original_video_frame_count': len(observations), 'width': 100, 'height': 100,
              'nominal_fps': None, 'annotated_categories': ['dog'],
              'frames': [{'original_video_frame_index': i, 'annotation_status': statuses[i],
                          'label_source': 'human_verified', 'observations': obs}
                         for i, obs in enumerate(observations)]}
    record.update(kw)
    return {'schema_version': '1.0', 'recordings': [record]}


def predictions(observations=None, identity_space='visual_identity_id'):
    observations = [[pred()] for _ in range(4)] if observations is None else observations
    return {'schema_version': '1.0', 'run_id': 'run', 'identity_space': identity_space,
            'recordings': [{'recording_id': 'rec', 'frames': [
                {'original_video_frame_index': i, 'observations': obs} for i, obs in enumerate(observations)]}]}


class VisualMetricTests(unittest.TestCase):
    def test_perfect_identity_matches_official_fraction_scores(self):
        report = evaluate_visual_identity(references(), predictions())
        metrics = report['combined']['metrics']
        self.assertEqual(metrics['IDF1'], 1)
        self.assertEqual(metrics['HOTA'], 1)
        self.assertEqual(metrics['IDTP'], 4)
        self.assertEqual(len(report['hota_iou_thresholds']), 19)
        self.assertEqual(report['metric_provenance']['license'], 'MIT')

    def test_identity_switch_and_fragmentation_known_values(self):
        report = evaluate_visual_identity(references(), predictions([
            [pred('a', 'v1')], [pred('a', 'v1')], [pred('b', 'v2')], [pred('b', 'v2')]]))
        metrics = report['combined']['metrics']
        self.assertEqual(metrics['IDF1'], .5)
        self.assertAlmostEqual(metrics['HOTA'], math.sqrt(.5))
        self.assertEqual(metrics['IDFP'], 2)
        self.assertEqual(metrics['IDFN'], 2)
        # The same identity split across a genuinely empty observation frame.
        refs = references([[gt()], [gt()], [], [gt()], [gt()]])
        output = predictions([[pred('a', 'v1')], [pred('a', 'v1')], [], [pred('b', 'v2')], [pred('b', 'v2')]])
        fragmented = evaluate_visual_identity(refs, output)['combined']['metrics']
        self.assertEqual(fragmented['IDF1'], .5)
        self.assertAlmostEqual(fragmented['HOTA'], math.sqrt(.5))

    def test_missed_observation_known_scores(self):
        report = evaluate_visual_identity(references(), predictions([[pred()], [pred()], [], [pred()]]))
        metrics = report['combined']['metrics']
        self.assertAlmostEqual(metrics['IDF1'], 6/7)
        self.assertAlmostEqual(metrics['HOTA'], .75)
        self.assertEqual(metrics['IDFN'], 1)

    def test_extra_detection_penalized_without_fake_ground_truth(self):
        extra = [[pred(), pred('fake_track', 'fake_visual', BOX_B)] for _ in range(4)]
        metrics = evaluate_visual_identity(references(), predictions(extra))['combined']['metrics']
        self.assertAlmostEqual(metrics['IDF1'], 2/3)
        self.assertAlmostEqual(metrics['HOTA'], math.sqrt(.5))
        self.assertEqual(metrics['IDFP'], 4)

    def test_false_merge_of_different_noncooccurring_animals_is_penalized(self):
        refs = references([[gt('first')], [gt('first')], [gt('second')], [gt('second')]])
        metrics = evaluate_visual_identity(refs, predictions())['combined']['metrics']
        self.assertEqual(metrics['IDF1'], .5)
        self.assertAlmostEqual(metrics['HOTA'], math.sqrt(.5))

    def test_identity_spaces_and_unresolved_observations_remain_separate(self):
        refs = references()
        output = predictions([[pred('stable_track', None)] for _ in range(4)])
        report = evaluate_visual_identity(refs, output)
        self.assertEqual(report['per_recording']['rec']['diagnostics']['unresolved_visual_observations'], 4)
        self.assertEqual(report['combined']['metrics']['IDF1'], .25)
        self.assertAlmostEqual(report['combined']['metrics']['HOTA'], .5)
        output['identity_space'] = 'tracklet_id'
        tracklet = evaluate_visual_identity(refs, output, identity_space='tracklet_id')
        self.assertEqual(tracklet['combined']['metrics']['IDF1'], 1)
        self.assertEqual(tracklet['combined']['metrics']['HOTA'], 1)

    def test_unlabeled_frames_are_excluded_not_negatives(self):
        refs = references([[gt()], []], ['complete', 'unlabeled'])
        output = predictions([[pred()], [pred('extra', 'extra', BOX_B)]])
        report = evaluate_visual_identity(refs, output)
        self.assertEqual(report['combined']['metrics']['HOTA'], 1)
        self.assertEqual(report['unlabeled_original_frames'], 1)
        self.assertEqual(report['per_recording']['rec']['diagnostics']['ignored_unlabeled_predictions'], 1)
        none = evaluate_visual_identity(references([[]], ['unlabeled']), predictions([[pred()]]))
        self.assertEqual(none['status'], 'unavailable_no_complete_frames')
        self.assertIsNone(none['combined'])

    def test_empty_zero_and_known_negative_frames_are_honest(self):
        zero = evaluate_visual_identity(references([]), predictions([]))
        self.assertIsNone(zero['combined'])
        empty = evaluate_visual_identity(references([[]]), predictions([[]]))
        self.assertIsNone(empty['combined']['metrics']['IDF1'])
        self.assertIsNone(empty['combined']['metrics']['HOTA'])
        negative = evaluate_visual_identity(references([[]]), predictions([[pred()]]))
        self.assertEqual(negative['combined']['metrics']['IDF1'], 0)
        self.assertEqual(negative['combined']['metrics']['HOTA'], 0)
        self.assertEqual(negative['combined']['metrics']['IDFP'], 1)

    def test_combining_recordings_does_not_merge_identically_named_ids(self):
        refs, output = references(), predictions()
        second_ref = copy.deepcopy(refs['recordings'][0])
        second_ref.update(recording_id='second', source_group_ids=['second_session'])
        refs['recordings'].append(second_ref)
        second_pred = copy.deepcopy(output['recordings'][0])
        second_pred['recording_id'] = 'second'
        # Same tracker name should remain recording-scoped, despite a different GT name.
        for frame in second_ref['frames']:
            frame['observations'][0]['ground_truth_identity_id'] = 'different_animal'
        output['recordings'].append(second_pred)
        result = evaluate_visual_identity(refs, output)
        self.assertEqual(result['combined']['metrics']['IDF1'], 1)
        self.assertEqual(result['combined']['metrics']['HOTA'], 1)
        self.assertEqual(result['combined']['metrics']['IDTP'], 8)

    def test_iou_localization_scoring_and_no_nominal_fps_dependence(self):
        # IoU=1/3: IDF1 fails default .5; HOTA succeeds only at 6/19 alpha thresholds.
        output = predictions([[pred(box=[5, 0, 15, 10])] for _ in range(4)])
        result = evaluate_visual_identity(references(), output)
        self.assertEqual(result['combined']['metrics']['IDF1'], 0)
        self.assertAlmostEqual(result['combined']['metrics']['HOTA'], 6/19)
        changed = references(nominal_fps=29.97)
        self.assertEqual(result['combined']['metrics'], evaluate_visual_identity(changed, output)['combined']['metrics'])


class VisualValidationTests(unittest.TestCase):
    def test_rejects_untrusted_identity_labels_and_unlabeled_truth(self):
        for source in ('breed_vote', 'acoustic_match', 'backtracked_pseudo', None):
            refs = references()
            refs['recordings'][0]['frames'][0]['label_source'] = source
            with self.subTest(source=source), self.assertRaises(ValueError):
                evaluate_visual_identity(refs, predictions())
        refs = references()
        refs['recordings'][0]['frames'][0]['observations'][0]['label_source'] = 'direct_inference'
        with self.assertRaises(ValueError):
            evaluate_visual_identity(refs, predictions())
        with self.assertRaises(ValueError):
            references_bad = references([[gt()]], ['unlabeled'])
            evaluate_visual_identity(references_bad, predictions([[pred()]]))

    def test_original_frame_grid_and_empty_observations_are_required(self):
        for field in ('frames', 'original_video_frame_count'):
            refs = references()
            refs['recordings'][0].pop(field)
            with self.assertRaises(ValueError):
                evaluate_visual_identity(refs, predictions())
        output = predictions()
        output['recordings'][0]['frames'].pop()
        with self.assertRaises(ValueError):
            evaluate_visual_identity(references(), output)
        output = predictions()
        output['recordings'][0]['frames'][0]['original_video_frame_index'] = True
        with self.assertRaises(ValueError):
            evaluate_visual_identity(references(), output)
        with self.assertRaises(ValueError):
            evaluate_visual_identity(references(nominal_fps=0), predictions())

    def test_bounds_duplicate_ownership_and_simultaneous_false_merge_rejected(self):
        for box in ([0, 0, 0, 1], [-1, 0, 10, 10], [0, 0, 101, 10], [0, 0, float('nan'), 10], [False, 0, 10, 10]):
            with self.subTest(box=box), self.assertRaises(ValueError):
                evaluate_visual_identity(references(), predictions([[pred(box=box)] for _ in range(4)]))
        with self.assertRaises(ValueError):
            evaluate_visual_identity(references(), predictions([[pred(), pred()]]*4))
        with self.assertRaises(ValueError):
            evaluate_visual_identity(references(), predictions([[pred('a', 'merged'), pred('b', 'merged', BOX_B)]]*4))
        refs = references([[gt(), gt()]]*4)
        with self.assertRaises(ValueError):
            evaluate_visual_identity(refs, predictions())

    def test_source_split_content_leakage_and_absent_prediction_runs(self):
        refs = references(source_sha256='a'*64)
        second = copy.deepcopy(refs['recordings'][0])
        second.update(recording_id='train', split='train')
        refs['recordings'].append(second)
        with self.assertRaises(ValueError):
            validate_visual_references(refs)
        second['source_group_ids'] = ['other_session']
        with self.assertRaises(ValueError):
            validate_visual_references(refs)
        second['source_sha256'] = 'b'*64
        self.assertEqual(len(validate_visual_references(refs)), 2)
        with self.assertRaises(ValueError):
            evaluate_visual_identity(references(), {'schema_version': '1.0', 'run_id': 'run',
                                                   'identity_space': 'visual_identity_id', 'recordings': []})

    def test_no_display_or_profile_identity_substitution(self):
        output = predictions()
        output['identity_space'] = 'display_id'
        with self.assertRaises(ValueError):
            evaluate_visual_identity(references(), output, identity_space='display_id')
        output = predictions()
        observation = output['recordings'][0]['frames'][0]['observations'][0]
        observation.pop('tracklet_id')
        observation['display_id'] = 'Dog #1'
        with self.assertRaises(ValueError):
            evaluate_visual_identity(references(), output)


class VisualCliTests(unittest.TestCase):
    def test_cli_dry_run_atomic_report_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for filename, payload in [('refs.json', references()), ('preds.json', predictions()),
                                      ('config.json', {'schema_version': '1.0'})]:
                (root/filename).write_text(json.dumps(payload))
            output = root/'report.json'
            command = [sys.executable, str(ROOT/'scripts/evaluate_visual_identity.py'),
                       '--references', str(root/'refs.json'), '--predictions', str(root/'preds.json'),
                       '--config', str(root/'config.json'), '--output', str(output)]
            dry = subprocess.run(command+['--dry-run'], capture_output=True, text=True, timeout=15)
            self.assertEqual(dry.returncode, 0, dry.stderr)
            self.assertFalse(output.exists())
            written = subprocess.run(command, capture_output=True, text=True, timeout=15)
            self.assertEqual(written.returncode, 0, written.stderr)
            report = json.loads(output.read_text())
            self.assertEqual(report['combined']['metrics']['IDF1'], 1)
            original = output.read_bytes()
            denied = subprocess.run(command, capture_output=True, text=True, timeout=15)
            self.assertNotEqual(denied.returncode, 0)
            self.assertEqual(output.read_bytes(), original)
            self.assertEqual(list(root.glob('.av-json-*')), [])


if __name__ == '__main__':
    unittest.main()
