import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from backend.audio_visual.evaluation import evaluate_events, maximum_matching, validate_manifest


ROOT = Path(__file__).resolve().parents[2]


def event(eid, start=100, end=200, category='dog', **kw):
    return {'event_id': eid, 'category': category, 'sample_rate': 1000,
            'start_sample': start, 'end_sample': end, **kw}


def reference(eid='ref', start=100, end=200, category='dog', **kw):
    return event(eid, start, end, category, label_source='human_verified', **kw)


def prediction(eid='pred', start=100, end=200, category='dog', **kw):
    return event(eid, start, end, category, recording_id=kw.pop('recording_id', 'rec'), **kw)


def manifest(events=None, **recording_kw):
    recording = {'recording_id': 'rec', 'split': 'test', 'source_group_ids': ['session'],
                 'sample_rate': 1000, 'sample_frames': 1000, 'coverage_label_source': 'human_verified',
                 'category_coverage': {'dog': 'complete', 'cat': 'unlabeled'},
                 'events': [reference()] if events is None else events}
    recording.update(recording_kw)
    return {'schema_version': '1.0', 'recordings': [recording]}


class MatchingTests(unittest.TestCase):
    def test_augmenting_path_prevents_greedy_under_count(self):
        self.assertEqual(maximum_matching([[0, 1], [0]], 2), [(0, 1), (1, 0)])
        refs = [reference('r0', 100, 200), reference('r1', 110, 220)]
        preds = [prediction('p0', 100, 210), prediction('p1', 105, 195)]
        result = evaluate_events(manifest(refs), preds, onset_tolerance_seconds='.015',
                                 offset_tolerance_seconds='.015')
        self.assertEqual(result['micro']['true_positive'], 2)
        self.assertEqual(result['micro']['f1'], 1)

    def test_duplicate_predictions_only_credit_once(self):
        result = evaluate_events(manifest(), [prediction('one'), prediction('two')])
        self.assertEqual(result['micro']['true_positive'], 1)
        self.assertEqual(result['micro']['false_positive'], 1)
        self.assertEqual(result['micro']['recall'], 1)
        self.assertEqual(len(result['false_alarms']), 1)

    def test_matching_does_not_cross_recordings_or_categories(self):
        data = manifest()
        second = copy.deepcopy(data['recordings'][0])
        second.update(recording_id='rec2', source_group_ids=['session2'], events=[])
        data['recordings'].append(second)
        result = evaluate_events(data, [prediction(recording_id='rec2')])
        self.assertEqual(result['micro']['true_positive'], 0)
        self.assertEqual(result['micro']['false_negative'], 1)
        self.assertEqual(result['micro']['false_positive'], 1)

    def test_collar_boundaries_and_optional_iou(self):
        result = evaluate_events(manifest(), [prediction(start=90, end=210)],
                                 onset_tolerance_seconds='.01', offset_tolerance_seconds='.01')
        self.assertEqual(result['micro']['true_positive'], 1)
        self.assertAlmostEqual(result['onset_error']['mean_signed_seconds'], -.01)
        self.assertAlmostEqual(result['offset_error']['mean_absolute_seconds'], .01)
        result = evaluate_events(manifest(), [prediction(start=90, end=210)],
                                 onset_tolerance_seconds='.01', offset_tolerance_seconds='.01', minimum_iou='.9')
        self.assertEqual(result['micro']['true_positive'], 0)
        self.assertIsNone(result['onset_error']['mean_absolute_seconds'])
        result = evaluate_events(manifest(), [prediction(start=89, end=210)],
                                 onset_tolerance_seconds='.01', offset_tolerance_seconds='.01')
        self.assertEqual(result['micro']['true_positive'], 0)

    def test_empty_predictions_and_known_negatives_have_honest_denominators(self):
        result = evaluate_events(manifest(), [])
        self.assertIsNone(result['micro']['precision'])
        self.assertEqual(result['micro']['recall'], 0)
        self.assertEqual(result['micro']['f1'], 0)
        result = evaluate_events(manifest([]), [])
        self.assertEqual(result['known_negative_recording_category_pairs'], 1)
        self.assertIsNone(result['micro']['precision'])
        self.assertIsNone(result['micro']['recall'])
        self.assertIsNone(result['micro']['f1'])
        result = evaluate_events(manifest([]), [prediction()])
        self.assertEqual(result['micro']['false_positive'], 1)
        self.assertIsNone(result['micro']['recall'])

    def test_unlabeled_categories_are_excluded_not_negatives(self):
        result = evaluate_events(manifest(), [prediction(category='cat')])
        self.assertEqual(result['micro']['false_positive'], 0)
        self.assertEqual(result['micro']['false_negative'], 1)
        self.assertEqual(len(result['ignored_unlabeled_predictions']), 1)

    def test_overlap_references_are_not_collapsed(self):
        result = evaluate_events(manifest([reference('a', 100, 300), reference('b', 200, 400)]),
                                 [prediction('p', 100, 300)], onset_tolerance_seconds=0, offset_tolerance_seconds=0)
        self.assertEqual(result['micro']['true_positive'], 1)
        self.assertEqual(result['micro']['false_negative'], 1)

    def test_all_small_graphs_match_bruteforce_oracle(self):
        import itertools
        for bits in range(1 << 9):
            graph = [[right for right in range(3) if bits & (1 << (left * 3 + right))]
                     for left in range(3)]
            oracle = 0
            for assignment in itertools.product(range(-1, 3), repeat=3):
                matched = [right for right in assignment if right >= 0]
                if len(set(matched)) != len(matched):
                    continue
                if all(right < 0 or right in graph[left] for left, right in enumerate(assignment)):
                    oracle = max(oracle, len(matched))
            self.assertEqual(len(maximum_matching(graph, 3)), oracle, graph)

    def test_long_augmenting_graph_is_iterative(self):
        graph = [[i, i+1] for i in range(1500)] + [[0]]
        self.assertEqual(len(maximum_matching(graph, 1501)), 1501)


class ValidationTests(unittest.TestCase):
    def test_rejects_pseudolabels_clip_labels_and_ambiguous_coverage(self):
        for label in ('acoustic_match', 'backtracked_pseudo', 'direct_inference', 'dataset_clip', None):
            data = manifest()
            data['recordings'][0]['events'][0]['label_source'] = label
            with self.subTest(label=label), self.assertRaises(ValueError):
                evaluate_events(data, [])
        for coverage in ({'dog': 'partial'}, {'dog': 'unlabeled'}, {}):
            with self.subTest(coverage=coverage), self.assertRaises(ValueError):
                evaluate_events(manifest(category_coverage=coverage), [])

    def test_source_group_split_leakage_is_rejected(self):
        data = manifest()
        second = copy.deepcopy(data['recordings'][0])
        second.update(recording_id='train_rec', split='train')
        data['recordings'].append(second)
        with self.assertRaisesRegex(ValueError, 'leaks across splits'):
            validate_manifest(data)
        second['source_group_ids'] = ['independent_source']
        self.assertEqual(len(validate_manifest(data)), 2)
        with self.assertRaises(ValueError):
            evaluate_events(data, [prediction(recording_id='train_rec')])

    def test_content_hash_and_negative_coverage_provenance(self):
        data = manifest([], source_sha256='a'*64)
        second = copy.deepcopy(data['recordings'][0])
        second.update(recording_id='different_id', split='train', source_group_ids=['other_group'])
        data['recordings'].append(second)
        with self.assertRaisesRegex(ValueError, 'content leaks'):
            validate_manifest(data)
        with self.assertRaises(ValueError):
            evaluate_events(manifest([], coverage_label_source='direct_inference'), [])

    def test_invalid_bounds_rates_and_categories_are_not_silently_clamped(self):
        for change in ({'start_sample': -1}, {'start_sample': True}, {'end_sample': 1001},
                       {'end_sample': 100}, {'sample_rate': 16000}, {'category': 'bird'},
                       {'proposal_category': 'cat'}, {'event_id': ''}):
            pred = prediction()
            pred.update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                evaluate_events(manifest(), [pred])
        pred = prediction()
        pred['proposal_category'] = pred.pop('category')
        self.assertEqual(evaluate_events(manifest(), [pred])['micro']['true_positive'], 1)

    def test_duplicate_reference_geometry_and_ids_are_rejected(self):
        for refs in ([reference(), reference()], [reference('a'), reference('b')]):
            with self.assertRaises(ValueError):
                evaluate_events(manifest(refs), [])
        with self.assertRaises(ValueError):
            evaluate_events(manifest(), [prediction(), prediction()])
        with self.assertRaises(ValueError):
            evaluate_events(manifest(), None)

    def test_invalid_criteria_are_rejected(self):
        for options in ({'minimum_iou': '1.1'}, {'minimum_iou': float('nan')},
                        {'onset_tolerance_seconds': '-.1'}, {'offset_tolerance_seconds': float('inf')},
                        {'split': 'missing'}, {'minimum_iou': True}, {'onset_tolerance_seconds': False}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                evaluate_events(manifest(), [], **options)


class CliTests(unittest.TestCase):
    def test_cli_dryrun_completed_run_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            refs, config, output = root/'refs.json', root/'config.json', root/'report.json'
            refs.write_text(json.dumps(manifest()))
            config.write_text(json.dumps({'schema_version': '1.0', 'split': 'test'}))
            run = root/'run'
            run.mkdir()
            (run/'recording.json').write_text(json.dumps({'recording_id': 'rec', 'error_count': 0}))
            (run/'events.jsonl').write_text(json.dumps(prediction())+'\n')
            command = [sys.executable, str(ROOT/'scripts/evaluate_audio_visual_events.py'),
                       '--references', str(refs), '--predictions', str(run), '--config', str(config),
                       '--output', str(output)]
            dryrun = subprocess.run(command+['--dry-run'], capture_output=True, text=True, timeout=10)
            self.assertEqual(dryrun.returncode, 0, dryrun.stderr)
            self.assertFalse(output.exists())
            result = subprocess.run(command, capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(output.read_text())
            self.assertEqual(report['micro']['true_positive'], 1)
            # A completion marker cannot hide errors or a conflicting sample clock.
            bad_output = root/'bad.json'
            bad_command = command[:-1] + [str(bad_output)]
            for metadata in ({'recording_id': 'rec', 'error_count': 1},
                             {'recording_id': 'rec', 'error_count': 0,
                              'pcm': {'original_sample_rate': 48000, 'original_sample_frames': 1000}}):
                (run/'recording.json').write_text(json.dumps(metadata))
                rejected = subprocess.run(bad_command, capture_output=True, text=True, timeout=10)
                self.assertNotEqual(rejected.returncode, 0)
                self.assertFalse(bad_output.exists())
            (run/'recording.json').write_text(json.dumps({'recording_id': 'rec', 'error_count': 0}))
            original = output.read_bytes()
            duplicate = subprocess.run(command, capture_output=True, text=True, timeout=10)
            self.assertNotEqual(duplicate.returncode, 0)
            self.assertEqual(output.read_bytes(), original)
            self.assertEqual(list(root.glob('.av-evaluation-*')), [])

    def test_cli_rejects_missing_null_and_partial_runs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'refs.json').write_text(json.dumps(manifest()))
            (root/'config.json').write_text(json.dumps({'schema_version': '1.0'}))
            pred = root/'pred.json'
            pred.write_text('null')
            command = [sys.executable, str(ROOT/'scripts/evaluate_audio_visual_events.py'),
                       '--references', str(root/'refs.json'), '--predictions', str(pred),
                       '--config', str(root/'config.json'), '--output', str(root/'out.json')]
            result = subprocess.run(command, capture_output=True, text=True, timeout=10)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse((root/'out.json').exists())
            partial = root/'partial'
            partial.mkdir()
            (partial/'events.jsonl').write_text('')
            command[command.index(str(pred))] = str(partial)
            result = subprocess.run(command, capture_output=True, text=True, timeout=10)
            self.assertNotEqual(result.returncode, 0)


if __name__ == '__main__':
    unittest.main()
