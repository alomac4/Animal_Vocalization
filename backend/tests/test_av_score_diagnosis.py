import json
import hashlib
from pathlib import Path
import tempfile
import unittest
from scripts.diagnose_audio_visual_scores import diagnose


class ScoreDiagnosisTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(); self.addCleanup(self.directory.cleanup)
        self.runs = Path(self.directory.name); self.run = self.runs / 'r'; self.run.mkdir()
        self.classes = [{'mid': 'dog', 'index': '0', 'display_name': 'Dog'},
                        {'mid': 'cat', 'index': '1', 'display_name': 'Cat'}]
        self.rec = {'recording_id': 'r', 'source_sha256': 'a'*64, 'split': 'validation',
            'sample_rate': 1000, 'sample_frames': 640,
            'category_coverage': {'dog': 'complete', 'cat': 'complete'},
            'events': [{'event_id': 'e', 'category': 'dog', 'sample_rate': 1000,
                'start_sample': 50, 'end_sample': 200, 'label_source': 'dataset_strong'}]}
        self.metadata = {'recording_id': 'r', 'source_sha256': 'a'*64, 'error_count': 0,
            'audio': {'sample_rate': 1000, 'decoded_sample_frames': 640},
            'config': {'model': 'panns_sed', 'category_mids': {'dog': ['dog'], 'cat': ['cat']}}}
        self.windows = [{'start_seconds': '0', 'end_seconds': '.32', 'scores': [.8, .01]},
                        {'start_seconds': '.32', 'end_seconds': '.64', 'scores': [.01, .01]}]

    def run_report(self):
        self.metadata['config_sha256'] = hashlib.sha256(json.dumps(self.metadata['config'], sort_keys=True).encode()).hexdigest()
        (self.run / 'recording.json').write_text(json.dumps(self.metadata))
        (self.run / 'model_windows.json').write_text(json.dumps(self.windows))
        return diagnose({'recordings': [self.rec]}, self.runs, self.classes)

    def test_overlap_is_not_a_boundary_match(self):
        report = self.run_report()
        self.assertEqual(report['summary']['dog']['events_with_supra_threshold_overlap'], 1)
        self.assertEqual(report['summary']['dog']['events_shorter_than_native_bin'], 1)
        self.assertEqual(report['summary']['cat']['clip_tn'], 1)
        self.assertAlmostEqual(report['summary']['dog']['reference_union_seconds'], .15)
        self.assertAlmostEqual(report['summary']['dog']['supra_threshold_outside_reference_seconds'], .17)
        self.assertIn('boundary_quality_unresolved', report['reference_events'][0]['failure_bucket'])

    def test_distinguishes_category_failure_from_temporal_failure(self):
        self.windows[0]['scores'][0] = .01
        report = self.run_report()
        self.assertEqual(report['summary']['dog']['events_in_undetected_clips'], 1)
        self.windows[1]['scores'][0] = .8
        report = self.run_report()
        self.assertEqual(report['summary']['dog']['events_without_overlap_but_clip_detected'], 1)

    def test_refuses_test_data_and_unknown_coverage(self):
        self.rec['split'] = 'test'
        with self.assertRaises(ValueError): self.run_report()
        self.rec['split'] = 'validation'; self.rec['category_coverage']['cat'] = 'unlabeled'
        with self.assertRaises(ValueError): self.run_report()

    def test_refuses_source_clock_mismatch_and_nonfinite_scores(self):
        self.metadata['source_sha256'] = 'b'*64
        with self.assertRaises(ValueError): self.run_report()
        self.metadata['source_sha256'] = 'a'*64; self.windows[0]['scores'][0] = float('nan')
        with self.assertRaises(ValueError): self.run_report()

    def test_refuses_gaps_and_lost_tails(self):
        self.windows[1]['start_seconds'] = '.33'
        with self.assertRaises(ValueError): self.run_report()
        self.windows[1]['start_seconds'] = '.32'; self.windows[1]['end_seconds'] = '.63'
        with self.assertRaises(ValueError): self.run_report()

    def test_refuses_path_traversal(self):
        self.rec['recording_id'] = '../r'
        with self.assertRaises(ValueError): self.run_report()


if __name__ == '__main__': unittest.main()
