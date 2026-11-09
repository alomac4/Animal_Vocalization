import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from backend.audio_visual.refinement import apply_refinement, tune_refinement, validate_disjoint, _validate_native_windows


ROOT = Path(__file__).resolve().parents[2]
CLASSES = [{'index': '0', 'mid': 'dog_mid', 'display_name': 'Dog'},
           {'index': '1', 'mid': 'cat_mid', 'display_name': 'Cat'}]
CATEGORIES = {'dog': ['dog_mid'], 'cat': ['cat_mid']}
CONFIG = {'model': 'panns_sed', 'window_seconds': .32, 'hop_seconds': .32,
          'checkpoint_sha256': 'a'*64, 'model_rate': 32000, 'category_mids': CATEGORIES}


def recording(rid='validation_rec', split='validation', group='validation_session'):
    return {'recording_id': rid, 'split': split, 'source_group_ids': [group],
            'source_sha256': hashlib.sha256(rid.encode()).hexdigest(),
            'sample_rate': 1000, 'sample_frames': 960, 'coverage_label_source': 'human_verified',
            'category_coverage': {'dog': 'complete', 'cat': 'complete'},
            'events': [{'event_id': 'reference', 'category': 'dog', 'sample_rate': 1000,
                        'start_sample': 0, 'end_sample': 320, 'label_source': 'human_verified'}]}


def manifest(**kwargs):
    return {'schema_version': '1.0', 'recordings': [recording(**kwargs)]}


def windows():
    return [{'start_seconds': '0', 'end_seconds': '.32', 'scores': [.05, .05]},
            {'start_seconds': '.32', 'end_seconds': '.64', 'scores': [.6, .05]},
            {'start_seconds': '.64', 'end_seconds': '.96', 'scores': [.05, .05]}]


class RefinementTests(unittest.TestCase):
    def tune(self, refs=None, values=None, **kwargs):
        refs = refs or manifest()
        values = {'validation_rec': windows()} if values is None else values
        return tune_refinement(refs, values, CLASSES, CATEGORIES, CONFIG, **kwargs)

    def test_fixed_grid_fits_validation_then_freezes_global_decisions(self):
        result = self.tune()
        self.assertEqual(result['search']['candidate_count'], 45)
        self.assertEqual(len(result['candidates']), 45)
        self.assertEqual(result['selected']['thresholds'], {'dog': '0.5', 'cat': '0.5'})
        self.assertEqual(result['selected']['onset_correction_seconds'], '-0.32')
        self.assertEqual(result['selected']['offset_correction_seconds'], '-0.32')
        self.assertEqual(result['validation_report']['micro']['f1'], 1)
        self.assertEqual(result['postprocessor_id'], self.tune()['postprocessor_id'])
        self.assertEqual(result['native_score_grid_seconds'], '.32')
        self.assertEqual(result['calibration_status'], 'uncalibrated')

    def test_apply_uses_no_reference_events_and_keeps_identity_unknown(self):
        result = self.tune()
        rec = recording('test_rec', 'test', 'test_session')
        rec.pop('events')
        output = apply_refinement(rec, windows(), CLASSES, CATEGORIES, result, CONFIG, holdout=True)
        self.assertEqual(len(output), 1)
        event = output[0]
        self.assertEqual((event['start_sample'], event['end_sample']), (0, 320))
        self.assertEqual((event['coarse_start_sample'], event['coarse_end_sample']), (320, 640))
        self.assertIsNone(event['assigned_profile_id'])
        self.assertEqual(event['attribution_status'], 'not_run')
        self.assertEqual(event['identity_status'], 'unknown')
        self.assertEqual(event['label_source'], 'direct_inference')
        self.assertIsNone(event['original_video_frame_indices'])
        self.assertFalse(event['postprocessor_validation_source_seen'])

    def test_validation_sources_are_never_claimed_as_holdout(self):
        result = self.tune()
        seen = apply_refinement(recording(), windows(), CLASSES, CATEGORIES, result, CONFIG)
        self.assertTrue(seen[0]['postprocessor_validation_source_seen'])
        with self.assertRaisesRegex(ValueError, 'holdout shares'):
            apply_refinement(recording(), windows(), CLASSES, CATEGORIES, result, CONFIG, holdout=True)
        changed = recording('new_id', 'test', 'validation_session')
        with self.assertRaises(ValueError):
            apply_refinement(changed, windows(), CLASSES, CATEGORIES, result, CONFIG, holdout=True)

    def test_tuner_rejects_test_labels_sources_and_missing_outputs(self):
        with self.assertRaisesRegex(ValueError, 'validation recordings only'):
            self.tune(manifest(split='test'))
        with self.assertRaises(ValueError):
            self.tune(audit_manifest=manifest(rid='test_rec', split='test'))
        test = manifest(rid='test_rec', split='test', group='test_source')
        self.assertIsNone(validate_disjoint(manifest(), test))
        with self.assertRaises(ValueError):
            self.tune(values={})
        with self.assertRaises(ValueError):
            self.tune(values={'validation_rec': []})
        invalid = manifest()
        invalid['recordings'][0]['events'][0]['label_source'] = 'acoustic_match'
        with self.assertRaises(ValueError):
            self.tune(invalid)
        invalid = manifest()
        invalid['recordings'][0]['events'] = []
        with self.assertRaises(ValueError):
            self.tune(invalid)

    def test_model_class_and_parameter_mismatch_rejected(self):
        result = self.tune()
        for changed in ({**CONFIG, 'checkpoint_sha256': 'b'*64}, {**CONFIG, 'hop_seconds': .01}):
            with self.assertRaises(ValueError):
                apply_refinement(recording(), windows(), CLASSES, CATEGORIES, result, changed)
        classes = copy.deepcopy(CLASSES)
        classes.reverse()
        with self.assertRaises(ValueError):
            apply_refinement(recording(), windows(), classes, CATEGORIES, result, CONFIG)
        invalid = copy.deepcopy(result)
        invalid['selected']['onset_correction_seconds'] = '.01'
        with self.assertRaises(ValueError):
            apply_refinement(recording(), windows(), CLASSES, CATEGORIES, invalid, CONFIG)
        invalid = copy.deepcopy(result)
        invalid['selected']['thresholds']['dog'] = '0.1'
        with self.assertRaises(ValueError):
            apply_refinement(recording(), windows(), CLASSES, CATEGORIES, invalid, CONFIG)

    def test_interpolated_grid_or_truncated_tail_is_not_native_evidence(self):
        changed = windows()
        changed[1]['start_seconds'] = '.01'
        with self.assertRaises(ValueError):
            self.tune(values={'validation_rec': changed})
        changed = windows()
        changed[-1]['end_seconds'] = '.80'
        with self.assertRaises(ValueError):
            self.tune(values={'validation_rec': changed})

    def test_short_native_padding_preserves_only_real_sample_bounds(self):
        rec = recording()
        rec['sample_frames'] = 100
        values = [{'start_seconds': '0', 'end_seconds': '.32', 'scores': [.8, .1],
                   'right_padding_model_samples': 7040}]
        _validate_native_windows(rec, values)
        for invalid in (True, -1, 7100, 10240):
            changed = [{**values[0], 'right_padding_model_samples': invalid}]
            with self.subTest(padding=invalid), self.assertRaises(ValueError):
                _validate_native_windows(rec, changed)
        with self.assertRaises(ValueError):
            _validate_native_windows(rec, [{**values[0], 'right_padding_model_samples': 0}])

    def test_all_zero_scores_report_failure_without_broadening_search(self):
        values = windows()
        for value in values:
            value['scores'] = [0, 0]
        result = self.tune(values={'validation_rec': values})
        self.assertEqual(result['validation_report']['micro']['f1'], 0)
        self.assertEqual(result['validation_report']['micro']['false_negative'], 1)
        self.assertEqual(result['search']['candidate_count'], 45)
        self.assertEqual(result['selected']['onset_correction_seconds'], '0')
        self.assertEqual(result['selected']['offset_correction_seconds'], '0')

    def test_corrected_intervals_clamp_and_do_not_keep_stale_video_indices(self):
        result = self.tune()
        rec = recording()
        # Model proposes the first bin; the frozen negative shifts cross sample zero.
        values = windows()
        values[0]['scores'] = [.6, 0]
        values[1]['scores'] = [0, 0]
        output = apply_refinement(rec, values, CLASSES, CATEGORIES, result, CONFIG)
        # Both shifted bounds collapse to zero; no empty/inverted event may survive.
        self.assertEqual(output, [])


class TunerCliTests(unittest.TestCase):
    def test_cli_dryrun_provenance_and_nonoverwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            references, config, classes = root/'references.json', root/'config.json', root/'classes.csv'
            references.write_text(json.dumps(manifest()))
            config.write_text(json.dumps(CONFIG))
            classes.write_text('index,mid,display_name\n0,dog_mid,Dog\n1,cat_mid,Cat\n')
            run = root/'run'
            run.mkdir()
            (run/'model_windows.json').write_text(json.dumps(windows()))
            rec = recording()
            metadata = {'recording_id': rec['recording_id'], 'source_sha256': rec['source_sha256'],
                        'error_count': 0, 'config': CONFIG,
                        'pcm': {'original_sample_rate': 1000, 'original_sample_frames': 960}}
            (run/'recording.json').write_text(json.dumps(metadata))
            output = root/'frozen.json'
            command = [sys.executable, str(ROOT/'scripts/tune_audio_visual_refinement.py'),
                       '--references', str(references), '--runs', str(run), '--class-map', str(classes),
                       '--config', str(config), '--output', str(output)]
            result = subprocess.run(command+['--dry-run'], capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse(output.exists())
            result = subprocess.run(command, capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            artifact = json.loads(output.read_text())
            self.assertEqual(artifact['search']['candidate_count'], 45)
            self.assertEqual(artifact['reference_file_sha256'], hashlib.sha256(references.read_bytes()).hexdigest())
            unchanged = output.read_bytes()
            result = subprocess.run(command, capture_output=True, text=True, timeout=10)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(output.read_bytes(), unchanged)
            self.assertEqual(list(root.glob('.av-refinement-*')), [])


if __name__ == '__main__':
    unittest.main()
