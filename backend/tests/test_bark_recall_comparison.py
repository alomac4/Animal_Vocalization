"""Contracts for the offline real-video bark A/B report."""
from copy import deepcopy
import unittest

from scripts.compare_bark_recall_experiment import (
    GAIN_OPTIONS, DECODER_OPTIONS, LIMITATIONS, comparison_configs, summarize_run,
)


class BarkRecallComparisonTests(unittest.TestCase):
    def test_configs_are_independent_and_live_input_is_not_mutated(self):
        live = {'model': 'panns', 'model_rate': 32000, 'checkpoint': 'local',
                'experimental_audio_preprocessing': {'enabled': False},
                'experimental_bark_decoder': {'enabled': False}}
        before = deepcopy(live)
        baseline, experiment = comparison_configs(live)
        self.assertEqual(live, before)
        self.assertNotIn('experimental_audio_preprocessing', baseline)
        self.assertNotIn('experimental_bark_decoder', baseline)
        self.assertEqual(experiment['experimental_audio_preprocessing'], GAIN_OPTIONS)
        self.assertEqual(experiment['experimental_bark_decoder'], DECODER_OPTIONS)
        experiment['experimental_audio_preprocessing']['max_gain_db'] = 1
        self.assertEqual(GAIN_OPTIONS['max_gain_db'], 12)

    def test_summary_reports_normalized_timings_and_complete_unknown_intervals(self):
        metadata = {'wall_seconds': 11.5, 'video_frame_count': 300}
        bark = {'status': 'ready', 'analyzed_duration_seconds': 60., 'bark_count': 2,
                'events_truncated': False, 'boundary_status': 'experimental_score_grid_unvalidated',
                'calibration_status': 'uncalibrated', 'experimental_decoding': {'split_count': 1},
                'events': [
                    {'start_seconds': 1., 'end_seconds': 1.5, 'source_status': 'unknown'},
                    {'start_seconds': 2., 'end_seconds': 2.25, 'source_status': 'unknown'},
                ]}
        diagnostics = {'status': 'applied_experimental_parallel_gain'}
        result = summarize_run(metadata, [{}], [
            {'experimental_audio_preprocessing': diagnostics},
            {'experimental_audio_preprocessing': diagnostics},
        ], bark, 12.)
        self.assertEqual(result['bark_interval_count'], 2)
        self.assertEqual(result['bark_interval_total_seconds'], .75)
        self.assertEqual(result['wall_seconds_per_input_minute'], 12.)
        self.assertEqual(result['wall_seconds_per_detected_interval'], 6.)
        self.assertEqual(result['wall_seconds_per_source_video_frame'], .04)
        self.assertEqual(result['preprocessing_window_status_counts'],
                         {'applied_experimental_parallel_gain': 2})
        self.assertTrue(all(event['source_status'] == 'unknown' for event in result['bark_intervals']))

    def test_missing_truth_and_current_mono_limits_are_explicit(self):
        text = ' '.join(LIMITATIONS).lower()
        for phrase in ('ground-truth bark timestamps', 'recall', 'downmixed to mono',
                       'per-channel', 'cocktail-party', 'source identity stays unknown'):
            self.assertIn(phrase, text)

    def test_incomplete_or_truncated_outputs_are_rejected(self):
        metadata = {'wall_seconds': 1., 'video_frame_count': 1}
        bark = {'status': 'ready', 'analyzed_duration_seconds': 1., 'bark_count': 1,
                'events': [], 'events_truncated': True}
        with self.assertRaises(ValueError):
            summarize_run(metadata, [], [], bark, 1.)


if __name__ == '__main__':
    unittest.main()
