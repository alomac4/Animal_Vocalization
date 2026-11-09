"""Synthetic numerical/timing fixtures only; no animal-accuracy assertions."""
from dataclasses import replace
from fractions import Fraction
import json
import importlib.util
import random
import unittest

from backend.audio_visual.synchrony import (
    AudioEnvelope, MotionSeries, SynchronyConfig, synchrony_features,
)


def fixture(count=401):
    randomizer = random.Random(19)
    values = [randomizer.uniform(.1, 2) for _ in range(count)]
    envelope = AudioEnvelope('rec_fixture', 1000, count * 10,
                             [i * 10 for i in range(count)],
                             [i * 10 + 1 for i in range(count)], values)
    motion = MotionSeries('rec_fixture', [1000+i for i in range(count)],
                          [20*i+1 for i in range(count)], '1/2000',
                          ['1/100'] * count, values)
    return envelope, motion


def features(envelope, motion, **kwargs):
    return synchrony_features(envelope, motion, window_start_seconds='2201/2000',
                             window_end_seconds='5801/2000', offset_seconds='0', **kwargs)


class SynchronyTests(unittest.TestCase):
    def test_aligned_features_preserve_native_clock_and_abstain_from_ownership(self):
        envelope, motion = fixture()
        result = features(envelope, motion)
        self.assertAlmostEqual(result['primary']['local']['correlation'], 1)
        self.assertEqual(result['primary']['lag_seconds'], '0')
        self.assertFalse(result['missing']['local'])
        self.assertTrue(result['missing']['global'])
        self.assertEqual(result['timing']['original_frame_indices'][0], 1000)
        self.assertEqual(result['timing']['audio_original_sample_rate'], 1000)
        self.assertEqual(result['timing']['motion_time_base'], '1/2000')
        self.assertEqual(result['policy']['lag_selection'], 'fixed_configuration_no_event_shift_optimization')
        self.assertNotIn('probability', result)
        self.assertNotIn('assigned_profile_id', result)
        self.assertNotIn('source_score', result)
        self.assertNotIn('best_lag_seconds', result)
        json.dumps(result, allow_nan=False)

    def test_fixed_signed_shift_negatives_do_not_choose_a_per_event_lag(self):
        envelope, motion = fixture()
        for shift in (-100, -50, -25, 25, 50, 100):
            values = [envelope.values[i-shift] if 0 <= i-shift < len(envelope.values) else 0
                      for i in range(len(envelope.values))]
            result = features(envelope, replace(motion, local_motion=values))
            by_lag = {Fraction(row['lag_seconds']): row for row in result['diagnostic_lags']}
            expected = Fraction(shift, 100)
            self.assertAlmostEqual(by_lag[expected]['local']['correlation'], 1)
            self.assertLess(abs(result['primary']['local']['correlation']), .4)
            self.assertEqual(result['primary']['lag_seconds'], '0')
        configured = features(envelope, replace(motion, local_motion=values),
                              config=SynchronyConfig(fixed_lag_seconds='1'))
        self.assertAlmostEqual(configured['primary']['local']['correlation'], 1)

    def test_shuffle_and_mute_are_feature_diagnostics_not_attribution_results(self):
        envelope, motion = fixture()
        result = features(envelope, motion)
        self.assertGreater(result['ablations']['local_shuffle_correlation_delta'], .7)
        self.assertEqual(result['ablations']['muted_audio']['local']['status'], 'zero_audio_envelope')
        self.assertIsNone(result['ablations']['muted_audio']['local']['correlation'])
        self.assertEqual(result['ablations']['attribution_ablation_status'], 'not_evaluated_no_attribution_model')
        self.assertEqual(result['ablations'], features(envelope, motion)['ablations'])

    def test_zero_and_constant_envelopes_are_undefined_not_confidence_zero(self):
        envelope, motion = fixture()
        for value, reason in ((0, 'zero_audio_envelope'), (2, 'constant_audio_envelope')):
            result = features(replace(envelope, values=[value]*401), motion)
            self.assertIsNone(result['primary']['local']['correlation'])
            self.assertEqual(result['primary']['local']['status'], reason)
            self.assertTrue(result['missing']['local'])
            self.assertGreater(result['signal_quality']['local_observed_usable_frames'], 0)
        static = features(envelope, replace(motion, local_motion=[0]*401))
        self.assertEqual(static['primary']['local']['status'], 'zero_motion_signal')

    def test_camera_only_motion_is_separate_and_compensated_signal_is_degenerate(self):
        envelope, motion = fixture()
        result = features(envelope, replace(motion, global_motion=motion.local_motion))
        self.assertAlmostEqual(result['primary']['local']['correlation'], 1)
        self.assertAlmostEqual(result['primary']['global']['correlation'], 1)
        self.assertIsNone(result['primary']['compensated']['correlation'])
        self.assertEqual(result['primary']['compensated']['status'], 'zero_motion_signal')
        self.assertTrue(result['signal_quality']['global_motion_supplied'])

    def test_original_camera_compensation_can_leave_a_relative_signal(self):
        envelope, motion = fixture()
        camera = [random.Random(i).uniform(0, 1) for i in range(401)]
        measured = [a+b for a, b in zip(motion.local_motion, camera)]
        result = features(envelope, replace(motion, local_motion=measured, global_motion=camera))
        self.assertAlmostEqual(result['primary']['compensated']['correlation'], 1)
        self.assertEqual(result['policy']['compensation'], 'signed_local_minus_caller_supplied_global_in_same_units')

    def test_occlusion_tiny_or_missing_visual_values_never_imply_silent(self):
        envelope, motion = fixture()
        for change in ({'occluded': [True]*401}, {'tiny': [True]*401},
                       {'local_motion': [None]*401, 'available': [False]*401}):
            result = features(envelope, replace(motion, **change))
            self.assertTrue(result['missing']['local'])
            self.assertEqual(result['primary']['local']['status'], 'insufficient_paired_evidence')
            self.assertEqual(result['signal_quality']['local_observed_usable_frames'], 0)
        result = features(envelope, replace(motion, occluded=[True]*401,
                                           global_motion=motion.local_motion))
        self.assertTrue(result['missing']['local'])
        self.assertFalse(result['missing']['global'])

    def test_missing_interval_is_not_interpolated_as_zero_or_across_gap(self):
        envelope, motion = fixture()
        mask = [True]*401
        for index in range(150, 220):
            mask[index] = False
        result = features(envelope, replace(motion, available=mask))
        self.assertAlmostEqual(result['primary']['local']['correlation'], 1)
        self.assertLess(result['primary']['local']['coverage_fraction'], .7)
        self.assertGreater(result['primary']['local']['coverage_fraction'], .3)

    def test_sparse_or_skipped_frames_cannot_masquerade_as_full_cadence(self):
        envelope, motion = fixture()
        sparse = replace(motion, original_frame_indices=[0, 1, 2, 3, 4],
                         pts=[1, 2001, 4001, 6001, 8001],
                         presentation_durations=['1']*5,
                         local_motion=[envelope.values[i] for i in (0, 100, 200, 300, 400)])
        result = features(envelope, sparse)
        self.assertTrue(result['missing']['local'])
        self.assertTrue(result['signal_quality']['insufficient_visual_cadence'])
        self.assertEqual(result['signal_quality']['intervals_exceeding_visual_gap'], 4)
        skipped_ids = [frame_id + (1 if index >= 200 else 0) for index, frame_id in enumerate(motion.original_frame_indices)]
        skipped = features(envelope, replace(motion, original_frame_indices=skipped_ids),
                           config=SynchronyConfig(grid_step_seconds='1/200'))
        self.assertEqual(skipped['signal_quality']['unobserved_original_frame_count'], 1)
        self.assertLess(skipped['primary']['local']['coverage_fraction'], 1)

    def test_oversampling_two_motion_observations_does_not_create_evidence(self):
        envelope, motion = fixture()
        motion = replace(motion, original_frame_indices=[0, 1], pts=[2201, 2281],
                         presentation_durations=['1/25', '1/25'], local_motion=[.1, 1.5])
        result = synchrony_features(envelope, motion, window_start_seconds='2201/2000',
                                    window_end_seconds='2281/2000', offset_seconds='0',
                                    config=SynchronyConfig(grid_step_seconds='1/1000'))
        self.assertEqual(result['timing']['grid_points'], 40)
        self.assertTrue(result['missing']['local'])

    def test_vfr_resampling_uses_actual_pts_and_preserves_original_ids(self):
        envelope, _ = fixture()
        times = [Fraction(2*i*10+1, 2000) for i in range(401)]
        envelope = replace(envelope, values=[1+2*float(t) for t in times])
        pts = [1]
        for i in range(130):
            pts.append(pts[-1] + (40, 60, 40, 80)[i % 4])
        durations = [str(Fraction(b-a, 2000)) for a, b in zip(pts, pts[1:])] + ['1/50']
        motion = MotionSeries('rec_fixture', list(range(600, 600+len(pts))), pts, '1/2000', durations,
                              [1+2*float(Fraction(p, 2000)) for p in pts])
        result = features(envelope, motion)
        self.assertAlmostEqual(result['primary']['local']['correlation'], 1)
        self.assertEqual(result['timing']['original_frame_indices'], list(range(600, 731)))
        self.assertNotIn('fps', result['timing'])

    def test_no_evidence_and_unverified_alignment_remain_unavailable(self):
        envelope, motion = fixture()
        no_motion = replace(motion, original_frame_indices=[], pts=[], presentation_durations=[], local_motion=[])
        result = features(envelope, no_motion)
        self.assertTrue(all(result['missing'].values()))
        self.assertEqual(result['signal_quality']['original_motion_frames'], 0)
        result = synchrony_features(envelope, motion, window_start_seconds='1', window_end_seconds='2')
        self.assertEqual(result['alignment_status'], 'unverified')
        self.assertTrue(all(result['missing'].values()))
        self.assertIsNone(result['timing']['audio_offset_seconds'])

    def test_nonzero_audio_origin_and_explicit_offset_have_auditable_sign(self):
        envelope, motion = fixture()
        envelope = replace(envelope, stream_start_seconds='10')
        aligned = synchrony_features(envelope, motion, window_start_seconds='2201/2000',
                                     window_end_seconds='5801/2000', offset_seconds='-10')
        self.assertAlmostEqual(aligned['primary']['local']['correlation'], 1)
        self.assertEqual(aligned['timing']['audio_stream_start_seconds'], '10')
        self.assertEqual(aligned['timing']['audio_offset_seconds'], '-10')
        uncorrected = features(envelope, motion)
        self.assertTrue(uncorrected['missing']['local'])
        self.assertEqual(uncorrected['signal_quality']['available_audio_grid_points'], 0)

    def test_multiple_sources_and_speech_like_overlay_do_not_gain_source_semantics(self):
        envelope, motion = fixture()
        result = features(envelope, motion, overlap_status='multiple_sources')
        self.assertAlmostEqual(result['primary']['local']['correlation'], 1)
        self.assertEqual(result['overlap_status'], 'multiple_sources')
        self.assertIn('speech_playback_or_music_may_drive_the_envelope', result['limitations'])
        self.assertIn('multiple_source_envelopes_are_not_individual_sources', result['limitations'])
        self.assertNotIn('candidate_scores', result)

    def test_invalid_clocks_provenance_and_lengths_are_rejected(self):
        envelope, motion = fixture()
        for change in ({'crop_provenance': 'enhanced'}, {'recording_id': 'other'},
                       {'pts': [1]*401}, {'time_base': '0'},
                       {'original_frame_indices': [0]*401}, {'local_motion': [1]},
                       {'global_motion': [1]}, {'pts': [0.0]*401}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                features(envelope, replace(motion, **change))
        for change in ({'sample_rate': True}, {'end_samples': [4011]*401},
                       {'start_samples': [0]*401}, {'stream_start_seconds': '1e999999999'},
                       {'available': [1]*401}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                features(replace(envelope, **change), motion)

    def test_nonfinite_corrupt_or_falsely_available_values_are_rejected(self):
        envelope, motion = fixture()
        for value in (float('nan'), float('inf'), True, -1):
            with self.subTest(value=value), self.assertRaises(ValueError):
                features(replace(envelope, values=[value]*401), motion)
        for value in (float('nan'), float('inf'), True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                features(envelope, replace(motion, local_motion=[value]*401, available=[False]*401))
        with self.assertRaises(ValueError):
            features(envelope, replace(motion, local_motion=[None]*401, available=[True]*401))
        with self.assertRaises(ValueError):
            features(envelope, replace(motion, local_motion=[1e308]*401, global_motion=[-1e308]*401))

    @unittest.skipUnless(importlib.util.find_spec('numpy'), 'NumPy array interoperability is optional')
    def test_existing_numpy_arrays_and_boolean_masks_keep_exact_clocks(self):
        import numpy as np
        envelope, motion = fixture()
        envelope = replace(envelope, start_samples=np.array(envelope.start_samples, dtype=np.int64),
                           end_samples=np.array(envelope.end_samples, dtype=np.int64),
                           values=np.array(envelope.values, dtype=np.float32),
                           available=np.ones(401, dtype=bool))
        motion = replace(motion, pts=np.array(motion.pts, dtype=np.int64),
                         original_frame_indices=np.array(motion.original_frame_indices, dtype=np.int64),
                         local_motion=np.array(motion.local_motion, dtype=np.float32),
                         available=np.ones(401, dtype=bool), occluded=np.zeros(401, dtype=bool))
        self.assertAlmostEqual(features(envelope, motion)['primary']['local']['correlation'], 1)

    def test_budgets_and_lag_policy_reject_unbounded_shift_fitting(self):
        envelope, motion = fixture()
        for config in (SynchronyConfig(fixed_lag_seconds='2'),
                       SynchronyConfig(diagnostic_lags_seconds=('0', '2')),
                       SynchronyConfig(diagnostic_lags_seconds=('0', '0')),
                       SynchronyConfig(max_input_points=10), SynchronyConfig(max_grid_points=10),
                       SynchronyConfig(grid_step_seconds='1/1000000'),
                       SynchronyConfig(minimum_paired_points=2)):
            with self.subTest(config=config), self.assertRaises(ValueError):
                features(envelope, motion, config=config)
        with self.assertRaises(ValueError):
            synchrony_features(envelope, motion, window_start_seconds='0', window_end_seconds='31')
        with self.assertRaises(ValueError):
            synchrony_features(envelope, motion, window_start_seconds=0.0, window_end_seconds='1')


if __name__ == '__main__':
    unittest.main()
