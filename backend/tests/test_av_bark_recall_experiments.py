"""Synthetic contracts for default-off recall/separation experiments."""
from fractions import Fraction
from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from backend.audio_visual.audio_preprocessing import (channel_model_views,channel_scoring_options,
    detection_views,fuse_score_windows,preprocessing_options)
from backend.audio_visual.baselines import Baseline
from backend.audio_visual.bark_decoding import decode_activity_bins, decoder_options
from backend.audio_visual.bark_results import (bark_analysis,_panns_classes,visual_gate_analysis,
    visual_gate_options)


GAIN = {
    'enabled': True,
    'mode': 'bounded_gain_parallel_view',
    'target_activity_dbfs': -18,
    'max_gain_db': 12,
    'peak_limit': .9,
    'min_activity_to_noise_db': 6,
    'frame_milliseconds': 20,
}
DECODER = {
    'enabled': True,
    'mode': 'hysteresis_valley_v1',
    'onset_threshold': .3,
    'offset_threshold': .2,
    'split_valley_threshold': .28,
    'split_min_drop': .2,
    'min_peak_distance_seconds': .4,
}
CHANNELS={'enabled':True,'mode':'mixture_and_channels_max','max_channels':2}
VISUAL_GATE={'enabled':True,'mode':'dog_activity_union_v1','dog_threshold':.3}


def rows(scores):
    return [{'start': Fraction(index, 2), 'end': Fraction(index, 2) + 1,
             'score': score, 'eligible': True}
            for index, score in enumerate(scores)]


def inspected():
    return {'audio': {'stream_index': 1, 'sample_rate': 1000, 'channels': 1,
                      'decoded_sample_frames': 4000, 'decoded_start_pts': 0,
                      'time_base': '1/1000', 'clock_status': 'available'},
            'video_pts': [{'index': 0, 'pts': 0, 'time_base': '1/1000', 'duration': '4'}],
            'container_start_seconds': '0'}


def window(start, score):
    classes = _panns_classes()
    values = [0.] * len(classes)
    values[next(index for index, row in enumerate(classes) if row['mid'] == '/m/05tny_')] = score
    return {'start_seconds': str(start), 'end_seconds': str(start + 1), 'scores': values}


class AudioPreprocessingTests(unittest.TestCase):
    def test_quiet_transient_adds_bounded_parallel_view_without_changing_original(self):
        waveform = np.full(32000, .001, dtype=np.float32)
        waveform[8000:8640] = .02
        before = waveform.copy()
        views, report = detection_views(waveform, 32000, GAIN)
        self.assertEqual(report['status'], 'applied_experimental_parallel_gain')
        self.assertEqual(len(views), 2)
        np.testing.assert_array_equal(waveform, before)
        np.testing.assert_array_equal(views[0], before)
        self.assertLessEqual(float(np.max(np.abs(views[1]))), GAIN['peak_limit'] + 1e-6)
        self.assertGreater(report['applied_gain_db'], 0)
        self.assertFalse(report['physical_snr_improvement_claimed'])

    def test_steady_noise_is_not_boosted_and_peak_limit_is_respected(self):
        noise = np.full(3200, .01, dtype=np.float32)
        views, report = detection_views(noise, 32000, GAIN)
        self.assertEqual((len(views), report['status']), (1, 'skipped_low_contrast'))
        peaked = noise.copy()
        peaked[0] = .89
        views, report = detection_views(peaked, 32000, GAIN)
        self.assertEqual(len(views), 1)
        self.assertEqual(report['status'], 'skipped_no_safe_gain')

    def test_invalid_or_implicit_options_are_rejected(self):
        for value in ({}, {'enabled': 1}, {'enabled': False, 'max_gain_db': 2},
                      {'enabled': True, 'mode': 'denoise'},
                      {**GAIN, 'max_gain_db': 30}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                preprocessing_options(value)

    def test_panns_adapter_keeps_baseline_and_fuses_parallel_view(self):
        calls = []

        class Tensor:
            def __init__(self, value):
                self.value = np.asarray(value)

            def __getitem__(self, item):
                return Tensor(self.value[item])

            def numpy(self):
                return self.value

        def infer(batch):
            calls.append(batch.copy())
            peak = float(np.max(np.abs(batch)))
            return {'clipwise_output': Tensor([[peak, peak / 2]])}

        model = object.__new__(Baseline)
        model.rate = 32000
        model.model = infer
        model.config = {'model': 'panns', 'window_seconds': 1, 'hop_seconds': 1,
                        'experimental_audio_preprocessing': GAIN}
        waveform = np.full(32000, .001, dtype='<f4')
        waveform[8000:8640] = .02
        fake_torch = SimpleNamespace(from_numpy=lambda value: value,
                                     maximum=lambda left, right: Tensor(np.maximum(left.value, right.value)),
                                     cat=lambda parts: Tensor(np.concatenate([part.value for part in parts])),
                                     inference_mode=nullcontext)
        with patch.dict('sys.modules', torch=fake_torch):
            result = model.score(waveform.tobytes())
        self.assertEqual((len(result), len(calls)), (1, 2))
        self.assertGreater(result[0]['scores'][0], .02)
        self.assertEqual(result[0]['experimental_audio_preprocessing']['view_count'], 2)

    def test_stereo_channel_views_retain_mixture_and_fuse_aligned_scores(self):
        stereo=np.zeros((32000,2),dtype='<f4');stereo[100:200,0]=.8;stereo[300:400,1]=.6
        views,report=channel_model_views(stereo.tobytes(),
            {'original_channels':2,'original_sample_rate':32000},32000,CHANNELS)
        self.assertEqual((len(views),report['channel_views']),(2,2))
        mixture=[{'start_seconds':'0','end_seconds':'1','right_padding_model_samples':0,'scores':[.2,.7]}]
        channels=[[{'start_seconds':'0','end_seconds':'1','right_padding_model_samples':0,'scores':[.8,.1]}],
                  [{'start_seconds':'0','end_seconds':'1','right_padding_model_samples':0,'scores':[.4,.9]}]]
        fused=fuse_score_windows(mixture,channels,report)
        self.assertEqual(fused[0]['scores'],[.8,.9])
        self.assertEqual(mixture[0]['scores'],[.2,.7])
        self.assertTrue(fused[0]['experimental_channel_scoring']['mixture_retained'])

    def test_invalid_channel_options_and_mono_source_abstain(self):
        for value in ({},{'enabled':1},{'enabled':False,'max_channels':2},
                      {'enabled':True,'mode':'unknown','max_channels':2},
                      {**CHANNELS,'max_channels':5}):
            with self.subTest(value=value),self.assertRaises(ValueError):channel_scoring_options(value)
        views,report=channel_model_views(np.zeros(100,dtype='<f4').tobytes(),
            {'original_channels':1,'original_sample_rate':32000},32000,CHANNELS)
        self.assertEqual((views,report['status']),((),'skipped_mono_source'))


class BarkDecoderTests(unittest.TestCase):
    def test_deep_valley_splits_dense_run_but_shallow_valley_does_not(self):
        split, report = decode_activity_bins(rows([.8, .25, .85]), DECODER)
        self.assertEqual(split, [(Fraction(0), Fraction(1)), (Fraction(1), Fraction(2))])
        self.assertEqual(report['split_count'], 1)
        joined, report = decode_activity_bins(rows([.8, .45, .85]), DECODER)
        self.assertEqual(joined, [(Fraction(0), Fraction(2))])
        self.assertEqual(report['split_count'], 0)

    def test_subthreshold_evidence_never_starts_a_public_event(self):
        spans, _ = decode_activity_bins(rows([.29, .25, .29]), DECODER)
        self.assertEqual(spans, [])
        ineligible = rows([.9])
        ineligible[0]['eligible'] = False
        self.assertEqual(decode_activity_bins(ineligible, DECODER)[0], [])

    def test_bark_result_integration_preserves_unknown_and_marks_unvalidated_grid(self):
        config = {'model': 'panns', 'experimental_bark_decoder': DECODER}
        result = bark_analysis(inspected(), config,
                               [window(Fraction(0), .8), window(Fraction(1, 2), .25),
                                window(Fraction(1), .85)])
        self.assertEqual(result['bark_count'], 2)
        self.assertEqual([(event['start_seconds'], event['end_seconds'])
                          for event in result['events']], [(0., 1.), (1., 2.)])
        self.assertTrue(all(event['source_status'] == 'unknown' for event in result['events']))
        self.assertEqual(result['boundary_status'], 'experimental_score_grid_unvalidated')
        self.assertEqual(result['experimental_decoding']['calibration_status'], 'unvalidated')

    def test_lowering_absolute_onset_below_existing_policy_is_rejected(self):
        for value in ({}, {'enabled': 1}, {'enabled': False, 'mode': 'hysteresis_valley_v1'},
                      {**DECODER, 'onset_threshold': .29},
                      {**DECODER, 'offset_threshold': .4}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                decoder_options(value)

    def test_private_visual_gate_uses_generic_dog_without_publishing_it_as_bark(self):
        classes=_panns_classes();values=[0.]*len(classes)
        values[next(i for i,row in enumerate(classes) if row['mid']=='/m/0bt9lr')]=.55
        windows=[{'start_seconds':'0','end_seconds':'1','scores':values}]
        strict=bark_analysis(inspected(),{'model':'panns'},windows)
        gated=visual_gate_analysis(inspected(),{'model':'panns','experimental_visual_gate':VISUAL_GATE},windows)
        self.assertEqual(strict['bark_count'],0)
        self.assertEqual(gated['bark_count'],1)
        self.assertEqual(gated['public_bark_count'],0)
        self.assertTrue(gated['private_visual_gate'])

    def test_invalid_private_visual_gate_options_are_rejected(self):
        for value in ({},{'enabled':1},{'enabled':False,'dog_threshold':.3},
                      {'enabled':True,'mode':'unknown','dog_threshold':.3},
                      {**VISUAL_GATE,'dog_threshold':.05}):
            with self.subTest(value=value),self.assertRaises(ValueError):visual_gate_options(value)


if __name__ == '__main__':
    unittest.main()
