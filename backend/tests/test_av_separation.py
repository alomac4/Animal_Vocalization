from dataclasses import replace
import math
import threading
import time
import unittest

import numpy as np

from backend.audio_visual.separation import (
    AudioWindow, CleanReference, SeparationCancelled, SeparationConfig, SeparationError,
    SourceStream, assess_quality, separate_window, si_sdr, validate_sources,
)


def signals(channels=1):
    # Orthogonal periodic signals with exact synthetic provenance, no animal class claim.
    t = np.arange(1024)/1024
    first = .2*np.sin(2*np.pi*7*t)
    second = .15*np.sin(2*np.pi*31*t)
    if channels == 2:
        first = np.stack([first, .2*np.cos(2*np.pi*7*t)], axis=1)
        second = np.stack([second, .15*np.cos(2*np.pi*31*t)], axis=1)
    else:
        first, second = first[:, None], second[:, None]
    return first, second


def window(channels=1):
    a, b = signals(channels)
    return AudioWindow('rec', 'event', 100, 1124, 1024, channels, 2048, a+b)


def source(sid, samples, win=None, **kw):
    win = win or window(samples.shape[1])
    return SourceStream(sid, win.recording_id, win.event_id, win.start_sample, win.end_sample,
                        win.sample_rate, win.channels, samples, **kw)


def reference(rid, samples, win=None, intervals=()):
    win = win or window(samples.shape[1])
    return CleanReference(rid, win.start_sample, win.end_sample, win.sample_rate, win.channels, samples,
                          {'kind': 'clean_reference_stem', 'label_source': 'synthetic_ground_truth'}, intervals)


class Operation:
    def __init__(self, outputs=None, cancel_during_poll=False):
        self.outputs = outputs
        self.cancelled = False
        self.cancel_during_poll = cancel_during_poll
        self.event = None

    def poll(self, timeout_seconds):
        if self.cancel_during_poll:
            self.event.set()
        if self.outputs is None:
            time.sleep(min(timeout_seconds, .002))
        return self.outputs

    def cancel(self):
        self.cancelled = True


class Adapter:
    adapter_id = 'synthetic_test_adapter'
    adapter_version = 'test1'
    checkpoint_sha256 = None
    preprocessing = {'kind': 'synthetic_test_operation_not_a_separator_model'}

    def __init__(self, operation):
        self.operation = operation
        self.started = False

    def start(self, audio_window, *, cancel_event, deadline):
        self.started = True
        self.operation.event = cancel_event
        if audio_window.samples.flags.writeable:
            raise AssertionError('Input ownership must be immutable')
        return self.operation


class GateTests(unittest.TestCase):
    def test_default_off_never_calls_adapter_and_single_source_not_requested(self):
        adapter = Adapter(Operation())
        result = separate_window(window(), adapter=adapter, context={'overlap_status': 'confirmed_overlap'})
        self.assertEqual(result['status'], 'disabled')
        self.assertFalse(adapter.started)
        result = separate_window(window(), adapter=adapter,
                                 config=SeparationConfig(enabled=True),
                                 context={'overlap_status': 'single_source_candidate'})
        self.assertEqual(result['status'], 'not_requested')
        self.assertFalse(adapter.started)
        absent = separate_window(window(), config=SeparationConfig(enabled=True), context={'ambiguous': True})
        self.assertEqual(absent['status'], 'unavailable_no_adapter')
        self.assertFalse(absent['enrollment_eligible'])

    def test_unordered_slots_keep_hashes_and_unknown_count_not_individuals(self):
        a, b = signals()
        # Dog/bird/speech are supplied scenario tags, never inferred from these tones.
        outputs = [source('slot_b', b, metadata={'scenario_tags': ['dog', 'bird', 'speech']}), source('slot_a', a)]
        adapter = Adapter(Operation(outputs))
        result = separate_window(window(), adapter=adapter, config=SeparationConfig(enabled=True), context={'noisy': True})
        self.assertEqual(result['source_count_status'], 'unknown')
        self.assertEqual([s.source_stream_id for s in result['sources']], ['slot_b', 'slot_a'])
        self.assertEqual(len(result['source_metadata']), 2)
        self.assertFalse(result['enrollment_eligible'])
        self.assertIsNone(result['quality'])
        self.assertIn('preprocessing_sha256', result['provenance'])
        self.assertFalse(result['sources'][0].samples.flags.writeable)
        b[0, 0] = 99
        self.assertNotEqual(result['sources'][0].samples[0, 0], 99)

    def test_cancellation_and_timeout_cancel_operation_and_reject_late_outputs(self):
        cancel = threading.Event()
        cancel.set()
        adapter = Adapter(Operation())
        with self.assertRaises(SeparationCancelled):
            separate_window(window(), adapter=adapter, config=SeparationConfig(enabled=True),
                            context={'ambiguous': True}, cancel_event=cancel)
        self.assertFalse(adapter.started)
        operation = Operation(cancel_during_poll=True)
        with self.assertRaises(SeparationCancelled):
            separate_window(window(), adapter=Adapter(operation), config=SeparationConfig(enabled=True), context={'noisy': True})
        self.assertTrue(operation.cancelled)
        operation = Operation()
        with self.assertRaisesRegex(SeparationError, 'deadline'):
            separate_window(window(), adapter=Adapter(operation),
                            config=SeparationConfig(enabled=True, timeout_seconds=.005, poll_seconds=.002),
                            context={'noisy': True})
        self.assertTrue(operation.cancelled)

    def test_late_adapter_output_and_input_mutation_are_rejected(self):
        a, _ = signals()
        class Late(Operation):
            def poll(self, timeout_seconds):
                time.sleep(.01)
                return self.outputs
        operation = Late([source('a', a)])
        with self.assertRaisesRegex(SeparationError, 'deadline'):
            separate_window(window(), adapter=Adapter(operation),
                            config=SeparationConfig(enabled=True, timeout_seconds=.005, poll_seconds=.002),
                            context={'ambiguous': True})
        self.assertTrue(operation.cancelled)
        class Mutating(Adapter):
            def start(self, audio_window, *, cancel_event, deadline):
                audio_window.samples.flags.writeable = True
                audio_window.samples[0, 0] = .5
                return self.operation
        operation = Operation([source('a', a)])
        with self.assertRaisesRegex(SeparationError, 'changed the canonical'):
            separate_window(window(), adapter=Mutating(operation), config=SeparationConfig(enabled=True),
                            context={'ambiguous': True})
        self.assertTrue(operation.cancelled)

    def test_window_count_rate_offset_gain_clipping_and_identity_checks(self):
        a, b = signals()
        base = source('a', a)
        for changed in (replace(base, sample_rate=16000), replace(base, channels=2),
                        replace(base, end_sample=1123), replace(base, start_sample=101),
                        replace(base, samples=a[:-1]), replace(base, applied_gain=float('nan')),
                        replace(base, metadata={'profile_id': 'pet'})):
            with self.subTest(changed=changed.source_stream_id), self.assertRaises(ValueError):
                validate_sources(window(), [changed])
        with self.assertRaises(ValueError):
            validate_sources(window(), [base, base])
        with self.assertRaises(ValueError):
            validate_sources(window(), [base], SeparationConfig(known_source_count=2))
        with self.assertRaises(ValueError):
            separate_window(window(), config=SeparationConfig(max_window_seconds=.5))
        with self.assertRaises(ValueError):
            validate_sources(window(), [replace(base, samples='some/path.wav')])
        clipped = source('clipped', a*10)
        result = separate_window(window(), adapter=Adapter(Operation([clipped])),
                                 config=SeparationConfig(enabled=True), context={'noisy': True})
        self.assertGreater(result['source_metadata'][0]['signal']['full_scale_value_count'], 0)
        self.assertFalse(result['enrollment_eligible'])


class QualityTests(unittest.TestCase):
    def test_analytic_si_sdr_and_si_sdri(self):
        a, b = signals()
        # Orthogonal equal-amplitude noise at 1/10 target amplitude gives exactly20dB.
        noise = b*(.2/.15)*.1
        self.assertAlmostEqual(si_sdr(a, a+noise)['value_db'], 20, places=9)
        self.assertAlmostEqual(si_sdr(a, 3*(a+noise))['value_db'], 20, places=9)
        report = assess_quality(window(), [source('a', a+.1*b), source('b', b+.1*a)],
                                references=[reference('ref_a', a), reference('ref_b', b)])
        self.assertTrue(report['complete_reference_slot_assignment'])
        self.assertAlmostEqual(report['mean_si_sdri_db'], 20, places=8)
        self.assertFalse(report['enrollment_eligible'])

    def test_source_permutation_is_matched_by_reference_not_slot_order(self):
        a, b = signals()
        report = assess_quality(window(), [source('first_slot', b+.1*a), source('second_slot', a+.1*b)],
                                references=[reference('ref_a', a), reference('ref_b', b)])
        mapping = {row['reference_id']: row['source_stream_id'] for row in report['matches']}
        self.assertEqual(mapping, {'ref_a': 'second_slot', 'ref_b': 'first_slot'})
        self.assertTrue(all(row['si_sdri_db'] is not None for row in report['matches']))

    def test_missing_refs_never_substitute_mixture_and_reference_misuse_rejected(self):
        a, b = signals()
        report = assess_quality(window(), [source('a', a)])
        self.assertEqual(report['status'], 'not_available_missing_clean_references')
        self.assertIsNone(report['mean_si_sdri_db'])
        for bad in ([window().samples], ['clean.wav'], [reference('mixture', window().samples)],
                    [reference('scaled_mix', window().samples*2)]):
            with self.subTest(bad_type=type(bad[0]).__name__), self.assertRaises(ValueError):
                assess_quality(window(), [source('a', a)], references=bad)
        ref = reference('a', a)
        with self.assertRaises(ValueError):
            assess_quality(window(), [source('a', a)], references=[ref, ref])
        with self.assertRaises(ValueError):
            assess_quality(window(), [source('a', a)], references=[replace(ref, sample_rate=48000)])
        with self.assertRaises(ValueError):
            assess_quality(window(), [source('a', a)], references=[replace(ref, provenance={'kind': 'clean_reference_stem', 'label_source': 'acoustic_match'})])

    def test_silence_zero_estimate_perfect_projection_explicit_null(self):
        a, b = signals()
        silence = np.zeros_like(a)
        self.assertEqual(si_sdr(silence, a)['status'], 'unavailable_zero_reference_energy')
        self.assertEqual(si_sdr(a, silence)['status'], 'unavailable_zero_estimate_energy')
        perfect = si_sdr(a, a)
        self.assertEqual(perfect['status'], 'perfect_projection_zero_residual')
        self.assertIsNone(perfect['value_db'])
        report = assess_quality(window(), [source('zero', silence)], references=[reference('a', a)])
        self.assertEqual(report['unmatched_reference_ids'], ['a'])
        self.assertEqual(report['unmatched_source_stream_ids'], ['zero'])
        self.assertIsNone(report['mean_si_sdri_db'])
        self.assertEqual(report['unavailable_reference_pairs'][0]['status'], 'unavailable_zero_estimate_energy')
        all_zero = replace(window(), samples=silence)
        report = assess_quality(all_zero, [source('zero', silence, all_zero)], references=[reference('silent', silence, all_zero)])
        self.assertIsNone(report['mean_si_sdri_db'])
        self.assertEqual(report['matches'], [])

    def test_activity_leakage_and_tail_retention_are_reference_diagnostics(self):
        a, b = signals()
        values = a+.1*b
        values[-100:] = 0
        refs = [reference('a', a, intervals=((100, 500), (1024, 1124))), reference('b', b)]
        report = assess_quality(window(), [source('a', values), source('b', b+.1*a)], references=refs)
        pair = next(row for row in report['matches'] if row['reference_id'] == 'a')
        self.assertEqual(pair['activity_retention']['intervals'][-1]['estimate_rms'], 0)
        self.assertEqual(pair['tail_retention']['intervals'][0]['estimate_rms'], 0)
        self.assertIsNotNone(pair['other_reference_projection_fraction']['b'])
        self.assertIsNone(next(row for row in report['matches'] if row['reference_id']=='b')['activity_retention'])
        invalid = reference('a', a, intervals=((99, 500),))
        with self.assertRaises(ValueError):
            assess_quality(window(), [source('a', a)], references=[invalid])

    def test_wrong_source_count_prevents_mean_and_stereo_preserves_channels(self):
        a, b = signals()
        report = assess_quality(window(), [source('one', a+.1*b)], references=[reference('a', a), reference('b', b)])
        self.assertFalse(report['complete_reference_slot_assignment'])
        self.assertEqual(len(report['unmatched_reference_ids']), 1)
        self.assertIsNone(report['mean_si_sdri_db'])
        a, b = signals(2)
        report = assess_quality(window(2), [source('a', a+.1*b), source('b', b+.1*a)],
                                references=[reference('a', a), reference('b', b)])
        self.assertAlmostEqual(report['mean_si_sdri_db'], 20, places=8)
        self.assertEqual(report['matches'][0]['source_signal']['sample_value_count'], 2048)


if __name__ == '__main__':
    unittest.main()
