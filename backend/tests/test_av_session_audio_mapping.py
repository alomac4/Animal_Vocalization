import unittest
import numpy as np

from scripts.measure_dog_session_audio_mapping import (
    log_rms_envelope, normalized_match, measure_envelopes, stream_origin,
)


class SessionAudioMappingTests(unittest.TestCase):
    def test_origins_are_explicit_and_conflicting_metadata_rejected(self):
        with self.assertRaises(ValueError):
            stream_origin({})
        with self.assertRaises(ValueError):
            stream_origin({'start_time': '1'}, '0')
        self.assertEqual(str(stream_origin({}, '0')[0]), '0')
        self.assertEqual(stream_origin({'start_time': '1.25'})[1], 'stream_metadata')

    def test_known_shift_survives_gain_and_dc(self):
        rng = np.random.default_rng(15)
        reference = rng.normal(size=4000)
        query = reference[137:937]
        result = normalized_match(reference * 2 + .4, query * 3 - .8)
        self.assertEqual(result['reference_envelope_index'], 137)
        self.assertAlmostEqual(result['correlation'], 1)
        self.assertLess(result['best_other_correlation'], .2)

    def test_repeated_content_retains_equally_strong_alternative(self):
        rng = np.random.default_rng(19)
        query = rng.normal(size=800)
        reference = np.r_[query, rng.normal(size=700), query]
        result = normalized_match(reference, query)
        self.assertAlmostEqual(result['correlation'], 1)
        self.assertAlmostEqual(result['best_other_correlation'], 1)
        self.assertGreater(abs(result['reference_envelope_index'] - result['best_other_reference_envelope_index']), 200)

    def test_fixed_queries_and_controls_are_reproducible_without_acceptance(self):
        rng = np.random.default_rng(29)
        session = rng.normal(size=12000)
        reference = np.r_[rng.normal(size=321), session * 2 + .7, rng.normal(size=901)]
        result = measure_envelopes(reference, session)
        self.assertEqual(result, measure_envelopes(reference, session))
        self.assertEqual([r['relative_offset_seconds'] for r in result['rows']], ['321/100'] * 5)
        self.assertEqual([r['session_envelope_start_index'] for r in result['rows']], [1000, 3000, 5000, 7000, 9000])
        self.assertTrue(all(r['shuffled_200ms_blocks_best_correlation'] < .25 for r in result['rows']))
        self.assertEqual(result['offset_span_seconds'], '0')
        self.assertIsNone(result['accepted_offset_seconds'])
        self.assertFalse(result['physical_camera_alignment_verified'])
        self.assertFalse(result['visible_source_labels_inferred'])

    def test_ambiguous_consistent_offset_is_still_not_accepted(self):
        rng = np.random.default_rng(21)
        session = rng.normal(size=4000)
        result = measure_envelopes(np.r_[session, session], session)
        self.assertIsNone(result['accepted_offset_seconds'])
        self.assertTrue(all(r['best_other_correlation'] > .999 for r in result['rows']))

    def test_silence_nonfinite_and_invalid_support_are_rejected(self):
        for reference, query in [(np.zeros(100), np.ones(10)),
                                 (np.arange(100), np.ones(10)),
                                 (np.ones(100), np.arange(10)),
                                 (np.arange(2), np.arange(10)),
                                 (np.r_[np.nan, np.ones(99)], np.arange(10))]:
            with self.subTest(reference=reference.shape, query=query.shape):
                with self.assertRaises(ValueError):
                    normalized_match(reference, query)
        with self.assertRaises(ValueError):
            measure_envelopes(np.arange(1000), np.arange(1000), query_seconds=20)

    def test_bandlimited_envelope_preserves_shape_under_gain_and_dc(self):
        rng = np.random.default_rng(51)
        carrier = rng.normal(size=5 * 8000)
        modulation = .3 + .2 * np.sin(np.arange(len(carrier)) / 1700)
        audio = carrier * modulation
        first = log_rms_envelope(audio)
        second = log_rms_envelope(3 * audio + .4)
        # Remove filter-edge supports; the log-gain is a constant offset.
        np.testing.assert_allclose((second-first)[20:-20], np.log(3), atol=1e-8)


if __name__ == '__main__':
    unittest.main()
