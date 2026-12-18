"""Unit tests for scripts.bark_peaks envelope / isolate / decode / metrics.

Synthetic signals only (tone bursts, impulses, seeded white noise): no DogSpeak
audio is read and nothing here measures real bark-counting accuracy.  numpy +
standard library; scipy is used only, when installed, to cross-check the numpy
resampler.
"""
import itertools
import math
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from scripts.bark_peaks import BAND_HZ, FRAME_SECONDS, HOP, N_FFT, SAMPLE_RATE
from scripts.bark_peaks.decode import estimate_bounds, pick_peaks, rule_based_peaks
from scripts.bark_peaks.envelope import (band_envelope_db, frame_times, read_audio,
                                         resample_poly, to_mono_16k)
from scripts.bark_peaks.isolate import (REASONS, IsolatedBark, find_isolated_barks,
                                        local_maxima, peak_prominences, raw_peak_frame,
                                        summarize_timings)
from scripts.bark_peaks.metrics import (count_metrics, evaluate_items, event_metrics, gap_bin,
                                        match_events, read_audacity_labels)

try:
    from scipy import signal as scipy_signal
except ImportError:  # pragma: no cover - depends on the environment
    scipy_signal = None

DB_PER_NEPER_POWER = 10.0 / math.log(10.0)


def burst(total_s, peak_s, rise_sigma_s, fall_sigma_s, amp=0.5, freq_hz=1000.0):
    """Tone with an asymmetric Gaussian amplitude envelope peaking at ``peak_s``."""
    t = np.arange(int(round(total_s * SAMPLE_RATE))) / SAMPLE_RATE
    sigma = np.where(t < peak_s, rise_sigma_s, fall_sigma_s)
    return amp * np.exp(-0.5 * ((t - peak_s) / sigma) ** 2) * np.sin(2 * np.pi * freq_hz * t)


def crossing_offset(sigma_s, drop_db=20.0):
    """Offset from the peak where a Gaussian-amplitude burst's POWER is ``drop_db`` lower."""
    return sigma_s * math.sqrt(drop_db / DB_PER_NEPER_POWER)


def noise(total_s, amp=1e-4, seed=0):
    return amp * np.random.default_rng(seed).standard_normal(int(round(total_s * SAMPLE_RATE)))


class EnvelopeTests(unittest.TestCase):
    def test_frame_count_and_times(self):
        for n in (0, 1, HOP - 1, HOP, HOP + 1, 16000, 16001, 33333):
            env = band_envelope_db(np.zeros(n))
            self.assertEqual(env.shape, (1 + n // HOP,))
        self.assertEqual(band_envelope_db(np.zeros(1000), hop=100, n_fft=256).shape, (11,))
        times = frame_times(4)
        np.testing.assert_allclose(times, [0.0, 0.01, 0.02, 0.03])
        self.assertAlmostEqual(FRAME_SECONDS, HOP / SAMPLE_RATE)
        self.assertEqual((SAMPLE_RATE, HOP, N_FFT), (16000, 160, 512))

    def test_silence_reads_minus_120_db(self):
        np.testing.assert_allclose(band_envelope_db(np.zeros(800)), -120.0)
        np.testing.assert_allclose(band_envelope_db(np.zeros(0)), [-120.0])

    def test_frames_are_centred_on_i_times_hop(self):
        for smooth, frames in ((1, (0, 1, 2, 25, 40, 49)), (3, (1, 2, 25, 40, 49))):
            for k in frames:
                x = np.zeros(8000)
                x[k * HOP] = 1.0
                env = band_envelope_db(x, smooth_frames=smooth)
                self.assertEqual(int(np.argmax(env)), k, (smooth, k))
        # Zero power beyond the ends: smoothing attenuates edge frames.
        flat = band_envelope_db(np.ones(8000) * np.sin(np.arange(8000) * 2 * np.pi * 1000 / SAMPLE_RATE))
        self.assertLess(flat[-1], flat[25] - 1.0)

    def test_band_level_calibration_and_band_limit(self):
        t = np.arange(SAMPLE_RATE) / SAMPLE_RATE
        inside = band_envelope_db(0.5 * np.sin(2 * np.pi * 1000.0 * t))
        outside = band_envelope_db(0.5 * np.sin(2 * np.pi * 100.0 * t))
        middle = slice(10, -10)
        np.testing.assert_allclose(inside[middle], 10 * math.log10(0.5 ** 2 / 2), atol=0.1)
        self.assertGreater(float(np.min(inside[middle] - outside[middle])), 30.0)
        self.assertEqual(BAND_HZ, (300.0, 6000.0))

    def test_smooth_frames_must_be_odd(self):
        with self.assertRaises(ValueError):
            band_envelope_db(np.zeros(1000), smooth_frames=2)

    def test_to_mono_16k_channels_and_dtype(self):
        stereo = np.stack([np.ones(100), np.zeros(100)], axis=1)
        mono = to_mono_16k(stereo, SAMPLE_RATE)
        self.assertEqual(mono.dtype, np.float32)
        np.testing.assert_allclose(mono, 0.5)
        np.testing.assert_allclose(to_mono_16k(np.arange(5.0), SAMPLE_RATE), np.arange(5.0))
        with self.assertRaises(ValueError):
            to_mono_16k(np.zeros((2, 2, 2)), SAMPLE_RATE)

    def test_resampling_preserves_a_tone(self):
        for rate in (48000, 44100, 8000):
            t = np.arange(rate // 2) / rate
            out = to_mono_16k(0.5 * np.sin(2 * np.pi * 1000.0 * t), rate)
            self.assertEqual(out.size, -(-(rate // 2) * SAMPLE_RATE // rate))
            t16 = np.arange(out.size) / SAMPLE_RATE
            middle = slice(800, -800)
            np.testing.assert_allclose(out[middle], 0.5 * np.sin(2 * np.pi * 1000.0 * t16)[middle],
                                       atol=2e-3)

    @unittest.skipIf(scipy_signal is None, 'scipy not installed')
    def test_resample_poly_matches_scipy(self):
        x = np.random.default_rng(3).standard_normal(5000)
        for up, down in ((1, 3), (160, 441), (2, 1), (3, 2)):
            ours = resample_poly(x, up, down)
            ref = scipy_signal.resample_poly(x, up, down)
            self.assertEqual(ours.shape, ref.shape)
            np.testing.assert_allclose(ours, ref, atol=1e-9)

    def test_read_audio_pcm_wav_without_soundfile(self):
        with tempfile.TemporaryDirectory() as folder:
            path16 = Path(folder) / 'stereo16.wav'
            pcm = np.array([[0, 16384], [-32768, 32767], [1, -1]], dtype='<i2')
            with wave.open(str(path16), 'wb') as stream:
                stream.setnchannels(2)
                stream.setsampwidth(2)
                stream.setframerate(16000)
                stream.writeframes(pcm.tobytes())
            audio, rate = read_audio(path16)
            self.assertEqual(rate, 16000)
            self.assertEqual(audio.dtype, np.float32)
            np.testing.assert_allclose(audio, pcm / 32768.0)

            path24 = Path(folder) / 'mono24.wav'
            values = np.array([0, 1, -1, 8388607, -8388608, 4194304], dtype=np.int64)
            raw = b''.join(int(v & 0xFFFFFF).to_bytes(3, 'little') for v in values)
            with wave.open(str(path24), 'wb') as stream:
                stream.setnchannels(1)
                stream.setsampwidth(3)
                stream.setframerate(44100)
                stream.writeframes(raw)
            audio, rate = read_audio(path24)
            self.assertEqual((rate, audio.shape), (44100, (6, 1)))
            np.testing.assert_allclose(audio[:, 0], values / 8388608.0, rtol=1e-6)


class PeakHelperTests(unittest.TestCase):
    def test_local_maxima_and_prominence(self):
        x = np.array([0, 2, 1, 3, 3, 3, 0, 1, 0, 5], dtype=float)
        np.testing.assert_array_equal(local_maxima(x), [1, 4, 7])
        np.testing.assert_array_equal(local_maxima(x, include_edges=True), [1, 4, 7, 9])
        np.testing.assert_allclose(peak_prominences(x, [1, 4, 7]), [1.0, 3.0, 1.0])

    def test_raw_peak_frame(self):
        raw = np.array([0, 1, 5, 4, 6, 2, 0], dtype=float)
        self.assertEqual(raw_peak_frame(raw, 3, 1), 4)
        self.assertEqual(raw_peak_frame(raw, 3, 1, 0, 3), 2)
        self.assertEqual(raw_peak_frame(np.array([1.0, 3.0, 3.0]), 1, 1), 1)   # tie: closest


class IsolationTests(unittest.TestCase):
    def test_single_bark_is_accepted_with_rise_and_fall_within_one_frame(self):
        peak, rise_sigma, fall_sigma = 0.6, 0.03, 0.06
        x = burst(1.5, peak, rise_sigma, fall_sigma) + noise(1.5)
        barks, reasons = find_isolated_barks(x)
        self.assertEqual(len(barks), 1, reasons)
        self.assertEqual(sorted(reasons), sorted(REASONS))
        self.assertEqual(sum(reasons.values()), 0, reasons)
        bark = barks[0]
        self.assertLessEqual(abs(bark.peak_s - peak), FRAME_SECONDS)
        self.assertEqual(int(round(bark.peak_s / FRAME_SECONDS)), int(round(peak / FRAME_SECONDS)))
        self.assertLessEqual(abs(bark.rise_s - crossing_offset(rise_sigma)), FRAME_SECONDS)
        self.assertLessEqual(abs(bark.fall_s - crossing_offset(fall_sigma)), FRAME_SECONDS)
        # Start/end come from interpolated crossings of the unsmoothed envelope.
        self.assertLessEqual(abs(bark.start_s - (peak - crossing_offset(rise_sigma))), FRAME_SECONDS / 2)
        self.assertLessEqual(abs(bark.end_s - (peak + crossing_offset(fall_sigma))), FRAME_SECONDS / 2)
        self.assertAlmostEqual(bark.duration_s, bark.rise_s + bark.fall_s)
        self.assertTrue(bark.start_s <= bark.peak_s <= bark.end_s)
        self.assertAlmostEqual(bark.cut_start_s, bark.start_s - 0.05)
        self.assertAlmostEqual(bark.cut_end_s, bark.end_s + 0.05)
        self.assertGreaterEqual(bark.peak_db - bark.floor_db, 20.0)

    def test_two_separated_barks_in_one_clip(self):
        x = (burst(1.8, 0.5, 0.02, 0.04) + burst(1.8, 1.2, 0.02, 0.04, amp=0.25)
             + noise(1.8))
        barks, reasons = find_isolated_barks(x)
        self.assertEqual(len(barks), 2, reasons)
        self.assertLess(abs(barks[0].peak_s - 0.5), FRAME_SECONDS)
        self.assertLess(abs(barks[1].peak_s - 1.2), FRAME_SECONDS)

    def test_two_close_bursts_are_multiple_peaks(self):
        # 60 ms apart: one region with a second prominent peak; 90 ms apart: two
        # regions without the required quiet between them.
        for gap in (0.06, 0.09):
            x = burst(1.5, 0.6, 0.012, 0.012) + burst(1.5, 0.6 + gap, 0.012, 0.012, amp=0.4) + noise(1.5)
            barks, reasons = find_isolated_barks(x)
            self.assertEqual(barks, [], gap)
            self.assertGreaterEqual(reasons['multiple_peaks'], 1, (gap, reasons))

    def test_burst_touching_an_edge_is_truncated(self):
        for peak in (0.005, 0.995):
            x = burst(1.0, peak, 0.03, 0.03) + noise(1.0)
            barks, reasons = find_isolated_barks(x)
            self.assertEqual(barks, [], peak)
            self.assertGreaterEqual(reasons['truncated'], 1, (peak, reasons))

    def test_clip_edge_does_not_count_as_quiet(self):
        x = burst(1.0, 0.06, 0.01, 0.02) + noise(1.0)
        barks, reasons = find_isolated_barks(x)
        self.assertEqual(barks, [])
        self.assertEqual(reasons['truncated'], 1, reasons)
        relaxed, _ = find_isolated_barks(x, min_quiet_s=0.01)
        self.assertEqual(len(relaxed), 1)
        self.assertGreaterEqual(relaxed[0].start_s, 0.02)
        self.assertAlmostEqual(relaxed[0].cut_start_s, 0.0)

    def test_low_snr_silent_and_duration_rejections(self):
        loud_noise = burst(1.5, 0.6, 0.03, 0.06) + noise(1.5, amp=0.1)
        barks, reasons = find_isolated_barks(loud_noise)
        self.assertEqual(barks, [])
        self.assertGreaterEqual(reasons['low_snr'], 1, reasons)

        for silent in (np.zeros(16000), np.zeros(0)):
            barks, reasons = find_isolated_barks(silent)
            self.assertEqual((barks, reasons['silent']), ([], 1))

        x = burst(1.5, 0.6, 0.03, 0.06) + noise(1.5)
        barks, reasons = find_isolated_barks(x, min_duration_s=0.5)
        self.assertEqual((barks, reasons['too_short']), ([], 1))
        barks, reasons = find_isolated_barks(x, max_duration_s=0.1)
        self.assertEqual((barks, reasons['too_long']), ([], 1))

    def test_summarize_timings(self):
        barks = [IsolatedBark(0.0, 0.02, 0.10, 0.0, 0.15, -10.0, -60.0),
                 IsolatedBark(1.0, 1.04, 1.20, 0.95, 1.25, -12.0, -60.0),
                 {'start_s': 2.0, 'peak_s': 2.03, 'end_s': 2.09}]
        summary = summarize_timings(barks, groups=['a', 'b', 'a'])
        self.assertEqual(summary['rise_ms']['n'], 3)
        self.assertAlmostEqual(summary['rise_ms']['median'], 30.0)
        self.assertAlmostEqual(summary['fall_ms']['mean'], (80.0 + 160.0 + 60.0) / 3)
        self.assertAlmostEqual(summary['duration_ms']['p90'], float(np.percentile([100, 200, 90], 90)))
        self.assertEqual(sorted(summary['by_group']), ['a', 'b'])
        self.assertAlmostEqual(summary['by_group']['a']['rise_ms']['mean'], 25.0)
        self.assertEqual(summary['by_group']['b']['fall_ms']['n'], 1)
        self.assertNotIn('by_group', summarize_timings(barks))
        self.assertIsNone(summarize_timings([])['rise_ms']['median'])
        with self.assertRaises(ValueError):
            summarize_timings(barks, groups=['a'])


class DecodeTests(unittest.TestCase):
    def prob(self):
        p = np.zeros(60)
        p[0], p[10], p[13], p[30], p[37], p[50] = 0.95, 0.9, 0.8, 0.7, 0.6, 0.4
        return p

    def test_pick_peaks_threshold_and_spacing(self):
        p = self.prob()
        np.testing.assert_array_equal(pick_peaks(p), [0, 10, 30, 37])
        np.testing.assert_array_equal(pick_peaks(p, min_distance_frames=8), [0, 10, 30])
        np.testing.assert_array_equal(pick_peaks(p, threshold=0.3, min_distance_frames=1),
                                      [0, 10, 13, 30, 37, 50])
        self.assertEqual(pick_peaks(p).dtype, np.int64)
        tie = np.zeros(30)
        tie[[20, 23]] = 0.8
        np.testing.assert_array_equal(pick_peaks(tie), [20])
        flat = np.zeros(30)
        flat[10:13] = 0.8
        np.testing.assert_array_equal(pick_peaks(flat), [11])
        self.assertEqual(pick_peaks(np.zeros(0)).size, 0)

    def test_pick_peaks_activity_gate_applies_before_spacing(self):
        p = self.prob()
        activity = np.ones(60)
        activity[30] = 0.1
        np.testing.assert_array_equal(pick_peaks(p, activity_prob=activity, activity_threshold=0.5),
                                      [0, 10, 37])
        np.testing.assert_array_equal(pick_peaks(p, activity_prob=activity), [0, 10, 30, 37])
        activity = np.ones(60)
        activity[10] = 0.1
        np.testing.assert_array_equal(pick_peaks(p, activity_prob=activity, activity_threshold=0.5),
                                      [0, 13, 30, 37])
        with self.assertRaises(ValueError):
            pick_peaks(p, activity_threshold=0.5)

    def test_estimate_bounds_clamping(self):
        peaks = [0.5, 0.02, 0.4, 0.59]
        bounds = estimate_bounds(peaks, rise_s=0.03, fall_s=0.1, duration_s=0.6)
        self.assertEqual([b[1] for b in bounds], peaks)                 # input order kept
        expected = {0.02: (0.0, 0.02, 0.12), 0.4: (0.37, 0.4, 0.45),
                    0.5: (0.47, 0.5, 0.545), 0.59: (0.56, 0.59, 0.6)}
        for start, peak, end in bounds:
            np.testing.assert_allclose((start, peak, end), expected[peak], atol=1e-12)
            self.assertTrue(0.0 <= start <= peak <= end <= 0.6)
        ordered = sorted(bounds, key=lambda b: b[1])
        for first, second in zip(ordered, ordered[1:]):
            self.assertLessEqual(first[2], second[0] + 1e-12)
        raw = estimate_bounds(peaks, rise_s=0.03, fall_s=0.1, clamp=False)
        np.testing.assert_allclose(raw[1], (-0.01, 0.02, 0.12))
        np.testing.assert_allclose(raw[0], (0.47, 0.5, 0.6))
        self.assertEqual(estimate_bounds([], rise_s=0.03, fall_s=0.1, duration_s=1.0), [])
        unbounded = estimate_bounds([0.01], rise_s=0.03, fall_s=0.1)
        np.testing.assert_allclose(unbounded[0], (0.0, 0.01, 0.11))

    def test_rule_based_peaks(self):
        x = noise(1.8, amp=1e-3)
        for peak in (0.3, 0.8, 1.4):
            x = x + burst(1.8, peak, 0.02, 0.04)
        times = rule_based_peaks(x)
        self.assertEqual(len(times), 3, times)
        np.testing.assert_allclose(times, [0.3, 0.8, 1.4], atol=0.02)
        self.assertEqual(rule_based_peaks(np.zeros(16000)).size, 0)
        self.assertEqual(rule_based_peaks(noise(1.0, amp=1e-3)).size, 0)


def brute_force_match(ref, est, tol):
    best = (0, 0.0)
    for k in range(min(len(ref), len(est)), 0, -1):
        for refs in itertools.combinations(range(len(ref)), k):
            for ests in itertools.permutations(range(len(est)), k):
                gaps = [abs(est[j] - ref[i]) for i, j in zip(refs, ests)]
                if all(g <= tol + 1e-9 for g in gaps):
                    cost = sum(gaps)
                    if k > best[0] or (k == best[0] and cost < best[1]):
                        best = (k, cost)
        if best[0] == k:
            return best
    return best


class MetricTests(unittest.TestCase):
    def test_match_events_beats_greedy_nearest(self):
        # Greedy closest-first pairs ref 0.05 with est 0.04 and then finds nothing.
        pairs = match_events([0.0, 0.05], [0.04, 0.09], 0.05)
        self.assertEqual(pairs, [(0, 0), (1, 1)])

    def test_match_events_minimises_cost_among_maximum_matchings(self):
        pairs = match_events([0.0, 0.1], [0.04, 0.06, 0.11], 0.05)
        self.assertEqual(pairs, [(0, 0), (1, 2)])
        # Unsorted input: indices refer to the given order.
        pairs = match_events([0.1, 0.0], [0.11, 0.06, 0.04], 0.05)
        self.assertEqual(pairs, [(0, 0), (1, 2)])
        self.assertEqual(match_events([0.1], [0.15], 0.05), [(0, 0)])     # boundary is inclusive
        self.assertEqual(match_events([0.1], [0.1501], 0.05), [])
        self.assertEqual(match_events([], [0.1], 0.05), [])

    def test_match_events_is_optimal_on_random_cases(self):
        rng = np.random.default_rng(11)
        for _ in range(150):
            ref = np.round(rng.uniform(0, 0.4, rng.integers(0, 5)), 3).tolist()
            est = np.round(rng.uniform(0, 0.4, rng.integers(0, 5)), 3).tolist()
            pairs = match_events(ref, est, 0.05)
            self.assertEqual(len({i for i, _ in pairs}), len(pairs))
            self.assertEqual(len({j for _, j in pairs}), len(pairs))
            cost = sum(abs(est[j] - ref[i]) for i, j in pairs)
            self.assertTrue(all(abs(est[j] - ref[i]) <= 0.05 + 1e-9 for i, j in pairs))
            count, best_cost = brute_force_match(ref, est, 0.05)
            self.assertEqual(len(pairs), count, (ref, est))
            self.assertAlmostEqual(cost, best_cost, places=9)

    def test_zero_over_zero_conventions(self):
        both_empty = event_metrics([], [])
        self.assertEqual((both_empty['tp'], both_empty['fp'], both_empty['fn']), (0, 0, 0))
        self.assertEqual((both_empty['precision'], both_empty['recall'], both_empty['f1']), (1.0, 1.0, 1.0))
        missed = event_metrics([0.1, 0.5], [])
        self.assertEqual((missed['precision'], missed['recall'], missed['f1'], missed['fn']), (1.0, 0.0, 0.0, 2))
        false_alarm = event_metrics([], [0.3])
        self.assertEqual((false_alarm['precision'], false_alarm['recall'], false_alarm['f1'],
                          false_alarm['fp']), (0.0, 1.0, 0.0, 1))
        half = event_metrics([0.1, 0.5], [0.12, 0.9])
        self.assertEqual((half['tp'], half['fp'], half['fn']), (1, 1, 1))
        self.assertAlmostEqual(half['f1'], 0.5)

        empty = count_metrics([], [])
        self.assertEqual(empty['n'], 0)
        self.assertIsNone(empty['mae'])
        no_ref = count_metrics([0, 0], [1, 0])
        self.assertIsNone(no_ref['relative_mae'])
        self.assertAlmostEqual(no_ref['mae'], 0.5)
        counts = count_metrics([3, 5, 2], [3, 7, 1])
        self.assertAlmostEqual(counts['mae'], 1.0)
        self.assertAlmostEqual(counts['bias'], 1.0 / 3)
        self.assertAlmostEqual(counts['exact_rate'], 1.0 / 3)
        self.assertAlmostEqual(counts['within1_rate'], 2.0 / 3)
        self.assertAlmostEqual(counts['relative_mae'], 3.0 / 10)

    def test_evaluate_items_gap_bins(self):
        items = [
            {'ref_peaks': [0.10, 0.25], 'est_peaks': [0.11, 0.26], 'min_gap_s': 0.15,
             'ref_starts': [0.08, 0.22], 'ref_ends': [0.2, 0.4],
             'est_starts': [0.09, 0.20], 'est_ends': [0.21, 0.43]},
            {'ref_peaks': [0.1, 0.4], 'est_peaks': [0.1]},                  # gap computed: 0.3
            {'ref_peaks': [0.1, 0.9], 'est_peaks': [0.1, 0.9, 1.5], 'min_gap_s': 0.8},
            {'ref_peaks': [0.5], 'est_peaks': [], 'min_gap_s': None},
            {'ref_peaks': [], 'est_peaks': []},
        ]
        result = evaluate_items(items, tolerance_s=0.05, gap_bins=(0.2, 0.5))
        bins = result['by_gap_bin']
        self.assertEqual(list(bins), ['<0.2', '0.2-0.5', '>=0.5', 'single_or_none'])
        self.assertEqual([bins[k]['n_items'] for k in bins], [1, 1, 1, 2])
        self.assertEqual(result['overall']['n_items'], 5)
        self.assertEqual(bins['<0.2']['event']['tp'], 2)
        self.assertEqual(bins['0.2-0.5']['event']['fn'], 1)
        self.assertEqual(bins['>=0.5']['event']['fp'], 1)
        self.assertEqual(bins['single_or_none']['count']['n'], 2)
        self.assertAlmostEqual(bins['single_or_none']['event']['recall'], 0.0)
        overall = result['overall']['event']
        self.assertEqual((overall['tp'], overall['fp'], overall['fn']), (5, 1, 2))
        start = bins['<0.2']['start_abs_error_s']
        self.assertEqual(start['n'], 2)
        self.assertAlmostEqual(start['median'], 0.015)
        self.assertAlmostEqual(start['p90'], float(np.percentile([0.01, 0.02], 90)))
        self.assertAlmostEqual(bins['<0.2']['end_abs_error_s']['median'], 0.02)
        self.assertEqual(bins['>=0.5']['start_abs_error_s']['n'], 0)
        self.assertIsNone(bins['>=0.5']['start_abs_error_s']['median'])
        self.assertAlmostEqual(bins['<0.2']['peak_abs_error_s']['median'], 0.01)
        empty = evaluate_items([])
        self.assertEqual(empty['overall']['n_items'], 0)
        self.assertIsNone(empty['by_gap_bin']['<0.2']['event']['f1'])
        self.assertEqual(gap_bin(None), 'single_or_none')
        self.assertEqual([gap_bin(g) for g in (0.1, 0.2, 0.49, 0.5)], ['<0.2', '0.2-0.5', '0.2-0.5', '>=0.5'])

    def test_read_audacity_labels(self):
        text = ('0.100000\t0.250000\tbark one\r\n'
                '\\\t300.000000\t4000.000000\r\n'
                '\r\n'
                '0.500000\t0.500000\tpeak\n'
                '0.700000\t0.800000\n'
                '1,25\t1,5\tcomma\n'
                '2.0 2.4 spaced label\n')
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'labels.txt'
            path.write_bytes(text.encode('utf-8'))
            labels = read_audacity_labels(path)
            self.assertEqual(labels, [(0.1, 0.25, 'bark one'), (0.5, 0.5, 'peak'), (0.7, 0.8, ''),
                                      (1.25, 1.5, 'comma'), (2.0, 2.4, 'spaced label')])
            path.write_text('0.5\t0.4\tbackwards\n', encoding='utf-8')
            with self.assertRaises(ValueError):
                read_audacity_labels(path)


if __name__ == '__main__':
    unittest.main()
