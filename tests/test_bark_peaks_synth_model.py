"""Unit tests for scripts.bark_peaks.synth (numpy only) and scripts.bark_peaks.model (torch).

No real data: all clips are synthetic tone bursts.  Torch tests are skipped when
torch is not installed.  Nothing here measures real bark-counting accuracy.
"""
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.bark_peaks import FRAME_SECONDS, HOP, N_MELS, SAMPLE_RATE
from scripts.bark_peaks.synth import (
    BarkClip,
    MixConfig,
    activity_targets,
    bark_clip_from_cut,
    frame_count,
    heatmap_targets,
    make_mixture,
)

try:
    import torch
except ImportError:  # pragma: no cover - depends on the environment
    torch = None


def tone_burst(duration_s=0.3, peak_s=0.15, sigma_s=0.02, freq_hz=1000.0):
    """Symmetric Gaussian-envelope tone burst whose envelope peaks exactly at ``peak_s``."""
    t = np.arange(int(round(duration_s * SAMPLE_RATE))) / SAMPLE_RATE
    envelope = np.exp(-0.5 * ((t - peak_s) / sigma_s) ** 2)
    return (envelope * np.sin(2 * np.pi * freq_hz * t)).astype(np.float32)


def burst_clip(dog, breed='breed0', sigma_s=0.02, freq_hz=1000.0):
    return BarkClip(wave=tone_burst(sigma_s=sigma_s, freq_hz=freq_hz), peak_offset_s=0.15,
                    start_offset_s=0.15 - 3 * sigma_s, end_offset_s=0.15 + 3 * sigma_s,
                    dog_id=dog, breed=breed)


def frame_energy(wave):
    """Hann-windowed energy on the shared centred framing (zero-pad N_FFT // 2 = 256)."""
    padded = np.pad(np.asarray(wave, dtype=np.float64), (256, 256))
    n_frames = 1 + len(wave) // HOP
    index = np.arange(512)[None, :] + HOP * np.arange(n_frames)[:, None]
    frames = padded[index] * np.hanning(512)[None, :]
    return (frames ** 2).sum(axis=1)


def quiet_config(**overrides):
    """Deterministic, effectively noise-free configuration for alignment tests."""
    base = dict(duration_s=2.0, snr_db_range=(200.0, 200.0), reverb_prob=0.0, clip_prob=0.0,
                empty_prob=0.0, single_prob=0.0)
    base.update(overrides)
    return MixConfig(**base)


class SynthMixtureTests(unittest.TestCase):
    def pool(self):
        return {f'dog_{d}': [burst_clip(f'dog_{d}', breed=f'breed{d % 2}', freq_hz=f)
                             for f in (700.0, 1000.0, 1500.0)] for d in range(4)}

    def background(self):
        rng = np.random.default_rng(123)
        return [rng.standard_normal(8000).astype(np.float32),
                rng.standard_normal(40000).astype(np.float32)]

    def test_same_seed_is_deterministic_and_different_seed_differs(self):
        cfg = MixConfig(reverb_prob=1.0, clip_prob=1.0, empty_prob=0.0, single_prob=0.0)
        first = make_mixture(self.pool(), np.random.default_rng(7), cfg, self.background())
        second = make_mixture(self.pool(), np.random.default_rng(7), cfg, self.background())
        other = make_mixture(self.pool(), np.random.default_rng(8), cfg, self.background())
        self.assertTrue(np.array_equal(first['wave'], second['wave']))
        for key in ('peaks_s', 'starts_s', 'ends_s'):
            self.assertTrue(np.array_equal(first[key], second[key]))
        self.assertEqual(first['dog_ids'], second['dog_ids'])
        self.assertEqual(first['min_gap_s'], second['min_gap_s'])
        self.assertEqual(first['meta'], second['meta'])
        self.assertFalse(np.array_equal(first['wave'], other['wave']))

    def test_label_invariants_over_many_seeds(self):
        cfg = MixConfig()
        pool = self.pool()
        n = int(round(cfg.duration_s * SAMPLE_RATE))
        kinds = set()
        for seed in range(40):
            mix = make_mixture(pool, np.random.default_rng(seed), cfg, self.background())
            kinds.add(mix['meta']['kind'])
            wave = mix['wave']
            self.assertEqual(wave.dtype, np.float32)
            self.assertEqual(wave.shape, (n,))
            self.assertTrue(np.all(np.isfinite(wave)))
            peak_abs = float(np.max(np.abs(wave)))
            self.assertLessEqual(peak_abs, 10 ** (cfg.level_dbfs_range[1] / 20) + 1e-6)
            self.assertGreaterEqual(peak_abs, 10 ** (cfg.level_dbfs_range[0] / 20) - 1e-6)
            peaks, starts, ends = mix['peaks_s'], mix['starts_s'], mix['ends_s']
            self.assertEqual(peaks.shape, starts.shape)
            self.assertEqual(peaks.shape, ends.shape)
            self.assertEqual(len(mix['dog_ids']), peaks.size)
            self.assertEqual(len(mix['breeds']), peaks.size)
            self.assertTrue(np.all(np.diff(peaks) >= 0))
            self.assertTrue(np.all((peaks >= 0) & (peaks < n / SAMPLE_RATE)))
            self.assertTrue(np.all(starts <= peaks) and np.all(peaks <= ends))
            self.assertTrue(np.all(starts >= 0) and np.all(ends <= n / SAMPLE_RATE))
            self.assertTrue(set(mix['dog_ids']) <= set(pool))
            if peaks.size >= 2:
                self.assertAlmostEqual(mix['min_gap_s'], float(np.min(np.diff(peaks))))
            else:
                self.assertIsNone(mix['min_gap_s'])
        self.assertIn('bouts', kinds)

    def test_single_bark_envelope_peak_matches_label(self):
        pool = {'dog_0': [burst_clip('dog_0')]}
        cfg = quiet_config(single_prob=1.0)
        checked = 0
        for seed in range(20):
            mix = make_mixture(pool, np.random.default_rng(seed), cfg)
            self.assertEqual(mix['peaks_s'].size, 1)
            peak = float(mix['peaks_s'][0])
            if not 0.1 < peak < cfg.duration_s - 0.1:
                continue
            best = int(np.argmax(frame_energy(mix['wave'])))
            self.assertLessEqual(abs(best * FRAME_SECONDS - peak), FRAME_SECONDS + 1e-9)
            checked += 1
        self.assertGreaterEqual(checked, 10)

    def test_dense_bout_every_labelled_peak_is_a_local_envelope_maximum(self):
        pool = {'dog_0': [burst_clip('dog_0', sigma_s=0.005)]}
        cfg = quiet_config(dog_count_probs=(1.0,), barks_per_bout=(4, 8),
                           short_interval_prob=1.0)
        checked = 0
        for seed in range(10):
            mix = make_mixture(pool, np.random.default_rng(seed), cfg)
            energy = frame_energy(mix['wave'])
            if mix['peaks_s'].size >= 2:
                # labels follow the integer-sample placement: +/- half a sample per bark
                self.assertGreaterEqual(mix['min_gap_s'], 0.10 - 1.0 / SAMPLE_RATE - 1e-9)
            for peak in mix['peaks_s']:
                if not 0.05 < peak < cfg.duration_s - 0.05:
                    continue
                centre = int(round(peak / FRAME_SECONDS))
                lo, hi = max(0, centre - 3), min(energy.size, centre + 4)
                best = lo + int(np.argmax(energy[lo:hi]))
                self.assertLessEqual(abs(best - centre), 1)
                checked += 1
        self.assertGreaterEqual(checked, 20)

    def test_activity_intervals_cover_labelled_and_uncounted_edge_barks(self):
        pool = self.pool()
        cfg = MixConfig(duration_s=1.0, empty_prob=0.0, single_prob=0.0)
        duration = cfg.duration_s
        saw_uncounted = False
        for seed in range(60):
            mix = make_mixture(pool, np.random.default_rng(seed), cfg)
            a_starts, a_ends = mix['active_starts_s'], mix['active_ends_s']
            self.assertEqual(a_starts.shape, a_ends.shape)
            self.assertTrue(np.all(a_starts <= a_ends))
            self.assertTrue(np.all((a_starts >= 0) & (a_ends <= duration)))
            self.assertGreaterEqual(a_starts.size, mix['peaks_s'].size)
            n_frames = frame_count(mix['wave'].size)
            labelled = activity_targets(mix['starts_s'], mix['ends_s'], n_frames)
            everything = activity_targets(a_starts, a_ends, n_frames)
            self.assertTrue(np.all(everything >= labelled))   # superset of the labelled activity
            saw_uncounted |= a_starts.size > mix['peaks_s'].size
        self.assertTrue(saw_uncounted)   # bouts cut by an edge leave audible, uncounted barks

    def test_empty_mixture_and_empty_pool(self):
        cfg = MixConfig(duration_s=1.0, empty_prob=1.0, single_prob=0.0)
        mix = make_mixture({}, np.random.default_rng(0), cfg)
        self.assertEqual(mix['peaks_s'].size, 0)
        self.assertIsNone(mix['min_gap_s'])
        self.assertEqual(mix['wave'].shape, (SAMPLE_RATE,))
        self.assertGreater(float(np.max(np.abs(mix['wave']))), 0.0)
        with self.assertRaises(ValueError):
            make_mixture({}, np.random.default_rng(0), MixConfig(empty_prob=0.0))
        with self.assertRaises(ValueError):
            MixConfig(empty_prob=0.6, single_prob=0.6)

    def test_bark_clip_validation_and_cut_conversion(self):
        wave = tone_burst()
        clip = bark_clip_from_cut(wave, cut_start_s=10.0, start_s=10.09, peak_s=10.15,
                                  end_s=10.21, dog_id='dog_7', breed='b')
        self.assertAlmostEqual(clip.peak_offset_s, 0.15)
        self.assertAlmostEqual(clip.start_offset_s, 0.09)
        self.assertEqual(clip.wave.dtype, np.float32)
        with self.assertRaises(ValueError):
            BarkClip(wave=wave, peak_offset_s=0.1, start_offset_s=0.2, end_offset_s=0.3,
                     dog_id='d', breed='b')
        with self.assertRaises(ValueError):
            BarkClip(wave=wave, peak_offset_s=5.0, start_offset_s=0.0, end_offset_s=6.0,
                     dog_id='d', breed='b')


class TargetTests(unittest.TestCase):
    def test_heatmap_exact_ones_gaussian_shape_and_max_combination(self):
        heat = heatmap_targets([0.07, 0.10, 5.0, -1.0], 20, sigma_frames=2.0)
        self.assertEqual(heat.dtype, np.float32)
        self.assertEqual(heat.shape, (20,))
        self.assertEqual(heat[7], 1.0)
        self.assertEqual(heat[10], 1.0)
        self.assertEqual(int(np.sum(heat == 1.0)), 2)  # out-of-range peaks ignored
        self.assertAlmostEqual(float(heat[5]), math.exp(-4 / 8), places=6)
        # between the peaks the larger of the two Gaussians wins
        self.assertAlmostEqual(float(heat[8]), math.exp(-1 / 8), places=6)
        self.assertAlmostEqual(float(heat[9]), math.exp(-1 / 8), places=6)
        self.assertTrue(np.all((heat >= 0) & (heat <= 1)))
        self.assertTrue(np.array_equal(heatmap_targets([], 5), np.zeros(5, np.float32)))
        sharp = heatmap_targets([0.03], 6, sigma_frames=0.0)
        self.assertTrue(np.array_equal(sharp, np.array([0, 0, 0, 1, 0, 0], np.float32)))

    def test_activity_frames_with_inclusive_centres(self):
        act = activity_targets([0.07, 0.30], [0.12, 0.305], 40)
        self.assertEqual(act.dtype, np.float32)
        expected = np.zeros(40, np.float32)
        expected[7:13] = 1.0
        expected[30] = 1.0
        self.assertTrue(np.array_equal(act, expected))
        self.assertTrue(np.array_equal(activity_targets([], [], 3), np.zeros(3, np.float32)))
        with self.assertRaises(ValueError):
            activity_targets([0.1], [], 3)

    def test_targets_from_mixture_line_up(self):
        mix = make_mixture({'d': [burst_clip('d')]}, np.random.default_rng(3),
                           quiet_config(dog_count_probs=(1.0,)))
        n_frames = frame_count(mix['wave'].size)
        self.assertEqual(n_frames, 1 + mix['wave'].size // HOP)
        heat = heatmap_targets(mix['peaks_s'], n_frames)
        act = activity_targets(mix['starts_s'], mix['ends_s'], n_frames)
        for peak in mix['peaks_s']:
            frame = int(round(peak / FRAME_SECONDS))
            self.assertEqual(heat[frame], 1.0)
            self.assertEqual(act[frame], 1.0)


@unittest.skipUnless(torch is not None, 'torch is not installed')
class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scripts.bark_peaks import model as model_module
        cls.m = model_module

    def test_filterbank_shape_and_no_empty_rows(self):
        bank = self.m.mel_filterbank()
        self.assertEqual(bank.shape, (N_MELS, 512 // 2 + 1))
        self.assertTrue(np.all(bank.sum(axis=1) > 0))
        self.assertLessEqual(float(bank.max()), 1.0 + 1e-6)

    def test_logmel_frame_count_for_odd_lengths(self):
        frontend = self.m.LogMel()
        for n in (0, 1, 159, 160, 161, 321, 16001):
            out = frontend(torch.zeros(2, n))
            self.assertEqual(tuple(out.shape), (2, N_MELS, 1 + n // HOP))
            self.assertTrue(bool(torch.isfinite(out).all()))

    def test_logmel_centre_alignment(self):
        wave = np.zeros(8000, np.float32)
        wave[4000:4050] = tone_burst(duration_s=50 / SAMPLE_RATE, peak_s=25 / SAMPLE_RATE,
                                      sigma_s=0.01)
        out = self.m.LogMel()(torch.from_numpy(wave))[0].sum(dim=0).numpy()
        self.assertLessEqual(abs(int(np.argmax(out)) - 4025 // HOP), 1)

    def test_network_shape_size_and_deterministic_init(self):
        net = self.m.BarkPeakNet().eval()
        params = self.m.count_parameters(net)
        self.assertGreaterEqual(params, 100_000)
        self.assertLessEqual(params, 400_000)
        with torch.no_grad():
            for n in (1, 161, 4799, 16003):
                out = net(torch.zeros(2, n))
                self.assertEqual(tuple(out.shape), (2, 2, 1 + n // HOP))
        same = self.m.BarkPeakNet(init_seed=0).state_dict()
        for key, value in net.state_dict().items():
            self.assertTrue(torch.equal(value, same[key]), key)
        other = self.m.BarkPeakNet(init_seed=1).state_dict()
        self.assertFalse(torch.equal(other['head.weight'], same['head.weight']))
        self.assertLess(net.receptive_radius_frames, 50)

    def test_losses_finite_with_and_without_positives(self):
        logits = torch.zeros(2, 30, requires_grad=True)
        loss = self.m.peak_focal_loss(logits, torch.zeros(2, 30))
        self.assertTrue(bool(torch.isfinite(loss)))
        self.assertGreaterEqual(float(loss), 0.0)
        loss.backward()
        self.assertTrue(bool(torch.isfinite(logits.grad).all()))
        target = torch.from_numpy(np.stack([heatmap_targets([0.1], 30), heatmap_targets([], 30)]))
        good = torch.full((2, 30), -8.0)
        good[0, 10] = 8.0
        bad = torch.full((2, 30), 8.0)
        good_loss = self.m.peak_focal_loss(good, target)
        bad_loss = self.m.peak_focal_loss(bad, target)
        self.assertTrue(bool(torch.isfinite(good_loss)) and bool(torch.isfinite(bad_loss)))
        self.assertLess(float(good_loss), float(bad_loss))
        extreme = self.m.peak_focal_loss(torch.full((1, 5), 1e4), torch.zeros(1, 5))
        self.assertTrue(bool(torch.isfinite(extreme)))
        act = self.m.activity_loss(torch.zeros(1, 10), torch.ones(1, 10))
        self.assertAlmostEqual(float(act), math.log(2.0), places=5)
        with self.assertRaises(ValueError):
            self.m.peak_focal_loss(torch.zeros(1, 4), torch.zeros(1, 5))

    def test_predict_chunked_equals_single_pass(self):
        rng = np.random.default_rng(5)
        wave = (0.01 * rng.standard_normal(48123)).astype(np.float32)
        for start in (3000, 17000, 30000):
            wave[start:start + 4800] += tone_burst()[:4800] * 0.5
        net = self.m.BarkPeakNet()
        peak_full, act_full = self.m.predict(net, wave, chunk_s=60.0)
        peak_chunked, act_chunked = self.m.predict(net, wave, chunk_s=1.5, overlap_s=1.0)
        frames = 1 + wave.size // HOP
        for array in (peak_full, act_full, peak_chunked, act_chunked):
            self.assertEqual(array.shape, (frames,))
            self.assertEqual(array.dtype, np.float32)
            self.assertTrue(np.all((array >= 0) & (array <= 1)))
        np.testing.assert_allclose(peak_chunked, peak_full, atol=1e-5, rtol=0)
        np.testing.assert_allclose(act_chunked, act_full, atol=1e-5, rtol=0)
        self.assertTrue(net.training)  # previous mode restored
        with self.assertRaises(ValueError):
            self.m.predict(net, wave, chunk_s=1.0, overlap_s=2.0)
        with self.assertRaises(ValueError):
            self.m.predict(net, np.zeros((10, 2), np.float32))

    def test_predict_tiny_inputs(self):
        net = self.m.BarkPeakNet()
        for n in (0, 1, 159):
            peak, activity = self.m.predict(net, np.zeros(n, np.float32))
            self.assertEqual(peak.shape, (1,))
            self.assertEqual(activity.shape, (1,))

    def test_checkpoint_round_trip(self):
        net = self.m.BarkPeakNet(init_seed=4)
        with torch.no_grad():
            net.input_norm.running_mean.fill_(-3.0)  # make eval state non-default
        config = {'timing': {'rise_ms_median': np.float64(28.5), 'fall_ms_median': 91.0},
                  'threshold': 0.42, 'seed': np.int64(0)}
        wave = (0.1 * np.random.default_rng(1).standard_normal(4000)).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'best.pt'
            self.m.save_checkpoint(path, net, config)
            self.assertFalse((Path(tmp) / 'best.pt.partial').exists())
            loaded, loaded_config = self.m.load_checkpoint(path)
            raw = torch.load(path, map_location='cpu', weights_only=True)
            self.assertEqual(raw['format'], self.m.CHECKPOINT_FORMAT)
            with self.assertRaises(TypeError):
                self.m.save_checkpoint(Path(tmp) / 'bad.pt', net, {'x': object()})
            with self.assertRaises(ValueError):
                self.m.save_checkpoint(Path(tmp) / 'bad.pt', net,
                                       {'architecture': {'tcn_channels': 1}})
        self.assertFalse(loaded.training)
        self.assertEqual(loaded_config['timing'], {'rise_ms_median': 28.5, 'fall_ms_median': 91.0})
        self.assertEqual(loaded_config['threshold'], 0.42)
        self.assertEqual(loaded_config['architecture'], net.hparams)
        expected = self.m.predict(net, wave)
        actual = self.m.predict(loaded, wave)
        np.testing.assert_allclose(actual[0], expected[0], atol=1e-6, rtol=0)
        np.testing.assert_allclose(actual[1], expected[1], atol=1e-6, rtol=0)


if __name__ == '__main__':
    unittest.main()
