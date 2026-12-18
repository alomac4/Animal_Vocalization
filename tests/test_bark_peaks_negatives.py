"""v2 hard negatives: v1 reproducibility, negative/distractor mixtures, negatives store."""
import csv
import json
import pickle
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from scripts.bark_peaks import SAMPLE_RATE
from scripts.bark_peaks.negatives import NegativeList, load_negatives, prepare, stable_split
from scripts.bark_peaks.synth import MixConfig, make_mixture
from tests.test_bark_peaks_synth_model import burst_clip


def pool():
    return {f'dog_{d}': [burst_clip(f'dog_{d}', freq_hz=f) for f in (700.0, 1000.0, 1500.0)] for d in range(4)}


def negatives():
    rng = np.random.default_rng(5)
    return [(0.3 * rng.standard_normal(SAMPLE_RATE)).astype(np.float32),
            (0.3 * np.sin(np.arange(3 * SAMPLE_RATE) * 0.05)).astype(np.float32)]


class HardNegativeMixtureTests(unittest.TestCase):
    def test_v1_configuration_ignores_supplied_distractors_and_keeps_its_draws(self):
        cfg = MixConfig()
        for seed in range(20):
            a = make_mixture(pool(), np.random.default_rng(seed), cfg)
            b = make_mixture(pool(), np.random.default_rng(seed), cfg, distractors=negatives())
            np.testing.assert_array_equal(a['wave'], b['wave'])
            np.testing.assert_array_equal(a['peaks_s'], b['peaks_s'])

    def test_negative_mixture_has_audio_but_no_labels(self):
        cfg = MixConfig(negative_prob=1.0, distractor_prob=1.0)
        for seed in range(10):
            mix = make_mixture(pool(), np.random.default_rng(seed), cfg, backgrounds=negatives(),
                               distractors=negatives())
            self.assertEqual(mix['meta']['kind'], 'negative')
            self.assertEqual(len(mix['peaks_s']), 0)
            self.assertEqual(len(mix['active_starts_s']), 0)
            self.assertGreaterEqual(mix['meta']['n_distractors'], 1)
            self.assertGreater(float(np.max(np.abs(mix['wave']))), 0.0)

    def test_distractors_never_add_labels_or_activity(self):
        with_d = MixConfig(empty_prob=0.0, single_prob=0.0, distractor_prob=1.0, distractors_per_mix=(3, 3))
        for seed in range(10):
            mix = make_mixture(pool(), np.random.default_rng(seed), with_d, distractors=negatives())
            self.assertEqual(mix['meta']['n_distractors'], 3)
            self.assertEqual(len(mix['peaks_s']), len(mix['dog_ids']))
            self.assertLessEqual(len(mix['peaks_s']), mix['meta']['n_placed'])

    def test_invalid_hard_negative_settings_rejected(self):
        for bad in ({'negative_prob': 1.5}, {'distractor_prob': -0.1}, {'distractors_per_mix': (0, 2)},
                    {'distractor_seconds_range': (0.5, 0.1)}):
            with self.assertRaises(ValueError):
                MixConfig(**bad)


def write_wav(path, seconds, rate=16000, freq=440.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(seconds * rate)) / rate
    data = (0.2 * np.sin(2 * np.pi * freq * t) * 32767).astype('<i2')
    with wave.open(str(path), 'wb') as out:
        out.setnchannels(1); out.setsampwidth(2); out.setframerate(rate)
        out.writeframes(data.tobytes())


class NegativeStoreTests(unittest.TestCase):
    def test_prepare_excludes_dogs_splits_by_fold_and_round_trips(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            esc = root / 'esc' / 'ESC-50-master'
            (esc / 'meta').mkdir(parents=True)
            rows = [('1-a.wav', 1, 'rain'), ('4-b.wav', 4, 'door_wood_knock'), ('5-c.wav', 5, 'clapping'),
                    ('2-d.wav', 2, 'dog')]
            with (esc / 'meta' / 'esc50.csv').open('w', newline='') as handle:
                writer = csv.writer(handle)
                writer.writerow(['filename', 'fold', 'target', 'category', 'esc10', 'src_file', 'take'])
                for name, fold, category in rows:
                    writer.writerow([name, fold, 0, category, False, 'x', 'A'])
                    write_wav(esc / 'audio' / name, 1.0, rate=44100)
            musan = root / 'musan' / 'musan'
            write_wav(musan / 'music' / 'fma' / 'music-1.wav', 2.0)
            write_wav(musan / 'noise' / 'free-sound' / 'noise-1.wav', 2.0)
            write_wav(musan / 'noise' / 'free-sound' / 'noise-2.wav', 2.0)
            (musan / 'noise' / 'free-sound' / 'ANNOTATIONS').write_text('noise-2 dog barking in yard\n')
            (root / 'libri').mkdir()
            manifest = prepare(esc50=root / 'esc', librispeech=root / 'libri', musan=root / 'musan',
                               out=root / 'store')
            index = json.loads((root / 'store' / 'index.json').read_text())
            self.assertNotIn('2-d.wav', [row['file'] for row in index])
            self.assertNotIn('noise-2.wav', [row['file'] for row in index])
            self.assertEqual({row['file']: row['split'] for row in index if row['source'] == 'esc50'},
                             {'1-a.wav': 'train', '4-b.wav': 'validation', '5-c.wav': 'test'})
            splits, digest = load_negatives(root / 'store')
            self.assertEqual(len(digest), 64)
            clip = splits['test'][0]
            self.assertEqual(clip.dtype, np.float32)
            self.assertEqual(clip.shape[0], SAMPLE_RATE)
            restored = pickle.loads(pickle.dumps(splits['test']))
            np.testing.assert_array_equal(restored[0], clip)
            self.assertIn('esc50', manifest['minutes_by_split_and_source']['test'])
            del splits, restored, clip  # Windows: release memory maps before rewriting
            import gc
            gc.collect()
            (root / 'store' / 'negatives_test.npy').write_bytes(b'tampered')
            with self.assertRaises(ValueError):
                load_negatives(root / 'store')

    def test_stable_split_is_deterministic(self):
        self.assertEqual(stable_split('librispeech:84'), stable_split('librispeech:84'))
        self.assertEqual({stable_split(f'k{i}') for i in range(200)}, {'train', 'validation', 'test'})


class IntervalMatchingTests(unittest.TestCase):
    def test_one_peak_per_interval_ignore_regions_and_false_alarms(self):
        from scripts.train_bark_peaks import match_intervals
        barks = [(1.0, 1.3), (1.35, 1.6), (5.0, 5.2)]
        ignore = [(7.0, 8.0)]
        # Two peaks in the first bark (one is extra), one in the second, none in the
        # third; one on a labelled howl (ignored) and one in silence (false alarm).
        tp, fp, fn, ignored, counted = match_intervals([1.1, 1.2, 1.5, 7.5, 9.0], barks, ignore, 0.1)
        self.assertEqual((tp, fn, ignored), (2, 1, 1))
        self.assertEqual(fp, 2)
        self.assertEqual(counted, 4)


if __name__ == '__main__':
    unittest.main()
