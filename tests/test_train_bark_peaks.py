"""Tests for scripts/train_bark_peaks.py (measure / train / evaluate / predict / evaluate-real).

Fixtures are tiny synthetic PCM16 WAV files (asymmetric tone bursts standing in
for barks: fast rise, slow fall) plus metadata.csv, frozen-split and exclusion
files in a temporary directory; no DogSpeak audio is read and nothing is
written outside the temporary directory.  Torch parts are skipped when torch is
not installed.

Caveats of the real pipeline, restated so nobody mistakes these tests for an
accuracy check: its labels are automatic (from isolated DogSpeak barks found by
envelope rules), DogSpeak is CC BY-NC-SA 4.0 noncommercial research data,
synthetic-mixture scores are not real-world accuracy, and a bark count never
identifies which dog barked.  Nothing here measures real bark-counting accuracy.

Host notes: one test runs the pipeline in a subprocess with scipy and soundfile
import-blocked (mimicking the CUDA interpreter); another starts two 'spawn'
synthesis workers (Windows start method).  Run from the repository root, e.g.
``python -m unittest tests.test_train_bark_peaks`` with PYTHONPYCACHEPREFIX set.
"""
import contextlib
import csv
import gc
import hashlib
import io
import json
import os
import pickle
import struct
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from scripts import train_bark_peaks as tbp
from scripts.bark_peaks import HOP, SAMPLE_RATE
from scripts.bark_peaks.synth import BarkClip, MixConfig, _linear_convolve_head, _next_fast_len

try:
    import torch
except ImportError:  # pragma: no cover - depends on the environment
    torch = None

try:
    import soundfile
except ImportError:  # pragma: no cover - depends on the environment
    soundfile = None

REPO_ROOT = Path(__file__).resolve().parents[1]
SR = SAMPLE_RATE
CLIP_S = 1.6
BARK_PEAKS_S = (0.45, 1.15)
RISE_SIGMA_S = 0.010
FALL_SIGMA_S = 0.040

# canonical dog -> (breed, frozen split or None when unassigned)
DOGS = {
    'dog_1': ('husky', 'train'),
    'dog_2': ('chihuahua', 'train'),
    'dog_7': ('husky', 'train'),
    'dog_3': ('husky', 'validation'),
    'dog_4': ('chihuahua', 'validation'),
    'dog_5': ('husky', 'test'),
    'dog_6': ('chihuahua', 'test'),
    'dog_9': ('husky', None),
}
EXPECTED_SKIPS = {'duplicate_decoded': 2, 'empty_file': 1, 'excluded_listed': 1,
                  'excluded_listed_hash': 1, 'missing_audio': 1, 'unassigned_dog': 1}
EXPECTED_USED = {'train': 7, 'validation': 4, 'test': 4}


# ----------------------------------------------------------------------------
# Fixture helpers (independent of the code under test)
# ----------------------------------------------------------------------------

def bark_signal(seed, *, peaks_s=BARK_PEAKS_S, duration_s=CLIP_S, rate=SR, f0=700.0):
    """Low noise plus asymmetric Gaussian-envelope harmonic bursts peaking at ``peaks_s``."""
    t = np.arange(int(round(duration_s * rate))) / rate
    rng = np.random.default_rng(seed)
    x = 3e-4 * rng.standard_normal(t.size)
    carrier = sum(np.sin(2 * np.pi * f0 * k * t + k) / k for k in (1, 2, 3))
    for peak in peaks_s:
        d = t - peak
        sigma = np.where(d < 0, RISE_SIGMA_S, FALL_SIGMA_S)
        x = x + 0.3 * np.exp(-0.5 * (d / sigma) ** 2) * carrier
    return x


def to_pcm16(x):
    return np.round(np.clip(x, -1.0, 1.0) * 32767.0).astype('<i2')


def write_wav(path, pcm, rate=SR):
    """Write integer PCM (``(n,)`` or ``(n, channels)``) with the stdlib wave module."""
    pcm = np.asarray(pcm)
    channels = 1 if pcm.ndim == 1 else pcm.shape[1]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), 'wb') as writer:
        writer.setnchannels(channels)
        writer.setsampwidth(pcm.dtype.itemsize)
        writer.setframerate(rate)
        writer.writeframes(np.ascontiguousarray(pcm).tobytes())
    return path


def decoded_hash(pcm16_mono, rate=SR):
    """Breed-trainer duplicate identity: sha256(float32 mono bytes + str(rate))."""
    mono = np.asarray(pcm16_mono, dtype=np.int16).astype(np.float32) / np.float32(32768.0)
    return hashlib.sha256(mono.tobytes() + str(rate).encode()).hexdigest()


def sha256_path(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def quiet(callable_, *args, **kwargs):
    """Run with stdout captured (the CLI prints progress JSON)."""
    with contextlib.redirect_stdout(io.StringIO()):
        return callable_(*args, **kwargs)


def build_dataset(root):
    """DogSpeak-shaped fixture: files/metadata.csv + files/dogspeak_released/dog_<n>/*.wav."""
    root = Path(root)
    files = root / 'files'
    released = files / 'dogspeak_released'
    rows, info = [], {'dog7_names': [], 'unusable_names': [], 'hash_excluded': None, 'duplicate_names': []}
    counter = [0]

    def add(raw_dog, folder, kind='normal', pcm=None):
        breed = DOGS[tbp.canonical_dog(raw_dog)][0]
        name = f'{len(rows)}_{breed}_M_{raw_dog}.wav'
        rows.append({'filename': name, 'breed': breed, 'sex': 'male', 'dog_id': raw_dog})
        path = released / folder / name
        if kind == 'missing':
            return name, None
        if kind == 'zero':
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'')
            return name, None
        counter[0] += 1
        if pcm is None:
            pcm = to_pcm16(bark_signal(counter[0]))
        if kind == 'stereo':
            write_wav(path, np.stack([pcm, (pcm // 2).astype('<i2')], axis=1))
        else:
            write_wav(path, pcm)
        return name, pcm

    for dog in ('dog_1', 'dog_2', 'dog_3', 'dog_4', 'dog_5'):
        add(dog, dog)
        add(dog, dog)
    info['unusable_names'].append(add('dog_1', 'dog_1', 'zero')[0])     # listed -> excluded_listed
    add('dog_2', 'dog_2', 'zero')                                   # unlisted -> empty_file
    # Upstream DogSpeak keeps dog_7 in dog_7a/dog_7b folders while metadata says dog_7.
    info['dog7_names'].append(add('dog_7', 'dog_7a')[0])
    info['dog7_names'].append(add('dog_7', 'dog_7b')[0])
    info['dog7_names'].append(add('dog_7b', 'dog_7b')[0])           # raw half id -> canonical dog_7
    add('dog_3', 'dog_3', 'missing')                                # in metadata, not on disk
    dup_pcm = to_pcm16(bark_signal(999))
    info['duplicate_names'] = [add('dog_4', 'dog_4', pcm=dup_pcm)[0], add('dog_4', 'dog_4', pcm=dup_pcm)[0]]
    name, pcm = add('dog_5', 'dog_5')
    info['hash_excluded'] = (name, decoded_hash(pcm))
    add('dog_6', 'dog_6')
    name, _ = add('dog_6', 'dog_6', 'stereo')
    info['stereo'] = name
    add('dog_9', 'dog_9')                                           # not in any frozen split

    metadata = files / 'metadata.csv'
    with open(metadata, 'w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=('filename', 'breed', 'sex', 'dog_id'))
        writer.writeheader()
        writer.writerows(rows)
    splits = {'metadata_sha256': sha256_path(metadata), 'splits': {
        split: {'dogs': sorted(d for d, (_, s) in DOGS.items() if s == split)}
        for split in ('train', 'validation', 'test')}}
    splits_path = root / 'run-summary.json'
    splits_path.write_text(json.dumps(splits, indent=2), encoding='utf-8')
    unusable = root / 'excluded_unusable.json'
    unusable.write_text(json.dumps([{'filename': n, 'reason': 'upstream_zero_byte_audio'}
                                    for n in info['unusable_names']]), encoding='utf-8')
    duplicates = root / 'excluded_duplicates.json'
    duplicates.write_text(json.dumps([{'filename': '99999_husky_M_dog_5.wav',
                                       'decoded_sha256': info['hash_excluded'][1]}]), encoding='utf-8')

    # Recordings outside the dataset for predict / evaluate-real.
    test_clip = write_wav(root / 'owner_clip_16k.wav', to_pcm16(bark_signal(5000)))
    stereo = to_pcm16(bark_signal(5001, rate=22050))
    clip_22k = write_wav(root / 'owner_clip_22k_stereo.wav',
                         np.stack([stereo, (stereo // 2).astype('<i2')], axis=1), rate=22050)
    labels = root / 'owner_clip_16k.labels.txt'
    labels.write_text(''.join(f'{p:.6f}\t{p:.6f}\tbark\n' for p in BARK_PEAKS_S)
                      + '\\\t1000.000000\t3000.000000\n\n', encoding='utf-8')
    return dict(info, root=root, files=files, metadata=metadata, splits=splits_path,
                unusable=unusable, duplicates=duplicates, rows=rows, test_clip=test_clip,
                clip_22k=clip_22k, labels=labels)


def measure_argv(fx, out, *extra):
    return ['measure', '--metadata', str(fx['metadata']), '--audio-root', str(fx['files']),
            '--splits', str(fx['splits']), '--exclusions', str(fx['unusable']), str(fx['duplicates']),
            '--out', str(out), *extra]


def train_argv(measure_dir, out):
    return ['train', '--measure-dir', str(measure_dir), '--out', str(out), '--device', 'cpu',
            '--threads', '1', '--epochs', '1', '--steps-per-epoch', '2', '--batch', '2',
            '--val-mixtures', '4', '--mix-seconds', '1.0', '--workers', '0',
            '--thresholds', '0.3,0.5', '--max-minutes', '10']


_FIXTURE = {}


def shared_fixture():
    """Build the dataset fixture and run ``measure`` once per test module."""
    if not _FIXTURE:
        temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        try:
            fx = build_dataset(Path(temp.name))
            fx['measure_dir'] = fx['root'] / 'measure_v1'
            fx['manifest'] = quiet(tbp.main, measure_argv(fx, fx['measure_dir'], '--spot-check', '3'))
        except BaseException:
            temp.cleanup()
            raise
        fx['temp'] = temp
        _FIXTURE.update(fx)
    return _FIXTURE


def tearDownModule():  # noqa: N802 - unittest hook name
    temp = _FIXTURE.get('temp')
    _FIXTURE.clear()
    gc.collect()  # release memory maps (Windows locks mapped files)
    if temp is not None:
        temp.cleanup()


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


# ----------------------------------------------------------------------------
# CLI arguments
# ----------------------------------------------------------------------------

class ArgumentParsingTests(unittest.TestCase):
    def parse(self, argv):
        return tbp.build_parser().parse_args(argv)

    def assert_rejected(self, argv):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.parse(argv)

    def test_train_defaults_suit_the_host(self):
        args = self.parse(['train', '--measure-dir', 'm', '--out', 'o'])
        self.assertEqual(args.device, 'cuda')
        self.assertEqual(args.gpu_memory_fraction, 0.9)
        self.assertEqual(args.batch, 128)
        self.assertEqual(args.workers, tbp.DEFAULT_WORKERS)
        self.assertTrue(1 <= tbp.DEFAULT_WORKERS <= 20)
        self.assertEqual(args.prefetch, tbp.DEFAULT_PREFETCH)
        self.assertEqual(args.max_minutes, 30.0)
        self.assertEqual(args.thresholds, tbp.DEFAULT_THRESHOLDS)
        self.assertIsNone(args.activity_threshold)

    def test_evaluation_commands_default_to_cpu_with_gpu_cap(self):
        common = {'evaluate': ['--run', 'r', '--measure-dir', 'm'],
                  'predict': ['--run', 'r', '--audio', 'a.wav'],
                  'evaluate-real': ['--run', 'r', '--audio', 'a.wav', '--labels', 'l.txt']}
        for command, extra in common.items():
            args = self.parse([command, *extra])
            self.assertEqual(args.device, 'cpu', command)
            self.assertEqual(args.gpu_memory_fraction, 0.9, command)
            self.assertEqual(args.threads, tbp.DEFAULT_EVAL_THREADS, command)

    def test_threshold_grid_is_sorted_and_unique(self):
        args = self.parse(['train', '--measure-dir', 'm', '--out', 'o', '--thresholds', '0.5, 0.3,0.5'])
        self.assertEqual(args.thresholds, (0.3, 0.5))

    def test_invalid_values_are_rejected(self):
        base = ['train', '--measure-dir', 'm', '--out', 'o']
        for extra in (['--gpu-memory-fraction', '0'], ['--gpu-memory-fraction', '1.5'],
                      ['--batch', '0'], ['--workers', '-1'], ['--thresholds', '0,0.5'],
                      ['--thresholds', 'a,b'], ['--activity-threshold', '1.2'], ['--device', 'mps'],
                      ['--lr', 'nan']):
            self.assert_rejected(base + extra)

    def test_required_arguments(self):
        self.assert_rejected([])
        self.assert_rejected(['train', '--out', 'o'])
        self.assert_rejected(['measure', '--metadata', 'm', '--audio-root', 'a', '--splits', 's'])
        self.assert_rejected(['evaluate-real', '--run', 'r', '--audio', 'a.wav'])

    def test_measure_isolation_overrides(self):
        args = self.parse(['measure', '--metadata', 'm', '--audio-root', 'a', '--splits', 's', '--out', 'o',
                           '--drop-db', '15', '--min-snr-db', '25'])
        overrides, effective = tbp.isolation_parameters(args)
        self.assertEqual(overrides, {'drop_db': 15.0, 'min_snr_db': 25.0})
        self.assertEqual(effective['drop_db'], 15.0)
        self.assertIn('min_prominence_db', effective)


# ----------------------------------------------------------------------------
# Canonical dog ids, frozen splits, exclusions, audio location
# ----------------------------------------------------------------------------

class CanonicalDogAndSplitTests(unittest.TestCase):
    def setUp(self):
        self._temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self._temp.name)

    def tearDown(self):
        self._temp.cleanup()

    def test_canonical_dog(self):
        self.assertEqual(tbp.canonical_dog('dog_7a'), 'dog_7')
        self.assertEqual(tbp.canonical_dog('dog_7b'), 'dog_7')
        self.assertEqual(tbp.canonical_dog('dog_12'), 'dog_12')
        for bad in ('dog_7c', 'dog_', 'cat_1', '../dog_1', 'dog_1/x'):
            with self.assertRaises(ValueError):
                tbp.canonical_dog(bad)

    def test_assign_splits_maps_halves_to_one_canonical_dog(self):
        rows = [{'filename': '1_husky_M_dog_7.wav', 'breed': 'husky', 'dog_id': 'dog_7'},
                {'filename': '2_husky_M_dog_7a.wav', 'breed': 'husky', 'dog_id': 'dog_7a'},
                {'filename': '3_husky_M_dog_7b.wav', 'breed': 'husky', 'dog_id': 'dog_7b'},
                {'filename': '4_husky_M_dog_8.wav', 'breed': 'husky', 'dog_id': 'dog_8'}]
        assigned, unassigned = tbp.assign_splits(rows, {'dog_7': 'train'})
        self.assertEqual({r['canonical_dog_id'] for r in assigned}, {'dog_7'})
        self.assertEqual({r['split'] for r in assigned}, {'train'})
        self.assertEqual([r['dog_id'] for r in unassigned], ['dog_8'])
        conflicting = rows[:2] + [{'filename': '5_pitbull_M_dog_7b.wav', 'breed': 'pitbull', 'dog_id': 'dog_7b'}]
        with self.assertRaises(ValueError):
            tbp.assign_splits(conflicting, {'dog_7': 'train'})

    def write_splits(self, splits):
        path = self.root / 'summary.json'
        path.write_text(json.dumps({'splits': splits}), encoding='utf-8')
        return path

    def test_frozen_splits_are_canonical_and_disjoint(self):
        good = self.write_splits({'train': {'dogs': ['dog_1', 'dog_7']}, 'validation': {'dogs': ['dog_2']},
                                  'test': {'dogs': ['dog_3']}})
        assignment, _ = tbp.load_frozen_splits(good)
        self.assertEqual(assignment, {'dog_1': 'train', 'dog_7': 'train', 'dog_2': 'validation',
                                      'dog_3': 'test'})
        for splits in ({'train': {'dogs': ['dog_7a']}, 'validation': {'dogs': []}, 'test': {'dogs': []}},
                       {'train': {'dogs': ['dog_1']}, 'validation': {'dogs': ['dog_1']}, 'test': {'dogs': []}},
                       {'train': {'dogs': ['dog_1']}, 'validation': {'dogs': ['dog_2']}},
                       {'train': {'dogs': []}, 'validation': {'dogs': []}, 'test': {'dogs': []}}):
            with self.assertRaises(ValueError):
                tbp.load_frozen_splits(self.write_splits(splits))

    def test_locate_audio_handles_dog7_halves_and_flat_cache(self):
        released = self.root / 'files' / 'dogspeak_released'
        in_a = released / 'dog_7a' / '1_husky_M_dog_7.wav'
        in_b = released / 'dog_7b' / '2_husky_M_dog_7.wav'
        normal = released / 'dog_12' / '3_husky_M_dog_12.wav'
        for path in (in_a, in_b, normal):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'RIFF')
        for audio_root in (self.root / 'files', released):
            self.assertEqual(tbp.locate_audio(audio_root, {'filename': in_a.name, 'dog_id': 'dog_7'}), in_a)
            self.assertEqual(tbp.locate_audio(audio_root, {'filename': in_b.name, 'dog_id': 'dog_7'}), in_b)
            self.assertEqual(tbp.locate_audio(audio_root, {'filename': normal.name, 'dog_id': 'dog_12'}), normal)
        self.assertIsNone(tbp.locate_audio(released, {'filename': 'missing_dog_7.wav', 'dog_id': 'dog_7'}))
        flat = self.root / 'flat'
        flat.mkdir()
        (flat / in_a.name).write_bytes(b'RIFF')
        self.assertEqual(tbp.locate_audio(flat, {'filename': in_a.name, 'dog_id': 'dog_7'}), flat / in_a.name)

    def test_unsafe_filenames_are_rejected(self):
        unsafe = ['../x.wav', 'a/b.wav', 'x.mp3', '.wav']
        if os.name == 'nt':  # path separators / drive prefixes only on Windows
            unsafe += ['a\\b.wav', 'C:x.wav']
        for bad in unsafe:
            with self.assertRaises(ValueError, msg=bad):
                tbp.check_filename(bad)
        self.assertEqual(tbp.check_filename('12_husky_M_dog_7.wav'), '12_husky_M_dog_7.wav')
        with self.assertRaises(ValueError):
            tbp.audio_candidates(self.root, {'filename': '../escape.wav', 'dog_id': 'dog_1'})

    def write_metadata(self, header, rows):
        path = self.root / 'metadata.csv'
        with open(path, 'w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(rows)
        return path

    def test_read_metadata_validation(self):
        header = ('filename', 'breed', 'sex', 'dog_id')
        good = self.write_metadata(header, [('1_husky_M_dog_7.wav', 'husky', 'male', 'dog_7')])
        self.assertEqual(tbp.read_metadata(good)[0]['dog_id'], 'dog_7')
        for header_, rows in ((header, [('1.wav', 'husky', 'male', 'dog_1'), ('1.wav', 'husky', 'male', 'dog_1')]),
                              (header, [('1.wav', 'husky', 'male', 'wolf_1')]),
                              (header, [('../1.wav', 'husky', 'male', 'dog_1')]),
                              (('filename', 'breed'), [('1.wav', 'husky')])):
            with self.assertRaises(ValueError):
                tbp.read_metadata(self.write_metadata(header_, rows))

    def test_load_exclusions(self):
        first = self.root / 'unusable.json'
        first.write_text(json.dumps(['a.wav', {'filename': 'b.wav'}]), encoding='utf-8')
        second = self.root / 'dups.json'
        second.write_text(json.dumps([{'filename': 'c.wav', 'decoded_sha256': 'abc'}]), encoding='utf-8')
        names, hashes, sources = tbp.load_exclusions([first, second])
        self.assertEqual(names, {'a.wav', 'b.wav', 'c.wav'})
        self.assertEqual(hashes, {'abc'})
        self.assertEqual([s['entries'] for s in sources], [2, 1])
        self.assertEqual(sources[0]['sha256'], sha256_path(first))
        bad = self.root / 'bad.json'
        for content in ([{'name': 'x.wav'}], {'filename': 'x.wav'}, ['../x.wav']):
            bad.write_text(json.dumps(content), encoding='utf-8')
            with self.assertRaises(ValueError):
                tbp.load_exclusions([bad])

    def test_refuse_existing(self):
        target = self.root / 'exists.json'
        tbp._refuse_existing(target)  # absent: fine
        target.write_text('{}', encoding='utf-8')
        with self.assertRaises(FileExistsError):
            tbp._refuse_existing(target)
        with self.assertRaises(FileExistsError):
            tbp._refuse_existing(self.root)


# ----------------------------------------------------------------------------
# Audio I/O without soundfile
# ----------------------------------------------------------------------------

def float_wav_bytes(samples, rate=SR):
    """Minimal IEEE-float (format tag 3) mono WAV, which the stdlib wave module rejects."""
    data = np.asarray(samples, dtype='<f4').tobytes()
    fmt = struct.pack('<HHIIHH', 3, 1, rate, rate * 4, 4, 32)
    return (b'RIFF' + struct.pack('<I', 4 + 8 + len(fmt) + 8 + len(data)) + b'WAVE'
            + b'fmt ' + struct.pack('<I', len(fmt)) + fmt + b'data' + struct.pack('<I', len(data)) + data)


class AudioIoTests(unittest.TestCase):
    def setUp(self):
        self._temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self._temp.name)

    def tearDown(self):
        self._temp.cleanup()

    def test_pcm_widths_use_libsndfile_scaling(self):
        cases = {
            'u8.wav': (np.array([0, 64, 128, 255], dtype=np.uint8), np.array([-1.0, -0.5, 0.0, 127 / 128])),
            'i16.wav': (np.array([-32768, -1, 0, 1, 32767], dtype='<i2'),
                        np.array([-32768, -1, 0, 1, 32767]) / 32768.0),
            'i32.wav': (np.array([-2 ** 31, -5, 0, 7, 2 ** 31 - 1], dtype='<i4'),
                        np.array([-2 ** 31, -5, 0, 7, 2 ** 31 - 1]) / 2.0 ** 31),
        }
        for name, (ints, expected) in cases.items():
            path = write_wav(self.root / name, ints)
            audio, rate = tbp.read_wav_pcm(path)
            self.assertEqual((audio.dtype, audio.shape, rate), (np.float32, (ints.size, 1), SR), name)
            np.testing.assert_array_equal(audio[:, 0], expected.astype(np.float32), err_msg=name)
        # 24-bit: little-endian 3-byte two's complement.
        values = np.array([-(1 << 23), -1, 0, 1, (1 << 23) - 1], dtype=np.int64)
        raw = b''.join(int(v & 0xFFFFFF).to_bytes(3, 'little') for v in values)
        path = self.root / 'i24.wav'
        with wave.open(str(path), 'wb') as writer:
            writer.setnchannels(1)
            writer.setsampwidth(3)
            writer.setframerate(SR)
            writer.writeframes(raw)
        audio, _ = tbp.read_wav_pcm(path)
        np.testing.assert_array_equal(audio[:, 0], (values / 2.0 ** 23).astype(np.float32))

    def test_stereo_mean_and_decoded_hash_match_breed_trainer(self):
        pcm = to_pcm16(bark_signal(1, duration_s=0.2))
        mono_path = write_wav(self.root / 'mono.wav', pcm)
        audio, rate, reader = tbp.read_audio(mono_path)
        self.assertEqual((reader, rate, audio.shape), ('wave', SR, (pcm.size, 1)))
        mono = audio.mean(axis=1)  # exactly what cmd_measure and the breed trainer hash
        self.assertEqual(tbp.decoded_sha256(mono, rate), decoded_hash(pcm))
        stereo_path = write_wav(self.root / 'stereo.wav', np.stack([pcm, -pcm], axis=1))
        audio, _, _ = tbp.read_audio(stereo_path)
        self.assertEqual(audio.shape, (pcm.size, 2))
        np.testing.assert_array_equal(audio[:, 1], -audio[:, 0])
        wave16k, info = tbp.read_audio_16k(stereo_path)
        self.assertEqual((info['channels'], info['original_rate'], info['reader']), (2, SR, 'wave'))
        np.testing.assert_allclose(wave16k, 0.0, atol=1e-7)

    def test_read_audio_16k_resamples_other_rates(self):
        pcm = to_pcm16(bark_signal(2, duration_s=0.5, rate=22050))
        path = write_wav(self.root / 'clip22k.wav', pcm, rate=22050)
        wave16k, info = tbp.read_audio_16k(path)
        self.assertEqual(info['original_rate'], 22050)
        self.assertEqual(wave16k.dtype, np.float32)
        self.assertLessEqual(abs(wave16k.size - int(round(pcm.size * SR / 22050))), 1)
        self.assertAlmostEqual(info['duration_s'], wave16k.size / SR)

    def test_write_wav_pcm16_roundtrip_and_overwrite_refusal(self):
        pcm = to_pcm16(bark_signal(3, duration_s=0.1))
        path = self.root / 'out.wav'
        tbp.write_wav_pcm16(path, pcm.astype(np.int16))
        with wave.open(str(path), 'rb') as reader:
            self.assertEqual((reader.getnchannels(), reader.getsampwidth(), reader.getframerate()), (1, 2, SR))
        audio, _ = tbp.read_wav_pcm(path)
        np.testing.assert_array_equal(np.round(audio[:, 0] * 32768).astype(np.int16), pcm)
        with self.assertRaises(FileExistsError):
            tbp.write_wav_pcm16(path, pcm.astype(np.int16))
        with self.assertRaises(ValueError):
            tbp.write_wav_pcm16(self.root / 'float.wav', np.zeros(4, dtype=np.float32))

    def test_non_pcm_wav_needs_soundfile(self):
        samples = np.array([0.0, 0.25, -0.5, 0.75], dtype=np.float32)
        path = self.root / 'float.wav'
        path.write_bytes(float_wav_bytes(samples))
        if soundfile is None:
            with self.assertRaises(ValueError):
                tbp.read_audio(path)
        else:
            audio, rate, reader = tbp.read_audio(path)
            self.assertEqual((reader, rate), ('soundfile', SR))
            np.testing.assert_array_equal(audio[:, 0], samples)

    @unittest.skipUnless(soundfile is not None, 'soundfile is not installed')
    def test_stdlib_reader_equals_soundfile(self):
        x = bark_signal(4, duration_s=0.3)
        for subtype in ('PCM_U8', 'PCM_16', 'PCM_24', 'PCM_32'):
            path = self.root / f'{subtype}.wav'
            soundfile.write(str(path), np.stack([x, -0.5 * x], axis=1), SR, subtype=subtype)
            ours, rate = tbp.read_wav_pcm(path)
            theirs, their_rate = soundfile.read(str(path), dtype='float32', always_2d=True)
            self.assertEqual(rate, their_rate)
            np.testing.assert_array_equal(ours, theirs, err_msg=subtype)

    def test_matches_envelope_reader(self):
        from scripts.bark_peaks import envelope
        if not hasattr(envelope, 'read_audio'):
            self.skipTest('scripts.bark_peaks.envelope has no read_audio')
        path = write_wav(self.root / 'e.wav', np.stack([to_pcm16(bark_signal(5, duration_s=0.2))] * 2, axis=1))
        ours, rate, _ = tbp.read_audio(path)
        theirs, their_rate = envelope.read_audio(path)
        self.assertEqual(rate, their_rate)
        np.testing.assert_array_equal(ours, theirs)


# ----------------------------------------------------------------------------
# synth.py host changes (numpy FFT convolution instead of scipy)
# ----------------------------------------------------------------------------

class SynthNumpyConvolutionTests(unittest.TestCase):
    def test_next_fast_len_is_smallest_5_smooth(self):
        def smooth(v):
            for p in (2, 3, 5):
                while v % p == 0:
                    v //= p
            return v == 1
        for target in list(range(1, 400)) + [112000, 96000 + 16000 - 1]:
            got = _next_fast_len(target)
            self.assertGreaterEqual(got, target)
            self.assertTrue(smooth(got), target)
            self.assertFalse(any(smooth(v) for v in range(target, got)), target)

    def test_linear_convolution_head_equals_direct(self):
        rng = np.random.default_rng(0)
        for n, m in ((1, 2), (5, 3), (7, 7), (300, 1000), (4000, 1600), (16000, 2)):
            signal, kernel = rng.standard_normal(n), rng.standard_normal(m)
            got = _linear_convolve_head(signal, kernel, n)
            np.testing.assert_allclose(got, np.convolve(signal, kernel)[:n], rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(_linear_convolve_head(np.ones(3), np.ones(2), 6), [1, 2, 2, 1, 0, 0],
                                   atol=1e-12)  # zero-padded beyond the full length
        self.assertEqual(_linear_convolve_head(np.ones(3), np.ones(2), 0).size, 0)


# ----------------------------------------------------------------------------
# measure on the fixture
# ----------------------------------------------------------------------------

class MeasureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fx = shared_fixture()
        cls.out = cls.fx['measure_dir']
        cls.manifest = cls.fx['manifest']
        cls.rows = read_jsonl(cls.out / 'barks.jsonl')

    def test_skip_reasons_exclusions_and_duplicates(self):
        self.assertEqual(self.manifest['clip_skips'], EXPECTED_SKIPS)
        skipped = read_jsonl(self.out / 'skipped_clips.jsonl')
        by_reason = {}
        for entry in skipped:
            by_reason.setdefault(entry['reason'], set()).add(entry['filename'])
        self.assertEqual(by_reason['excluded_listed'], set(self.fx['unusable_names']))
        self.assertEqual(by_reason['duplicate_decoded'], set(self.fx['duplicate_names']))
        self.assertEqual(by_reason['excluded_listed_hash'], {self.fx['hash_excluded'][0]})
        used = {row['filename'] for row in self.rows}
        for names in by_reason.values():
            self.assertFalse(names & used)
        detected = json.loads((self.out / 'excluded_duplicates_detected.json').read_text(encoding='utf-8'))
        self.assertEqual({c['filename'] for c in detected['clips']}, set(self.fx['duplicate_names']))

    def test_counts_and_stdlib_reader(self):
        counts = self.manifest['counts']
        self.assertEqual(counts['clips_used'], sum(EXPECTED_USED.values()))
        self.assertEqual(self.manifest['audio_readers'], {'wave': sum(EXPECTED_USED.values()) + 3})
        self.assertTrue(self.manifest['metadata_matches_frozen_summary'])
        for split, clips in EXPECTED_USED.items():
            stats = self.manifest['splits'][split]
            self.assertEqual(stats['clips_analysed'], clips, split)
            self.assertGreater(stats['barks'], 0, split)
        # Clean fixture: (almost) every burst is found, never more than two per clip.
        expected_barks = 2 * sum(EXPECTED_USED.values())
        self.assertGreaterEqual(len(self.rows), int(0.75 * expected_barks))
        per_clip = {}
        for row in self.rows:
            per_clip[row['filename']] = per_clip.get(row['filename'], 0) + 1
        self.assertLessEqual(max(per_clip.values()), 2)

    def test_canonical_dogs_frozen_splits_and_dog7_halves(self):
        expected_split = {dog: split for dog, (_, split) in DOGS.items()}
        for row in self.rows:
            self.assertEqual(tbp.canonical_dog(row['dog_id']), row['dog_id'])
            self.assertEqual(row['split'], expected_split[row['dog_id']])
            self.assertEqual(row['breed'], DOGS[row['dog_id']][0])
        dog7 = [row for row in self.rows if row['dog_id'] == 'dog_7']
        self.assertEqual({row['filename'] for row in dog7}, set(self.fx['dog7_names']))
        self.assertEqual({row['raw_dog_id'] for row in dog7}, {'dog_7', 'dog_7b'})
        self.assertNotIn('dog_9', {row['dog_id'] for row in self.rows})
        dogs_by_split = {}
        for row in self.rows:
            dogs_by_split.setdefault(row['split'], set()).add(row['dog_id'])
        splits = list(dogs_by_split.values())
        for i, first in enumerate(splits):
            for second in splits[i + 1:]:
                self.assertFalse(first & second)
        stereo = [row for row in self.rows if row['filename'] == self.fx['stereo']]
        self.assertTrue(stereo and all(row['channels'] == 2 for row in stereo))

    def test_rise_fall_timings_follow_the_bursts(self):
        for row in self.rows:
            self.assertLess(min(abs(row['peak_s'] - p) for p in BARK_PEAKS_S), 0.02, row)
            self.assertLess(row['rise_ms'], row['fall_ms'], row)  # fast rise, slow fall
            self.assertAlmostEqual(row['rise_ms'] + row['fall_ms'], row['duration_ms'], places=2)
            self.assertLessEqual(row['start_offset_s'], row['peak_offset_s'])
            self.assertLessEqual(row['peak_offset_s'], row['end_offset_s'])
            self.assertGreaterEqual(row['start_offset_s'], 0.0)
            self.assertLessEqual(row['end_offset_s'], row['cache_length'] / SR + 1e-6)
        stats = json.loads((self.out / 'timing_stats.json').read_text(encoding='utf-8'))
        self.assertLess(stats['overall']['rise_ms']['median'], stats['overall']['fall_ms']['median'])
        self.assertEqual(set(stats['by_split']), {'train', 'validation', 'test'})
        self.assertIn('automatic', stats['label_source'])
        timing = tbp.train_timing(self.rows)
        self.assertEqual(timing['n_train_barks'], sum(row['split'] == 'train' for row in self.rows))
        self.assertAlmostEqual(timing['rise_s'] * 1000.0, timing['rise_ms_median'])

    def test_outputs_are_hashed_and_provenance_recorded(self):
        for name, digest in self.manifest['files'].items():
            self.assertEqual(sha256_path(self.out / name), digest, name)
        provenance = self.manifest['provenance']
        self.assertEqual(provenance['argv'][0], 'measure')
        self.assertIn('CC BY-NC-SA 4.0', provenance['license'])
        notes = ' '.join(provenance['notes'])
        for phrase in ('automatic', 'noncommercial', 'not real-world accuracy', 'which dog barked'):
            self.assertIn(phrase, notes)
        self.assertIn('scripts/train_bark_peaks.py', provenance['code_sha256'])
        self.assertIn('metadata.csv', provenance['file_sha256'])
        offsets = np.load(self.out / 'bark_offsets.npy')
        self.assertEqual(offsets.shape, (len(self.rows), 2))
        self.assertEqual(int(offsets[:, 1].sum()), self.manifest['counts']['cache_samples'])

    def test_spot_check_files_are_pcm16_with_audacity_labels(self):
        folder = self.out / 'spot_check'
        with open(folder / 'spot_check.csv', newline='', encoding='utf-8') as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 3)
        for row in rows:
            with wave.open(str(folder / row['wav']), 'rb') as reader:
                self.assertEqual((reader.getnchannels(), reader.getsampwidth(), reader.getframerate()), (1, 2, SR))
            lines = (folder / row['labels_file']).read_text(encoding='utf-8').splitlines()
            self.assertEqual([line.split('\t')[2] for line in lines], ['auto_bark', 'auto_peak'])
            self.assertEqual(row['owner_single_bark_yes_no'], '')

    def test_measure_refuses_existing_output(self):
        with self.assertRaises(FileExistsError):
            quiet(tbp.main, measure_argv(self.fx, self.out))

    def test_load_measure_and_lazy_pool(self):
        data = tbp.load_measure(self.out)
        try:
            pool = tbp.build_pool(data, 'train')
            self.assertEqual(sorted(pool), ['dog_1', 'dog_2', 'dog_7'])
            train_rows = [row for row in data['rows'] if row['split'] == 'train']
            self.assertEqual(sum(len(clips) for clips in pool.values()), len(train_rows))
            row = next(r for r in train_rows if r['dog_id'] == 'dog_7')
            k = [r['index'] for r in train_rows if r['dog_id'] == 'dog_7'].index(row['index'])
            clip = pool['dog_7'][k]
            self.assertIsInstance(clip, BarkClip)
            begin, length = (int(v) for v in data['offsets'][row['index']])
            expected = np.asarray(data['audio'][begin:begin + length]).astype(np.float32) / np.float32(tbp.PCM_SCALE)
            np.testing.assert_array_equal(clip.wave, expected)
            self.assertEqual((clip.dog_id, clip.breed), ('dog_7', 'husky'))
            self.assertAlmostEqual(clip.peak_offset_s, row['peak_offset_s'])
            self.assertEqual(len(pool['dog_7'][0:2]), min(2, len(pool['dog_7'])))
            # Pickles without the cache (spawned workers reopen the memory map).
            payload = pickle.dumps(pool['dog_7'])
            self.assertLess(len(payload), 4096)
            restored = pickle.loads(payload)
            np.testing.assert_array_equal(restored[k].wave, clip.wave)
            restored.audio.close()
            capped = tbp.build_pool(data, 'train', max_per_dog=1, seed=3)
            again = tbp.build_pool(data, 'train', max_per_dog=1, seed=3)
            self.assertTrue(all(len(clips) == 1 for clips in capped.values()))
            for dog in capped:
                np.testing.assert_array_equal(capped[dog][0].wave, again[dog][0].wave)
            val_pool = tbp.build_pool(data, 'validation')
            test_pool = tbp.build_pool(data, 'test')
            self.assertFalse(set(pool) & set(val_pool) or set(pool) & set(test_pool) or set(val_pool) & set(test_pool))
        finally:
            del data
            gc.collect()

    def test_spawned_workers_reopen_the_bark_cache(self):
        data = tbp.load_measure(self.out)
        try:
            pool = tbp.build_pool(data, 'train')
            cfg = MixConfig(duration_s=1.0)
            with tbp.BatchSource(pool, cfg, 11, 3, 2.0, workers=0) as local, \
                    tbp.BatchSource(pool, cfg, 11, 3, 2.0, workers=1, prefetch=1) as remote:
                for step in range(2):
                    for a, b in zip(local.get(step), remote.get(step)):
                        np.testing.assert_array_equal(a, b)
        finally:
            del data
            gc.collect()

    def test_reference_events_derive_peak_inside_range_labels(self):
        wave16k, _ = tbp.read_audio_16k(self.fx['test_clip'])
        labels = [(p - 0.03, p + 0.08, 'bark') for p in BARK_PEAKS_S]
        times, starts, ends, all_ranges = tbp.reference_events(labels, wave16k, 'peak')
        self.assertTrue(all_ranges)
        np.testing.assert_allclose(times, BARK_PEAKS_S, atol=0.02)
        np.testing.assert_allclose(starts, [p - 0.03 for p in BARK_PEAKS_S])
        times, _, _, all_ranges = tbp.reference_events([(0.5, 0.5, 'x'), (0.2, 0.3, 'y')], wave16k, 'start')
        self.assertFalse(all_ranges)
        np.testing.assert_allclose(times, [0.2, 0.5])


# ----------------------------------------------------------------------------
# Batch synthesis: in-process vs spawned workers
# ----------------------------------------------------------------------------

def tone_pool():
    t = np.arange(int(0.3 * SR)) / SR
    pool = {}
    for d, f0 in (('dog_1', 600.0), ('dog_2', 900.0), ('dog_3', 1300.0)):
        clips = []
        for k in range(3):
            peak = 0.1 + 0.02 * k
            wave_ = (np.exp(-0.5 * ((t - peak) / 0.02) ** 2) * np.sin(2 * np.pi * f0 * t)).astype(np.float32)
            clips.append(BarkClip(wave=wave_, peak_offset_s=peak, start_offset_s=peak - 0.05,
                                  end_offset_s=peak + 0.08, dog_id=d, breed='b'))
        pool[d] = clips
    return pool


class BatchSourceTests(unittest.TestCase):
    cfg = MixConfig(duration_s=0.5)

    def test_in_process_batches_are_seeded(self):
        pool = tone_pool()
        with tbp.BatchSource(pool, self.cfg, 3, 4, 2.0, workers=0) as first, \
                tbp.BatchSource(pool, self.cfg, 3, 4, 2.0, workers=0) as second:
            waves, heat, act = first.get(5)
            self.assertEqual(waves.shape, (4, 8000))
            self.assertEqual(heat.shape, (4, 1 + 8000 // HOP))
            self.assertEqual(act.shape, heat.shape)
            self.assertEqual((waves.dtype, heat.dtype, act.dtype), (np.float32,) * 3)
            for a, b in zip((waves, heat, act), second.get(5)):
                np.testing.assert_array_equal(a, b)
            self.assertFalse(np.array_equal(waves, first.get(6)[0]))

    def test_spawned_workers_match_in_process_batches(self):
        pool = tone_pool()
        with tbp.BatchSource(pool, self.cfg, 7, 5, 2.0, workers=0) as local, \
                tbp.BatchSource(pool, self.cfg, 7, 5, 2.0, workers=2, prefetch=2) as remote:
            self.assertEqual(remote.workers, 2)
            for step in range(4):  # more steps than slots: exercises slot reuse
                for a, b in zip(local.get(step), remote.get(step)):
                    np.testing.assert_array_equal(a, b)
            with self.assertRaises(ValueError):
                remote.get(10)  # worker-backed batches must be consecutive
        remote.close()  # idempotent
        self.assertEqual(remote.blocks, [])


# ----------------------------------------------------------------------------
# Decision rules that guard against test leakage
# ----------------------------------------------------------------------------

class SelectionRuleTests(unittest.TestCase):
    def test_threshold_tuning_minimises_validation_count_error(self):
        refs = [np.array([0.2, 0.6]), np.array([0.3])]
        peak = np.zeros(101, dtype=np.float32)
        peak[[20, 60]] = 0.8
        peak[40] = 0.4  # a weaker false peak that only a low threshold picks
        second = np.zeros(101, dtype=np.float32)
        second[30] = 0.7
        probs = [(peak, np.ones_like(peak)), (second, np.ones_like(second))]
        best, table = tbp.tune_threshold(probs, refs, (0.3, 0.5, 0.75), 6, None, 0.05)
        self.assertEqual(best['threshold'], 0.5)
        self.assertEqual(best['count_mae'], 0.0)
        self.assertEqual([row['threshold'] for row in table], [0.3, 0.5, 0.75])


# ----------------------------------------------------------------------------
# train -> evaluate -> predict -> evaluate-real (tiny CPU run)
# ----------------------------------------------------------------------------

@unittest.skipUnless(torch is not None, 'torch is not installed')
class TorchPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fx = shared_fixture()
        cls.run_dir = cls.fx['root'] / 'run_cpu'
        cls.summary = quiet(tbp.main, train_argv(cls.fx['measure_dir'], cls.run_dir))

    def test_train_outputs_and_validation_only_selection(self):
        for name in ('best.pt', 'best_config.json', 'history.json', 'train_summary.json', 'training_script.py'):
            self.assertTrue((self.run_dir / name).is_file(), name)
        config = json.loads((self.run_dir / 'best_config.json').read_text(encoding='utf-8'))
        self.assertEqual(config['data']['train_dogs'], ['dog_1', 'dog_2', 'dog_7'])
        self.assertEqual(config['data']['validation_dogs'], ['dog_3', 'dog_4'])
        self.assertIn(config['decode']['threshold'], (0.3, 0.5))
        self.assertIn('validation only', config['decode']['selection'])
        self.assertEqual(config['training']['batch'], 2)
        self.assertEqual(config['training']['gpu_memory_fraction'], 0.9)
        self.assertEqual(config['measure_manifest_sha256'], sha256_path(self.fx['measure_dir'] / 'measure_manifest.json'))
        self.assertGreater(config['timing']['rise_s'], 0.0)
        self.assertLess(config['timing']['rise_s'], config['timing']['fall_s'])
        self.assertEqual(self.summary['best']['epoch'], 1)
        self.assertIn('test dogs untouched', self.summary['protocol'])
        self.assertEqual(self.summary['checkpoint_sha256'], sha256_path(self.run_dir / 'best.pt'))
        history = json.loads((self.run_dir / 'history.json').read_text(encoding='utf-8'))
        self.assertEqual(len(history['epochs']), 1)
        self.assertIn('validation_baseline_rule_based', history)
        from scripts.bark_peaks.model import load_checkpoint
        model, ckpt_config = load_checkpoint(self.run_dir / 'best.pt')
        self.assertEqual(ckpt_config['decode']['threshold'], config['decode']['threshold'])
        self.assertFalse(model.training)

    def test_train_refuses_existing_run(self):
        with self.assertRaises(FileExistsError):
            quiet(tbp.main, train_argv(self.fx['measure_dir'], self.run_dir))

    def test_evaluate_once_on_held_out_test_dogs(self):
        other = self.fx['root'] / 'measure_other'
        quiet(tbp.main, measure_argv(self.fx, other, '--limit', '3', '--spot-check', '0'))
        common = ['--device', 'cpu', '--threads', '1', '--test-mixtures', '3']
        with self.assertRaises(ValueError):  # a different measurement than training used
            quiet(tbp.main, ['evaluate', '--run', str(self.run_dir), '--measure-dir', str(other), *common])
        self.assertFalse((self.run_dir / 'results.json').exists())
        results = quiet(tbp.main, ['evaluate', '--run', str(self.run_dir),
                                   '--measure-dir', str(self.fx['measure_dir']), *common])
        self.assertEqual(results['test_set']['dogs'], ['dog_5', 'dog_6'])
        self.assertEqual(len(results['items']), 3)
        for key in ('model', 'baseline_rule_based'):
            self.assertIn(key, results['headline'])
            self.assertIn(key, results)
        self.assertIn('frozen from validation', results['protocol'])
        self.assertTrue((self.run_dir / 'results.json').is_file())
        with self.assertRaises(FileExistsError):  # one evaluation only
            quiet(tbp.main, ['evaluate', '--run', str(self.run_dir),
                             '--measure-dir', str(self.fx['measure_dir']), *common])

    def test_predict_writes_json_and_audacity_labels(self):
        out = self.fx['root'] / 'predict_22k.json'
        labels = self.fx['root'] / 'predict_22k.labels.txt'
        argv = ['predict', '--run', str(self.run_dir), '--audio', str(self.fx['clip_22k']), '--out', str(out),
                '--audacity-out', str(labels), '--device', 'cpu', '--threads', '1']
        result = quiet(tbp.main, argv)
        self.assertEqual(result['count'], len(result['events']))
        self.assertEqual(result['audio']['original_rate'], 22050)
        self.assertEqual(result['audio']['channels'], 2)
        self.assertEqual(result['audio']['reader'], 'wave')
        self.assertAlmostEqual(result['audio']['duration_s'], CLIP_S, delta=0.01)
        for event in result['events']:
            self.assertLessEqual(event['start_s'], event['peak_s'])
            self.assertLessEqual(event['peak_s'], event['end_s'])
        written = json.loads(out.read_text(encoding='utf-8'))
        self.assertEqual(written['count'], result['count'])
        self.assertEqual(len([l for l in labels.read_text(encoding='utf-8').splitlines() if l]), 2 * result['count'])
        with self.assertRaises(FileExistsError):
            quiet(tbp.main, argv)

    def test_evaluate_real_with_point_labels(self):
        out = self.fx['root'] / 'real_eval.json'
        argv = ['evaluate-real', '--run', str(self.run_dir), '--audio', str(self.fx['test_clip']),
                '--labels', str(self.fx['labels']), '--match', 'peak', '--out', str(out),
                '--device', 'cpu', '--threads', '1']
        result = quiet(tbp.main, argv)
        self.assertEqual(result['reference_count'], 2)
        self.assertEqual(result['labels']['point_labels'], 2)
        np.testing.assert_allclose(result['reference_times_s'], BARK_PEAKS_S)
        for key in ('model', 'baseline_rule_based'):
            report = result[key]
            self.assertEqual(report['count_error'], report['count'] - 2)
            self.assertEqual(len(report['matches']) + len(report['missed_reference_s']), 2)
        with self.assertRaises(FileExistsError):
            quiet(tbp.main, argv)


# ----------------------------------------------------------------------------
# Host interpreter simulation: no scipy, no soundfile
# ----------------------------------------------------------------------------

BLOCKED_IMPORT_SCRIPT = r'''
import contextlib, importlib.abc, io, json, sys
BLOCKED = {'scipy', 'soundfile'}
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split('.')[0] in BLOCKED:
            raise ModuleNotFoundError(f'{name} is blocked to mimic the CUDA interpreter', name=name)
        return None
sys.meta_path.insert(0, Block())
cfg = json.loads(sys.argv[1])
from scripts import train_bark_peaks as tbp
ran_torch = False
with contextlib.redirect_stdout(io.StringIO()):
    tbp.main(cfg['measure'])
    wave16k, info = tbp.read_audio_16k(cfg['resample_wav'])
    try:
        import torch
    except ImportError:
        torch = None
    if torch is not None:
        for argv in cfg['torch_steps']:
            tbp.main(argv)
        ran_torch = True
loaded = sorted(m for m in sys.modules if m.split('.')[0] in BLOCKED)
print(json.dumps({'blocked_loaded': loaded, 'ran_torch': ran_torch, 'samples': int(wave16k.shape[0]),
                  'reader': info['reader']}))
'''


class HostInterpreterSimulationTests(unittest.TestCase):
    def test_pipeline_runs_without_scipy_and_soundfile(self):
        fx = shared_fixture()
        base = fx['root'] / 'no_scipy'
        measure_dir, run = base / 'measure', base / 'run'
        cfg = {
            'measure': measure_argv(fx, measure_dir, '--spot-check', '1'),
            'resample_wav': str(fx['clip_22k']),
            'torch_steps': [
                train_argv(measure_dir, run),
                ['evaluate', '--run', str(run), '--measure-dir', str(measure_dir), '--device', 'cpu',
                 '--threads', '1', '--test-mixtures', '2'],
                ['predict', '--run', str(run), '--audio', str(fx['test_clip']), '--out', str(base / 'p.json'),
                 '--device', 'cpu', '--threads', '1'],
            ],
        }
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
        proc = subprocess.run([sys.executable, '-c', BLOCKED_IMPORT_SCRIPT, json.dumps(cfg)], cwd=str(REPO_ROOT),
                              env=env, capture_output=True, text=True, timeout=900)
        self.assertEqual(proc.returncode, 0, proc.stderr[-4000:])
        report = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(report['blocked_loaded'], [])
        self.assertEqual(report['reader'], 'wave')
        self.assertLessEqual(abs(report['samples'] - int(round(CLIP_S * SR))), 1)
        self.assertTrue((measure_dir / 'measure_manifest.json').is_file())
        if torch is not None:
            self.assertTrue(report['ran_torch'])
            self.assertTrue((run / 'results.json').is_file())
            self.assertTrue((base / 'p.json').is_file())


if __name__ == '__main__':
    unittest.main()
