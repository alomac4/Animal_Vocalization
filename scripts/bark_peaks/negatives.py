"""Real non-bark audio for hard negatives (backgrounds and foreground distractors).

RESEARCH CODE ONLY. ``prepare`` converts three downloaded datasets into one
int16 16 kHz store with leak-free splits; ``load_negatives`` returns, per split,
a picklable memory-mapped sequence of float32 clips for ``make_mixture``.

Sources and splits (each clip is cut into chunks of at most ``CHUNK_SECONDS``):

* ESC-50 (CC BY-NC 3.0, Piczak 2015): every class except ``dog``; folds 1-3 train,
  4 validation, 5 test (the dataset's own folds keep source recordings together).
* LibriSpeech dev-clean (CC BY 4.0, Panayotov et al. 2015): read speech; split by
  speaker so no voice appears in two splits.
* MUSAN (Snyder et al. 2015; music/noise/speech, mixed CC licences): split by file;
  noise files whose name or annotation mentions dogs/barking/animals are excluded.

Licences are noncommercial-compatible at most; models trained with these
negatives inherit the most restrictive terms (DogSpeak CC BY-NC-SA 4.0, ESC-50
CC BY-NC 3.0). No bark labels come from these datasets: they are only negatives.
"""
from __future__ import annotations

import collections.abc
import csv
import hashlib
import json
import operator
import re
from pathlib import Path

import numpy as np

from scripts.bark_peaks import SAMPLE_RATE
from scripts.bark_peaks.envelope import read_audio, to_mono_16k

SPLITS = ('train', 'validation', 'test')
CHUNK_SECONDS = 30.0
PCM_SCALE = 32767.0
EXCLUDE_PATTERN = re.compile(r'dog|bark|puppy|howl|growl|whimper|yelp|woof|animal|kennel', re.IGNORECASE)
DEFAULT_CAPS_MINUTES = {'esc50': None, 'librispeech': 90.0, 'musan_music': 180.0,
                        'musan_noise': 120.0, 'musan_speech': 60.0, 'audioset': None}


def stable_split(key: str) -> str:
    """70/15/15 split by a stable hash of a grouping key (speaker or file)."""
    value = int(hashlib.sha256(key.encode('utf-8')).hexdigest()[:8], 16) / 0xFFFFFFFF
    return 'train' if value < 0.70 else 'validation' if value < 0.85 else 'test'


def _esc50_items(root: Path):
    meta = next(root.rglob('esc50.csv'))
    audio_dir = meta.parent.parent / 'audio'
    with meta.open(newline='', encoding='utf-8') as handle:
        for row in csv.DictReader(handle):
            if row['category'] == 'dog':
                continue
            fold = int(row['fold'])
            split = 'train' if fold <= 3 else 'validation' if fold == 4 else 'test'
            yield 'esc50', row['category'], audio_dir / row['filename'], split


def _librispeech_items(root: Path):
    for path in sorted(root.rglob('*.flac')):
        speaker = path.name.split('-')[0]
        yield 'librispeech', 'speech', path, stable_split('librispeech:' + speaker)


def _musan_annotations(root: Path) -> dict:
    notes = {}
    for annotation in root.rglob('ANNOTATIONS'):
        for line in annotation.read_text(encoding='utf-8', errors='replace').splitlines():
            parts = line.split(None, 1)
            if parts:
                notes[parts[0]] = line
    return notes


def _musan_items(root: Path):
    notes = _musan_annotations(root)
    for kind in ('music', 'noise', 'speech'):
        folder = next((p for p in root.rglob(kind) if p.is_dir()), None)
        if folder is None:
            continue
        for path in sorted(folder.rglob('*.wav')):
            if kind == 'noise' and (EXCLUDE_PATTERN.search(path.stem) or
                                    EXCLUDE_PATTERN.search(notes.get(path.stem, ''))):
                continue
            yield f'musan_{kind}', kind, path, stable_split('musan:' + path.stem)


def _audioset_items(root: Path):
    """``prepare_audioset_barks`` negatives: split given by the sub-folder name."""
    for split in SPLITS:
        for path in sorted((root / split).glob('*.wav')):
            yield 'audioset', 'youtube_no_dog_label', path, split


def prepare(*, esc50: Path, librispeech: Path, musan: Path = None, out: Path, caps_minutes=None, seed: int = 0,
            audioset: Path = None) -> dict:
    """Write ``negatives_<split>.npy`` (int16) + ``index.json`` + ``manifest.json`` into new ``out``."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(f'Refusing to overwrite {out}')
    caps = dict(DEFAULT_CAPS_MINUTES, **(caps_minutes or {}))
    groups = collections.defaultdict(list)
    sources = [('esc50', _esc50_items(Path(esc50))), ('librispeech', _librispeech_items(Path(librispeech)))]
    if musan is not None:  # optional: the large MUSAN download may arrive later
        sources.append(('musan', _musan_items(Path(musan))))
    if audioset is not None:
        sources.append(('audioset', _audioset_items(Path(audioset))))
    for source, items in sources:
        for item in items:
            groups[item[0]].append(item)
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True)
    buffers = {split: [] for split in SPLITS}
    offsets = {split: 0 for split in SPLITS}
    index, excluded_total = [], 0
    chunk = int(CHUNK_SECONDS * SAMPLE_RATE)
    for source in sorted(groups):
        items = groups[source]
        order = rng.permutation(len(items))
        cap = caps.get(source)
        budget = None if cap is None else int(cap * 60 * SAMPLE_RATE)
        used = 0
        for k in order:
            source_name, category, path, split = items[int(k)]
            if budget is not None and used >= budget:
                break
            audio, rate = read_audio(path)[:2]
            wave = np.asarray(to_mono_16k(audio, int(rate)), dtype=np.float32)
            if wave.size < SAMPLE_RATE // 4 or not np.isfinite(wave).all() or float(np.max(np.abs(wave))) < 1e-4:
                excluded_total += 1
                continue
            for begin in range(0, wave.size, chunk):
                piece = wave[begin:begin + chunk]
                if piece.size < SAMPLE_RATE // 4:
                    continue
                pcm = np.clip(np.round(piece * PCM_SCALE), -32768, 32767).astype(np.int16)
                buffers[split].append(pcm)
                index.append({'split': split, 'source': source_name, 'category': category,
                              'file': path.name, 'offset': offsets[split], 'length': int(pcm.size)})
                offsets[split] += int(pcm.size)
                used += int(pcm.size)
    hashes = {}
    for split in SPLITS:
        array = np.concatenate(buffers[split]) if buffers[split] else np.zeros(0, dtype=np.int16)
        path = out / f'negatives_{split}.npy'
        np.save(path, array, allow_pickle=False)
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (out / 'index.json').write_text(json.dumps(index), encoding='utf-8')
    summary = collections.defaultdict(lambda: collections.defaultdict(float))
    for row in index:
        summary[row['split']][row['source']] += row['length'] / SAMPLE_RATE / 60.0
    manifest = {
        'format': 'bark_peaks.negatives.v1', 'sample_rate': SAMPLE_RATE, 'chunk_seconds': CHUNK_SECONDS,
        'caps_minutes': caps, 'seed': seed, 'files_sha256': hashes,
        'index_sha256': hashlib.sha256((out / 'index.json').read_bytes()).hexdigest(),
        'minutes_by_split_and_source': {s: {k: round(v, 2) for k, v in d.items()} for s, d in summary.items()},
        'skipped_silent_or_short_files': excluded_total,
        'exclusions': 'ESC-50 dog class; MUSAN noise matching ' + EXCLUDE_PATTERN.pattern,
        'licences': {'esc50': 'CC BY-NC 3.0', 'librispeech': 'CC BY 4.0', 'musan': 'mixed CC (see MUSAN README)',
                     'audioset': 'labels CC BY 4.0; YouTube audio via HF mirror, research use'},
        'use': 'negatives only (backgrounds and unlabelled distractors); never bark labels',
    }
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return manifest


class NegativeList(collections.abc.Sequence):
    """Picklable, lazily memory-mapped float32 clips of one split."""

    def __init__(self, path, offsets, lengths):
        self.path = str(path)
        self.offsets = np.asarray(offsets, dtype=np.int64)
        self.lengths = np.asarray(lengths, dtype=np.int64)
        self._array = None

    def _data(self):
        if self._array is None:
            self._array = np.load(self.path, mmap_mode='r', allow_pickle=False)
        return self._array

    def __len__(self):
        return int(self.offsets.shape[0])

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        k = operator.index(index)
        if k < 0:
            k += len(self)
        if not 0 <= k < len(self):
            raise IndexError('NegativeList index out of range')
        begin, length = int(self.offsets[k]), int(self.lengths[k])
        return np.asarray(self._data()[begin:begin + length]).astype(np.float32) / np.float32(PCM_SCALE)

    def __getstate__(self):
        return {'path': self.path, 'offsets': self.offsets, 'lengths': self.lengths}

    def __setstate__(self, state):
        self.path, self.offsets, self.lengths = state['path'], state['offsets'], state['lengths']
        self._array = None


def load_negatives(directory) -> tuple[dict, str]:
    """({split: NegativeList}, manifest sha256) after verifying the store's hashes."""
    directory = Path(directory)
    manifest_path = directory / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('format') != 'bark_peaks.negatives.v1':
        raise ValueError('Unknown negatives store format')
    for name, digest in manifest['files_sha256'].items():
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Negatives store file changed: {name}')
    index = json.loads((directory / 'index.json').read_text(encoding='utf-8'))
    splits = {}
    for split in SPLITS:
        rows = [row for row in index if row['split'] == split]
        splits[split] = NegativeList(directory / f'negatives_{split}.npy',
                                     [row['offset'] for row in rows], [row['length'] for row in rows])
    return splits, hashlib.sha256(manifest_path.read_bytes()).hexdigest()
