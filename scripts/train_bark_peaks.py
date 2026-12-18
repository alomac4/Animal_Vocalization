"""Dense bark counting research CLI: measure, train, evaluate, predict, evaluate-real.

Owner's design, implemented as five subcommands:

1. ``measure``: find isolated single barks in DogSpeak automatically (envelope
   rule in ``scripts.bark_peaks.isolate``) and measure, per bark, milliseconds
   from START to PEAK (rise) and from PEAK to END (fall). Writes typical
   (median) and mean timings overall, by breed and by frozen split.
2. ``train``: synthesize dense bouts from those isolated barks, so every bark's
   start/peak/end time is known exactly, and train a SMALL model that outputs a
   bark-PEAK probability and a bark-activity probability every 10 ms frame.
3. ``evaluate``: one evaluation on synthetic mixtures built only from held-out
   (test-split) dogs, model versus the no-training rule-based baseline.
4. ``predict``: count = number of picked peaks; approximate start = peak minus
   the typical (train-split median) rise, end = peak plus the typical fall,
   clamped so that neighbouring estimates do not overlap.
5. ``evaluate-real``: compare predictions with the owner's Audacity labels.

Important limits (also recorded in every output):

- Labels are AUTOMATIC. They are derived from DogSpeak barks that an envelope
  rule judged isolated; they are not human annotations and can be wrong.
- DogSpeak (Lekhak et al., 2025) is CC BY-NC-SA 4.0 noncommercial research
  data. Models and statistics derived from it inherit that restriction.
- Synthetic-mixture results are NOT real-world accuracy. Real-world claims need
  the owner's labelled clips (``evaluate-real``).
- A bark count never identifies which dog barked.

This is research code; review it before running. The owner authorised running
it on this Windows PC (the research container is not used). Data conventions
(metadata.csv columns, canonical dog ids such as dog_7a/dog_7b -> dog_7, the
frozen dog-disjoint splits from run-summary.json, empty/duplicate exclusions,
mono handling, decoded-PCM duplicate hashes, refusal to overwrite and the
wall-clock budget) follow ``scripts/train_uta_audio_breed.py``. No network
access, downloads or installs; the DogSpeak copy is only read, never modified.

Host environment
----------------
* AUDIO interpreter (CPU torch, has scipy + soundfile):
  ``C:\\Work\\Classes\\Animal_Vocalization_Approach2\\backend\\.audio-venv\\Scripts\\python.exe``
* CUDA interpreter (RTX 4090; numpy 2.x + torch only, NO scipy / soundfile; it
  is the shared Approach 1 environment, so never install anything into it):
  ``C:\\Work\\Classes\\Animal_Vocalization\\.venv\\Scripts\\python.exe``

Every subcommand imports only numpy + stdlib at module level (torch is imported
lazily by train / evaluate / predict / evaluate-real), so all of them run under
either interpreter. WAV files are read with the stdlib ``wave`` module (integer
PCM; DogSpeak is PCM16 mono 16 kHz); soundfile is only an optional lazy
fallback for other formats (float WAV, FLAC: clear error when it is missing,
so convert such files to PCM WAV for the CUDA interpreter). Non-16 kHz input
is resampled by ``scripts.bark_peaks.envelope.to_mono_16k`` (numpy port of
scipy's ``resample_poly``), so scipy is never needed.
Synthesis workers use the Windows-safe ``spawn`` start method and exchange
batches through shared memory; worker functions are top-level and picklable.

Host paths: dataset ``C:\\Work\\Classes\\Animal_Vocalization_Approach2_data\\dogspeak\\files``
(``metadata.csv`` + ``dogspeak_released\\dog_<n>\\<file>.wav``; dog_7 lives in
dog_7a/dog_7b folders while metadata.csv says dog_7); outputs go under
``C:\\Work\\Classes\\Animal_Vocalization_Approach2_data\\bark_peaks\\`` (outside Git).

Example (PowerShell, from the Approach 2 repository root; outputs must not exist):

    $env:PYTHONPYCACHEPREFIX = "$env:TEMP\\bark_peaks_pycache"
    $data = 'C:\\Work\\Classes\\Animal_Vocalization_Approach2_data'
    $audio = 'C:\\Work\\Classes\\Animal_Vocalization_Approach2\\backend\\.audio-venv\\Scripts\\python.exe'
    $cuda = 'C:\\Work\\Classes\\Animal_Vocalization\\.venv\\Scripts\\python.exe'
    # 1. measure (CPU; either interpreter works for the PCM16 16 kHz DogSpeak files)
    & $audio -u -m scripts.train_bark_peaks measure `
      --metadata "$data\\dogspeak\\files\\metadata.csv" `
      --audio-root "$data\\dogspeak\\files\\dogspeak_released" `
      --splits docs\\uta_audio_breed\\full_dataset\\run-summary.json `
      --exclusions docs\\uta_audio_breed\\full_dataset\\excluded_unusable.json `
                   docs\\uta_audio_breed\\full_dataset\\excluded_duplicates.json `
      --out "$data\\bark_peaks\\measure_v1"
    # 2. train (GPU; defaults: --batch 128, --workers min(20, CPUs - 4),
    #    --gpu-memory-fraction 0.9, --max-minutes 30)
    & $cuda -u -m scripts.train_bark_peaks train `
      --measure-dir "$data\\bark_peaks\\measure_v1" --out "$data\\bark_peaks\\run_v1"
    # 3. one held-out synthetic evaluation (test dogs only)
    & $cuda -u -m scripts.train_bark_peaks evaluate --device cuda `
      --run "$data\\bark_peaks\\run_v1" --measure-dir "$data\\bark_peaks\\measure_v1"
    # 4. predict / 5. evaluate-real (CPU is enough; either interpreter works for
    #    PCM WAV at any rate; non-PCM files need soundfile = AUDIO interpreter)
    & $audio -u -m scripts.train_bark_peaks predict --run "$data\\bark_peaks\\run_v1" `
      --audio clip.wav --out "$data\\bark_peaks\\clip.prediction.json" `
      --audacity-out "$data\\bark_peaks\\clip.predicted_labels.txt"
    & $audio -u -m scripts.train_bark_peaks evaluate-real --run "$data\\bark_peaks\\run_v1" `
      --audio clip.wav --labels clip.labels.txt --match start `
      --out "$data\\bark_peaks\\clip.real_eval.json"

Smoke test of the pipeline on a small seeded subset: add ``--limit 500`` to
measure and e.g. ``--epochs 2 --steps-per-epoch 20 --val-mixtures 50`` to train.
"""
from __future__ import annotations

import argparse
import atexit
import collections
import collections.abc
import csv
import dataclasses
import hashlib
import importlib.metadata
import inspect
import json
import math
import multiprocessing
import operator
import os
import platform
import re
import sys
import time
import wave
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from multiprocessing import shared_memory
from pathlib import Path

if __package__ in (None, ''):
    # Allow ``python scripts/train_bark_peaks.py``; ``python -m`` is preferred.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from scripts.bark_peaks import FRAME_SECONDS, HOP, SAMPLE_RATE
from scripts.bark_peaks.decode import estimate_bounds, pick_peaks, rule_based_peaks
from scripts.bark_peaks.envelope import band_power, frame_times, power_to_db, smooth_power, to_mono_16k
from scripts.bark_peaks.isolate import SMOOTH_FRAMES, find_isolated_barks, raw_peak_frame, summarize_timings
from scripts.bark_peaks.metrics import (count_metrics, evaluate_items, event_metrics,
                                        match_events, read_audacity_labels)
from scripts.bark_peaks.synth import (BarkClip, MixConfig, activity_targets,
                                      heatmap_targets, make_mixture)
from scripts.bark_peaks.negatives import load_negatives, prepare as prepare_negative_store
# Single source of truth for canonical dog ids (dog_7a / dog_7b -> dog_7). That
# module imports only the standard library at module level.
from scripts.train_uta_audio_breed import canonical_dog

SPLITS = ('train', 'validation', 'test')
# Independent seeded random streams; every random draw is keyed by
# (seed, stream, ...) so results do not depend on worker count or call order.
STREAM_LIMIT, STREAM_SPOT, STREAM_TRAIN, STREAM_VAL, STREAM_TEST, STREAM_POOL = range(6)
PCM_SCALE = 32767.0
GAP_BINS = (0.2, 0.5)
# Host defaults (owner's Windows PC: 24 logical CPUs, 63 GB RAM, RTX 4090 24 GB).
# ~4.7 ms per 6-s mixture on one core, so ~20 synthesis workers feed a batch of
# 128 every ~40-50 ms, roughly matching a ~0.27 M-parameter model's GPU step.
DEFAULT_GPU_MEMORY_FRACTION = 0.9
DEFAULT_BATCH = 128
DEFAULT_WORKERS = max(1, min(20, (os.cpu_count() or 2) - 4))
DEFAULT_PREFETCH = 4
DEFAULT_TRAIN_THREADS = 4
DEFAULT_EVAL_THREADS = max(1, min(8, os.cpu_count() or 1))
DEFAULT_THRESHOLDS = tuple(round(0.10 + 0.05 * i, 2) for i in range(17))  # 0.10 .. 0.90
LICENSE = ('DogSpeak (Lekhak et al., 2025, DOI 10.1145/3746027.3758298): CC BY-NC-SA 4.0, '
           'noncommercial research data; derived models/statistics inherit the restriction')
NOTES = (
    'Labels are automatic: derived from DogSpeak barks that an envelope rule judged isolated; '
    'they are not human annotations.',
    'DogSpeak is CC BY-NC-SA 4.0 noncommercial research data.',
    'Synthetic-mixture results are not real-world accuracy.',
    'A bark count never identifies which dog barked.',
)
SPOT_FIELDS = ('wav', 'labels_file', 'index', 'filename', 'dog_id', 'breed', 'split',
               'start_offset_s', 'peak_offset_s', 'end_offset_s', 'rise_ms', 'fall_ms',
               'duration_ms', 'peak_db', 'floor_db', 'clip_start_s', 'clip_peak_s', 'clip_end_s',
               'owner_single_bark_yes_no', 'owner_start_ok_yes_no', 'owner_end_ok_yes_no',
               'owner_notes')


# ----------------------------------------------------------------------------
# Small utilities
# ----------------------------------------------------------------------------

def _positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError('must be a positive integer')
    return value


def _nonneg_int(text):
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError('must be a non-negative integer')
    return value


def _positive_float(text):
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError('must be a positive number')
    return value


def _nonneg_float(text):
    value = float(text)
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError('must be a non-negative number')
    return value


def _fraction(text):
    value = float(text)
    if not 0.0 < value <= 1.0:
        raise argparse.ArgumentTypeError('must be in (0, 1]')
    return value


def _unit_interval(text):
    value = float(text)
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError('must be in [0, 1]')
    return value


def _threshold_list(text):
    try:
        values = sorted({round(float(part), 6) for part in str(text).split(',') if part.strip()})
    except ValueError:
        raise argparse.ArgumentTypeError('thresholds must be comma-separated numbers') from None
    if not values or any(not 0.0 < v < 1.0 for v in values):
        raise argparse.ArgumentTypeError('thresholds must be numbers in (0, 1)')
    return tuple(values)


def _rng(*entropy):
    return np.random.default_rng(np.random.SeedSequence([int(e) for e in entropy]))


def sha256_file(path, chunk=1 << 20):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(chunk), b''):
            digest.update(block)
    return digest.hexdigest()


def _json_default(obj):
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f'Object of type {type(obj).__name__} is not JSON serializable')


def _dumps(obj):
    return json.dumps(obj, indent=2, default=_json_default) + '\n'


def _plain(obj):
    """JSON round trip: builtin types only (needed for torch weights_only loading)."""
    return json.loads(json.dumps(obj, default=_json_default))


def _refuse_existing(path):
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError(f'Refusing to overwrite existing output: {path}')


def _write_json_new(path, obj):
    text = _dumps(obj)
    with open(path, 'x', encoding='utf-8') as stream:
        stream.write(text)


def _write_json_replace(path, obj):
    """Atomically rewrite a file this run created itself (e.g. history.json)."""
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(_dumps(obj), encoding='utf-8')
    os.replace(temp, path)


def _r(value, digits=6):
    return round(float(value), digits)


def _nan_to(value, replacement):
    if value is None:
        return replacement
    value = float(value)
    return replacement if math.isnan(value) else value


def _opt_float(value):
    return None if value is None else float(value)


def _slug(text):
    return re.sub(r'[^A-Za-z0-9]+', '-', str(text)).strip('-') or 'x'


def _min_gap(times):
    times = np.sort(np.asarray(times, dtype=np.float64))
    return float(np.min(np.diff(times))) if times.size >= 2 else None


def _gap_bin(min_gap_s):
    if min_gap_s is None:
        return 'single_or_none'
    if min_gap_s < GAP_BINS[0]:
        return f'<{GAP_BINS[0]}'
    if min_gap_s < GAP_BINS[1]:
        return f'{GAP_BINS[0]}-{GAP_BINS[1]}'
    return f'>={GAP_BINS[1]}'


def _package_versions():
    versions = {}
    for name in ('numpy', 'scipy', 'soundfile', 'torch'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _code_sha256():
    here = Path(__file__).resolve()
    root = here.parents[1]
    paths = [here] + sorted((here.parent / 'bark_peaks').glob('*.py'))
    return {path.relative_to(root).as_posix(): sha256_file(path) for path in paths if path.is_file()}


def _provenance(argv, *, seeds, config, files=None):
    """Git-independent provenance recorded in every output JSON."""
    return {
        'argv': [str(a) for a in argv],
        'seeds': dict(seeds),
        'config': _plain(config),
        'file_sha256': dict(files or {}),
        'code_sha256': _code_sha256(),
        'package_versions': _package_versions(),
        'python': platform.python_version(),
        'platform': platform.platform(),
        'utc_timestamp': datetime.now(timezone.utc).isoformat(),
        'license': LICENSE,
        'notes': list(NOTES),
    }


# ----------------------------------------------------------------------------
# DogSpeak metadata, frozen splits and exclusions (breed-trainer conventions)
# ----------------------------------------------------------------------------

def check_filename(name):
    if not isinstance(name, str) or Path(name).name != name or not name.endswith('.wav') or name == '.wav':
        raise ValueError(f'Unsafe filename: {name!r}')
    return name


def read_metadata(path):
    """metadata.csv with filename, breed, dog_id (sex optional) columns."""
    with open(path, newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream)
        missing = {'filename', 'breed', 'dog_id'} - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f'metadata.csv lacks columns: {sorted(missing)}')
        rows = [dict(row) for row in reader]
    seen = set()
    for row in rows:
        check_filename(row['filename'])
        canonical_dog(row['dog_id'])
        if row['filename'] in seen:
            raise ValueError(f'Duplicate filename in metadata: {row["filename"]}')
        seen.add(row['filename'])
    return rows


def load_frozen_splits(path):
    """Canonical dog id -> split from the frozen breed run-summary.json."""
    summary = json.loads(Path(path).read_text(encoding='utf-8'))
    splits = summary.get('splits') if isinstance(summary, dict) else None
    if not isinstance(splits, dict) or any(not isinstance(splits.get(s), dict) for s in SPLITS):
        raise ValueError('Split summary lacks train/validation/test dog lists')
    assignment = {}
    for split in SPLITS:
        for dog in splits[split].get('dogs', ()):
            if canonical_dog(dog) != dog:
                raise ValueError(f'Frozen split lists a non-canonical dog id: {dog}')
            if dog in assignment:
                raise ValueError(f'Dog appears in more than one frozen split: {dog}')
            assignment[dog] = split
    if not assignment:
        raise ValueError('Frozen split summary lists no dogs')
    return assignment, summary


def assign_splits(rows, assignment):
    """Attach canonical dog id and frozen split; returns (assigned, unassigned)."""
    breeds = {}
    assigned, unassigned = [], []
    for row in sorted(rows, key=lambda r: r['filename']):
        check_filename(row['filename'])
        dog = canonical_dog(row['dog_id'])
        if breeds.setdefault(dog, row['breed']) != row['breed']:
            raise ValueError(f'Conflicting breed for dog {dog}')
        record = dict(row, canonical_dog_id=dog)
        split = assignment.get(dog)
        if split is None:
            unassigned.append(record)
        else:
            record['split'] = split
            assigned.append(record)
    return assigned, unassigned


def load_exclusions(paths):
    """Frozen exclusion lists (excluded_unusable.json / excluded_duplicates.json).

    Entries are filenames or dicts with ``filename`` and optionally the breed
    trainer's ``decoded_sha256`` (sha256 of mono float32 PCM bytes + rate).
    """
    names, hashes, sources = set(), set(), []
    for path in paths or ():
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        if not isinstance(data, list):
            raise ValueError(f'Exclusion file must hold a JSON list: {path}')
        for item in data:
            if isinstance(item, str):
                names.add(check_filename(item))
            elif isinstance(item, dict) and 'filename' in item:
                names.add(check_filename(item['filename']))
                if item.get('decoded_sha256'):
                    hashes.add(str(item['decoded_sha256']))
            else:
                raise ValueError(f'Unrecognised exclusion entry in {path}')
        sources.append({'path': str(path), 'sha256': sha256_file(path), 'entries': len(data)})
    return names, hashes, sources


def audio_candidates(audio_root, row):
    """Candidate paths, in order: flat cache layout (breed trainer), then upstream dog folders.

    ``audio_root`` may be the flat cache, the DogSpeak ``files`` folder or its
    ``dogspeak_released`` folder. Upstream DogSpeak stores dog_7 in two folders,
    ``dog_7a`` and ``dog_7b``, while metadata.csv lists ``dog_7``; so the raw id,
    the canonical id and the canonical id's a/b halves are all tried.
    """
    root = Path(audio_root)
    name = check_filename(row['filename'])
    raw_dog = str(row.get('dog_id', ''))
    folders = []
    if re.fullmatch(r'dog_\d+[ab]?', raw_dog):
        dog = canonical_dog(raw_dog)
        for folder in (raw_dog, dog, dog + 'a', dog + 'b'):
            if folder not in folders:
                folders.append(folder)
    candidates = [root / name]
    for base in (root, root / 'dogspeak_released'):
        candidates += [base / folder / name for folder in folders]
    return candidates


def locate_audio(audio_root, row):
    """First existing candidate from :func:`audio_candidates`, else ``None``."""
    for candidate in audio_candidates(audio_root, row):
        if candidate.is_file():
            return candidate
    return None


def decoded_sha256(mono, rate):
    """Same duplicate identity as the breed trainer's ``decoded_sha256``."""
    return hashlib.sha256(np.ascontiguousarray(mono).tobytes() + str(rate).encode()).hexdigest()


# ----------------------------------------------------------------------------
# Audio I/O (stdlib ``wave``; soundfile only as an optional lazy fallback)
# ----------------------------------------------------------------------------

def read_wav_pcm(path):
    """Integer-PCM WAV via the stdlib ``wave`` module -> ``(float32 (frames, channels), rate)``.

    Scaling equals soundfile/libsndfile ``sf.read(dtype='float32')`` exactly:
    ``int / 2**(bits - 1)`` (8-bit WAV is unsigned and centred first), so the
    decoded-PCM duplicate hashes match the breed trainer's. Raises
    ``wave.Error`` / ``EOFError`` for non-PCM or malformed files. A trailing
    partial frame is dropped.
    """
    with wave.open(str(path), 'rb') as reader:
        channels = reader.getnchannels()
        width = reader.getsampwidth()
        rate = reader.getframerate()
        if reader.getcomptype() != 'NONE':
            raise wave.Error(f'compressed WAV is not supported: {reader.getcomptype()}')
        raw = reader.readframes(reader.getnframes())
    if channels < 1 or rate < 1:
        raise wave.Error(f'invalid WAV header: channels={channels} rate={rate}')
    frame_bytes = width * channels
    usable = (len(raw) // frame_bytes) * frame_bytes
    raw = raw[:usable]
    if width == 1:
        values = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - np.float32(128.0)) / np.float32(128.0)
    elif width == 2:
        values = np.frombuffer(raw, dtype='<i2').astype(np.float32) / np.float32(32768.0)
    elif width == 3:
        triples = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        ints = triples[:, 0] | (triples[:, 1] << 8) | (triples[:, 2] << 16)
        ints = np.where(ints >= (1 << 23), ints - (1 << 24), ints)
        values = (ints.astype(np.float64) / float(1 << 23)).astype(np.float32)
    elif width == 4:
        values = (np.frombuffer(raw, dtype='<i4').astype(np.float64) / float(1 << 31)).astype(np.float32)
    else:
        raise wave.Error(f'unsupported PCM sample width: {width} bytes')
    return np.ascontiguousarray(values.reshape(-1, channels)), int(rate)


def read_audio(path):
    """``(float32 (frames, channels), rate, reader)`` for one audio file.

    Integer-PCM WAV is read with the stdlib (``reader == 'wave'``), so no
    optional package is needed for DogSpeak or ordinary PCM recordings. Other
    formats (e.g. float WAV, FLAC) fall back to soundfile when it is installed
    (``reader == 'soundfile'``); otherwise a clear ``ValueError`` is raised.
    """
    try:
        audio, rate = read_wav_pcm(path)
        return audio, rate, 'wave'
    except (wave.Error, EOFError) as exc:
        stdlib_error = exc
    try:
        import soundfile as sf
    except ImportError:
        raise ValueError(f'{path}: not an integer-PCM WAV readable by the stdlib wave module '
                         f'({type(stdlib_error).__name__}: {stdlib_error}) and soundfile is not installed '
                         'in this interpreter; convert the file to PCM16 WAV or use the audio interpreter'
                         ) from stdlib_error
    audio, rate = sf.read(str(path), dtype='float32', always_2d=True)
    return np.ascontiguousarray(audio, dtype=np.float32), int(rate), 'soundfile'


def write_wav_pcm16(path, pcm, rate=SAMPLE_RATE):
    """Write mono int16 PCM with the stdlib ``wave`` module; refuses to overwrite."""
    pcm = np.asarray(pcm)
    if pcm.dtype != np.int16 or pcm.ndim != 1:
        raise ValueError('write_wav_pcm16 expects a 1-D int16 array')
    with open(path, 'xb') as stream:
        with wave.open(stream, 'wb') as writer:
            writer.setnchannels(1)
            writer.setsampwidth(2)
            writer.setframerate(int(rate))
            writer.writeframes(pcm.astype('<i2', copy=False).tobytes())


def isolation_parameters(args):
    """(overrides passed to find_isolated_barks, full effective parameters)."""
    params = list(inspect.signature(find_isolated_barks).parameters.values())[1:]
    defaults = {p.name: p.default for p in params if p.default is not inspect.Parameter.empty}
    overrides = {}
    for name in ('drop_db', 'min_prominence_db', 'min_snr_db', 'min_quiet_s', 'max_duration_s'):
        value = getattr(args, name, None)
        if value is not None:
            if name not in defaults:
                raise ValueError(f'find_isolated_barks has no parameter {name}')
            overrides[name] = value
    return overrides, dict(defaults, **overrides)


# ----------------------------------------------------------------------------
# measure
# ----------------------------------------------------------------------------

def _timing_stats(barks, records):
    if not barks:
        return {'overall': None, 'by_breed': {}, 'by_split': {}, 'by_split_breed': {}}
    return {
        'overall': summarize_timings(barks),
        'by_breed': summarize_timings(barks, [r['breed'] for r in records]).get('by_group', {}),
        'by_split': summarize_timings(barks, [r['split'] for r in records]).get('by_group', {}),
        'by_split_breed': summarize_timings(
            barks, [f"{r['split']}/{r['breed']}" for r in records]).get('by_group', {}),
    }


def _write_spot_check(out, records, audio, count, seed):
    """Seeded sample of isolated-bark cuts as PCM16 WAV + Audacity labels for owner review."""
    folder = out / 'spot_check'
    folder.mkdir()
    k = min(int(count), len(records))
    chosen = sorted(_rng(seed, STREAM_SPOT).choice(len(records), size=k, replace=False).tolist()) if k else []
    rows = []
    for j, index in enumerate(chosen):
        rec = records[index]
        stem = (f"{j:03d}_{rec['split']}_{_slug(rec['breed'])}_"
                f"{_slug(Path(rec['filename']).stem)}_b{rec['bark_in_clip']}")
        pcm = np.array(audio[rec['cache_start']:rec['cache_start'] + rec['cache_length']], dtype=np.int16)
        write_wav_pcm16(folder / f'{stem}.wav', pcm, SAMPLE_RATE)
        # Audacity label track: automatic start-end range plus a point label at the peak.
        labels = (f"{rec['start_offset_s']:.6f}\t{rec['end_offset_s']:.6f}\tauto_bark\n"
                  f"{rec['peak_offset_s']:.6f}\t{rec['peak_offset_s']:.6f}\tauto_peak\n")
        with open(folder / f'{stem}.labels.txt', 'x', encoding='utf-8') as stream:
            stream.write(labels)
        rows.append({
            'wav': f'{stem}.wav', 'labels_file': f'{stem}.labels.txt', 'index': rec['index'],
            'filename': rec['filename'], 'dog_id': rec['dog_id'], 'breed': rec['breed'],
            'split': rec['split'], 'start_offset_s': rec['start_offset_s'],
            'peak_offset_s': rec['peak_offset_s'], 'end_offset_s': rec['end_offset_s'],
            'rise_ms': rec['rise_ms'], 'fall_ms': rec['fall_ms'], 'duration_ms': rec['duration_ms'],
            'peak_db': rec['peak_db'], 'floor_db': rec['floor_db'], 'clip_start_s': rec['start_s'],
            'clip_peak_s': rec['peak_s'], 'clip_end_s': rec['end_s'],
            'owner_single_bark_yes_no': '', 'owner_start_ok_yes_no': '', 'owner_end_ok_yes_no': '',
            'owner_notes': '',
        })
    with open(folder / 'spot_check.csv', 'x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=SPOT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return k


def cmd_measure(args, argv):
    out = Path(args.out)
    _refuse_existing(out)
    rows = read_metadata(args.metadata)
    assignment, summary = load_frozen_splits(args.splits)
    assigned, unassigned = assign_splits(rows, assignment)
    excluded_names, excluded_hashes, exclusion_sources = load_exclusions(args.exclusions)
    overrides, isolation = isolation_parameters(args)
    audio_root = Path(args.audio_root)
    if not audio_root.is_dir():
        raise FileNotFoundError(f'Audio root is not a directory: {audio_root}')
    metadata_sha = sha256_file(args.metadata)
    files = {'metadata.csv': metadata_sha, 'splits_summary': sha256_file(args.splits)}
    for source in exclusion_sources:
        files['exclusions:' + Path(source['path']).name] = source['sha256']
    config = {
        'metadata': str(args.metadata), 'audio_root': str(audio_root), 'splits': str(args.splits),
        'exclusions': [str(p) for p in args.exclusions], 'limit': args.limit,
        'spot_check': args.spot_check, 'isolation_parameters': isolation,
        'isolation_overrides': overrides, 'sample_rate': SAMPLE_RATE, 'hop': HOP,
        'pcm_scale': PCM_SCALE,
    }
    provenance = _provenance(argv, seeds={'limit_and_spot_check_seed': args.seed}, config=config, files=files)

    clip_skips = collections.Counter()
    readers = collections.Counter()
    skipped = []

    def skip(row, reason, detail=None):
        clip_skips[reason] += 1
        entry = {'filename': row['filename'], 'dog_id': row.get('canonical_dog_id'),
                 'split': row.get('split'), 'reason': reason}
        if detail:
            entry['detail'] = detail
        skipped.append(entry)

    for row in unassigned:
        skip(row, 'unassigned_dog')
    candidates = []
    for row in assigned:
        if row['filename'] in excluded_names:
            skip(row, 'excluded_listed')
        else:
            candidates.append(row)
    if args.limit is not None and args.limit < len(candidates):
        chosen = np.sort(_rng(args.seed, STREAM_LIMIT).choice(len(candidates), size=args.limit, replace=False))
        candidates = [candidates[int(i)] for i in chosen]
    by_name = {row['filename']: row for row in candidates}

    out.mkdir(parents=True, exist_ok=False)
    began = time.monotonic()
    region_rejections = collections.Counter()
    records, barks, raw_offsets = [], [], []
    clip_hash, clip_split = {}, {}
    error_limit = max(20, len(candidates) // 100)
    errors = 0
    written = 0
    raw_path = out / 'bark_audio.partial.bin'
    print(json.dumps({'candidates': len(candidates), 'unassigned': len(unassigned),
                      'excluded_listed': clip_skips['excluded_listed']}), flush=True)
    with open(raw_path, 'xb') as raw:
        for count, row in enumerate(candidates, 1):
            if count % 2000 == 0:
                print(f'measure {count}/{len(candidates)} isolated_barks={len(records)} '
                      f'elapsed_min={(time.monotonic() - began) / 60:.1f}', flush=True)
            path = locate_audio(audio_root, row)
            if path is None:
                skip(row, 'missing_audio')
                continue
            if path.stat().st_size == 0:
                skip(row, 'empty_file')
                continue
            try:
                audio, rate, reader = read_audio(path)
            except Exception as exc:  # undecodable upstream file
                skip(row, 'unreadable', f'{type(exc).__name__}: {exc}'[:300])
                continue
            if audio.shape[0] == 0 or not np.isfinite(audio).all():
                skip(row, 'invalid_audio')
                continue
            readers[reader] += 1
            rate = int(rate)
            mono = audio.mean(axis=1)
            digest = decoded_sha256(mono, rate)
            if digest in excluded_hashes:
                skip(row, 'excluded_listed_hash')
                continue
            try:
                wave = np.asarray(to_mono_16k(mono, rate), dtype=np.float32)
                found, reasons = find_isolated_barks(wave, **overrides)
            except Exception as exc:
                errors += 1
                skip(row, 'analysis_error', f'{type(exc).__name__}: {exc}'[:300])
                if errors > error_limit:
                    raise RuntimeError(f'Too many analysis errors ({errors}); last on {row["filename"]}') from exc
                continue
            clip_hash[row['filename']] = digest
            clip_split[row['filename']] = row['split']
            region_rejections.update({str(k): int(v) for k, v in dict(reasons).items()})
            n_samples = int(wave.shape[0])
            for bark_index, bark in enumerate(found):
                # floor/ceil so the cut always contains [start, end] (rounding
                # could otherwise give start_offset_s slightly below zero).
                lo = min(max(int(math.floor(bark.cut_start_s * SAMPLE_RATE + 1e-6)), 0), n_samples)
                hi = min(max(int(math.ceil(bark.cut_end_s * SAMPLE_RATE - 1e-6)), 0), n_samples)
                if hi <= lo:
                    region_rejections['empty_cut'] += 1
                    continue
                pcm = np.round(np.clip(wave[lo:hi], -1.0, 1.0) * PCM_SCALE).astype(np.int16)
                raw.write(pcm.tobytes())
                raw_offsets.append((written, hi - lo))
                written += hi - lo
                cut0 = lo / SAMPLE_RATE
                records.append({
                    'filename': row['filename'], 'dog_id': row['canonical_dog_id'],
                    'raw_dog_id': row['dog_id'], 'breed': row['breed'], 'sex': row.get('sex', ''),
                    'split': row['split'], 'bark_in_clip': bark_index,
                    'start_s': _r(bark.start_s), 'peak_s': _r(bark.peak_s), 'end_s': _r(bark.end_s),
                    'rise_ms': _r((bark.peak_s - bark.start_s) * 1000.0, 3),
                    'fall_ms': _r((bark.end_s - bark.peak_s) * 1000.0, 3),
                    'duration_ms': _r((bark.end_s - bark.start_s) * 1000.0, 3),
                    'peak_db': _r(bark.peak_db, 3), 'floor_db': _r(bark.floor_db, 3),
                    'cut_start_s': _r(cut0), 'cut_end_s': _r(hi / SAMPLE_RATE),
                    'start_offset_s': _r(bark.start_s - cut0), 'peak_offset_s': _r(bark.peak_s - cut0),
                    'end_offset_s': _r(bark.end_s - cut0),
                    'clip_seconds': _r(n_samples / SAMPLE_RATE), 'original_rate': rate,
                    'channels': int(audio.shape[1]), 'decoded_sha256': digest,
                })
                barks.append(bark)

    # Exact decoded duplicates are excluded entirely, as in the breed trainer.
    hash_counts = collections.Counter(clip_hash.values())
    duplicates = sorted(name for name, digest in clip_hash.items() if hash_counts[digest] > 1)
    duplicate_set = set(duplicates)
    for name in duplicates:
        skip(by_name[name], 'duplicate_decoded')
    keep = [i for i, rec in enumerate(records) if rec['filename'] not in duplicate_set]

    lengths = np.array([raw_offsets[i][1] for i in keep], dtype=np.int64)
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(np.int64) if keep else np.zeros(0, np.int64)
    offsets = np.stack([starts, lengths], axis=1) if keep else np.zeros((0, 2), dtype=np.int64)
    total = int(lengths.sum()) if keep else 0
    audio_path = out / 'bark_audio.npy'
    if total > 0:
        source = np.memmap(raw_path, dtype=np.int16, mode='r')
        target = np.lib.format.open_memmap(audio_path, mode='w+', dtype=np.int16, shape=(total,))
        for new_index, old_index in enumerate(keep):
            begin, length = raw_offsets[old_index]
            target[int(offsets[new_index, 0]):int(offsets[new_index, 0]) + length] = source[begin:begin + length]
        target.flush()
        del target, source
    else:
        np.save(audio_path, np.zeros(0, dtype=np.int16))
    raw_path.unlink()
    np.save(out / 'bark_offsets.npy', offsets)

    kept_records, kept_barks = [], []
    for new_index, old_index in enumerate(keep):
        kept_records.append(dict(records[old_index], index=new_index,
                                 cache_start=int(offsets[new_index, 0]),
                                 cache_length=int(offsets[new_index, 1])))
        kept_barks.append(barks[old_index])
    with open(out / 'barks.jsonl', 'x', encoding='utf-8') as stream:
        for rec in kept_records:
            stream.write(json.dumps(rec, default=_json_default) + '\n')
    with open(out / 'skipped_clips.jsonl', 'x', encoding='utf-8') as stream:
        for entry in skipped:
            stream.write(json.dumps(entry, default=_json_default) + '\n')
    _write_json_new(out / 'excluded_duplicates_detected.json', {
        'provenance': provenance,
        'rule': 'all clips whose decoded mono PCM hash occurs more than once are excluded',
        'clips': [{'filename': name, 'decoded_sha256': clip_hash[name], 'split': clip_split[name]}
                  for name in duplicates]})
    _write_json_new(out / 'rejections.json', {
        'provenance': provenance, 'clip_skips': dict(sorted(clip_skips.items())),
        'region_rejections': dict(sorted(region_rejections.items()))})
    stats = _timing_stats(kept_barks, kept_records)
    _write_json_new(out / 'timing_stats.json', dict(stats, provenance=provenance,
                                                    label_source='automatic isolated DogSpeak barks'))
    spot_audio = np.load(audio_path, mmap_mode='r') if total > 0 else np.zeros(0, dtype=np.int16)
    spot_count = _write_spot_check(out, kept_records, spot_audio, args.spot_check, args.seed)
    del spot_audio  # releases the memory map (Windows keeps mapped files locked)

    used = [name for name in clip_hash if name not in duplicate_set]
    split_stats = {}
    for split in SPLITS:
        split_records = [rec for rec in kept_records if rec['split'] == split]
        split_stats[split] = {
            'clips_analysed': sum(1 for name in used if clip_split[name] == split),
            'clips_with_barks': len({rec['filename'] for rec in split_records}),
            'barks': len(split_records),
            'dogs_with_barks': len({rec['dog_id'] for rec in split_records}),
            'barks_by_breed': dict(sorted(collections.Counter(rec['breed'] for rec in split_records).items())),
        }
    output_files = {}
    for name in ('barks.jsonl', 'bark_audio.npy', 'bark_offsets.npy', 'timing_stats.json',
                 'rejections.json', 'skipped_clips.jsonl', 'excluded_duplicates_detected.json'):
        output_files[name] = sha256_file(out / name)
    output_files['spot_check/spot_check.csv'] = sha256_file(out / 'spot_check' / 'spot_check.csv')
    manifest = {
        'format': 'bark_peaks.measure.v1',
        'provenance': provenance,
        'label_source': 'automatic: envelope-rule isolated single DogSpeak barks; not human annotation',
        'metadata_sha256': metadata_sha,
        'frozen_summary_metadata_sha256': summary.get('metadata_sha256'),
        'metadata_matches_frozen_summary': metadata_sha == summary.get('metadata_sha256'),
        'exclusion_sources': exclusion_sources,
        'isolation_parameters': isolation,
        'counts': {
            'metadata_clips': len(rows), 'assigned_clips': len(assigned),
            'unassigned_clips': len(unassigned), 'candidate_clips': len(candidates),
            'limit': args.limit, 'clips_decoded': len(clip_hash), 'clips_used': len(used),
            'clips_with_isolated_barks': len({rec['filename'] for rec in kept_records}),
            'isolated_barks_before_duplicate_removal': len(records),
            'isolated_barks': len(kept_records), 'cache_samples': total, 'spot_check': spot_count,
        },
        'clip_skips': dict(sorted(clip_skips.items())),
        'audio_readers': dict(sorted(readers.items())),
        'region_rejections': dict(sorted(region_rejections.items())),
        'splits': split_stats,
        'files': output_files,
        'sample_rate': SAMPLE_RATE, 'pcm_scale': PCM_SCALE,
        'seconds': time.monotonic() - began,
    }
    # Written last: its presence marks a completed measurement.
    _write_json_new(out / 'measure_manifest.json', manifest)
    print(json.dumps({'isolated_barks': len(kept_records), 'clips_used': len(used),
                      'splits': {s: split_stats[s]['barks'] for s in SPLITS}}), flush=True)
    return manifest


# ----------------------------------------------------------------------------
# Loading measurements, pools and timings
# ----------------------------------------------------------------------------

def load_measure(measure_dir, verify=True):
    folder = Path(measure_dir)
    manifest_path = folder / 'measure_manifest.json'
    if not manifest_path.is_file():
        raise FileNotFoundError(f'Measure directory is incomplete (no measure_manifest.json): {folder}')
    manifest_sha = sha256_file(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if verify:
        for name in ('barks.jsonl', 'bark_audio.npy', 'bark_offsets.npy'):
            expected = manifest.get('files', {}).get(name)
            if expected is None or sha256_file(folder / name) != expected:
                raise ValueError(f'{name} differs from the measure manifest')
    rows = [json.loads(line) for line in (folder / 'barks.jsonl').read_text(encoding='utf-8').splitlines()
            if line.strip()]
    offsets = np.load(folder / 'bark_offsets.npy')
    if offsets.ndim != 2 or offsets.shape != (len(rows), 2):
        raise ValueError('bark_offsets.npy does not align with barks.jsonl')
    if any(int(row['index']) != i for i, row in enumerate(rows)):
        raise ValueError('barks.jsonl indices are not sequential')
    total = int(offsets[:, 1].sum()) if len(rows) else 0
    audio_path = folder / 'bark_audio.npy'
    audio = np.load(audio_path, mmap_mode='r') if total > 0 else np.zeros(0, dtype=np.int16)
    if audio.ndim != 1 or audio.dtype != np.int16 or audio.shape[0] < total:
        raise ValueError('bark_audio.npy is not a 1-D int16 cache covering bark_offsets.npy')
    return {'dir': folder, 'manifest': manifest, 'manifest_sha256': manifest_sha,
            'rows': rows, 'offsets': offsets, 'audio': audio,
            'audio_source': BarkAudio(audio_path, audio)}


class BarkAudio:
    """The measure step's int16 bark cache, memory-mapped on first use.

    Pickles as its path only, so spawned synthesis workers reopen the memory map
    (shared through the OS page cache) instead of receiving a copy of the cache.
    """

    def __init__(self, path, array=None):
        self.path = str(path)
        self._array = array

    @property
    def array(self):
        if self._array is None:
            self._array = np.load(self.path, mmap_mode='r')
        return self._array

    def close(self):
        """Drop this object's reference to the memory map."""
        self._array = None

    def __getstate__(self):
        return {'path': self.path}

    def __setstate__(self, state):
        self.path = state['path']
        self._array = None


class ClipList(collections.abc.Sequence):
    """One dog's isolated barks; each item is decoded to a :class:`BarkClip` on access.

    Avoids holding a float32 copy of the whole training pool in every process.
    Item ``k`` equals ``BarkClip(int16 cut / PCM_SCALE as float32, offsets, dog, breed)``
    no matter which process decodes it, so batches do not depend on the worker count.
    """

    def __init__(self, audio, dog, breed, begins, lengths, peaks, starts, ends):
        self.audio = audio
        self.dog = str(dog)
        self.breed = str(breed)
        self.begins = np.asarray(begins, dtype=np.int64)
        self.lengths = np.asarray(lengths, dtype=np.int64)
        self.peaks = np.asarray(peaks, dtype=np.float64)
        self.starts = np.asarray(starts, dtype=np.float64)
        self.ends = np.asarray(ends, dtype=np.float64)
        size = self.begins.shape[0]
        if any(a.shape != (size,) for a in (self.lengths, self.peaks, self.starts, self.ends)):
            raise ValueError('ClipList arrays must be 1-D and aligned')

    def __len__(self):
        return int(self.begins.shape[0])

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        k = operator.index(index)
        if k < 0:
            k += len(self)
        if not 0 <= k < len(self):
            raise IndexError('ClipList index out of range')
        begin, length = int(self.begins[k]), int(self.lengths[k])
        cut = np.asarray(self.audio.array[begin:begin + length]).astype(np.float32) / np.float32(PCM_SCALE)
        return BarkClip(wave=cut, peak_offset_s=float(self.peaks[k]), start_offset_s=float(self.starts[k]),
                        end_offset_s=float(self.ends[k]), dog_id=self.dog, breed=self.breed)


def build_pool(data, split, *, max_per_dog=None, seed=0):
    """dict[canonical dog id, ClipList] (a sequence of BarkClip) for one frozen split."""
    by_dog = collections.defaultdict(list)
    for row in data['rows']:
        if row['split'] == split:
            by_dog[row['dog_id']].append(row)
    source = data.get('audio_source') or BarkAudio(Path(data['dir']) / 'bark_audio.npy', data['audio'])
    pool = {}
    for dog in sorted(by_dog):
        if canonical_dog(dog) != dog:
            raise ValueError(f'Measure rows hold a non-canonical dog id: {dog}')
        items = by_dog[dog]
        if max_per_dog is not None and len(items) > max_per_dog:
            dog_number = int(dog.split('_')[1])
            picked = np.sort(_rng(seed, STREAM_POOL, dog_number).choice(len(items), size=max_per_dog,
                                                                         replace=False))
            items = [items[int(i)] for i in picked]
        breeds = {row['breed'] for row in items}
        if len(breeds) != 1:
            raise ValueError(f'Conflicting breed for dog {dog}')
        spans = np.array([data['offsets'][int(row['index'])] for row in items], dtype=np.int64).reshape(-1, 2)
        pool[dog] = ClipList(source, dog, breeds.pop(), spans[:, 0], spans[:, 1],
                             [float(row['peak_offset_s']) for row in items],
                             [float(row['start_offset_s']) for row in items],
                             [float(row['end_offset_s']) for row in items])
    return pool


def train_timing(rows):
    """Typical (median) rise/fall of train-split isolated barks, used for decoding."""
    train_rows = [row for row in rows if row['split'] == 'train']
    if not train_rows:
        raise ValueError('No isolated train-split barks; cannot derive typical rise/fall')
    rise = np.array([float(row['rise_ms']) for row in train_rows])
    fall = np.array([float(row['fall_ms']) for row in train_rows])
    return {
        'rise_s': float(np.median(rise)) / 1000.0, 'fall_s': float(np.median(fall)) / 1000.0,
        'rise_ms_median': float(np.median(rise)), 'fall_ms_median': float(np.median(fall)),
        'rise_ms_mean': float(np.mean(rise)), 'fall_ms_mean': float(np.mean(fall)),
        'rise_ms_p25_p75': [float(np.percentile(rise, 25)), float(np.percentile(rise, 75))],
        'fall_ms_p25_p75': [float(np.percentile(fall, 25)), float(np.percentile(fall, 75))],
        'n_train_barks': len(train_rows), 'statistic': 'median',
        'source': 'automatically isolated train-split DogSpeak barks (measure step)',
    }


def mix_config_from(values):
    names = {f.name for f in dataclasses.fields(MixConfig)}
    unknown = set(values) - names
    if unknown:
        raise ValueError(f'Unknown MixConfig fields: {sorted(unknown)}')
    return MixConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in values.items()})


def _mix_overrides(value):
    """MixConfig overrides from a JSON object string or a JSON file path."""
    text = Path(value).read_text(encoding='utf-8') if Path(value).is_file() else value
    overrides = json.loads(text)
    if not isinstance(overrides, dict):
        raise ValueError('--mix-overrides must be a JSON object')
    return overrides


def _mixture_summary(mixtures):
    bins = collections.Counter(_gap_bin(m.get('min_gap_s')) for m in mixtures)
    dogs = collections.Counter(len(set(m.get('dog_ids') or ())) for m in mixtures)
    return {
        'mixtures': len(mixtures),
        'labelled_peaks': int(sum(len(m['peaks_s']) for m in mixtures)),
        'empty_mixtures': int(sum(len(m['peaks_s']) == 0 for m in mixtures)),
        'gap_bins': dict(sorted(bins.items())),
        'distinct_dogs_per_mixture': {str(k): v for k, v in sorted(dogs.items())},
    }


# ----------------------------------------------------------------------------
# On-the-fly synthesis (optionally in spawned worker processes)
# ----------------------------------------------------------------------------

# Per-process state of a synthesis worker, set by _init_synthesis_worker. Worker
# functions are top-level so they pickle under the Windows 'spawn' start method.
_WORKER_STATE = {}


def _example(pool, cfg, sigma_frames, entropy, negatives=None):
    """One mixture and its frame targets; a pure function of ``entropy``.

    ``negatives`` (real non-bark clips) serve as backgrounds and unlabelled
    distractors when the MixConfig enables them; ``None`` reproduces v1.
    """
    mix = make_mixture(pool, _rng(*entropy), cfg, backgrounds=negatives, distractors=negatives)
    wave = np.asarray(mix['wave'], dtype=np.float32)
    n_frames = 1 + wave.shape[0] // HOP
    heat = np.asarray(heatmap_targets(mix['peaks_s'], n_frames, sigma_frames=sigma_frames), dtype=np.float32)
    # Activity covers every audible bark, including edge barks whose peak lies
    # outside the mixture (those are not counted, so they have no heatmap peak).
    act = np.asarray(activity_targets(mix.get('active_starts_s', mix['starts_s']),
                                      mix.get('active_ends_s', mix['ends_s']), n_frames), dtype=np.float32)
    return wave, heat, act


def _slot_views(buffer, batch, n_samples, n_frames):
    """(waves, heat, activity) float32 arrays laid out back to back in one shared buffer."""
    wave_bytes = batch * n_samples * 4
    frame_bytes = batch * n_frames * 4
    waves = np.ndarray((batch, n_samples), dtype=np.float32, buffer=buffer, offset=0)
    heat = np.ndarray((batch, n_frames), dtype=np.float32, buffer=buffer, offset=wave_bytes)
    act = np.ndarray((batch, n_frames), dtype=np.float32, buffer=buffer, offset=wave_bytes + frame_bytes)
    return waves, heat, act


def _slot_bytes(batch, n_samples, n_frames):
    return 4 * batch * (n_samples + 2 * n_frames)


def _init_synthesis_worker(pool, cfg, sigma, seed, batch, n_samples, n_frames, block_names, negatives=None):
    """ProcessPoolExecutor initializer: attach the shared batch slots in this worker."""
    blocks = [shared_memory.SharedMemory(name=name) for name in block_names]
    _WORKER_STATE.clear()
    # Keep the SharedMemory objects referenced: their mappings back the views.
    _WORKER_STATE.update(pool=pool, cfg=cfg, sigma=float(sigma), seed=int(seed), negatives=negatives,
                         views=[_slot_views(block.buf, batch, n_samples, n_frames) for block in blocks],
                         blocks=blocks)
    atexit.register(_release_worker_state)


def _release_worker_state():
    """Drop the numpy views before closing the shared blocks (avoids BufferError noise at exit)."""
    _WORKER_STATE.pop('views', None)
    for block in _WORKER_STATE.pop('blocks', ()):
        try:
            block.close()
        except (BufferError, OSError):
            pass
    _WORKER_STATE.clear()


def _fill_slot_rows(slot, step, lo, hi):
    """Synthesize examples ``lo..hi-1`` of batch ``step`` straight into shared slot ``slot``."""
    state = _WORKER_STATE
    waves, heat, act = state['views'][slot]
    for i in range(lo, hi):
        wave_i, heat_i, act_i = _example(state['pool'], state['cfg'], state['sigma'],
                                         (state['seed'], STREAM_TRAIN, int(step), i), state.get('negatives'))
        if wave_i.shape != waves.shape[1:] or heat_i.shape != heat.shape[1:] or act_i.shape != act.shape[1:]:
            raise RuntimeError(f'example shapes {wave_i.shape}/{heat_i.shape} do not match the shared '
                               f'slot {waves.shape[1:]}/{heat.shape[1:]}')
        waves[i] = wave_i
        heat[i] = heat_i
        act[i] = act_i
    return slot, step, lo, hi


class BatchSource:
    """Seeded training batches; batch ``step`` is identical for any worker count.

    Example ``i`` of batch ``step`` is ``_example(..., (seed, STREAM_TRAIN, step, i))``.
    With ``workers > 0``, spawned processes (Windows-safe; no torch import) write
    examples directly into ``prefetch`` shared-memory batch slots, so no large
    arrays travel through pipes; ``get`` must then be called with consecutive
    steps 0, 1, 2, ... and returns private copies. ``workers == 0`` synthesizes
    in-process. Call :meth:`close` (or use ``with``) to stop workers and free the
    shared memory.
    """

    def __init__(self, pool, cfg, seed, batch, sigma_frames, workers=0, prefetch=DEFAULT_PREFETCH, negatives=None):
        self.pool, self.cfg, self.seed, self.batch = pool, cfg, int(seed), int(batch)
        self.negatives = negatives
        self.sigma = float(sigma_frames)
        self.prefetch = max(1, int(prefetch))
        self.n_samples = int(round(cfg.duration_s * SAMPLE_RATE))
        self.n_frames = 1 + self.n_samples // HOP
        self.executor = None
        self.blocks = []
        self.views = []
        self.pending = {}
        self.workers = 0
        self.next_submit = 0
        self.next_get = 0
        if self.batch < 1:
            raise ValueError('batch must be positive')
        if int(workers) > 0:
            self._start(int(workers))

    def _start(self, workers):
        context = multiprocessing.get_context('spawn')
        size = _slot_bytes(self.batch, self.n_samples, self.n_frames)
        try:
            for _ in range(self.prefetch):
                self.blocks.append(shared_memory.SharedMemory(create=True, size=size))
            self.views = [_slot_views(block.buf, self.batch, self.n_samples, self.n_frames)
                          for block in self.blocks]
            self.executor = ProcessPoolExecutor(
                max_workers=workers, mp_context=context, initializer=_init_synthesis_worker,
                initargs=(self.pool, self.cfg, self.sigma, self.seed, self.batch, self.n_samples,
                          self.n_frames, [block.name for block in self.blocks], self.negatives))
            self.workers = workers
            self.chunk = max(1, -(-self.batch // workers))
            for _ in range(self.prefetch):
                self._submit_next()
        except BaseException:
            self.close()
            raise

    def _keys(self, step):
        return [(self.seed, STREAM_TRAIN, int(step), i) for i in range(self.batch)]

    def _submit_next(self):
        step = self.next_submit
        slot = step % self.prefetch
        self.pending[step] = [self.executor.submit(_fill_slot_rows, slot, step, lo, min(self.batch, lo + self.chunk))
                              for lo in range(0, self.batch, self.chunk)]
        self.next_submit += 1

    def get(self, step):
        step = int(step)
        if self.executor is None:
            parts = [_example(self.pool, self.cfg, self.sigma, key, self.negatives) for key in self._keys(step)]
            waves, heat, act = (np.stack(column) for column in zip(*parts))
            return waves, heat, act
        if step != self.next_get:
            raise ValueError(f'worker-backed batches must be requested in order; expected step '
                             f'{self.next_get}, got {step}')
        for future in self.pending.pop(step):
            future.result()  # re-raises any worker error
        waves, heat, act = (np.array(view, copy=True) for view in self.views[step % self.prefetch])
        self.next_get += 1
        self._submit_next()  # the slot was copied out, so it can be refilled
        return waves, heat, act

    def close(self):
        if self.executor is not None:
            self.executor.shutdown(wait=True, cancel_futures=True)
            self.executor = None
        self.pending.clear()
        self.views = []
        for block in self.blocks:
            try:
                block.close()
            except BufferError:  # a caller still holds a view; the OS frees it at exit
                pass
            try:
                block.unlink()
            except FileNotFoundError:
                pass
        self.blocks = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


# ----------------------------------------------------------------------------
# Decoding and scoring helpers
# ----------------------------------------------------------------------------

def decode_peak_frames(peak_prob, activity_prob, threshold, min_distance_frames, activity_threshold):
    frames = pick_peaks(np.asarray(peak_prob, dtype=np.float32), threshold=float(threshold),
                        min_distance_frames=int(min_distance_frames),
                        activity_prob=None if activity_threshold is None else np.asarray(activity_prob,
                                                                                         dtype=np.float32),
                        activity_threshold=activity_threshold)
    return np.asarray(frames, dtype=np.int64)


def _prf(tp, fp, fn):
    """Pooled precision/recall/F1. 0/0 conventions: no predictions and no
    references is perfect (1.0); predictions without references give recall
    1.0 and precision 0.0; references without predictions give precision 1.0
    and recall 0.0; F1 = 2tp/(2tp+fp+fn), 1.0 when that denominator is 0."""
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    denominator = 2 * tp + fp + fn
    f1 = 2 * tp / denominator if denominator else 1.0
    return {'precision': float(precision), 'recall': float(recall), 'f1': float(f1)}


def quick_scores(refs, ests, tolerance_s):
    """Pooled event scores (per-item optimal matching) plus count errors."""
    tp = fp = fn = 0
    for ref, est in zip(refs, ests):
        result = event_metrics(np.asarray(ref, dtype=np.float64), np.asarray(est, dtype=np.float64),
                               tolerance_s)
        tp += int(result['tp'])
        fp += int(result['fp'])
        fn += int(result['fn'])
    counts = count_metrics([len(r) for r in refs], [len(e) for e in ests])
    return dict(tp=tp, fp=fp, fn=fn, **_prf(tp, fp, fn),
                count_mae=_opt_float(counts.get('mae')), count_bias=_opt_float(counts.get('bias')),
                exact_rate=_opt_float(counts.get('exact_rate')),
                within1_rate=_opt_float(counts.get('within1_rate')),
                relative_mae=_opt_float(counts.get('relative_mae')))


def tune_threshold(probs, refs, thresholds, min_distance_frames, activity_threshold, tolerance_s):
    """Choose the decode threshold on validation only: minimum count MAE, then
    maximum event F1, then closest to 0.5, then the lower threshold."""
    table = []
    for threshold in thresholds:
        ests = [decode_peak_frames(p, a, threshold, min_distance_frames, activity_threshold) * FRAME_SECONDS
                for p, a in probs]
        scores = quick_scores(refs, ests, tolerance_s)
        scores['threshold'] = float(threshold)
        table.append(scores)
    best = min(table, key=lambda s: (_nan_to(s['count_mae'], math.inf), -_nan_to(s['f1'], -math.inf),
                                     abs(s['threshold'] - 0.5), s['threshold']))
    return best, table


def _events_from_peaks(times, wave_len, decode, peak_prob=None, activity_prob=None, frames=None):
    times = np.asarray(times, dtype=np.float64)
    bounds = estimate_bounds(times, rise_s=float(decode['rise_s']), fall_s=float(decode['fall_s']),
                             clamp=True, duration_s=wave_len / SAMPLE_RATE)
    if len(bounds) != len(times):
        raise RuntimeError('estimate_bounds returned a different number of events than peaks')
    events = []
    for k, (start, peak, end) in enumerate(bounds):
        event = {'start_s': float(start), 'peak_s': float(peak), 'end_s': float(end)}
        if frames is not None:
            frame = int(frames[k])
            event['peak_prob'] = float(peak_prob[frame])
            event['activity_prob'] = float(activity_prob[frame])
        events.append(event)
    return events


def model_events(predict_fn, model, wave, decode, device):
    peak_prob, activity_prob = predict_fn(model, np.asarray(wave, dtype=np.float32), device=device)
    peak_prob = np.asarray(peak_prob, dtype=np.float32)
    activity_prob = np.asarray(activity_prob, dtype=np.float32)
    frames = decode_peak_frames(peak_prob, activity_prob, decode['threshold'],
                                decode['min_distance_frames'], decode['activity_threshold'])
    return _events_from_peaks(frames * FRAME_SECONDS, len(wave), decode, peak_prob, activity_prob, frames)


def baseline_events(wave, decode):
    times = np.sort(np.asarray(rule_based_peaks(np.asarray(wave, dtype=np.float32)), dtype=np.float64))
    return _events_from_peaks(times, len(wave), decode)


def _item(mix, events):
    return {
        'ref_peaks': np.asarray(mix['peaks_s'], dtype=np.float64),
        'ref_starts': np.asarray(mix['starts_s'], dtype=np.float64),
        'ref_ends': np.asarray(mix['ends_s'], dtype=np.float64),
        'est_peaks': np.array([e['peak_s'] for e in events], dtype=np.float64),
        'est_starts': np.array([e['start_s'] for e in events], dtype=np.float64),
        'est_ends': np.array([e['end_s'] for e in events], dtype=np.float64),
        'min_gap_s': mix.get('min_gap_s'),
    }


# ----------------------------------------------------------------------------
# Torch / run loading
# ----------------------------------------------------------------------------

def _setup_torch(device, gpu_memory_fraction, threads):
    import torch
    if device == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA was requested but is unavailable; refusing silent CPU fallback '
                               '(pass --device cpu explicitly)')
        torch.cuda.set_per_process_memory_fraction(float(gpu_memory_fraction))
    torch.set_num_threads(int(threads))
    return torch


def _training_config(config, run_dir):
    if isinstance(config, dict) and 'decode' in config and 'timing' in config:
        return config
    fallback = Path(run_dir) / 'best_config.json'
    if fallback.is_file():
        stored = json.loads(fallback.read_text(encoding='utf-8'))
        if 'decode' in stored and 'timing' in stored:
            return stored
    raise ValueError('Checkpoint config lacks decode/timing settings')


def decode_settings(config):
    threshold = config['decode'].get('threshold')
    if threshold is None:
        raise ValueError('Checkpoint has no tuned decode threshold')
    activity = config['decode'].get('activity_threshold')
    return {
        'threshold': float(threshold),
        'min_distance_frames': int(config['decode']['min_distance_frames']),
        'activity_threshold': None if activity is None else float(activity),
        'rise_s': float(config['timing']['rise_s']),
        'fall_s': float(config['timing']['fall_s']),
    }


def load_run(run_dir, device, gpu_memory_fraction, threads):
    run = Path(run_dir)
    checkpoint = run / 'best.pt'
    if not checkpoint.is_file():
        raise FileNotFoundError(f'No best.pt in {run}')
    torch = _setup_torch(device, gpu_memory_fraction, threads)
    from scripts.bark_peaks.model import load_checkpoint, predict
    model, config = load_checkpoint(checkpoint, map_location='cpu')
    model = model.to(device)
    model.eval()
    config = _training_config(config, run)
    return {'torch': torch, 'model': model, 'predict': predict, 'config': config,
            'decode': decode_settings(config), 'checkpoint_sha256': sha256_file(checkpoint)}


def read_audio_16k(path):
    """Mono float32 16 kHz waveform + provenance info (stdlib WAV reader first).

    Channels are averaged and other rates resampled by ``to_mono_16k`` (numpy
    only), so this works under both host interpreters for integer-PCM WAV.
    """
    path = Path(path)
    audio, rate, reader = read_audio(path)
    if audio.shape[0] == 0 or not np.isfinite(audio).all():
        raise ValueError(f'Audio is empty or non-finite: {path}')
    wave = np.asarray(to_mono_16k(audio, int(rate)), dtype=np.float32)
    if wave.ndim != 1:
        raise ValueError(f'to_mono_16k returned shape {wave.shape}; expected a 1-D waveform')
    info = {'path': str(path), 'sha256': sha256_file(path), 'original_rate': int(rate),
            'channels': int(audio.shape[1]), 'original_frames': int(audio.shape[0]),
            'reader': reader, 'duration_s': wave.shape[0] / SAMPLE_RATE}
    return wave, info


# ----------------------------------------------------------------------------
# train
# ----------------------------------------------------------------------------

def _predict_all(torch, model, predict_fn, waves, device):
    model.eval()
    probs = []
    with torch.no_grad():
        for wave in waves:
            peak, activity = predict_fn(model, np.asarray(wave, dtype=np.float32), device=device)
            probs.append((np.asarray(peak, dtype=np.float32), np.asarray(activity, dtype=np.float32)))
    model.train()
    return probs


def cmd_train(args, argv):
    out = Path(args.out)
    _refuse_existing(out)
    data = load_measure(args.measure_dir)
    timing = train_timing(data['rows'])
    train_pool = build_pool(data, 'train', max_per_dog=args.max_barks_per_dog, seed=args.seed)
    val_pool = build_pool(data, 'validation')
    if not train_pool or not val_pool:
        raise ValueError('Training needs isolated barks from both train and validation dogs')
    if set(train_pool) & set(val_pool):
        raise ValueError('Train and validation pools share dogs')
    cfg = dataclasses.replace(MixConfig(), duration_s=args.mix_seconds) if args.mix_seconds else MixConfig()
    if args.mix_overrides:
        cfg = mix_config_from(dict(dataclasses.asdict(cfg), **_mix_overrides(args.mix_overrides)))
    negatives, negatives_sha = (load_negatives(args.negatives) if args.negatives else ({}, None))
    init = None
    if args.init_run:
        init_checkpoint = Path(args.init_run) / 'best.pt'
        init = {'run': str(args.init_run), 'checkpoint_sha256': sha256_file(init_checkpoint)}
    print(json.dumps({'train_dogs': len(train_pool), 'train_barks': sum(map(len, train_pool.values())),
                      'validation_dogs': len(val_pool), 'validation_barks': sum(map(len, val_pool.values())),
                      'rise_ms_median': timing['rise_ms_median'], 'fall_ms_median': timing['fall_ms_median'],
                      'negative_clips': {k: len(v) for k, v in negatives.items()}, 'init': init}),
          flush=True)
    # Fixed seeded validation set, built only from validation dogs (and validation negatives).
    val_negatives = negatives.get('validation')
    val_set = [make_mixture(val_pool, _rng(args.val_seed, STREAM_VAL, i), cfg,
                            backgrounds=val_negatives, distractors=val_negatives) for i in range(args.val_mixtures)]
    val_refs = [np.asarray(m['peaks_s'], dtype=np.float64) for m in val_set]
    val_summary = _mixture_summary(val_set)
    baseline_val = quick_scores(val_refs, [np.sort(np.asarray(rule_based_peaks(np.asarray(m['wave'], np.float32)),
                                                              dtype=np.float64)) for m in val_set],
                                args.tolerance)
    config = {
        'format': 'bark_peaks.model.v1',
        'model_class': 'BarkPeakNet', 'model_kwargs': {},
        'constants': {'sample_rate': SAMPLE_RATE, 'hop': HOP, 'frame_seconds': FRAME_SECONDS},
        'timing': timing,
        'mix_config': dataclasses.asdict(cfg),
        'targets': {'sigma_frames': args.sigma_frames},
        'decode': {'threshold': None, 'min_distance_frames': args.min_distance_frames,
                   'activity_threshold': args.activity_threshold, 'threshold_grid': list(args.thresholds),
                   'tolerance_s': args.tolerance,
                   'selection': 'min validation count MAE, tie-break max validation event F1; '
                                'threshold tuned on validation only'},
        'training': {'seed': args.seed, 'val_seed': args.val_seed, 'batch': args.batch, 'epochs': args.epochs,
                     'steps_per_epoch': args.steps_per_epoch, 'lr': args.lr, 'weight_decay': args.weight_decay,
                     'schedule': 'AdamW + cosine annealing to 5% of lr over planned steps',
                     'activity_weight': args.activity_weight, 'grad_clip': args.grad_clip,
                     'max_minutes': args.max_minutes, 'device': args.device,
                     'gpu_memory_fraction': args.gpu_memory_fraction, 'threads': args.threads,
                     'workers': args.workers, 'prefetch': args.prefetch,
                     'synthesis': 'spawned workers write into shared-memory batch slots; '
                                  'batches are identical for any worker count',
                     'max_barks_per_dog': args.max_barks_per_dog,
                     'val_mixtures': args.val_mixtures},
        'data': {'measure_dir': str(args.measure_dir), 'train_dogs': sorted(train_pool),
                 'validation_dogs': sorted(val_pool),
                 'train_barks': sum(map(len, train_pool.values())),
                 'validation_barks': sum(map(len, val_pool.values()))},
        'measure_manifest_sha256': data['manifest_sha256'],
        'negatives': ({'dir': str(args.negatives), 'manifest_sha256': negatives_sha,
                       'use': 'train split for training, validation split for validation; test split untouched'}
                      if negatives_sha else None),
        'init_from': init,
        'license': LICENSE + ('; negatives include ESC-50 (CC BY-NC 3.0), LibriSpeech (CC BY 4.0), MUSAN'
                              if negatives_sha else ''),
        'notes': list(NOTES),
    }
    provenance = _provenance(argv, seeds={'seed': args.seed, 'val_seed': args.val_seed}, config=config,
                             files={'measure_manifest.json': data['manifest_sha256'],
                                    **({'negatives_manifest.json': negatives_sha} if negatives_sha else {})})
    out.mkdir(parents=True, exist_ok=False)
    (out / 'training_script.py').write_bytes(Path(__file__).read_bytes())
    # Spawned synthesis workers import only numpy + this module (never torch).
    source = BatchSource(train_pool, cfg, args.seed, args.batch, args.sigma_frames, args.workers, args.prefetch,
                         negatives=negatives.get('train'))
    try:
        return _train_loop(args, out, config, provenance, val_set, val_refs, val_summary, baseline_val, source)
    finally:
        source.close()


def load_real_validation(folder):
    """[(wave, bark intervals, ignore intervals)] from a prepare_audioset_barks folder."""
    folder = Path(folder)
    items = []
    for line in (folder / 'labels.jsonl').read_text(encoding='utf-8').splitlines():
        if line:
            row = json.loads(line)
            wave, _ = read_audio_16k(folder / row['clip'])
            items.append((wave, [tuple(b) for b in row['barks']], [(s, e) for s, e, *_ in row.get('ignore', [])]))
    return items


def tune_real(torch, model, predict_fn, real_val, args, activity_grid=(None, 0.3, 0.5)):
    """Best (threshold, activity gate) on real clips: max F1, then min count MAE.

    Count MAE alone degenerates on sparse real clips (predicting almost nothing
    scores well), so event F1 leads.
    """
    probs = _predict_all(torch, model, predict_fn, [item[0] for item in real_val], args.device)
    best = None
    for activity in activity_grid:
        for threshold in args.thresholds:
            tp = fp = fn = 0
            abs_error = 0
            for (peak, act), (_, barks, ignore) in zip(probs, real_val):
                frames = decode_peak_frames(peak, act, threshold, args.min_distance_frames, activity)
                a, b, c, _, counted = match_intervals(frames * FRAME_SECONDS, barks, ignore, 0.1)
                tp, fp, fn = tp + a, fp + b, fn + c
                abs_error += abs(counted - len(barks))
            row = dict(_prf(tp, fp, fn), threshold=float(threshold), activity_threshold=activity,
                       count_mae=abs_error / max(1, len(real_val)), tp=tp, fp=fp, fn=fn)
            if best is None or (-row['f1'], row['count_mae']) < (-best['f1'], best['count_mae']):
                best = row
    return best


def _train_loop(args, out, config, provenance, val_set, val_refs, val_summary, baseline_val, source):
    real_val = load_real_validation(args.real_val) if args.real_val else None
    torch = _setup_torch(args.device, args.gpu_memory_fraction, args.threads)
    from scripts.bark_peaks.model import (BarkPeakNet, activity_loss, count_parameters, peak_focal_loss,
                                          predict, save_checkpoint)
    device = torch.device(args.device)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.manual_seed(args.seed)
    model = BarkPeakNet(init_seed=args.seed).to(device)   # --seed also controls the initial weights
    if config.get('init_from'):
        # Fine-tune: start from an earlier run's selected weights (same architecture).
        from scripts.bark_peaks.model import load_checkpoint
        initial, _ = load_checkpoint(Path(config['init_from']['run']) / 'best.pt', map_location='cpu')
        model.load_state_dict(initial.state_dict(), strict=True)
    n_params = int(count_parameters(model))
    config = dict(config, parameters=n_params)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    planned_steps = args.epochs * args.steps_per_epoch
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, planned_steps),
                                                           eta_min=args.lr * 0.05)
    history = {'provenance': provenance, 'parameters': n_params, 'validation_set': val_summary,
               'validation_baseline_rule_based': baseline_val, 'epochs': []}
    print(json.dumps({'parameters': n_params, 'device': args.device, 'workers': source.workers,
                      'validation': val_summary, 'baseline_validation_count_mae': baseline_val['count_mae'],
                      'baseline_validation_f1': baseline_val['f1']}), flush=True)
    began = time.monotonic()
    budget_s = args.max_minutes * 60.0
    stopped_reason = 'completed'
    global_step = 0
    best_key, best_record, best_decode = None, None, None
    for epoch in range(1, args.epochs + 1):
        tick = time.monotonic()
        model.train()
        totals = {'loss': 0.0, 'peak_loss': 0.0, 'activity_loss': 0.0}
        steps = 0
        for _ in range(args.steps_per_epoch):
            if time.monotonic() - began > budget_s:
                stopped_reason = 'time_budget'
                break
            waves, heat, act = source.get(global_step)
            x = torch.from_numpy(waves).to(device)
            heat_t = torch.from_numpy(heat).to(device)
            act_t = torch.from_numpy(act).to(device)
            logits = model(x)
            if logits.ndim != 3 or tuple(logits.shape[:2]) != (x.shape[0], 2) or logits.shape[2] != heat_t.shape[1]:
                raise RuntimeError(f'Model output {tuple(logits.shape)} does not match targets {tuple(heat_t.shape)}')
            peak_loss = peak_focal_loss(logits[:, 0], heat_t)
            act_loss = activity_loss(logits[:, 1], act_t)
            loss = peak_loss + args.activity_weight * act_loss
            # One host/device synchronisation per step for all three values.
            loss_value, peak_value, act_value = torch.stack(
                [loss.detach(), peak_loss.detach(), act_loss.detach()]).tolist()
            if not math.isfinite(loss_value):
                raise RuntimeError(f'Non-finite training loss at step {global_step}')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            scheduler.step()
            totals['loss'] += loss_value
            totals['peak_loss'] += peak_value
            totals['activity_loss'] += act_value
            steps += 1
            global_step += 1
        if steps == 0:
            break
        probs = _predict_all(torch, model, predict, [m['wave'] for m in val_set], args.device)
        best_t, table = tune_threshold(probs, val_refs, args.thresholds, args.min_distance_frames,
                                       args.activity_threshold, args.tolerance)
        key = (_nan_to(best_t['count_mae'], math.inf), -_nan_to(best_t['f1'], -math.inf))
        real_best = None
        if real_val:
            # Real human-labelled validation clips decide checkpoint and decoding.
            real_best = tune_real(torch, model, predict, real_val, args)
            key = (-real_best['f1'], real_best['count_mae'])
            best_t = dict(best_t, threshold=real_best['threshold'], real_validation=real_best)
        improved = best_key is None or key < best_key
        if improved:
            best_key = key
            checkpoint_config = _plain(config)
            checkpoint_config['decode']['threshold'] = best_t['threshold']
            if real_best is not None:
                checkpoint_config['decode']['activity_threshold'] = real_best['activity_threshold']
                checkpoint_config['decode']['selection'] = (
                    'max real-validation (AudioSet balanced-train strong labels) event F1, '
                    'tie-break real count MAE; threshold and activity gate tuned on that set only')
            checkpoint_config['selected'] = {'epoch': epoch, 'global_step': global_step, 'validation': best_t}
            checkpoint_config = _plain(checkpoint_config)
            save_checkpoint(out / 'best.pt', model, checkpoint_config)
            _write_json_replace(out / 'best_config.json', dict(checkpoint_config, provenance=provenance))
            best_decode = decode_settings(checkpoint_config)
            best_record = {'epoch': epoch, 'global_step': global_step, 'validation': best_t}
        elapsed = time.monotonic() - tick
        record = {
            'epoch': epoch, 'steps': steps, 'global_step': global_step,
            'loss': totals['loss'] / steps, 'peak_loss': totals['peak_loss'] / steps,
            'activity_loss': totals['activity_loss'] / steps, 'lr': float(scheduler.get_last_lr()[0]),
            'validation': best_t,
            'threshold_table': [{'threshold': s['threshold'], 'count_mae': s['count_mae'], 'f1': s['f1']}
                                for s in table],
            'improved': improved, 'seconds': elapsed,
            'elapsed_minutes': (time.monotonic() - began) / 60.0,
        }
        history['epochs'].append(record)
        _write_json_replace(out / 'history.json', history)
        print(f"epoch {epoch:03d}/{args.epochs} steps={steps} loss={record['loss']:.4f} "
              f"val_count_mae={best_t['count_mae']:.4f} val_f1={best_t['f1']:.4f} "
              f"threshold={best_t['threshold']:.2f} improved={improved} seconds={elapsed:.1f}"
              + (f" real_mae={real_best['count_mae']:.3f} real_f1={real_best['f1']:.3f} "
                 f"real_p={real_best['precision']:.3f} real_r={real_best['recall']:.3f} "
                 f"activity={real_best['activity_threshold']}" if real_best else ''), flush=True)
        if stopped_reason == 'time_budget':
            break
    if best_record is None:
        raise RuntimeError('No epoch completed within the time budget; no checkpoint was saved')
    summary = {
        'provenance': provenance,
        'parameters': n_params,
        'best': best_record,
        'decode': best_decode,
        'validation_baseline_rule_based': baseline_val,
        'validation_set': val_summary,
        'stopped_reason': stopped_reason,
        'epochs_completed': len(history['epochs']),
        'global_steps': global_step,
        'training_seconds': time.monotonic() - began,
        'peak_gpu_bytes': int(torch.cuda.max_memory_allocated()) if args.device == 'cuda' else None,
        'torch_version': torch.__version__,
        'device_name': torch.cuda.get_device_name() if args.device == 'cuda' else 'cpu',
        'checkpoint_sha256': sha256_file(out / 'best.pt'),
        'protocol': 'validation-only selection of checkpoint and decode threshold; test dogs untouched',
    }
    _write_json_new(out / 'train_summary.json', summary)
    print(json.dumps({'best': best_record, 'decode': best_decode, 'stopped_reason': stopped_reason}), flush=True)
    return summary


# ----------------------------------------------------------------------------
# evaluate (synthetic, held-out test dogs)
# ----------------------------------------------------------------------------

def cmd_evaluate(args, argv):
    run = Path(args.run)
    results_path = run / args.results_name
    _refuse_existing(results_path)
    data = load_measure(args.measure_dir)
    loaded = load_run(run, args.device, args.gpu_memory_fraction, args.threads)
    config, decode = loaded['config'], loaded['decode']
    expected = config.get('measure_manifest_sha256')
    if expected is not None and expected != data['manifest_sha256']:
        raise ValueError('Measure directory differs from the one used for training')
    cfg = mix_config_from(config['mix_config'])
    if args.mix_overrides:
        # Same test distribution for runs trained differently (e.g. v1 vs v2).
        cfg = mix_config_from(dict(dataclasses.asdict(cfg), **_mix_overrides(args.mix_overrides)))
    test_negatives, negatives_sha = None, None
    if args.negatives:
        splits, negatives_sha = load_negatives(args.negatives)
        test_negatives = splits['test']
    test_pool = build_pool(data, 'test')
    if not test_pool:
        raise ValueError('No isolated barks for test dogs')
    trained_on = set(config.get('data', {}).get('train_dogs', ())) | set(config.get('data', {}).get(
        'validation_dogs', ()))
    if set(test_pool) & trained_on:
        raise ValueError('Test dogs overlap train/validation dogs')
    tolerance = args.tolerance
    model_items, baseline_items, compact, mixtures = [], [], [], []
    refs, model_ests, baseline_ests = [], [], []
    began = time.monotonic()
    with loaded['torch'].no_grad():
        for i in range(args.test_mixtures):
            mix = make_mixture(test_pool, _rng(args.seed, STREAM_TEST, i), cfg,
                               backgrounds=test_negatives, distractors=test_negatives)
            wave = np.asarray(mix['wave'], dtype=np.float32)
            predicted = model_events(loaded['predict'], loaded['model'], wave, decode, args.device)
            baseline = baseline_events(wave, decode)
            model_items.append(_item(mix, predicted))
            baseline_items.append(_item(mix, baseline))
            refs.append(np.asarray(mix['peaks_s'], dtype=np.float64))
            model_ests.append(model_items[-1]['est_peaks'])
            baseline_ests.append(baseline_items[-1]['est_peaks'])
            mixtures.append({'peaks_s': mix['peaks_s'], 'min_gap_s': mix.get('min_gap_s'),
                             'dog_ids': mix.get('dog_ids')})
            compact.append({'index': i, 'reference_count': len(mix['peaks_s']), 'model_count': len(predicted),
                            'baseline_count': len(baseline), 'min_gap_s': mix.get('min_gap_s'),
                            'gap_bin': _gap_bin(mix.get('min_gap_s')),
                            'distinct_dogs': len(set(mix.get('dog_ids') or ()))})
            if (i + 1) % 200 == 0:
                print(f'evaluate {i + 1}/{args.test_mixtures} elapsed_s={time.monotonic() - began:.1f}', flush=True)
    provenance = _provenance(argv, seeds={'test_seed': args.seed},
                             config={'run': str(run), 'measure_dir': str(args.measure_dir),
                                     'test_mixtures': args.test_mixtures, 'tolerance_s': tolerance,
                                     'gap_bins': GAP_BINS, 'device': args.device, 'decode': decode,
                                     'mix_config': dataclasses.asdict(cfg),
                                     'negatives': str(args.negatives) if args.negatives else None},
                             files={'best.pt': loaded['checkpoint_sha256'],
                                    'measure_manifest.json': data['manifest_sha256'],
                                    **({'negatives_manifest.json': negatives_sha} if negatives_sha else {})})
    results = {
        'provenance': provenance,
        'protocol': ('one evaluation on a fixed seeded synthetic set built only from test-split dogs; '
                     'decode threshold frozen from validation; no fitting after this evaluation'),
        'decode': decode,
        'baseline': {'function': 'scripts.bark_peaks.decode.rule_based_peaks', 'kwargs': 'library defaults',
                     'bounds': 'same estimate_bounds rise/fall as the model'},
        'test_set': dict(_mixture_summary(mixtures), dogs=sorted(test_pool)),
        'headline': {'model': quick_scores(refs, model_ests, tolerance),
                     'baseline_rule_based': quick_scores(refs, baseline_ests, tolerance)},
        'model': evaluate_items(model_items, tolerance_s=tolerance, gap_bins=GAP_BINS),
        'baseline_rule_based': evaluate_items(baseline_items, tolerance_s=tolerance, gap_bins=GAP_BINS),
        'items': compact,
        'notes': list(NOTES),
    }
    _write_json_new(results_path, results)
    print(json.dumps({'headline': results['headline']}, default=_json_default), flush=True)
    return results


# ----------------------------------------------------------------------------
# predict and evaluate-real
# ----------------------------------------------------------------------------

def cmd_predict(args, argv):
    for target in (args.out, args.audacity_out):
        if target is not None:
            _refuse_existing(target)
    loaded = load_run(args.run, args.device, args.gpu_memory_fraction, args.threads)
    wave, info = read_audio_16k(args.audio)
    with loaded['torch'].no_grad():
        events = model_events(loaded['predict'], loaded['model'], wave, loaded['decode'], args.device)
    provenance = _provenance(argv, seeds={}, config={'run': str(args.run), 'decode': loaded['decode'],
                                                     'device': args.device},
                             files={'best.pt': loaded['checkpoint_sha256'], 'audio': info['sha256']})
    result = {
        'provenance': provenance,
        'audio': info,
        'count': len(events),
        'peaks_s': [e['peak_s'] for e in events],
        'events': events,
        'decode': loaded['decode'],
        'bounds_note': ('start = peak - typical rise, end = peak + typical fall (train-split medians), '
                        'clamped so neighbours do not overlap; approximate, not measured'),
        'notes': list(NOTES),
    }
    if args.audacity_out is not None:
        lines = []
        for k, event in enumerate(events, 1):
            lines.append(f"{event['start_s']:.6f}\t{event['end_s']:.6f}\tbark_{k}")
            lines.append(f"{event['peak_s']:.6f}\t{event['peak_s']:.6f}\tpeak_{k}")
        with open(args.audacity_out, 'x', encoding='utf-8') as stream:
            stream.write('\n'.join(lines) + ('\n' if lines else ''))
    if args.out is not None:
        _write_json_new(args.out, result)
    else:
        print(_dumps(result), end='')
    return result


def reference_events(labels, wave, match):
    """Reference event times from Audacity labels.

    ``start``: label start (a point label is a start marker).
    ``peak``: a point label is the peak; for a range label the reference peak is
    derived from the band envelope inside the range exactly as the automatic
    labels define a peak (smoothed maximum, then the loudest raw frame among
    the frames it averages; documented as derived).
    Returns (times, starts, ends, all_ranges) sorted by time.
    """
    labels = sorted(((float(s), float(e)) for s, e, _ in labels), key=lambda se: se)
    starts = np.array([s for s, _ in labels], dtype=np.float64)
    ends = np.array([e for _, e in labels], dtype=np.float64)
    is_point = np.array([abs(e - s) <= 1e-9 for s, e in labels], dtype=bool)
    if match == 'start':
        times = starts.copy()
    else:
        times = np.empty(len(labels), dtype=np.float64)
        envelope = raw_db = times_axis = None
        for k, (start, end) in enumerate(labels):
            if is_point[k]:
                times[k] = start
                continue
            if envelope is None:
                power = band_power(np.asarray(wave, dtype=np.float64))
                raw_db = power_to_db(power)
                envelope = power_to_db(smooth_power(power, SMOOTH_FRAMES))   # == band_envelope_db
                times_axis = np.asarray(frame_times(len(envelope)), dtype=np.float64)
            inside = np.flatnonzero((times_axis >= start) & (times_axis <= end))
            if inside.size == 0:
                times[k] = 0.5 * (start + end)
                continue
            # Same peak definition as the automatic labels (isolate) and the
            # rule baseline: loudest raw frame among those averaged into the
            # smoothed maximum.
            smoothed_peak = int(inside[np.argmax(envelope[inside])])
            frame = raw_peak_frame(raw_db, smoothed_peak, SMOOTH_FRAMES // 2, int(inside[0]), int(inside[-1]))
            times[k] = float(times_axis[frame])
    order = np.argsort(times, kind='stable')
    all_ranges = bool(len(labels)) and not bool(is_point.any())
    return times[order], starts[order], ends[order], all_ranges


def _real_report(ref_times, ref_starts, ref_ends, all_ranges, events, match, tolerance):
    key = 'start_s' if match == 'start' else 'peak_s'
    est = np.array([e[key] for e in events], dtype=np.float64)
    order = np.argsort(est, kind='stable')
    est = est[order]
    ordered = [events[int(i)] for i in order]
    pairs = sorted((int(i), int(j)) for i, j in match_events(ref_times, est, tolerance))
    matched_ref = {i for i, _ in pairs}
    matched_est = {j for _, j in pairs}
    item = {'ref_peaks': ref_times, 'est_peaks': est, 'min_gap_s': _min_gap(ref_times)}
    if match == 'peak' and all_ranges:
        item.update(ref_starts=ref_starts, ref_ends=ref_ends,
                    est_starts=np.array([e['start_s'] for e in ordered], dtype=np.float64),
                    est_ends=np.array([e['end_s'] for e in ordered], dtype=np.float64))
    return {
        'event_kind': match,
        'count': len(events),
        'count_error': len(events) - len(ref_times),
        'event': event_metrics(ref_times, est, tolerance),
        'evaluate_items': evaluate_items([item], tolerance_s=tolerance, gap_bins=GAP_BINS),
        'matches': [{'reference_s': float(ref_times[i]), 'estimate_s': float(est[j]),
                     'error_s': float(est[j] - ref_times[i])} for i, j in pairs],
        'missed_reference_s': [float(t) for i, t in enumerate(ref_times) if i not in matched_ref],
        'false_alarm_s': [float(t) for j, t in enumerate(est) if j not in matched_est],
        'events': ordered,
    }


def cmd_evaluate_real(args, argv):
    if args.out is not None:
        _refuse_existing(args.out)
    pattern = re.compile(args.label_regex) if args.label_regex else None
    labels = [label for label in read_audacity_labels(args.labels)
              if pattern is None or pattern.search(str(label[2]))]
    loaded = load_run(args.run, args.device, args.gpu_memory_fraction, args.threads)
    wave, info = read_audio_16k(args.audio)
    ref_times, ref_starts, ref_ends, all_ranges = reference_events(labels, wave, args.match)
    with loaded['torch'].no_grad():
        predicted = model_events(loaded['predict'], loaded['model'], wave, loaded['decode'], args.device)
    baseline = baseline_events(wave, loaded['decode'])
    provenance = _provenance(argv, seeds={}, config={'run': str(args.run), 'match': args.match,
                                                     'tolerance_s': args.tolerance,
                                                     'label_regex': args.label_regex,
                                                     'decode': loaded['decode'], 'device': args.device},
                             files={'best.pt': loaded['checkpoint_sha256'], 'audio': info['sha256'],
                                    'labels': sha256_file(args.labels)})
    result = {
        'provenance': provenance,
        'audio': info,
        'labels': {'path': str(args.labels), 'used_labels': len(labels),
                   'range_labels': int(sum(abs(e - s) > 1e-9 for s, e, _ in labels)),
                   'point_labels': int(sum(abs(e - s) <= 1e-9 for s, e, _ in labels)),
                   'reference_source': ('label start' if args.match == 'start' else
                                        'point label time, or band-envelope maximum inside a range label')},
        'reference_count': int(len(ref_times)),
        'reference_times_s': [float(t) for t in ref_times],
        'model': _real_report(ref_times, ref_starts, ref_ends, all_ranges, predicted, args.match, args.tolerance),
        'baseline_rule_based': _real_report(ref_times, ref_starts, ref_ends, all_ranges, baseline, args.match,
                                            args.tolerance),
        'decode': loaded['decode'],
        'notes': list(NOTES) + ['Estimated starts/ends are peak -/+ typical train-split timings, '
                                'not measured boundaries.'],
    }
    if args.out is not None:
        _write_json_new(args.out, result)
    else:
        print(_dumps(result), end='')
    return result


# ----------------------------------------------------------------------------
# prepare-negatives and false-alarms (real non-bark audio)
# ----------------------------------------------------------------------------

def cmd_prepare_negatives(args, argv):
    manifest = prepare_negative_store(esc50=args.esc50, librispeech=args.librispeech, musan=args.musan,
                                      out=args.out, seed=args.seed, audioset=args.audioset)
    print(json.dumps({'minutes': manifest['minutes_by_split_and_source'],
                      'skipped': manifest['skipped_silent_or_short_files']}, indent=2), flush=True)
    return manifest


def cmd_false_alarms(args, argv):
    """Peaks per minute on held-out real non-bark audio (every peak is a false alarm)."""
    results_path = Path(args.run) / args.results_name
    _refuse_existing(results_path)
    splits, negatives_sha = load_negatives(args.negatives)
    clips = splits[args.split]
    index = [row for row in json.loads((Path(args.negatives) / 'index.json').read_text(encoding='utf-8'))
             if row['split'] == args.split]
    loaded = load_run(args.run, args.device, args.gpu_memory_fraction, args.threads)
    decode = loaded['decode']
    by_source = collections.defaultdict(lambda: {'minutes': 0.0, 'model_peaks': 0, 'baseline_peaks': 0,
                                                 'clips': 0, 'clips_with_model_peak': 0})
    by_category = collections.defaultdict(lambda: {'minutes': 0.0, 'model_peaks': 0})
    began = time.monotonic()
    with loaded['torch'].no_grad():
        for k, row in enumerate(index):
            wave = clips[k]
            minutes = wave.shape[0] / SAMPLE_RATE / 60.0
            model_count = len(model_events(loaded['predict'], loaded['model'], wave, decode, args.device))
            baseline_count = len(baseline_events(wave, decode))
            entry = by_source[row['source']]
            entry['minutes'] += minutes
            entry['model_peaks'] += model_count
            entry['baseline_peaks'] += baseline_count
            entry['clips'] += 1
            entry['clips_with_model_peak'] += int(model_count > 0)
            category = by_category[f"{row['source']}:{row['category']}"]
            category['minutes'] += minutes
            category['model_peaks'] += model_count
    def rates(entry):
        minutes = max(entry['minutes'], 1e-9)
        out = dict(entry, model_peaks_per_minute=entry['model_peaks'] / minutes)
        if 'baseline_peaks' in entry:
            out['baseline_peaks_per_minute'] = entry['baseline_peaks'] / minutes
        return out
    total = {'minutes': sum(e['minutes'] for e in by_source.values()),
             'model_peaks': sum(e['model_peaks'] for e in by_source.values()),
             'baseline_peaks': sum(e['baseline_peaks'] for e in by_source.values()),
             'clips': sum(e['clips'] for e in by_source.values()),
             'clips_with_model_peak': sum(e['clips_with_model_peak'] for e in by_source.values())}
    worst = sorted(((name, rates(entry)) for name, entry in by_category.items() if entry['minutes'] > 0.5),
                   key=lambda item: -item[1]['model_peaks_per_minute'])[:15]
    results = {
        'provenance': _provenance(argv, seeds={}, config={'run': str(args.run), 'split': args.split,
                                                          'decode': decode, 'device': args.device},
                                  files={'best.pt': loaded['checkpoint_sha256'],
                                         'negatives_manifest.json': negatives_sha}),
        'protocol': 'every detected peak on non-bark audio counts as a false alarm',
        'total': rates(total), 'by_source': {k: rates(v) for k, v in sorted(by_source.items())},
        'worst_categories': dict(worst), 'seconds': time.monotonic() - began,
    }
    _write_json_new(results_path, results)
    print(json.dumps({'total': results['total'], 'by_source': results['by_source']}, default=_json_default,
                     indent=1), flush=True)
    return results


def match_intervals(peaks, intervals, ignore, tolerance):
    """Greedy one-to-one matching of peaks to labelled bark intervals.

    A peak can match an interval widened by ``tolerance``; the closest unmatched
    peak to each interval's centre wins (intervals in time order). Unmatched peaks
    inside a widened ``ignore`` interval are neither hits nor false alarms.
    Returns (tp, fp, fn, ignored, counted_peaks).
    """
    peaks = sorted(float(p) for p in peaks)
    used = set()
    tp = 0
    for start, end in sorted(intervals):
        centre = 0.5 * (start + end)
        candidates = [(abs(p - centre), k) for k, p in enumerate(peaks)
                      if k not in used and start - tolerance <= p <= end + tolerance]
        if candidates:
            used.add(min(candidates)[1])
            tp += 1
    rest = [p for k, p in enumerate(peaks) if k not in used]
    ignored = sum(any(s - tolerance <= p <= e + tolerance for s, e in ignore) for p in rest)
    fp = len(rest) - ignored
    return tp, fp, len(intervals) - tp, ignored, len(peaks) - ignored


def cmd_evaluate_intervals(args, argv):
    """Real clips with labelled bark intervals (prepare_audioset_barks output)."""
    results_path = Path(args.run) / args.results_name
    _refuse_existing(results_path)
    folder = Path(args.dir)
    rows = [json.loads(line) for line in (folder / 'labels.jsonl').read_text(encoding='utf-8').splitlines() if line]
    loaded = load_run(args.run, args.device, args.gpu_memory_fraction, args.threads)
    decode = loaded['decode']
    thresholds = sorted(set(list(args.thresholds) + [decode['threshold']]))
    per_threshold = {t: {'tp': 0, 'fp': 0, 'fn': 0, 'ignored': 0, 'abs_count_error': 0, 'count_error': 0,
                         'exact': 0, 'within1': 0} for t in thresholds}
    baseline = {'tp': 0, 'fp': 0, 'fn': 0, 'ignored': 0, 'abs_count_error': 0, 'count_error': 0}
    labelled = 0
    clips = []
    with loaded['torch'].no_grad():
        for row in rows:
            wave, _ = read_audio_16k(folder / row['clip'])
            barks = [tuple(b) for b in row['barks']]
            ignore = [(s, e) for s, e, *_ in row.get('ignore', [])]
            labelled += len(barks)
            peak_prob, activity_prob = loaded['predict'](loaded['model'], wave, device=args.device)
            peak_prob = np.asarray(peak_prob, dtype=np.float32)
            activity_prob = np.asarray(activity_prob, dtype=np.float32)
            clip_counts = {}
            for t in thresholds:
                frames = decode_peak_frames(peak_prob, activity_prob, t, decode['min_distance_frames'],
                                            decode['activity_threshold'])
                tp, fp, fn, ignored, counted = match_intervals(frames * FRAME_SECONDS, barks, ignore, args.tolerance)
                entry = per_threshold[t]
                error = counted - len(barks)
                entry.update(tp=entry['tp'] + tp, fp=entry['fp'] + fp, fn=entry['fn'] + fn,
                             ignored=entry['ignored'] + ignored, abs_count_error=entry['abs_count_error'] + abs(error),
                             count_error=entry['count_error'] + error, exact=entry['exact'] + int(error == 0),
                             within1=entry['within1'] + int(abs(error) <= 1))
                clip_counts[t] = counted
            base_peaks = np.sort(np.asarray(rule_based_peaks(np.asarray(wave, dtype=np.float32)), dtype=np.float64))
            tp, fp, fn, ignored, counted = match_intervals(base_peaks, barks, ignore, args.tolerance)
            baseline.update(tp=baseline['tp'] + tp, fp=baseline['fp'] + fp, fn=baseline['fn'] + fn,
                            ignored=baseline['ignored'] + ignored,
                            abs_count_error=baseline['abs_count_error'] + abs(counted - len(barks)),
                            count_error=baseline['count_error'] + counted - len(barks))
            clips.append({'clip': row['clip'], 'labelled_barks': len(barks),
                          'model_count_at_run_threshold': clip_counts[decode['threshold']],
                          'baseline_count': counted})
    n = max(1, len(rows))

    def summarise(entry):
        return dict(entry, **_prf(entry['tp'], entry['fp'], entry['fn']), count_mae=entry['abs_count_error'] / n,
                    count_bias=entry['count_error'] / n,
                    **({'exact_rate': entry['exact'] / n, 'within1_rate': entry['within1'] / n}
                       if 'exact' in entry else {}))
    table = {f'{t:.2f}': summarise(entry) for t, entry in per_threshold.items()}
    best = min(table.items(), key=lambda kv: (kv[1]['count_mae'], -kv[1]['f1']))
    results = {
        'provenance': _provenance(argv, seeds={}, config={'run': str(args.run), 'dir': str(folder),
                                                          'tolerance_s': args.tolerance, 'decode': decode},
                                  files={'best.pt': loaded['checkpoint_sha256'],
                                         'labels.jsonl': sha256_file(folder / 'labels.jsonl')}),
        'protocol': ('peaks matched one-to-one to human bark intervals widened by tolerance; peaks on other '
                     'labelled dog vocalisations ignored; everything else is a false alarm'),
        'clips': len(rows), 'labelled_barks': labelled,
        'run_threshold': f"{decode['threshold']:.2f}",
        'at_run_threshold': table[f"{decode['threshold']:.2f}"],
        'best_threshold_on_this_set': {'threshold': best[0], **best[1]},
        'by_threshold': table,
        'baseline_rule_based': summarise(baseline),
        'items': clips,
    }
    _write_json_new(results_path, results)
    print(json.dumps({'clips': len(rows), 'labelled_barks': labelled, 'at_run_threshold': results['at_run_threshold'],
                      'best_threshold_on_this_set': results['best_threshold_on_this_set'],
                      'baseline': results['baseline_rule_based']}, indent=1, default=_json_default), flush=True)
    return results


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------

def _add_torch_options(parser, default_device, default_threads):
    parser.add_argument('--device', choices=('cuda', 'cpu'), default=default_device,
                        help=f'torch device (default {default_device}; cuda never falls back to cpu silently)')
    parser.add_argument('--gpu-memory-fraction', type=_fraction, default=DEFAULT_GPU_MEMORY_FRACTION,
                        help='torch.cuda.set_per_process_memory_fraction cap, applied only with --device cuda '
                             f'(default {DEFAULT_GPU_MEMORY_FRACTION})')
    parser.add_argument('--threads', type=_positive_int, default=default_threads,
                        help=f'torch CPU threads (default {default_threads})')


def build_parser():
    parser = argparse.ArgumentParser(prog='train_bark_peaks', description=__doc__.split('\n\n')[0],
                                     epilog='\n\n'.join(NOTES), formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)

    measure = sub.add_parser('measure', help='find isolated DogSpeak barks and measure rise/fall')
    measure.add_argument('--metadata', type=Path, required=True)
    measure.add_argument('--audio-root', type=Path, required=True)
    measure.add_argument('--splits', type=Path, required=True,
                         help='frozen run-summary.json with dog-disjoint split dog lists')
    measure.add_argument('--exclusions', type=Path, nargs='*', default=[],
                         help='excluded_unusable.json / excluded_duplicates.json lists')
    measure.add_argument('--out', type=Path, required=True, help='new directory (refused if it exists)')
    measure.add_argument('--limit', type=_positive_int, default=None, help='seeded random subset of clips')
    measure.add_argument('--spot-check', type=_nonneg_int, default=50)
    measure.add_argument('--seed', type=_nonneg_int, default=0)
    measure.add_argument('--drop-db', type=_positive_float, default=None)
    measure.add_argument('--min-prominence-db', type=_positive_float, default=None)
    measure.add_argument('--min-snr-db', type=_positive_float, default=None)
    measure.add_argument('--min-quiet-s', type=_positive_float, default=None)
    measure.add_argument('--max-duration-s', type=_positive_float, default=None)

    train = sub.add_parser('train', help='train the small peak/activity model on synthetic bouts')
    train.add_argument('--measure-dir', type=Path, required=True)
    train.add_argument('--out', type=Path, required=True, help='new run directory (refused if it exists)')
    _add_torch_options(train, 'cuda', DEFAULT_TRAIN_THREADS)
    train.add_argument('--max-minutes', type=_positive_float, default=30.0,
                       help='wall-clock training budget in minutes (default 30)')
    train.add_argument('--seed', type=_nonneg_int, default=0)
    train.add_argument('--val-seed', type=_nonneg_int, default=1000)
    train.add_argument('--batch', type=_positive_int, default=DEFAULT_BATCH,
                       help=f'mixtures per step (default {DEFAULT_BATCH})')
    train.add_argument('--val-mixtures', type=_positive_int, default=500)
    train.add_argument('--epochs', type=_positive_int, default=60)
    train.add_argument('--steps-per-epoch', type=_positive_int, default=250)
    train.add_argument('--lr', type=_positive_float, default=1e-3)
    train.add_argument('--weight-decay', type=_nonneg_float, default=1e-2)
    train.add_argument('--activity-weight', type=_nonneg_float, default=1.0)
    train.add_argument('--grad-clip', type=_positive_float, default=5.0)
    train.add_argument('--sigma-frames', type=_positive_float, default=2.0)
    train.add_argument('--mix-seconds', type=_positive_float, default=None,
                       help='mixture length (default MixConfig.duration_s)')
    train.add_argument('--min-distance-frames', type=_positive_int, default=6)
    train.add_argument('--activity-threshold', type=_unit_interval, default=None,
                       help='optional activity gate at picked peaks (default off)')
    train.add_argument('--thresholds', type=_threshold_list, default=DEFAULT_THRESHOLDS,
                       help='comma-separated validation threshold grid')
    train.add_argument('--tolerance', type=_positive_float, default=0.05, help='event match tolerance (s)')
    train.add_argument('--workers', type=_nonneg_int, default=DEFAULT_WORKERS,
                       help='spawned synthesis processes (0 = in-process; default min(20, CPUs - 4) = '
                            f'{DEFAULT_WORKERS} here); batches do not depend on it')
    train.add_argument('--prefetch', type=_positive_int, default=DEFAULT_PREFETCH,
                       help=f'shared-memory batch slots kept in flight (default {DEFAULT_PREFETCH})')
    train.add_argument('--max-barks-per-dog', type=_positive_int, default=None,
                       help='optional seeded cap on train-pool barks per dog (memory)')
    train.add_argument('--negatives', type=Path, default=None,
                       help='prepare-negatives store: real non-bark backgrounds/distractors')
    train.add_argument('--mix-overrides', default=None, help='JSON object (or file) of MixConfig overrides')
    train.add_argument('--init-run', type=Path, default=None, help='fine-tune from this run\'s best.pt')
    train.add_argument('--real-val', type=Path, default=None,
                       help='real labelled clips (labels.jsonl) used to select checkpoint and decoding')

    negatives = sub.add_parser('prepare-negatives', help='build the non-bark negatives store')
    negatives.add_argument('--esc50', type=Path, required=True)
    negatives.add_argument('--librispeech', type=Path, required=True)
    negatives.add_argument('--musan', type=Path, default=None)
    negatives.add_argument('--audioset', type=Path, default=None,
                           help='prepare_audioset_barks negatives/ folder (train/validation/test sub-folders)')
    negatives.add_argument('--out', type=Path, required=True)
    negatives.add_argument('--seed', type=_nonneg_int, default=0)

    intervals = sub.add_parser('evaluate-intervals', help='real clips with human bark intervals (AudioSet strong)')
    intervals.add_argument('--run', type=Path, required=True)
    intervals.add_argument('--dir', type=Path, required=True, help='folder with labels.jsonl and WAV clips')
    intervals.add_argument('--tolerance', type=_positive_float, default=0.1)
    intervals.add_argument('--thresholds', type=_threshold_list, default=DEFAULT_THRESHOLDS)
    intervals.add_argument('--results-name', default='real_intervals.json')
    _add_torch_options(intervals, 'cpu', DEFAULT_EVAL_THREADS)

    false_alarms = sub.add_parser('false-alarms', help='peaks per minute on held-out non-bark audio')
    false_alarms.add_argument('--run', type=Path, required=True)
    false_alarms.add_argument('--negatives', type=Path, required=True)
    false_alarms.add_argument('--split', choices=('validation', 'test'), default='test')
    false_alarms.add_argument('--results-name', default='false_alarms.json')
    _add_torch_options(false_alarms, 'cpu', DEFAULT_EVAL_THREADS)

    evaluate = sub.add_parser('evaluate', help='one synthetic evaluation on held-out test dogs')
    evaluate.add_argument('--run', type=Path, required=True)
    evaluate.add_argument('--measure-dir', type=Path, required=True)
    evaluate.add_argument('--test-mixtures', type=_positive_int, default=1000)
    evaluate.add_argument('--seed', type=_nonneg_int, default=1)
    evaluate.add_argument('--tolerance', type=_positive_float, default=0.05)
    evaluate.add_argument('--negatives', type=Path, default=None, help='use the test split as hard negatives')
    evaluate.add_argument('--mix-overrides', default=None, help='JSON MixConfig overrides for the test set')
    evaluate.add_argument('--results-name', default='results.json')
    _add_torch_options(evaluate, 'cpu', DEFAULT_EVAL_THREADS)

    predict = sub.add_parser('predict', help='count barks in one WAV')
    predict.add_argument('--run', type=Path, required=True)
    predict.add_argument('--audio', type=Path, required=True)
    predict.add_argument('--out', type=Path, default=None, help='JSON output (stdout when omitted)')
    predict.add_argument('--audacity-out', type=Path, default=None, help='optional Audacity label file')
    _add_torch_options(predict, 'cpu', DEFAULT_EVAL_THREADS)

    real = sub.add_parser('evaluate-real', help="compare predictions with the owner's Audacity labels")
    real.add_argument('--run', type=Path, required=True)
    real.add_argument('--audio', type=Path, required=True)
    real.add_argument('--labels', type=Path, required=True)
    real.add_argument('--tolerance', type=_positive_float, default=0.05)
    real.add_argument('--match', choices=('start', 'peak'), default='start')
    real.add_argument('--label-regex', default=None, help='only use labels whose text matches')
    real.add_argument('--out', type=Path, default=None)
    _add_torch_options(real, 'cpu', DEFAULT_EVAL_THREADS)
    return parser


COMMANDS = {
    'measure': cmd_measure,
    'train': cmd_train,
    'evaluate': cmd_evaluate,
    'predict': cmd_predict,
    'evaluate-real': cmd_evaluate_real,
    'prepare-negatives': cmd_prepare_negatives,
    'false-alarms': cmd_false_alarms,
    'evaluate-intervals': cmd_evaluate_intervals,
}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    return COMMANDS[args.command](args, argv)


if __name__ == '__main__':
    main()
