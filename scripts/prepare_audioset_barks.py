"""Real AudioSet bark clips (per-bark strong labels) and real non-bark negatives.

RESEARCH CODE. Reads Hugging Face ``agkphysics/AudioSet`` parquet shards (CC BY 4.0
audio mirror of Google AudioSet; YouTube-sourced) plus the AudioSet *strong* label
TSVs (Hershey et al., 2021; segment_id, start, end, label). Run with an
interpreter that has pyarrow + soundfile + numpy (the separate data venv).

Outputs (``--out`` must not exist):

* ``barks/<split>/<segment>.wav`` + ``barks/<split>/labels.jsonl`` for every clip
  with at least one strong ``Bark`` (/m/05tny_) event: 16 kHz mono PCM16 and the
  bark intervals; other dog vocalisations (yip, bow-wow, howl, growl, whimper)
  are listed as ``ignore`` intervals (neither a hit nor a false alarm).
* ``negatives/<split>/<video>.wav``: clips with NO dog-family label in either the
  clip-level labels or the strong labels, sampled up to ``--negatives-per-split``.
  ``bal_train`` shards provide train/validation negatives (85/15 by video hash);
  ``eval`` shards provide test negatives only. Eval data never enters training.

Caveats: AudioSet labels are human but imperfect (missed or merged barks occur);
clips without a dog label can still contain faint dogs. YouTube audio has varied
codecs, music and speech, which is why it is used here.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.bark_peaks.envelope import to_mono_16k  # noqa: E402

BARK = '/m/05tny_'
IGNORE = {'/m/07r_k2n': 'yip', '/m/07rc7d9': 'bow-wow', '/m/07qf0zm': 'howl', '/m/0ghcn6': 'growling',
          '/m/07srf8z': 'whimper_dog', '/t/dd00136': 'whimper_dog',
          # Generic intervals that usually cover dog vocalisations (often unlabelled barks):
          '/m/0bt9lr': 'dog', '/m/01z5f': 'canidae', '/m/068hy': 'domestic_animals_pets', '/m/0jbk': 'animal'}
# Dog, "Canidae, dogs, wolves", "Domestic animals, pets" (conservative: pets may be dogs).
DOG_FAMILY = {BARK, '/m/0bt9lr', '/m/01z5f', '/m/068hy', *IGNORE}


def read_strong(path):
    events = collections.defaultdict(list)
    with open(path, encoding='utf-8') as handle:
        next(handle)
        for line in handle:
            segment, start, end, label = line.rstrip('\n').split('\t')
            events[segment.rsplit('_', 1)[0]].append((segment, float(start), float(end), label))
    return events


def decode(audio_bytes):
    import soundfile
    data, rate = soundfile.read(io.BytesIO(audio_bytes), dtype='float32', always_2d=True)
    return np.asarray(to_mono_16k(data, int(rate)), dtype=np.float32)


def write_wav(path, samples):
    pcm = np.clip(np.round(samples * 32767.0), -32768, 32767).astype('<i2')
    with wave.open(str(path), 'wb') as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(pcm.tobytes())


def video_hash(video):
    return int(hashlib.sha256(video.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def relabel(args):
    strong = {'eval': read_strong(args.strong_eval), 'bal_train': read_strong(args.strong_train)}
    for split in ('eval', 'bal_train'):
        folder = args.out / 'barks' / split
        old = folder / 'labels.jsonl'
        rows = [json.loads(line) for line in old.read_text(encoding='utf-8').splitlines() if line]
        backup = folder / 'labels.v1.jsonl'
        if not backup.exists():
            backup.write_bytes(old.read_bytes())
        for row in rows:
            events = strong[split][row['clip'][:-4]]
            row['ignore'] = sorted((s, e, IGNORE[label]) for _, s, e, label in events if label in IGNORE)
        old.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
        print(split, len(rows), 'clips relabelled;', sum(len(r['ignore']) for r in rows), 'ignore intervals')


def main():
    import pyarrow.parquet as pq
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--shards', type=Path, required=True, help='folder with data/eval and data/bal_train')
    parser.add_argument('--strong-eval', type=Path, required=True)
    parser.add_argument('--strong-train', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--negatives-per-split', type=int, default=1500)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--relabel-only', action='store_true',
                        help='rebuild barks/*/labels.jsonl in an existing --out from the TSVs (audio unchanged); '
                             'the previous file is kept as labels.v1.jsonl')
    args = parser.parse_args()
    if args.relabel_only:
        return relabel(args)
    if args.out.exists():
        raise SystemExit(f'refusing to overwrite {args.out}')
    strong = {'eval': read_strong(args.strong_eval), 'bal_train': read_strong(args.strong_train)}
    rng = np.random.default_rng(args.seed)
    summary = {'barks': {}, 'negatives': collections.Counter(), 'labels_source': 'AudioSet strong TSVs'}
    for split in ('eval', 'bal_train'):
        bark_dir = args.out / 'barks' / split
        bark_dir.mkdir(parents=True)
        rows = []
        neg_budget = {'test': args.negatives_per_split} if split == 'eval' else {
            'train': int(args.negatives_per_split * 0.85), 'validation': args.negatives_per_split - int(args.negatives_per_split * 0.85)}
        for shard in sorted((args.shards / 'data' / split).glob('*.parquet')):
            table = pq.read_table(shard)
            for record in table.to_pylist():
                video = record['video_id']
                events = strong[split].get(video, [])
                labels = set(record['labels'] or ()) | {e[3] for e in events}
                barks = [(s, e) for _, s, e, label in events if label == BARK]
                if barks:
                    samples = decode(record['audio']['bytes'])
                    write_wav(bark_dir / f'{video}.wav', samples)
                    rows.append({'clip': f'{video}.wav', 'segment': events[0][0],
                                 'duration_s': samples.size / 16000.0,
                                 'barks': sorted(barks),
                                 'ignore': sorted((s, e, IGNORE[label]) for _, s, e, label in events if label in IGNORE)})
                    continue
                if labels & DOG_FAMILY:
                    continue
                target = 'test' if split == 'eval' else ('train' if video_hash(video) < 0.85 else 'validation')
                # Seeded subsample, roughly uniform over shards.
                if summary['negatives'][target] >= neg_budget[target] or rng.random() > 0.12:
                    continue
                folder = args.out / 'negatives' / target
                folder.mkdir(parents=True, exist_ok=True)
                write_wav(folder / f'{video}.wav', decode(record['audio']['bytes']))
                summary['negatives'][target] += 1
            print(f'{split} {shard.name}: bark clips {len(rows)} negatives {dict(summary["negatives"])}', flush=True)
        with open(bark_dir / 'labels.jsonl', 'w', encoding='utf-8') as handle:
            for row in rows:
                handle.write(json.dumps(row) + '\n')
        summary['barks'][split] = {'clips': len(rows), 'bark_events': sum(len(r['barks']) for r in rows)}
    summary['negatives'] = dict(summary['negatives'])
    summary['provenance'] = {'shards': str(args.shards), 'seed': args.seed,
                             'strong_eval_sha256': hashlib.sha256(args.strong_eval.read_bytes()).hexdigest(),
                             'strong_train_sha256': hashlib.sha256(args.strong_train.read_bytes()).hexdigest(),
                             'licence': 'AudioSet labels CC BY 4.0; audio from YouTube via HF mirror (research use)'}
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
