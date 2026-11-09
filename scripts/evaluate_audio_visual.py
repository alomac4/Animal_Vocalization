"""M1 clip-label pilot; never substitutes clip labels for event-boundary truth."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import resource
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.audio_visual.baselines import Baseline
from backend.audio_visual.categories import aggregate
from backend.audio_visual.media import inspect_media, decode_audio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    manifest = json.loads(args.manifest.read_text())
    records = manifest['records']
    if not records or len({r['source'] for r in records}) != len(records):
        parser.error('Expected unique nonempty evaluation sources')
    if args.output.exists():
        parser.error('Output already exists')
    if args.dry_run:
        print(json.dumps({'records': len(records), 'split_id': manifest['split_id'], 'model': config['model']}))
        return
    started = time.monotonic()
    model = Baseline(config)
    load_seconds = time.monotonic() - started
    predictions, errors = [], []
    # Manifest order is deterministic; no tuning on these clip labels.
    for record in records:
        try:
            start = time.monotonic()
            media = inspect_media(record['source'])
            pcm = decode_audio(record['source'], media, model_rate=config['model_rate'])
            if pcm is None:
                raise ValueError('Evaluation source lacks audio')
            windows = model.score(pcm['model_pcm'])
            if not windows:
                raise ValueError('Evaluation source has empty audio')
            categories = {name: 0.0 for name in config['category_mids']}
            for window in windows:
                coarse, _ = aggregate(window['scores'], model.classes, config['category_mids'])
                for name, score in coarse.items():
                    categories[name] = max(categories[name], score)
            positive = [name for name, value in categories.items() if value >= config['proposal_thresholds'][name]]
            predicted = max(positive, key=lambda name: categories[name]) if positive else 'background'
            predictions.append({**record, 'source_sha256': media['source_sha256'], 'scores': categories,
                                'prediction': predicted, 'seconds': time.monotonic() - start})
        except (OSError, RuntimeError, ValueError) as exc:
            errors.append({'filename': record['filename'], 'error_type': type(exc).__name__})
    correct = sum(r['prediction'] == r['category'] for r in predictions)
    labels = sorted({r['category'] for r in records} | {r['prediction'] for r in predictions})
    confusion = {label: {predicted: 0 for predicted in labels} for label in labels}
    for row in predictions:
        confusion[row['category']][row['prediction']] += 1
    output = {'schema_version': '1.0', 'model': config['model'], 'config': config,
              'config_sha256': hashlib.sha256(args.config.read_bytes()).hexdigest(),
              'manifest_sha256': hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
              'split_id': manifest['split_id'], 'annotation_semantics': manifest['annotation_semantics'],
              'scope': 'clip-label smoke pilot; no threshold tuning or event-boundary evaluation',
              'training_overlap': 'unknown; not proof of independent held-out generalization',
              'correct': correct, 'evaluated': len(predictions), 'requested': len(records),
              'clip_label_accuracy': correct / len(predictions) if predictions else None,
              'confusion': confusion, 'predictions': predictions, 'errors': errors,
              'load_seconds': load_seconds, 'wall_seconds': time.monotonic()-started,
              'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              'python': platform.python_version(), 'hardware': platform.machine()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as handle:
        json.dump(output, handle, indent=2, allow_nan=False)
    print(json.dumps({k: output[k] for k in ('model', 'correct', 'evaluated', 'clip_label_accuracy', 'wall_seconds')}))
    if errors:
        parser.exit(1, 'Evaluation has explicit errors; inspect report.\n')


if __name__ == '__main__':
    main()
