"""Evaluate trusted per-original-frame identities with official TrackEval HOTA/IDF1.

The schema is documented in backend.audio_visual.visual_evaluation. This script
loads annotations and predictions only; no model, dataset download, tracking,
profile enrollment or serving change is performed. Explicit JSON config accepts
schema_version=1.0, split, category, identity_space and identity_iou_threshold.
--dry-run validates and evaluates inputs without creating a report. Outputs are
published atomically and cannot overwrite an existing artifact.
"""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.audio_visual.export import write_json_new
from backend.audio_visual.visual_evaluation import evaluate_visual_identity


MAX_BYTES = 16 * 1024 * 1024


def read_json(path):
    if not path.is_file() or path.stat().st_size > MAX_BYTES:
        raise ValueError('Visual evaluation input must be a bounded regular file')
    raw = path.read_bytes()
    if len(raw) > MAX_BYTES:
        raise ValueError('Visual evaluation input byte budget exceeded')
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--references', required=True, type=Path)
    parser.add_argument('--predictions', required=True, type=Path)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    started = time.monotonic()
    try:
        if args.output.exists():
            raise FileExistsError('Visual evaluation output already exists')
        references, reference_hash = read_json(args.references)
        predictions, prediction_hash = read_json(args.predictions)
        config, config_hash = read_json(args.config)
        allowed = {'schema_version', 'split', 'category', 'identity_space', 'identity_iou_threshold'}
        if (not isinstance(config, dict) or config.get('schema_version') != '1.0'
                or set(config)-allowed):
            raise ValueError('Unsupported visual evaluation config')
        options = {key: value for key, value in config.items() if key != 'schema_version'}
        report = evaluate_visual_identity(references, predictions, **options)
        report.update(reference_manifest_sha256=reference_hash, prediction_manifest_sha256=prediction_hash,
                      config_sha256=config_hash, error_count=0, dry_run=args.dry_run,
                      wall_seconds=time.monotonic()-started,
                      package_versions={name: importlib.metadata.version(name) for name in ('numpy', 'scipy')})
        if not args.dry_run:
            write_json_new(args.output, report)
        combined = report['combined']
        print(json.dumps({'status': report['status'], 'run_id': report['run_id'],
                          'complete_original_frames': report['complete_original_frames'],
                          'metrics': combined['metrics'] if combined else None,
                          'dry_run': args.dry_run}, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError, ImportError) as exc:
        parser.exit(1, f'Visual identity evaluation failed ({type(exc).__name__}); no result accepted.\n')


if __name__ == '__main__':
    main()
