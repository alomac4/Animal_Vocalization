"""Evaluate original-sample event predictions against trusted strong annotations.

Reference schema is documented in backend.audio_visual.evaluation. --predictions
accepts event JSON arrays, JSONL, or completed benchmark run directories containing
recording.json and events.jsonl. Empty event arrays are valid; missing/null output
is not a negative result. Config JSON accepts schema_version=1.0, split,
onset_tolerance_seconds, offset_tolerance_seconds and minimum_iou. Outputs never
overwrite an existing report, and are published atomically using a hard link.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.audio_visual.evaluation import evaluate_events


MAX_INPUT_BYTES = 16 * 1024 * 1024


def read_json(path):
    if not path.is_file() or path.stat().st_size > MAX_INPUT_BYTES:
        raise ValueError('Input must be a bounded regular file')
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def read_predictions(paths):
    events, provenance, runs = [], [], {}
    for requested in paths:
        path = requested
        run_metadata = None
        if path.is_dir():
            run_metadata, metadata_hash = read_json(path / 'recording.json')
            if (not isinstance(run_metadata, dict) or type(run_metadata.get('error_count')) is not int
                    or run_metadata['error_count'] != 0):
                raise ValueError('Run completion metadata must report zero processing errors')
            path = path / 'events.jsonl'
            provenance.append({'path': str(requested / 'recording.json'), 'sha256': metadata_hash})
        if not path.is_file() or path.stat().st_size > MAX_INPUT_BYTES:
            raise ValueError('Prediction input must exist within the input budget')
        raw = path.read_bytes()
        if path.suffix.lower() == '.jsonl':
            batch = [json.loads(line) for line in raw.splitlines() if line.strip()]
        else:
            batch = json.loads(raw)
        if not isinstance(batch, list):
            raise ValueError('Predictions must be an explicit event array')
        if run_metadata is not None:
            rid = run_metadata.get('recording_id')
            if not isinstance(rid, str) or not rid:
                raise ValueError('Completed run metadata requires a recording ID')
            if rid in runs:
                raise ValueError('Duplicate run for the same recording')
            runs[rid] = run_metadata
            if any(not isinstance(event, dict) or event.get('recording_id') != rid for event in batch):
                raise ValueError('Run metadata and prediction recording IDs differ')
        events.extend(batch)
        provenance.append({'path': str(path), 'sha256': hashlib.sha256(raw).hexdigest()})
    return events, provenance, runs


def write_atomic_new(path, report):
    """Hard-link publication is atomic and refuses existing paths without a race."""
    data = json.dumps(report, indent=2, allow_nan=False) + '\n'
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                         prefix='.av-evaluation-', delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--references', required=True, type=Path)
    parser.add_argument('--predictions', required=True, type=Path, nargs='+')
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--dry-run', action='store_true', help='Validate and evaluate inputs without writing output')
    args = parser.parse_args()
    started = time.monotonic()
    try:
        references, reference_hash = read_json(args.references)
        config, config_hash = read_json(args.config)
        if not isinstance(config, dict) or config.get('schema_version') != '1.0':
            raise ValueError('Unsupported evaluation config schema')
        allowed = {'schema_version', 'split', 'onset_tolerance_seconds', 'offset_tolerance_seconds', 'minimum_iou'}
        if set(config) - allowed:
            raise ValueError('Unknown evaluation config keys')
        predictions, provenance, runs = read_predictions(args.predictions)
        options = {key: value for key, value in config.items() if key != 'schema_version'}
        report = evaluate_events(references, predictions, **options)
        selected = {row['recording_id']: row for row in references['recordings'] if row['split'] == report['split']}
        for rid, metadata in runs.items():
            if rid not in selected:
                raise ValueError('Run recording is outside selected evaluation split')
            expected = selected[rid]
            if ('source_sha256' in expected and metadata.get('source_sha256') != expected['source_sha256']):
                raise ValueError('Run source hash differs from reference recording')
            pcm = metadata.get('pcm')
            if pcm is not None and (pcm.get('original_sample_rate') != expected['sample_rate']
                                    or pcm.get('original_sample_frames') != expected['sample_frames']):
                raise ValueError('Run decoded sample clock differs from reference recording')
        if len(runs) == len(args.predictions) and set(runs) != set(selected):
            raise ValueError('Run-directory evaluation requires explicit completed output for every selected recording')
        report.update(reference_manifest_sha256=reference_hash, config_sha256=config_hash,
                      prediction_inputs=provenance, wall_seconds=time.monotonic()-started,
                      dry_run=args.dry_run, error_count=0)
        if args.output.exists():
            raise FileExistsError('Evaluation output already exists')
        if not args.dry_run:
            write_atomic_new(args.output, report)
        print(json.dumps({'split': report['split'], 'micro': report['micro'],
                          'ignored_unlabeled_predictions': len(report['ignored_unlabeled_predictions']),
                          'dry_run': args.dry_run}, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f'Event evaluation failed ({type(exc).__name__}); no report accepted.\n')


if __name__ == '__main__':
    main()
