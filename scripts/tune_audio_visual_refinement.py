"""Freeze a 45-candidate native-grid postprocessor using validation labels only.

No model is loaded. Inputs are completed inference run directories with original
recording metadata and model_windows.json, an actual class-map CSV, the pinned
model JSON config, and a strong-reference manifest containing validation only.
Optional --audit-references checks disjoint sources against test/evaluation data;
its labels never participate in candidate ranking. --dry-run validates the entire
search without writing. Existing artifacts cannot be replaced.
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
from backend.audio_visual.categories import class_map
from backend.audio_visual.evaluation import validate_manifest
from backend.audio_visual.refinement import tune_refinement


MAX_BYTES = 16 * 1024 * 1024


def _read(path):
    if not path.is_file() or path.stat().st_size > MAX_BYTES:
        raise ValueError('Expected a bounded regular input file')
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def _publish(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', prefix='.av-refinement-',
                                         dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(data, handle, indent=2, allow_nan=False)
            handle.write('\n')
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--references', required=True, type=Path)
    parser.add_argument('--runs', required=True, type=Path, nargs='+')
    parser.add_argument('--class-map', required=True, type=Path)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--categories', nargs='+', default=['dog', 'cat'])
    parser.add_argument('--audit-references', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    started = time.monotonic()
    try:
        references, reference_hash = _read(args.references)
        config, config_hash = _read(args.config)
        audit = _read(args.audit_references)[0] if args.audit_references else None
        lookup = validate_manifest(references)
        windows, inputs = {}, []
        if len(args.categories) != len(set(args.categories)):
            raise ValueError('Duplicate selected category')
        categories = {key: config['category_mids'][key] for key in args.categories}
        classes = class_map(args.class_map)
        for run in args.runs:
            metadata, metadata_hash = _read(run/'recording.json')
            values, window_hash = _read(run/'model_windows.json')
            if not isinstance(metadata, dict) or type(metadata.get('error_count')) is not int or metadata['error_count'] != 0:
                raise ValueError('Run completion metadata must report zero errors')
            rid = metadata['recording_id']
            if rid not in lookup or rid in windows:
                raise ValueError('Run recording absent or duplicated in validation references')
            recording = lookup[rid]
            if metadata.get('source_sha256') != recording.get('source_sha256'):
                raise ValueError('Run and validation source hashes differ')
            pcm = metadata['pcm']
            if (pcm['original_sample_rate'] != recording['sample_rate']
                    or pcm['original_sample_frames'] != recording['sample_frames']):
                raise ValueError('Run and validation decoded sample clocks differ')
            # Recorded run preprocessing/model decisions must match the frozen
            # model configuration; original proposal thresholds are immaterial.
            recorded_config = metadata.get('config')
            if recorded_config is None:
                raise ValueError('Run is missing model provenance')
            from backend.audio_visual.refinement import _model_fingerprint
            if _model_fingerprint(recorded_config) != _model_fingerprint(config):
                raise ValueError('Run model config does not match selected tuning model')
            windows[rid] = values
            inputs.append({'recording_id': rid, 'recording_metadata_sha256': metadata_hash,
                           'model_windows_sha256': window_hash})
        result = tune_refinement(references, windows, classes, categories, config, audit_manifest=audit)
        result.update(reference_file_sha256=reference_hash, model_config_file_sha256=config_hash,
                      class_map_file_sha256=hashlib.sha256(args.class_map.read_bytes()).hexdigest(),
                      precomputed_inputs=inputs, wall_seconds=time.monotonic()-started, dry_run=args.dry_run)
        if args.output.exists():
            raise FileExistsError('Output already exists')
        if not args.dry_run:
            _publish(args.output, result)
        print(json.dumps({'postprocessor_id': result['postprocessor_id'], 'selected': result['selected'],
                          'validation_micro': result['validation_report']['micro'],
                          'candidates': result['search']['candidate_count'], 'dry_run': args.dry_run}, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f'Validation tuning failed ({type(exc).__name__}); no frozen artifact accepted.\n')


if __name__ == '__main__':
    main()
