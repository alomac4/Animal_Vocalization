"""Run one frozen M1 model over explicit sources, retaining failures and completed empty runs."""
import argparse
import json
from pathlib import Path
import resource
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.audio_visual.export import write_run, write_json_new
from backend.audio_visual.pipeline import analyze_source, load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    try:
        if args.manifest.stat().st_size > 16 * 1024 * 1024:
            raise ValueError('Manifest exceeds budget')
        manifest = json.loads(args.manifest.read_text())
        config = json.loads(args.config.read_text())
        records = manifest.get('recordings', manifest.get('records'))
        if (not isinstance(records, list) or not 1 <= len(records) <= 1000
                or any(not isinstance(r, dict) or not isinstance(r.get('source'), str) for r in records)
                or len({r['source'] for r in records}) != len(records)):
            raise ValueError('Expected bounded unique sources')
        if args.output.exists():
            raise ValueError('Output already exists')
        if args.dry_run:
            print(json.dumps({'sources': len(records), 'model': config['model'], 'dry_run': True}))
            return
        started = time.monotonic()
        model = load_model(config)
        args.output.mkdir(parents=True, exist_ok=False)
        completed, errors = [], []
        for record in records:
            try:
                metadata, events, windows = analyze_source(record['source'], config, model=model)
                rid = metadata['recording_id']
                if record.get('recording_id', rid) != rid:
                    raise ValueError('Reference and source content recording IDs differ')
                if record.get('source_sha256', metadata['source_sha256']) != metadata['source_sha256']:
                    raise ValueError('Manifest source hash differs')
                write_run(args.output / rid, metadata, events, windows)
                completed.append({'recording_id': rid, 'source_sha256': metadata['source_sha256'],
                                  'events': len(events), 'wall_seconds': metadata['wall_seconds']})
                print(json.dumps({'recording_id': rid, 'events': len(events)}), flush=True)
            except (OSError, ValueError, RuntimeError) as exc:
                errors.append({'recording_id': record.get('recording_id'), 'error_type': type(exc).__name__})
        summary = {'schema_version': '1.0', 'model': config['model'], 'requested': len(records),
                   'completed': completed, 'errors': errors, 'error_count': len(errors),
                   'wall_seconds': time.monotonic()-started,
                   'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
        # Summary is a completion marker; individual recording.json files are atomic.
        write_json_new(args.output / 'summary.json', summary)
        if errors:
            parser.exit(1, 'Manifest processing has recorded failures.\n')
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        parser.exit(1, f'Manifest processing failed ({type(exc).__name__}); no accepted summary.\n')


if __name__ == '__main__':
    main()
