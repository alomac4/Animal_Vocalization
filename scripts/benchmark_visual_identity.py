"""M2 offline existing-tracker cache comparison with conservative embedding links."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.audio_visual.export import write_json_new
from backend.audio_visual.visual_benchmark import replay_cache


def read(path):
    if not path.is_file() or path.stat().st_size > 64 * 1024 * 1024:
        raise ValueError('Input exceeds bounded JSON budget')
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--source-sha256', required=True)
    parser.add_argument('--recording-id', required=True)
    parser.add_argument('--features', required=True, type=Path)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise ValueError('Output already exists')
        report = replay_cache(args.cache, expected_source_sha256=args.source_sha256,
                              expected_recording_id=args.recording_id, config=read(args.config),
                              feature_document=read(args.features))
        if not args.dry_run:
            args.output.mkdir(parents=True, exist_ok=False)
            write_json_new(args.output/'baseline.json', report['baseline'])
            write_json_new(args.output/'associated.json', report['associated'])
            write_json_new(args.output/'report.json', report)
        print(json.dumps({'metric_status': report['metric_status'], 'cache': report['cache'],
                          'feature_coverage': report['feature_coverage'], 'dry_run': args.dry_run}))
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        parser.exit(1, f'Visual comparison failed ({type(exc).__name__}); no accepted report.\n')


if __name__ == '__main__':
    main()
