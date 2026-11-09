"""M1 CPU baseline CLI. Select the isolated YAMNet interpreter for that config."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.audio_visual.export import write_run
from backend.audio_visual.media import inspect_media
from backend.audio_visual.pipeline import analyze_source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--dry-run', action='store_true', help='Inspect metadata/config without loading a model or writing output')
    args = parser.parse_args()
    try:
        config = json.loads(args.config.read_text())
        if args.output.exists():
            raise ValueError('Output directory already exists')
        if args.dry_run:
            print(json.dumps({'media': inspect_media(args.source), 'config': config, 'dry_run': True}, allow_nan=False))
            return
        metadata, events, windows = analyze_source(args.source, config)
        write_run(args.output, metadata, events, windows)
        print(json.dumps({'recording_id': metadata['recording_id'], 'events': len(events),
                          'wall_seconds': metadata['wall_seconds']}))
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f'M1 processing failed ({type(exc).__name__}); no result is accepted.\n')


if __name__ == '__main__':
    main()
