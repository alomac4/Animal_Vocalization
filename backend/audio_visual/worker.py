"""Private isolated CPU audio worker. Never run a server or download model weights."""
import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-result-bytes', type=int, required=True)
    args = parser.parse_args()
    try:
        from backend.audio_visual.application import analyze_upload
        from backend.audio_visual.worker_runtime import MAX_RESULT_BYTES
        if not 0 < args.max_result_bytes <= MAX_RESULT_BYTES:
            raise ValueError('Invalid IPC budget')
        if args.output.exists() or args.output.parent.is_symlink() or not args.output.parent.is_dir():
            raise ValueError('Expected new private output')
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        metadata, events, windows = analyze_upload(args.source, args.config, None)
        payload = {'metadata': metadata, 'events': events, 'windows': windows}
        count = 0
        try:
            with args.output.open('xb') as handle:
                for chunk in json.JSONEncoder(allow_nan=False, separators=(',', ':')).iterencode(payload):
                    encoded = chunk.encode('utf-8')
                    count += len(encoded)
                    if count > args.max_result_bytes:
                        raise ValueError('IPC output exceeds budget')
                    handle.write(encoded)
        except BaseException:
            args.output.unlink(missing_ok=True)
            raise
    except Exception:
        # Never expose checkpoint paths, configuration, raw model/tool output.
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
