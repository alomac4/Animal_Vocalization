"""Private isolated CPU audio worker. Never run a server or download model weights.

``--serve --config CONFIG`` is the opt-in warm mode (backend/warm_workers.py): the
configured audio model is loaded once and reused for requests that name a
configuration with identical contents; every request still writes its result to
its own new private output file exactly as a cold run does.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--max-result-bytes', type=int)
    parser.add_argument('--skip-matching', action='store_true',
                        help='Bark proposals only, before visual evidence exists.')
    parser.add_argument('--prior', type=Path,
                        help='Phase-1 proposal result to reuse for matching instead of re-scoring.')
    parser.add_argument('--serve', action='store_true',
                        help='Opt-in warm worker: keep the configured model loaded between requests.')
    return parser


def run_request(args, models=None):
    from backend.audio_visual.application import analyze_upload
    from backend.audio_visual.worker_runtime import MAX_RESULT_BYTES, read_worker_result
    if args.source is None or args.output is None or args.max_result_bytes is None:
        raise ValueError('Missing request arguments')
    if not 0 < args.max_result_bytes <= MAX_RESULT_BYTES:
        raise ValueError('Invalid IPC budget')
    if args.output.exists() or args.output.parent.is_symlink() or not args.output.parent.is_dir():
        raise ValueError('Expected new private output')
    if args.prior is not None and args.skip_matching:
        raise ValueError('A prior result is only reused for matching')
    prior = read_worker_result(args.prior) if args.prior is not None else None
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    model = None
    if models is not None and prior is None:
        # Reuse only for byte-identical configuration contents.
        model = models.get(hashlib.sha256(args.config.read_bytes()).hexdigest())
    metadata, events, windows = analyze_upload(args.source, args.config, None,
                                               matching=not args.skip_matching, prior=prior,
                                               model=model)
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


def serve_forever(parser, args):
    from backend.audio_visual.pipeline import load_model
    from backend.serve_loop import serve
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    raw = args.config.read_bytes()
    if len(raw) > 64 * 1024:
        raise ValueError('Explicit local audio configuration required')
    models = {hashlib.sha256(raw).hexdigest(): load_model(json.loads(raw))}

    def handle(argv):
        request = parser.parse_args(argv)
        if request.serve:
            return False
        try:
            run_request(request, models)
            return True
        except Exception:
            # Never expose checkpoint paths, configuration, raw model/tool output.
            return False

    return serve(handle)


def main():
    parser = build_parser()
    args = parser.parse_args()
    try:
        if args.serve:
            return serve_forever(parser, args)
        run_request(args)
    except Exception:
        # Never expose checkpoint paths, configuration, raw model/tool output.
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
