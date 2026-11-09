"""Read-only compatibility check for an explicitly selected isolated audio Python."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys


def check(config_path):
    from .media import run_tool
    if config_path.is_symlink() or not config_path.is_file() or config_path.stat().st_size > 65536:
        raise ValueError('Expected explicit local audio configuration')
    config = json.loads(config_path.read_text())
    if config.get('model') not in ('panns', 'panns_sed') or config.get('model_rate') != 32000:
        raise ValueError('Expected reviewed CPU PyTorch audio model configuration')
    checkpoint = Path(config['checkpoint'])
    if checkpoint.is_symlink() or not checkpoint.is_file() or checkpoint.stat().st_size > 512*1024*1024:
        raise ValueError('Expected bounded existing local checkpoint')
    digest = hashlib.sha256()
    with checkpoint.open('rb') as handle:
        while block := handle.read(1024*1024):
            digest.update(block)
    if digest.hexdigest() != config['checkpoint_sha256']:
        raise ValueError('Checkpoint integrity check failed')
    for tool in ('ffmpeg', 'ffprobe'):
        run_tool([tool, '-version'], timeout=10, max_bytes=65536)
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    from .pipeline import load_model
    model = load_model(config)
    if len(model.classes) != 527:
        raise ValueError('Expected reviewed canonical527class audio model')
    return {'status': 'ready', 'model': config['model'], 'device': 'cpu',
            'checkpoint_verified': True, 'ffmpeg_available': True, 'ffprobe_available': True,
            'versions': {name: importlib.metadata.version(name) for name in ('torch', 'numpy', 'torchlibrosa', 'librosa', 'scipy')},
            'scope': 'Local audio runtime only; not phone, VPN, CUDA visual rendering or model accuracy validation.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(check(args.config), allow_nan=False))
    except Exception:
        # No config, source media, token or checkpoint paths in diagnostic output.
        print(json.dumps({'status': 'unavailable', 'message': 'Audio preflight failed; check the isolated dependencies, local checkpoint/hash and FFmpeg tools.'}))
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
