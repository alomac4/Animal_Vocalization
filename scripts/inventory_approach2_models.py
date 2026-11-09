"""Read-only weight hashing; writes inventories, never imports/loads model files."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXTENSIONS = {'.pt', '.pth', '.onnx', '.tflite', '.h5', '.ckpt', '.safetensors', '.keras'}
EXCLUDED = {'.git', 'node_modules', '.venv', '.audio-venv', '.tf-venv', '.depth-venv',
            '__pycache__', 'android', 'ios', 'runtime', 'tools', 'dist'}
ROLES = {
    'backend/assets/dog-openimages-aug-best.pt': ('active', 'Fine-tuned dog boxes; CUDA visual worker'),
    'backend/assets/breed-full-best.pt': ('active', 'Crop-only visual breed detector; CUDA'),
    'backend/assets/realesr-general-x4v3.pth': ('optional_high_resolution', 'Real-ESRGAN crop enhancement; only high-resolution preset, disabled in matching demo'),
    'backend/assets/audio/Cnn6.pth': ('active', 'Frozen PANNs 527-class AudioSet CPU proposals'),
    'backend/assets/audio/dogspeak-full-best.pt': ('active', 'Five-breed full-data DogSpeak CNN; exploratory 256-D features, not dog ID'),
    'backend/assets/audio/dogflw/dog_face_localizer.tflite': ('active', 'DogFLW face localization; isolated TF CPU'),
    'backend/assets/audio/dogflw/dog_face_landmarks_full.tflite': ('active', 'DogFLW 46 landmarks; isolated TF CPU'),
    'backend/assets/depth_pro.pt': ('optional_disabled', 'Depth Pro distance estimation; distance is disabled'),
    'backend/assets/baseline-yolo12s.pt': ('unused_baseline', 'Original visual baseline, not selected by server'),
}


def is_weight(path: Path) -> bool:
    return path.suffix.lower() in EXTENSIONS or path.name in {'weights.npz', 'head.npz'}


def sha256(path: Path) -> str:
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def collect(external_inventory: Path) -> dict:
    local = []
    for folder, dirs, files in os.walk(ROOT, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in EXCLUDED and not (Path(folder) / d).is_symlink())
        for filename in sorted(files):
            path = Path(folder) / filename
            if path.is_symlink() or not is_weight(path):
                continue
            relative = path.relative_to(ROOT).as_posix()
            status, role = ROLES.get(relative, ('not_selected', 'Preserved base/research weight; not selected by deployed config'))
            local.append(dict(path=str(path), relative_path=relative, bytes=path.stat().st_size,
                              sha256=sha256(path), status=status, role=role))
    references = []
    config_files = list((ROOT / 'configs').glob('*.json')) + list((ROOT / 'backend').glob('*.example.json'))
    for config in sorted(config_files):
        try:
            value = json.loads(config.read_text(encoding='utf-8'))
        except (ValueError, UnicodeError):
            continue

        def scan(value, keys=()):
            if isinstance(value, dict):
                for key, item in value.items():
                    scan(item, keys + (key,))
            elif isinstance(value, list):
                for index, item in enumerate(value):
                    scan(item, keys + (str(index),))
            elif isinstance(value, str) and is_weight(Path(value)):
                references.append(dict(config=str(config), field='.'.join(keys), value=value,
                                       declared_sha256=None))
                # Preserve a sibling declared hash, without treating it as a local verification.
                parent = json.loads(config.read_text(encoding='utf-8'))
                for key in keys[:-1]:
                    parent = parent[int(key)] if isinstance(parent, list) else parent[key]
                if isinstance(parent, dict):
                    references[-1]['declared_sha256'] = parent.get(keys[-1] + '_sha256')

        scan(value)
    external = []
    for item in json.loads(external_inventory.read_text(encoding='utf-8')):
        if is_weight(Path(item['path'])):
            external.append(dict(path='/workspace/' + item['path'], bytes=item['bytes'],
                                 locally_verified_sha256=None,
                                 status='Docker inventory only; may duplicate a transferred local file'))
    return dict(scope='File integrity and deployment selection, not deserialization safety, model accuracy or complete Docker backup',
                workspace=str(ROOT), external_inventory_source=str(external_inventory),
                excluded_directories=sorted(EXCLUDED), active_weight_count=sum(x['status'] == 'active' for x in local),
                local_weights=local, configuration_references=references, docker_inventory_weights=external,
                deployed_preset='640-input matching demo; six active weights, Real-ESRGAN retained for high-resolution preset')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--external-inventory', type=Path, required=True)
    args = parser.parse_args()
    report = collect(args.external_inventory)
    json_path = ROOT / 'docs/APPROACH_2_MODEL_WEIGHTS.json'
    json_path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    lines = ['# Approach 2 model weight inventory', '', report['scope'], '',
             f"Active weight files: **{report['active_weight_count']}**. All paths are absolute.", '',
             'Files are not inside the APK. A digest confirms bytes, not training quality or licensing.', '',
             '## Local weight files', '']
    for item in report['local_weights']:
        lines.extend([f"### {item['relative_path']}", '', f"- Path: `{item['path']}`",
                      f"- Bytes: {item['bytes']:,}", f"- SHA-256: `{item['sha256']}`",
                      f"- Selection: **{item['status']}** — {item['role']}", ''])
    lines.extend(['## Other configured research checkpoints', '',
                  'These original declarations may use Linux paths/placeholders. Not active Windows deployment instructions.', ''])
    for item in report['configuration_references']:
        lines.extend([f"- `{item['config']}` / `{item['field']}`: `{item['value']}`; "
                      f"declared SHA-256: `{item['declared_sha256'] or 'not provided'}`."])
    lines.extend(['', '## Docker-only/original artifact inventory', '',
                  'Sizes come from the preserved external inventory; this task did not rehash every external file. '
                  'Duplicates in a delivery bundle do not imply distinct models. Null hashes are intentional.', ''])
    for item in report['docker_inventory_weights']:
        lines.append(f"- `{item['path']}` — {item['bytes']:,} bytes; external hash not independently verified here.")
    (ROOT / 'docs/APPROACH_2_MODEL_WEIGHTS.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps({'local_weights': len(report['local_weights']), 'active': report['active_weight_count'],
                      'external_weight_entries': len(report['docker_inventory_weights']), 'output': str(json_path)}))


if __name__ == '__main__':
    main()