"""Inspect a completed local pretrained run using the dog-bark pilot hierarchy.

This reuses cached scores, not a second model, and performs no accuracy evaluation.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.audio_visual.categories import class_map
from backend.audio_visual.contracts import AudioClock, seconds
from backend.audio_visual.dog_bark import dog_bark_hierarchy
from scripts.evaluate_audio_visual_events import read_json, write_atomic_new


def inspect_run(run):
    metadata, metadata_hash = read_json(run / 'recording.json')
    windows, windows_hash = read_json(run / 'model_windows.json')
    if (not isinstance(metadata, dict) or type(metadata.get('error_count')) is not int
            or metadata['error_count'] != 0):
        raise ValueError('Expected a completed zero-error pretrained run')
    config = metadata['config']
    if hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest() != metadata['config_sha256']:
        raise ValueError('Cached configuration hash mismatch')
    if config['model'] not in ('panns', 'panns_sed', 'yamnet'):
        raise ValueError('Unsupported pretrained class map')
    relative = 'yamnet/yamnet_class_map.csv' if config['model'] == 'yamnet' else 'panns/class_labels_indices.csv'
    labels = Path(__file__).resolve().parents[1] / 'backend/audio_visual/vendor' / relative
    classes = class_map(labels)
    if not isinstance(windows, list) or len(windows) > 10000:
        raise ValueError('Invalid score window budget')
    audio = metadata['audio']
    clock = AudioClock(audio['sample_rate'], audio['decoded_sample_frames'], audio['channels'])
    rows, previous = [], None
    for index, window in enumerate(windows):
        start, end = seconds(window['start_seconds']), seconds(window['end_seconds'])
        if start < 0 or end <= start or (previous is not None and start < previous):
            raise ValueError('Invalid model window ordering')
        previous = start
        left, right = clock.bounds(start, end)
        if left >= right:
            raise ValueError('Model window has no original audio samples')
        result = dog_bark_hierarchy(window['scores'], classes)
        rows.append({'model_window_index': index, 'original_start_sample': left,
                     'original_end_sample': right, 'sample_rate': clock.sample_rate,
                     'report': result})
    return {'schema_version': '1.0', 'recording_id': metadata['recording_id'],
        'source_sha256': metadata['source_sha256'], 'model': config['model'],
        'metadata_sha256': metadata_hash, 'windows_sha256': windows_hash,
        'class_map_sha256': hashlib.sha256(labels.read_bytes()).hexdigest(),
        'window_count': len(rows),
        'dog_eligible_windows': sum(row['report']['dog_branch_eligible'] for row in rows),
        'bark_candidate_windows': sum(row['report']['bark_candidate'] for row in rows),
        'windows': rows,
        'limitations': ['Cached model-window evidence, not precise event boundaries or source attribution.',
            'No bark-specific ground truth was evaluated; counts are not accuracy metrics.',
            'General and refinement stages share pretrained scores; no independent specialist was trained.',
            'Thresholds .2/.3 are pilot settings, not calibrated operating points.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    try:
        write_atomic_new(args.output, inspect_run(args.run))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.exit(2, f'Hierarchy inspection failed: {exc}\n')


if __name__ == '__main__': main()
