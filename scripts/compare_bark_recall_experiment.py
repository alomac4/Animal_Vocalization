"""Offline baseline/experimental bark comparison; never edits the input config.

This is an engineering A/B report, not an accuracy evaluation.  Without manual
ground-truth bark timestamps it cannot measure recall, precision, missed barks,
or whether an additional predicted interval is correct.
"""
import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.audio_visual.bark_results import bark_analysis
from backend.audio_visual.export import write_json_new


GAIN_OPTIONS = {
    'enabled': True,
    'mode': 'bounded_gain_parallel_view',
    'target_activity_dbfs': -24,
    'max_gain_db': 12,
    'peak_limit': .98,
    'min_activity_to_noise_db': 6,
    'frame_milliseconds': 20,
}
DECODER_OPTIONS = {
    'enabled': True,
    'mode': 'hysteresis_valley_v1',
    'onset_threshold': .3,
    'offset_threshold': .2,
    'split_valley_threshold': .28,
    'split_min_drop': .2,
    'min_peak_distance_seconds': .4,
}
LIMITATIONS = [
    'No ground-truth bark timestamps were supplied, so recall, precision, missed-bark rate and whether additional intervals are correct are unknown.',
    'Interval counts and times are model predictions, not annotated bark counts or exact millisecond boundaries.',
    'The selected audio stream is downmixed to mono before model inference; per-channel evidence is not evaluated.',
    'No cocktail-party/source-separation model is run; simultaneous vocalizers remain unresolved and source identity stays unknown.',
    'Wall time includes media inspection, audio decode, model loading, scoring and bark reduction for that run.',
    'Baseline runs first and experimental runs second; filesystem/process warm-up makes their wall-time delta descriptive, not an isolated preprocessing-cost benchmark.',
]


def comparison_configs(config):
    """Return independent baseline/experiment configs without mutating input."""
    if not isinstance(config, dict) or config.get('model') != 'panns' or config.get('model_rate') != 32000:
        raise ValueError('Comparison requires the reviewed 32 kHz PANNs Cnn6 configuration')
    baseline = deepcopy(config)
    baseline.pop('experimental_audio_preprocessing', None)
    baseline.pop('experimental_bark_decoder', None)
    experiment = deepcopy(baseline)
    experiment['experimental_audio_preprocessing'] = deepcopy(GAIN_OPTIONS)
    experiment['experimental_bark_decoder'] = deepcopy(DECODER_OPTIONS)
    return baseline, experiment


def _finite_nonnegative(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f'Invalid {name}')
    return float(value)


def summarize_run(metadata, events, windows, bark, measured_wall_seconds):
    if (not isinstance(metadata, dict) or not isinstance(events, list) or not isinstance(windows, list)
            or not isinstance(bark, dict) or bark.get('status') != 'ready'):
        raise ValueError('Comparison run did not produce a complete bark result')
    analyzed = _finite_nonnegative(bark.get('analyzed_duration_seconds'), 'analyzed duration')
    wall = _finite_nonnegative(measured_wall_seconds, 'comparison wall time')
    frame_count = metadata.get('video_frame_count')
    if type(frame_count) is not int or frame_count < 0:
        raise ValueError('Invalid source video frame count')
    intervals = []
    for event in bark.get('events', []):
        if (not isinstance(event, dict) or event.get('source_status') != 'unknown'
                or type(event.get('start_seconds')) not in (int, float)
                or type(event.get('end_seconds')) not in (int, float)
                or not 0 <= event['start_seconds'] < event['end_seconds']):
            raise ValueError('Invalid bark interval in comparison output')
        intervals.append({'start_seconds': float(event['start_seconds']),
                          'end_seconds': float(event['end_seconds']),
                          'duration_seconds': float(event['end_seconds'] - event['start_seconds']),
                          'source_status': 'unknown'})
    if bark.get('bark_count') != len(intervals) or bark.get('events_truncated'):
        raise ValueError('Comparison requires the complete untruncated interval list')
    preprocessing = [window.get('experimental_audio_preprocessing') for window in windows
                     if isinstance(window, dict) and window.get('experimental_audio_preprocessing') is not None]
    statuses = {}
    for item in preprocessing:
        if not isinstance(item, dict) or not isinstance(item.get('status'), str):
            raise ValueError('Invalid preprocessing diagnostics')
        statuses[item['status']] = statuses.get(item['status'], 0) + 1
    count = len(intervals)
    return {
        'pipeline_wall_seconds': _finite_nonnegative(metadata.get('wall_seconds'), 'pipeline wall time'),
        'measured_wall_seconds': wall,
        'wall_seconds_per_input_minute': None if analyzed == 0 else wall * 60 / analyzed,
        'wall_seconds_per_detected_interval': None if count == 0 else wall / count,
        'wall_seconds_per_source_video_frame': None if frame_count == 0 else wall / frame_count,
        'analyzed_duration_seconds': analyzed,
        'source_video_frame_count': frame_count,
        'proposal_event_count': len(events),
        'model_window_count': len(windows),
        'bark_interval_count': count,
        'bark_interval_total_seconds': sum(event['duration_seconds'] for event in intervals),
        'bark_intervals': intervals,
        'boundary_status': bark.get('boundary_status'),
        'calibration_status': bark.get('calibration_status'),
        'experimental_decoding': bark.get('experimental_decoding'),
        'preprocessing_window_status_counts': statuses,
    }


def compare(source, config, *, processor=None, clock=time.monotonic):
    """Run two independent analyses using only in-memory config copies."""
    if processor is None:
        from backend.audio_visual.pipeline import analyze_source
        processor = analyze_source
    baseline, experiment = comparison_configs(config)
    results = []
    for name, current in (('baseline', baseline), ('experimental_gain_and_decoder', experiment)):
        started = clock()
        metadata, events, windows = processor(source, current)
        bark = bark_analysis(metadata, current, windows, limit=None)
        elapsed = clock() - started
        results.append((name, current, metadata, summarize_run(metadata, events, windows, bark, elapsed)))
    base_name, base_config, base_metadata, base_summary = results[0]
    exp_name, exp_config, exp_metadata, exp_summary = results[1]
    if (base_metadata.get('source_sha256') != exp_metadata.get('source_sha256')
            or base_metadata.get('recording_id') != exp_metadata.get('recording_id')):
        raise ValueError('A/B runs did not analyze identical source content')
    return {
        'schema_version': '1.0',
        'kind': 'experimental_bark_recall_ab_comparison',
        'source_sha256': base_metadata['source_sha256'],
        'recording_id': base_metadata['recording_id'],
        'accuracy_status': 'unknown_no_ground_truth_timestamps',
        'runs': {
            base_name: {**base_summary,
                        'config_sha256': hashlib.sha256(json.dumps(base_config, sort_keys=True).encode()).hexdigest()},
            exp_name: {**exp_summary,
                       'config_sha256': hashlib.sha256(json.dumps(exp_config, sort_keys=True).encode()).hexdigest()},
        },
        'observed_deltas': {
            'bark_interval_count': exp_summary['bark_interval_count'] - base_summary['bark_interval_count'],
            'bark_interval_total_seconds': (exp_summary['bark_interval_total_seconds']
                                            - base_summary['bark_interval_total_seconds']),
            'measured_wall_seconds': exp_summary['measured_wall_seconds'] - base_summary['measured_wall_seconds'],
        },
        'limitations': list(LIMITATIONS),
    }


def _read_config(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 64 * 1024:
        raise ValueError('Expected a bounded regular local audio config')
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path,
                        help='New JSON path; existing files are never overwritten.')
    parser.add_argument('--dry-run', action='store_true',
                        help='Validate config construction without media/model inference or output.')
    args = parser.parse_args()
    try:
        config, before_hash = _read_config(args.config)
        baseline, experiment = comparison_configs(config)
        if args.output.exists():
            raise ValueError('Output already exists')
        if args.dry_run:
            print(json.dumps({'status': 'dry_run', 'model': baseline['model'],
                              'live_config_sha256': before_hash,
                              'experiment_is_in_memory_only': True,
                              'experimental_options': {
                                  'audio_preprocessing': experiment['experimental_audio_preprocessing'],
                                  'bark_decoder': experiment['experimental_bark_decoder'],
                              }}, allow_nan=False))
            return
        report = compare(args.source, config)
        _, after_hash = _read_config(args.config)
        if after_hash != before_hash:
            raise ValueError('Input configuration changed during comparison')
        report['input_config_sha256'] = before_hash
        report['input_config_unchanged'] = True
        write_json_new(args.output, report)
        print(json.dumps({'status': 'complete', 'output': str(args.output),
                          'accuracy_status': report['accuracy_status'],
                          'runs': {name: {'intervals': run['bark_interval_count'],
                                          'wall_seconds': run['measured_wall_seconds']}
                                   for name, run in report['runs'].items()}}, allow_nan=False))
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        parser.exit(1, f'Bark A/B comparison failed ({type(exc).__name__}); no report is accepted.\n')


if __name__ == '__main__':
    main()
