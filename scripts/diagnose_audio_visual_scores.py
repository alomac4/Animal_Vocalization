"""Inspect frozen validation scores; no threshold tuning or test-set access.

Overlap hits are diagnostics, NOT collar-based event recall or calibrated scores.
"""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.audio_visual.categories import aggregate, class_map
from backend.audio_visual.contracts import integer, seconds
from scripts.evaluate_audio_visual_events import read_json, write_atomic_new


def diagnose(manifest, runs, classes, threshold=.2):
    if threshold != .2:
        raise ValueError('Diagnostic threshold is fixed at the prior validation choice .2')
    recordings = manifest.get('recordings')
    if not isinstance(recordings, list) or not recordings:
        raise ValueError('Expected validation recordings')
    summary = {category: {'clip_tp': 0, 'clip_fp': 0, 'clip_fn': 0, 'clip_tn': 0,
                          'reference_events': 0, 'events_with_supra_threshold_overlap': 0,
                          'events_without_overlap_but_clip_detected': 0,
                          'events_in_undetected_clips': 0, 'events_shorter_than_native_bin': 0,
                          'reference_union_seconds': 0.0, 'supra_threshold_seconds': 0.0,
                          'supra_threshold_outside_reference_seconds': 0.0,
                          'reference_below_threshold_seconds': 0.0}
               for category in ('dog', 'cat')}
    rows, provenance, seen = [], [], set()
    expected_config_hash = None
    for rec in recordings:
        rid = rec['recording_id']
        if (rec.get('split') != 'validation' or not isinstance(rid, str)
                or not rid or Path(rid).name != rid or rid in ('.', '..') or rid in seen):
            raise ValueError('Only distinct validation recording IDs are permitted')
        seen.add(rid)
        metadata, mh = read_json(runs / rid / 'recording.json')
        windows, wh = read_json(runs / rid / 'model_windows.json')
        if (metadata.get('recording_id') != rid or metadata.get('source_sha256') != rec['source_sha256']
                or metadata.get('error_count') != 0
                or metadata['audio']['sample_rate'] != rec['sample_rate']
                or metadata['audio']['decoded_sample_frames'] != rec['sample_frames']):
            raise ValueError('Cached run source/clock/completion mismatch')
        config_hash = hashlib.sha256(json.dumps(metadata['config'], sort_keys=True).encode()).hexdigest()
        if (metadata['config'].get('model') != 'panns_sed'
                or metadata.get('config_sha256') != config_hash
                or type(metadata.get('error_count')) is not int
                or (expected_config_hash is not None and config_hash != expected_config_hash)):
            raise ValueError('Expected one hash-bound native SED configuration')
        expected_config_hash = config_hash
        if not isinstance(windows, list) or not windows or len(windows) > 10000:
            raise ValueError('Invalid score-window budget')
        rate = rec['sample_rate']; integer(rate, 'original sample rate', 1)
        duration = Fraction(rec['sample_frames'], rate)
        score_rows, previous = [], Fraction(0)
        for window in windows:
            start, end = seconds(window['start_seconds']), min(duration, seconds(window['end_seconds']))
            if start != previous or not start < end <= duration:
                raise ValueError('Missing/overlapping native score coverage')
            values, _ = aggregate(window['scores'], classes, metadata['config']['category_mids'])
            score_rows.append((start, end, values)); previous = end
        if previous != duration:
            raise ValueError('Native score grid lost recording tail')
        provenance.append({'recording_id': rid, 'metadata_sha256': mh, 'windows_sha256': wh,
                           'source_sha256': rec['source_sha256']})
        for category, counts in summary.items():
            if rec['category_coverage'].get(category) != 'complete':
                raise ValueError('Diagnosis requires complete dog/cat annotation coverage')
            refs = [event for event in rec['events'] if event['category'] == category]
            peak = max(values[category] for _, _, values in score_rows)
            detected = peak >= threshold
            counts['clip_' + ('tp' if refs and detected else 'fn' if refs else 'fp' if detected else 'tn')] += 1
            intervals = []
            for ref in refs:
                integer(ref['start_sample'], 'reference onset')
                integer(ref['end_sample'], 'reference offset', 1)
                if (ref['sample_rate'] != rate or ref['label_source'] != 'dataset_strong'
                        or not ref['start_sample'] < ref['end_sample'] <= rec['sample_frames']):
                    raise ValueError('Invalid strong reference source clock')
                start, end = Fraction(ref['start_sample'], rate), Fraction(ref['end_sample'], rate)
                intervals.append((start, end))
                overlapping = [(a, b, values[category]) for a, b, values in score_rows if a < end and b > start]
                hit = any(value >= threshold for _, _, value in overlapping)
                counts['reference_events'] += 1
                counts['events_with_supra_threshold_overlap'] += int(hit)
                counts['events_without_overlap_but_clip_detected'] += int(not hit and detected)
                counts['events_in_undetected_clips'] += int(not detected)
                counts['events_shorter_than_native_bin'] += int(end-start < Fraction(8,25))
                rows.append({'recording_id': rid, 'event_id': ref['event_id'], 'category': category,
                    'duration_seconds': float(end-start), 'clip_peak_score': peak,
                    'overlapping_bin_peak_score': max(value for _, _, value in overlapping),
                    'has_supra_threshold_overlap': hit,
                    'failure_bucket': 'overlap_present_boundary_quality_unresolved' if hit else
                                      'no_overlap_despite_clip_detection' if detected else 'clip_category_missed'})
            union = []
            for start, end in sorted(intervals):
                if union and start <= union[-1][1]:
                    union[-1] = (union[-1][0], max(end, union[-1][1]))
                else:
                    union.append((start, end))
            reference_time = sum((b-a for a, b in union), Fraction(0))
            active_time = shared_time = Fraction(0)
            for a, b, values in score_rows:
                if values[category] >= threshold:
                    active_time += b-a
                    shared_time += sum((max(Fraction(0), min(b, y)-max(a, x)) for x, y in union), Fraction(0))
            counts['reference_union_seconds'] += float(reference_time)
            counts['supra_threshold_seconds'] += float(active_time)
            counts['supra_threshold_outside_reference_seconds'] += float(active_time-shared_time)
            counts['reference_below_threshold_seconds'] += float(reference_time-shared_time)
    return {'schema_version': '1.0', 'scope': 'validation_only_frozen_score_diagnosis',
            'threshold': threshold, 'summary': summary, 'reference_events': rows,
            'cached_run_provenance': provenance,
            'limitations': ['Overlap hits are not event matches: false intervals, merged calls and boundary errors remain.',
                'Clip peaks and category scores are uncalibrated; no parameters or weights were changed.',
                'Pretrained data overlap unknown; validation was previously used for tuning and small-head fitting.',
                'Dog/cat complete inventory only; other species are not negatives.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--runs', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    try:
        manifest, digest = read_json(args.manifest)
        labels = Path(__file__).resolve().parents[1] / 'backend/audio_visual/vendor/panns/class_labels_indices.csv'
        report = diagnose(manifest, args.runs, class_map(labels))
        report.update(manifest_sha256=digest, class_map_sha256=hashlib.sha256(labels.read_bytes()).hexdigest())
        write_atomic_new(args.output, report)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f'Score diagnosis failed: {exc}\n')


if __name__ == '__main__':
    main()
