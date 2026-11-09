"""Apply a previously frozen native-grid postprocessor without reading truth labels.

--recordings accepts {schema_version:1.0, recordings:[...]} metadata. Only
recording_id, source_sha256, source_group_ids, sample_rate, sample_frames and
channels are selected from each entry; annotation/event/label fields are ignored.
No model inference, fitting, metric calculation or automatic download occurs.
Input --runs must be completed, hash/clock/model-matching inference directories,
one per recording. New outputs retain original raw score windows and declare
corrected boundaries, frozen provenance, unknown identity and unmapped video IDs.
The batch summary.json is the final completion marker; consumers require status
complete and error_count=0. --holdout rejects any validation source used in tuning.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.audio_visual.categories import class_map
from backend.audio_visual.contracts import integer
from backend.audio_visual.export import write_json_new, write_run
from backend.audio_visual.refinement import _model_fingerprint, apply_refinement


MAX_FILE_BYTES = 16 * 1024 * 1024
MAX_TOTAL_BYTES = 64 * 1024 * 1024
MAX_RUNS = 256
FACT_KEYS = ('recording_id', 'source_sha256', 'source_group_ids', 'sample_rate', 'sample_frames', 'channels')
# Deliberately exclude arbitrary annotations/labels from both selected facts and
# copied run metadata, even if the metadata manifest happens to contain them.
RUN_METADATA_KEYS = ('schema_version', 'source_sha256', 'source_size_bytes', 'integrity',
    'audio', 'video_frame_count', 'video_pts', 'sync', 'video_duration_convention', 'command',
    'recording_id', 'config', 'config_sha256', 'config_hash_convention', 'pcm', 'python',
    'hardware', 'package_versions', 'ffprobe_version', 'ffmpeg_version', 'wall_seconds',
    'peak_rss_kib', 'calibration_status')


class InputReader:
    def __init__(self):
        self.bytes_read = 0

    def raw(self, path):
        if not path.is_file() or path.stat().st_size > MAX_FILE_BYTES:
            raise ValueError('Expected a bounded regular input file')
        raw = path.read_bytes()
        self.bytes_read += len(raw)
        if len(raw) > MAX_FILE_BYTES or self.bytes_read > MAX_TOTAL_BYTES:
            raise ValueError('Refinement input byte budget exceeded')
        return raw

    def json(self, path):
        raw = self.raw(path)
        return json.loads(raw), hashlib.sha256(raw).hexdigest()


def recording_facts(manifest):
    if (not isinstance(manifest, dict) or manifest.get('schema_version') != '1.0'
            or not isinstance(manifest.get('recordings'), list)
            or not 0 < len(manifest['recordings']) <= MAX_RUNS):
        raise ValueError('Expected bounded, explicit recording metadata')
    facts = {}
    for entry in manifest['recordings']:
        if not isinstance(entry, dict):
            raise ValueError('Invalid recording metadata')
        # No annotation/event/category/label access is permitted below this line.
        row = {key: entry[key] for key in FACT_KEYS if key in entry}
        rid = row.get('recording_id')
        if not isinstance(rid, str) or re.fullmatch(r'[A-Za-z0-9_-]{1,128}', rid) is None:
            raise ValueError('Recording ID must be a safe directory basename')
        if rid in facts:
            raise ValueError('Duplicate recording metadata ID')
        digest = row.get('source_sha256')
        if not isinstance(digest, str) or re.fullmatch('[0-9a-f]{64}', digest) is None:
            raise ValueError('A source SHA-256 is required for clock/source binding')
        groups = row.get('source_group_ids')
        if (not isinstance(groups, list) or not groups
                or any(not isinstance(group, str) or not group.strip() for group in groups)
                or len(set(groups)) != len(groups)):
            raise ValueError('Explicit source groups are required, including for holdout checks')
        integer(row.get('sample_rate'), 'original sample rate', 1)
        integer(row.get('sample_frames'), 'original sample frames')
        integer(row.get('channels'), 'original channels', 1)
        facts[rid] = row
    return facts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recordings', required=True, type=Path)
    parser.add_argument('--runs', required=True, type=Path, nargs='+')
    parser.add_argument('--class-map', required=True, type=Path)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--frozen', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--holdout', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    started = time.monotonic()
    try:
        if args.output.exists():
            raise FileExistsError('Refinement output must be a new directory')
        if not 0 < len(args.runs) <= MAX_RUNS:
            raise ValueError('Run count exceeds input budget')
        reader = InputReader()
        manifest, recordings_file_hash = reader.json(args.recordings)
        facts = recording_facts(manifest)
        # Discard the rich input manifest: application cannot inspect truth labels.
        del manifest
        config, config_hash = reader.json(args.config)
        frozen, frozen_hash = reader.json(args.frozen)
        classes_raw = reader.raw(args.class_map)
        classes = class_map(args.class_map)
        categories = frozen['category_mids']
        if not isinstance(categories, dict) or not categories:
            raise ValueError('Frozen category machine IDs are missing')
        configured_categories = {name: config['category_mids'][name] for name in categories}
        if configured_categories != categories:
            raise ValueError('Frozen and model category machine IDs differ')
        model_hash = _model_fingerprint(config)
        runs = {}
        provenance = []
        for run in args.runs:
            metadata, metadata_hash = reader.json(run/'recording.json')
            windows, windows_hash = reader.json(run/'model_windows.json')
            if (not isinstance(metadata, dict) or type(metadata.get('error_count')) is not int
                    or metadata['error_count'] != 0):
                raise ValueError('Run completion metadata must report zero processing errors')
            rid = metadata.get('recording_id')
            if rid not in facts or rid in runs:
                raise ValueError('Run recording is missing from metadata or duplicated')
            expected = facts[rid]
            pcm = metadata.get('pcm')
            if (metadata.get('source_sha256') != expected['source_sha256']
                    or not isinstance(pcm, dict)
                    or pcm.get('original_sample_rate') != expected['sample_rate']
                    or pcm.get('original_sample_frames') != expected['sample_frames']
                    or pcm.get('original_channels') != expected['channels']):
                raise ValueError('Run source hash or original sample clock/channel count differs')
            if _model_fingerprint(metadata.get('config')) != model_hash:
                raise ValueError('Completed run uses a different inference model/preprocessing')
            runs[rid] = (metadata, windows)
            provenance.append({'recording_id': rid, 'recording_metadata_sha256': metadata_hash,
                               'model_windows_sha256': windows_hash})
        if set(runs) != set(facts):
            raise ValueError('Every recording requires one explicit completed inference run')
        prepared, errors = [], []
        for rid, fact in facts.items():
            metadata, windows = runs[rid]
            item_started = time.monotonic()
            try:
                events = apply_refinement(fact, windows, classes, categories, frozen, config, holdout=args.holdout)
                seen = (bool(set(fact['source_group_ids']) & set(frozen['validation_source_group_ids']))
                        or fact['source_sha256'] in frozen['validation_source_sha256']
                        or rid in frozen['validation_recording_ids'])
                corrected_metadata = {key: metadata[key] for key in RUN_METADATA_KEYS if key in metadata}
                corrected_metadata.update(error_count=0, boundary_status='validation_tuned_native_grid',
                    frozen_postprocessor={'postprocessor_id': frozen['postprocessor_id'],
                        'frozen_file_sha256': frozen_hash,
                        'validation_manifest_sha256': frozen['validation_manifest_sha256'],
                        'selected': frozen['selected'], 'holdout_requested': args.holdout,
                        'validation_source_seen': seen, 'native_score_grid_seconds': '.32',
                        'boundary_precision_status': 'native_grid_only_not_sample_accurate'},
                    base_inference_wall_seconds=metadata.get('wall_seconds'),
                    refinement_wall_seconds=time.monotonic()-item_started,
                    video_frame_mapping_status='not_recomputed_after_boundary_correction')
                prepared.append((rid, corrected_metadata, events, windows))
            except (OSError, ValueError, KeyError, TypeError) as exc:
                errors.append({'recording_id': rid, 'error_type': type(exc).__name__,
                               'stage': 'frozen_refinement_application'})
        summary = {'schema_version': '1.0', 'status': 'failed' if errors else 'complete',
                   'error_count': len(errors), 'errors': errors, 'dry_run': args.dry_run,
                   'recordings_requested': len(facts), 'recordings_validated': len(prepared),
                   'recordings_written': 0,
                   'events': sum(len(events) for _, _, events, _ in prepared),
                   'frozen_postprocessor_id': frozen['postprocessor_id'],
                   'frozen_file_sha256': frozen_hash, 'recordings_file_sha256': recordings_file_hash,
                   'model_config_file_sha256': config_hash,
                   'class_map_file_sha256': hashlib.sha256(classes_raw).hexdigest(),
                   'input_provenance': provenance, 'holdout_requested': args.holdout,
                   'truth_labels_used_for_inference': False,
                   'native_score_grid_seconds': '.32',
                   'wall_seconds': time.monotonic()-started}
        if not args.dry_run:
            args.output.mkdir(parents=True, exist_ok=False)
            # Do not publish partially successful inference if any recording failed.
            if not errors:
                for rid, metadata, events, windows in prepared:
                    write_run(args.output/rid, metadata, events, windows)
                    summary['recordings_written'] += 1
            write_json_new(args.output/'summary.json', summary)
        print(json.dumps({key: summary[key] for key in ('status', 'error_count', 'recordings_requested',
                                                       'recordings_validated', 'recordings_written', 'events', 'dry_run')}))
        if errors:
            parser.exit(1, 'Frozen refinement rejected one or more recordings; inspect explicit summary errors.\n')
    except (OSError, ValueError, KeyError, TypeError) as exc:
        # No source/input files are changed. An absent batch completion marker
        # means an output directory interrupted by a write failure is not accepted.
        parser.exit(1, f'Frozen refinement failed ({type(exc).__name__}); no complete batch accepted.\n')


if __name__ == '__main__':
    main()
