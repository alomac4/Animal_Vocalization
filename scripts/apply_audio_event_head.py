"""Apply frozen temporal-head weights to cached native PANN scores, without labels."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.audio_visual.event_head import load_head, load_runs, predict_recording, score_head
from backend.audio_visual.export import write_json_new, write_run
from scripts.apply_audio_visual_refinement import recording_facts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recordings', required=True, type=Path)
    parser.add_argument('--runs-root', required=True, type=Path)
    parser.add_argument('--class-map', required=True, type=Path)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--head', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--holdout', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    started = time.monotonic()
    try:
        if args.output.exists():
            raise FileExistsError('Head inference output already exists')
        facts = recording_facts(json.loads(args.recordings.read_text()))
        config = json.loads(args.config.read_text())
        data, provenance = load_runs({'recordings': list(facts.values())}, args.runs_root,
                                     args.class_map, config, allow_unlabeled=True)
        model, mean, std, head = load_head(args.head, provenance)
        import torch
        torch.set_num_threads(2)
        seen_groups, seen_hashes = set(head['seen_source_group_ids']), set(head['seen_source_sha256'])
        membership = {rid: bool(set(rec['source_group_ids']) & seen_groups) or rec['source_sha256'] in seen_hashes
                      for rid, rec in facts.items()}
        if args.holdout and any(membership.values()):
            raise ValueError('Requested head holdout shares training or validation source')
        head_hash = hashlib.sha256((args.head/'head.json').read_bytes()).hexdigest()
        if args.dry_run:
            print(json.dumps({'dry_run': True, 'recordings': len(facts), 'head_sha256': head_hash,
                              'holdout_source_disjoint': not any(membership.values())}))
            return
        args.output.mkdir(parents=True, exist_ok=False)
        rows, errors = [], []
        for rid, rec in facts.items():
            try:
                windows = score_head(model, data, rid, mean, std)
                events = predict_recording(rec, windows, head['threshold'])
                for event in events:
                    event.update(boundary_status='trained_head_native_grid', label_source='direct_inference',
                                 head_sha256=head_hash, native_score_grid_seconds='.32',
                                 head_training_source_seen=membership[rid])
                original = json.loads((args.runs_root/rid/'recording.json').read_text())
                metadata = {**original, 'boundary_status': 'trained_head_native_grid', 'error_count': 0,
                            'trained_event_head': {'head_sha256': head_hash, 'weights_sha256': head['weights_sha256'],
                                'version': head['head_version'], 'best_epoch': head['best_epoch'],
                                'threshold': head['threshold'], 'native_grid_seconds': '.32',
                                'training_source_seen': membership[rid], 'holdout_requested': args.holdout}}
                write_run(args.output/rid, metadata, events, windows)
                rows.append({'recording_id': rid, 'events': len(events)})
            except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
                errors.append({'recording_id': rid, 'error_type': type(exc).__name__})
        summary = {'schema_version': '1.0', 'error_count': len(errors), 'errors': errors,
                   'status': 'failed' if errors else 'complete', 'recordings': rows,
                   'head_sha256': head_hash, 'truth_labels_used_for_inference': False,
                   'wall_seconds': time.monotonic()-started}
        write_json_new(args.output/'summary.json', summary)
        print(json.dumps({key: summary[key] for key in ('status', 'error_count', 'wall_seconds')}))
        if errors:
            parser.exit(1, 'Temporal-head inference has explicit errors; batch not accepted.\n')
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        parser.exit(1, f'Frozen temporal-head inference failed ({type(exc).__name__}); no complete result accepted.\n')


if __name__ == '__main__':
    main()
