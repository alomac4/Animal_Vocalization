"""Run the fixed small CPU temporal-head pilot on source-disjoint strong labels."""
import argparse
import importlib.metadata
import hashlib
import subprocess
import json
from pathlib import Path
import resource
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.audio_visual.event_head import fit_head, load_runs, save_head, split_references
from backend.audio_visual.export import write_json_new


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--references', required=True, type=Path)
    parser.add_argument('--runs-root', required=True, type=Path)
    parser.add_argument('--class-map', required=True, type=Path)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--audit-references', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise FileExistsError('Training output already exists')
        started = time.monotonic()
        refs = json.loads(args.references.read_text())
        audit = json.loads(args.audit_references.read_text())
        config = json.loads(args.config.read_text())
        partition = split_references(refs, audit)
        data, provenance = load_runs(partition, args.runs_root, args.class_map, config)
        counts = {split: sum(rec['split'] == split for rec in partition['recordings']) for split in ('train', 'validation')}
        if args.dry_run:
            print(json.dumps({'dry_run': True, 'recordings': counts, 'protocol': '200epochs/120seconds/2CPUthreads/seed0'}))
            return
        args.output.mkdir(parents=True, exist_ok=False)
        write_json_new(args.output/'partition.json', partition)
        sources = [Path(__file__), Path(__file__).resolve().parents[1]/'backend/audio_visual/event_head.py']
        source_hashes = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}
        source_revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
        fitted = fit_head(partition, data)
        report = save_head(args.output, fitted, partition, provenance)
        report.update(error_count=0, total_wall_seconds=time.monotonic()-started,
                      optimizer={'name': 'Adam', 'learning_rate': .001},
                      padding='Conv1d zero padding; padded batch bins masked from BCE',
                      source_git_revision=source_revision, source_code_sha256=source_hashes,
                      peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      package_versions={name: importlib.metadata.version(name) for name in ('torch', 'numpy')})
        write_json_new(args.output/'head.json', report)
        print(json.dumps({'status': 'complete', 'best_epoch': report['best_epoch'],
                          'threshold': report['threshold'], 'training_wall_seconds': report['training_wall_seconds'],
                          'validation_micro': report['validation_report']['micro']}), flush=True)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        parser.exit(1, f'CPU temporal-head pilot failed ({type(exc).__name__}); no completed model accepted.\n')


if __name__ == '__main__':
    main()
