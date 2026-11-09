"""Supplementary tracker-only probe using trusted reference BOXES, never their identities.

This deliberately removes detector error from the experiment. It is not an
end-to-end detector/tracker benchmark and cannot establish dog tracking quality
when a different animal category is supplied. No trained visual encoder is used.
"""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.audio_visual.export import write_json_new
from backend.audio_visual.visual_evaluation import evaluate_visual_identity, validate_visual_references


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--references', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    try:
        if args.output.exists() or args.references.stat().st_size > 16*1024*1024:
            raise ValueError('Output exists or reference manifest exceeds budget')
        references = json.loads(args.references.read_text())
        config = json.loads(args.config.read_text())
        lookup = validate_visual_references(references)
        if config.get('experiment') != 'oracle_reference_boxes_tracker_only':
            raise ValueError('Explicit oracle-box experiment declaration required')
        if args.dry_run:
            print(json.dumps({'recordings': len(lookup), 'experiment': config['experiment'], 'dry_run': True}))
            return
        started = time.monotonic()
        from backend.temporal_tracking import TemporalDogTracker
        recordings = []
        for rid, record in lookup.items():
            tracker = TemporalDogTracker(config['tracker_fps'], algorithm='ocsort')
            frames = []
            for frame in record['frames']:
                # Select geometry/category only. Reference identities are neither
                # supplied to the tracker nor used in assigning its observations.
                boxes = [dict(box=tuple(o['box_xyxy']), confidence=1.0)
                         for o in frame['observations'] if o['category']==config['category']]
                tracked = tracker.update(boxes, frame['original_video_frame_index'])
                frames.append({'original_video_frame_index': frame['original_video_frame_index'],
                    'observations': [{'tracklet_id': 'track_'+str(o['track_id']),
                                      'visual_identity_id': None, 'category': config['category'],
                                      'box_xyxy': list(o['box'])} for o in tracked]})
            recordings.append({'recording_id': rid, 'frames': frames})
        predictions = {'schema_version': '1.0', 'run_id': 'oracle_box_ocsort_probe',
                       'identity_space': 'tracklet_id', 'recordings': recordings}
        metrics = evaluate_visual_identity(references, predictions, split=config['split'], category=config['category'], identity_space='tracklet_id')
        report = {'schema_version': '1.0', 'experiment': config['experiment'], 'config': config,
                  'metrics': metrics, 'predictions': predictions,
                  'wall_seconds': time.monotonic()-started,
                  'automatic_enrollment_enabled': False,
                  'limitations': ['Human/dataset reference boxes are oracle input; no detector precision measured.',
                    'Unlabeled frames are empty tracker updates and excluded from metrics.',
                    'Constant tracker score1 is an oracle-input weight, not measured detector confidence.',
                    'Tentative tracker outputs are retained; serving rendering remains unchanged.',
                    'One non-dog recording does not establish dog or independent session performance.']}
        write_json_new(args.output, report)
        print(json.dumps({'metrics': metrics['combined']['metrics'], 'wall_seconds': report['wall_seconds']}))
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        parser.exit(1, f'Oracle-box probe failed ({type(exc).__name__}); no accepted report.\n')


if __name__ == '__main__':
    main()
