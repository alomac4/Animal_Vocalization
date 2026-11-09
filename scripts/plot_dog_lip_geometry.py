"""Plot cached predicted lip geometry and acoustic context on native clocks."""
import argparse
from fractions import Fraction
import hashlib
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_audio_visual_events import read_json, write_atomic_new


def plot(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    prep, prep_hash = read_json(args.pilot / 'preparation.json')
    geometry, geometry_hash = read_json(args.geometry)
    if geometry['preparation_sha256'] != prep_hash or geometry['source_sha256'] != prep['source_sha256']:
        raise ValueError('Geometry does not belong to this preparation')
    if not 2 <= geometry['original_frame_count'] <= 96:
        raise ValueError('Expected bounded geometry')
    if args.output.exists():
        raise ValueError('Output directory must be new')
    context = None
    provenance = {}
    if bool(args.acoustic_context) != bool(args.view_mapping):
        raise ValueError('Acoustic context requires its parent view mapping')
    if args.acoustic_context:
        context, context_hash = read_json(args.acoustic_context)
        mapping, mapping_hash = read_json(args.view_mapping)
        if (mapping['derived_source_sha256'] != prep['source_sha256']
                or context['parent_video_sha256'] != mapping['parent_source_sha256']
                or [Fraction(v) for v in context['parent_excerpt_interval_seconds']]
                != [Fraction(v) for v in mapping['parent_interval_seconds']]):
            raise ValueError('Acoustic context and derived video have different clocks or sources')
        provenance.update(acoustic_context_sha256=context_hash, view_mapping_sha256=mapping_hash)
    tracks = sorted({r['tracklet_id'] for r in geometry['per_frame_geometry']})
    if not tracks or len(tracks) > 16:
        raise ValueError('Expected1..16 temporary tracks')
    start, end = [Fraction(v) for v in geometry['source_video_interval_seconds']]
    fig, axes = plt.subplots(1 + 2 * len(tracks), 1, figsize=(11, 3 + 4 * len(tracks)), sharex=True, squeeze=False)
    audio = prep['audio']
    if audio['stream_start_seconds'] is None:
        raise ValueError('Original audio origin is unavailable')
    envelope = audio['envelope']
    times = [Fraction(audio['stream_start_seconds']) + Fraction(r['start_sample'] + r['end_sample'], 2 * audio['sample_rate']) for r in envelope]
    selected = [(float(t), r['rms']) for t, r in zip(times, envelope) if start <= t < end]
    axes[0, 0].plot([r[0] for r in selected], [r[1] for r in selected], color='black', linewidth=1)
    axes[0, 0].set_ylabel('Original audio RMS')
    for track_index, track in enumerate(tracks):
        axis = axes[1 + 2 * track_index, 0]
        rows = [r for r in geometry['per_frame_geometry'] if r['tracklet_id'] == track]
        if len(rows) != geometry['original_frame_count']:
            raise ValueError('Missing explicit frame slots')
        if any(b['original_frame_index'] != a['original_frame_index'] + 1 for a, b in zip(rows, rows[1:])):
            raise ValueError('Nonadjacent frame slots require explicit missing values')
        times = [float(Fraction(r['presentation_seconds'])) for r in rows]
        if any(b <= a for a, b in zip(times, times[1:])):
            raise ValueError('Frame clocks are not strictly increasing')
        values = [r['predicted_lip_separation_normalized'] if r['available'] else np.nan for r in rows]
        axis.plot(times, values, marker='o', markersize=3, linewidth=1, label='Predicted lip distance / non-mouth RMS radius')
        axis.set_ylabel(f'{track}\nNormalized 2D distance')
        axis.legend(loc='upper left', fontsize=8)
        changes = [r for r in geometry['adjacent_geometry_changes'] if r['tracklet_id'] == track]
        if len(changes) != len(rows) - 1:
            raise ValueError('Missing adjacent-change slots')
        change_axis = axes[2 + 2 * track_index, 0]
        change_axis.plot([float(Fraction(r['pts']) * Fraction(r['time_base'])) for r in changes],
                         [r['absolute_normalized_separation_change'] if r['available'] else np.nan for r in changes],
                         color='purple', marker='o', markersize=3, linewidth=1)
        change_axis.set_ylabel('Absolute adjacent\nnormalized change')
    if context:
        for row in context['events']:
            if row['label'] not in ('Bark/yelp', 'Pant'):
                continue
            a, b = [Fraction(v) for v in row['derived_excerpt_interval_seconds']]
            if a >= end or b <= start:
                continue
            for axis in axes[:, 0]:
                axis.axvspan(float(max(a, start)), float(min(b, end)),
                             color='orange' if row['label'] == 'Bark/yelp' else 'gray', alpha=.18)
    for axis in axes[:, 0]:
        axis.set_xlim(float(start), float(end))
        axis.grid(alpha=.2)
    axes[-1, 0].set_xlabel('Source presentation time (seconds); missing values remain gaps')
    fig.suptitle('Predicted lip geometry — visibility and physical synchronization unverified\n'
                 + ('Orange: mapped expert Bark/yelp; gray: Pant acoustic context; source unknown'
                    if context else 'No acoustic labels supplied; source unknown'), fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, .92))
    args.output.mkdir(parents=True)
    destination = args.output / 'predicted-lip-timeline.png'
    fig.savefig(destination, dpi=150)
    plt.close(fig)
    write_atomic_new(args.output / 'plot-provenance.json', {
        'preparation_sha256': prep_hash, 'geometry_sha256': geometry_hash,
        'source_sha256': prep['source_sha256'], **provenance,
        'plot_sha256': hashlib.sha256(destination.read_bytes()).hexdigest(),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'mouth_open_status': 'not_inferred', 'assigned_source_tracklet_id': None,
        'physical_av_alignment_verified': False,
        'limitations': ['Numerical prediction availability is not lip visibility or anatomical accuracy.',
                        'Mapped acoustic annotations describe soundtrack content, not visible source truth.',
                        'Lines connect adjacent available display samples only; missing frame slots are NaN gaps.',
                        'This plot does not measure model runtime or train a model.']})
    print(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', type=Path, required=True)
    parser.add_argument('--geometry', type=Path, required=True)
    parser.add_argument('--acoustic-context', type=Path)
    parser.add_argument('--view-mapping', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        plot(args)
    except (ValueError, KeyError, OSError, TypeError) as exc:
        parser.exit(2, f'Predicted lip plot failed: {exc}\n')


if __name__ == '__main__':
    main()
