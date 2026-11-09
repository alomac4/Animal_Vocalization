"""Coarse window proposals only; no precise-onset or source-ownership claim."""
from dataclasses import asdict
import hashlib

from .categories import aggregate
from .contracts import Event, intersecting_frames, validate_events, validate_score, seconds


def propose(recording_id, clock, windows, classes, category_mids, thresholds,
            frames=(), offset_seconds=None, top_k=5):
    if set(thresholds) != set(category_mids):
        raise ValueError('Each configured category requires its own explicit threshold')
    for value in thresholds.values():
        validate_score(value)
    scored = []
    previous = None
    for window in windows:
        start, end = seconds(window['start_seconds']), seconds(window['end_seconds'])
        if end <= start or (previous is not None and start < previous):
            raise ValueError('Model windows must be ordered positive intervals')
        previous = start
        bounds = clock.bounds(start, end)
        categories, top = aggregate(window['scores'], classes, category_mids, top_k)
        if bounds[0] < bounds[1]:
            scored.append((bounds, categories, top))
    output = []
    for category, threshold in thresholds.items():
        active = None
        spans = []
        for bounds, categories, top in scored:
            if categories[category] < threshold:
                if active:
                    spans.append(active)
                    active = None
                continue
            if active and bounds[0] <= active['end']:
                active['end'] = max(active['end'], bounds[1])
                for name, score in categories.items():
                    active['scores'][name] = max(active['scores'][name], score)
                active['top'].extend(top)
            else:
                if active:
                    spans.append(active)
                active = {'start': bounds[0], 'end': bounds[1], 'scores': dict(categories), 'top': list(top)}
        if active:
            spans.append(active)
        for span in spans:
            key = f"{recording_id}:{category}:{span['start']}:{span['end']}"
            event = Event(recording_id, 'evt_' + hashlib.sha256(key.encode()).hexdigest()[:24],
                          span['start'], span['end'], clock.sample_rate, span['scores'])
            item = asdict(event)
            indices = None if offset_seconds is None else intersecting_frames(
                clock, event.start_sample, event.end_sample, frames, offset_seconds)
            unique = {}
            for score in span['top']:
                if score['mid'] not in unique or score['score'] > unique[score['mid']]['score']:
                    unique[score['mid']] = score
            item.update({'proposal_category': category, 'boundary_status': 'coarse_model_window',
                         'calibration_status': 'uncalibrated', 'vocalization': None,
                         'event_score': None, 'source_visibility': 'unknown',
                         'original_video_frame_indices': indices,
                         'original_video_frame_start': indices[0] if indices else None,
                         'original_video_frame_end_exclusive': indices[-1] + 1 if indices else None,
                         'video_alignment_status': 'unverified' if indices is None else 'supplied_offset',
                         'top_classes': sorted(unique.values(), key=lambda s: (-s['score'], s['mid']))[:top_k]})
            output.append(item)
    output.sort(key=lambda e: (e['start_sample'], e['proposal_category'], e['event_id']))
    fields = Event.__dataclass_fields__
    validate_events([Event(**{k: row[k] for k in fields}) for row in output], recording_id, clock)
    return output
