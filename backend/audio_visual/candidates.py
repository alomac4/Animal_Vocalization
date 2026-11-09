"""M3 baseline A: original observed-track windows plus mandatory abstention.

Temporal/species compatibility is not active-vocalizer evidence. Missing mouth,
motion, alignment or visibility information must not imply that an animal is
silent, off-screen or the source. This module performs no model inference,
profile enrollment or serving integration.
"""
from fractions import Fraction
from itertools import islice

from .contracts import VideoFrame, integer, seconds, validate_samples
from .visual_identity import Tracklet


def extract_candidates(event, clock, frames, tracklets, *, offset_seconds=None,
                       category=None, visual_identity_map=None, crop_samples=8,
                       context_seconds='.5', min_crop_pixels=16):
    """Gather real observed crop references and abstain, even with one candidate.

    All frames are original presentation intervals. Audio stream origin plus a
    supplied correction maps samples onto that clock; an absent correction is
    unverified alignment, not implicitly zero. No pixels are enhanced or loaded.
    """
    if (not isinstance(event.recording_id, str) or not event.recording_id
            or not isinstance(event.event_id, str) or not event.event_id):
        raise ValueError('Candidate extraction requires recording and event IDs')
    if event.sample_rate != clock.sample_rate:
        raise ValueError('Event and original audio clocks differ')
    validate_samples(clock, event.start_sample, event.end_sample)
    integer(crop_samples, 'candidate crop samples', 1)
    integer(min_crop_pixels, 'minimum crop size', 1)
    if crop_samples > 32:
        raise ValueError('Candidate crop pilot is limited to 32 views')
    context = seconds(context_seconds)
    if context < 0 or context > 2:
        raise ValueError('Candidate context must be between zero and two seconds')
    if category is not None and (not isinstance(category, str) or not category):
        raise ValueError('Invalid proposed event category')
    frames, tracklets = tuple(islice(frames, 200001)), tuple(islice(tracklets, 257))
    if len(frames) > 200000 or len(tracklets) > 256:
        raise ValueError('Candidate timeline budget exceeded')
    previous_end = None
    for index, frame in enumerate(frames):
        if not isinstance(frame, VideoFrame) or frame.index != index or (previous_end is not None and frame.start < previous_end):
            raise ValueError('Expected original nonoverlapping presentation intervals')
        previous_end = frame.start + frame.duration
    ids = set()
    scope = None
    ownership = set()
    for tracklet in tracklets:
        if not isinstance(tracklet, Tracklet) or tracklet.scope.recording_id != event.recording_id:
            raise ValueError('Candidate track belongs to another recording')
        if scope is not None and tracklet.scope != scope:
            raise ValueError('Candidate tracklets use different visual runs')
        scope = tracklet.scope
        if tracklet.tracklet_id in ids or len(tracklet.observations) > 10000:
            raise ValueError('Duplicate or oversized candidate tracklet')
        ids.add(tracklet.tracklet_id)
        for obs in tracklet.observations:
            if obs.frame_index >= len(frames) or obs.presentation_seconds != frames[obs.frame_index].start:
                raise ValueError('Observed crop uses another original-frame clock')
            key = obs.frame_index, obs.detection_id
            if key in ownership:
                raise ValueError('Detection observation belongs to multiple tracklets')
            ownership.add(key)
    mapping = {} if visual_identity_map is None else visual_identity_map
    if not isinstance(mapping, dict) or any(key not in ids or not isinstance(value, str) or not value for key, value in mapping.items()):
        raise ValueError('Visual hypothesis mapping must preserve source tracklet IDs')
    identity_frames = set()
    for tracklet in tracklets:
        identity = mapping.get(tracklet.tracklet_id)
        if identity is None:
            continue
        for obs in tracklet.observations:
            key = identity, obs.frame_index
            if key in identity_frames:
                raise ValueError('Visual identity hypothesis contradicts simultaneous tracklets')
            identity_frames.add(key)
    result = {'schema_version': '1.0', 'recording_id': event.recording_id, 'event_id': event.event_id,
              'visual_run_id': scope.run_id if scope else None, 'candidate_scores': [],
              'source_visibility': 'unknown', 'attribution_status': 'abstained',
              'assigned_profile_id': None, 'identity_status': 'unknown',
              'unknown_source_score': None, 'attribution_score': None,
              'alignment_status': 'unverified' if offset_seconds is None else 'supplied_offset',
              'baseline': 'time_species_compatibility_only',
              'policy': {'crop_samples': crop_samples, 'context_seconds': str(context),
                         'min_crop_pixels': min_crop_pixels,
                         'supplied_offset_seconds': None if offset_seconds is None else str(seconds(offset_seconds))},
              'automatic_enrollment_enabled': False}
    if offset_seconds is None:
        result['abstention_reason'] = 'audio_video_alignment_unverified'
        return result
    start = clock.stream_start + Fraction(event.start_sample, clock.sample_rate) + seconds(offset_seconds)
    end = clock.stream_start + Fraction(event.end_sample, clock.sample_rate) + seconds(offset_seconds)
    candidates = []
    for tracklet in tracklets:
        if category is not None and tracklet.category is not None and category != tracklet.category:
            continue
        observed, overlap = [], Fraction(0)
        for obs in tracklet.observations:
            frame = frames[obs.frame_index]
            if obs.animal_detected is False:
                continue
            if frame.start < end + context and frame.start + frame.duration > start - context:
                observed.append(obs)
            overlap += max(Fraction(0), min(end, frame.start + frame.duration) - max(start, frame.start))
        if not overlap:
            continue
        # Choose distinct observed frames nearest uniform context targets. A short
        # or occluded track yields fewer views, never fabricated padded observations.
        selected, remaining = [], list(observed)
        count = min(crop_samples, len(remaining))
        for index in range(count):
            target = ((start + end)/2 if count == 1 else
                      start-context + Fraction(index, count-1)*(end-start+2*context))
            chosen = min(range(len(remaining)), key=lambda k: (abs(remaining[k].presentation_seconds-target), remaining[k].frame_index))
            selected.append(remaining.pop(chosen))
        selected.sort(key=lambda obs: obs.frame_index)
        crops = []
        for obs in selected:
            width, height = obs.box[2]-obs.box[0], obs.box[3]-obs.box[1]
            crops.append({'original_video_frame_index': obs.frame_index,
                          'source_detection_id': obs.detection_id, 'original_box_xyxy': list(obs.box),
                          'presentation_seconds': str(obs.presentation_seconds),
                          'tiny_crop': width < min_crop_pixels or height < min_crop_pixels,
                          'occluded': obs.occluded, 'overlapping': obs.overlapping,
                          'original_crop': obs.original_crop,
                          'mouth_evidence_available': False,
                          'motion_evidence_available': False})
        candidates.append({'tracklet_id': tracklet.tracklet_id,
                           'visual_identity_id': mapping.get(tracklet.tracklet_id),
                           'score': None, 'observed_overlap_fraction': float(overlap/(end-start)),
                           'category_compatibility': 'compatible' if category is not None and tracklet.category is not None else 'unknown',
                           'crops': crops, 'requested_crop_views': crop_samples,
                           'missing_crop_views': crop_samples-len(crops),
                           'active_vocalizer_evidence': 'not_evaluated'})
    if len(candidates) > 64:
        raise ValueError('Candidate count exceeds the explicit pilot budget')
    candidates.sort(key=lambda row: (-row['observed_overlap_fraction'], row['tracklet_id']))
    result['candidate_scores'] = candidates
    result['abstention_reason'] = ('time_overlap_cannot_establish_vocalizer' if candidates
                                   else 'no_compatible_observation_source_still_unknown')
    return result
