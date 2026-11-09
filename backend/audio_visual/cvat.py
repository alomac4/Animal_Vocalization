"""Bounded CVAT video-box intake without interpolation or trusted label promotion.

Caller supplies original decoded frame clocks and source binding. XML filenames,
paths, URLs and metadata are never opened. Import validity is not review validity.
"""
from hashlib import sha256
from itertools import islice
import math
import re
import xml.etree.ElementTree as ET

from .contracts import VideoFrame, integer

MAX_XML_BYTES = 16 * 1024 * 1024
MAX_TRACKS = 2048
MAX_BOXES = 100000
MAX_FRAMES = 200000


def _text(value, name):
    if not isinstance(value, str) or not value.strip() or len(value) > 256:
        raise ValueError(f'Invalid {name}')
    return value


def _xml_integer(value, name):
    if not isinstance(value, str) or not re.fullmatch(r'(?:0|[1-9][0-9]{0,9})', value):
        raise ValueError(f'Invalid CVAT {name}')
    return int(value)


def _flag(element, name, *, required=False):
    raw = element.get(name)
    if raw is None and not required:
        return None
    if raw not in ('0', '1'):
        raise ValueError(f'Invalid or missing CVAT {name} flag')
    return raw == '1'


def _coordinate(element, name):
    raw = element.get(name)
    if raw is None or len(raw) > 64:
        raise ValueError('Missing or oversized box coordinate')
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError('Invalid box coordinate') from exc
    if not math.isfinite(value):
        raise ValueError('Nonfinite box coordinate')
    return value


def parse_cvat_video(xml_bytes, *, recording_id, source_sha256, frames, width, height,
                     original_frame_offset=0, allowed_labels=('dog',),
                     vocalization_attribute='Vocalization', barking_value='Barking',
                     annotation_provenance='caller_supplied_unreviewed_cvat'):
    """Import only explicit CVAT video keyframes as sparse observations.

    `original_index = cvat_frame + original_frame_offset`. The caller must know
    this mapping: no FPS, nominal duration, filenames or clip metadata infer it.
    Nonkeyframes and missing-keyframe records are retained separately; they never
    become observed keyframes. An exact positive attribute is a declared label,
    not source verification. Unmatched values and absent attributes stay unknown.
    """
    _text(recording_id, 'recording ID')
    _text(annotation_provenance, 'annotation provenance')
    _text(vocalization_attribute, 'vocalization attribute name')
    _text(barking_value, 'positive barking value')
    if not isinstance(source_sha256, str) or not re.fullmatch('[0-9a-f]{64}', source_sha256):
        raise ValueError('Expected original source SHA-256')
    if (not isinstance(allowed_labels, (tuple, list)) or not 1 <= len(allowed_labels) <= 32
            or any(not isinstance(label, str) or not label.strip() or len(label) > 256 for label in allowed_labels)
            or len(set(allowed_labels)) != len(allowed_labels)):
        raise ValueError('Expected explicit distinct allowed CVAT labels')
    integer(width, 'original image width', 1)
    integer(height, 'original image height', 1)
    if width > 16384 or height > 16384:
        raise ValueError('Image dimension budget exceeded')
    if type(original_frame_offset) is not int or abs(original_frame_offset) > MAX_FRAMES:
        raise ValueError('Invalid explicit original-frame offset')
    timeline = tuple(islice(frames, MAX_FRAMES+1))
    if not 1 <= len(timeline) <= MAX_FRAMES:
        raise ValueError('Missing or oversized original frame table')
    previous_end = None
    for index, frame in enumerate(timeline):
        if (not isinstance(frame, VideoFrame) or frame.index != index
                or (previous_end is not None and frame.start < previous_end)):
            raise ValueError('Expected contiguous original indices and nonoverlapping PTS intervals')
        previous_end = frame.start + frame.duration
    if not isinstance(xml_bytes, bytes) or not 1 <= len(xml_bytes) <= MAX_XML_BYTES:
        raise ValueError('Expected bounded UTF-8 XML bytes')
    try:
        text = xml_bytes.decode('utf-8-sig')
    except UnicodeDecodeError as exc:
        raise ValueError('CVAT input must be UTF-8') from exc
    if ('\x00' in text or re.search(r'<!\s*(?:DOCTYPE|ENTITY)\b', text, flags=re.IGNORECASE)
            or text.count('<') > 400000):
        raise ValueError('DTD/entity declarations or XML node budget are forbidden')
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise ValueError('Malformed CVAT XML') from exc
    if root.tag != 'annotations':
        raise ValueError('Expected CVAT annotations root')
    stack = [(root, 0)]
    while stack:
        node, depth = stack.pop()
        if depth > 32:
            raise ValueError('CVAT XML depth budget exceeded')
        stack.extend((child, depth+1) for child in node)
    if any(child.tag not in ('version', 'meta', 'track') for child in root):
        raise ValueError('Only CVAT video-track mode is supported; image/other mode rejected')
    if any(mode.text != 'interpolation' for mode in root.findall('./meta/task/mode')):
        raise ValueError('CVAT metadata declares unsupported image/annotation mode')
    declared_sizes=[]
    for size in root.findall('./meta/task/original_size'):
        declared_width=_xml_integer(size.findtext('width'),'declared original width')
        declared_height=_xml_integer(size.findtext('height'),'declared original height')
        if (declared_width,declared_height)!=(width,height):
            raise ValueError('CVAT task dimensions differ; explicit coordinate transform required')
        declared_sizes.append([declared_width,declared_height])
    for flipped in root.findall('./meta/task/flipped'):
        if flipped.text not in ('False','false','0'):
            raise ValueError('Flipped CVAT task requires an explicit geometry adapter')
    tracks = root.findall('track')
    if len(tracks) > MAX_TRACKS or sum(1 for _ in root.iter('box')) > MAX_BOXES:
        raise ValueError('CVAT track/box budget exceeded')
    annotation_hash = sha256(xml_bytes).hexdigest()
    observations, outside_annotations, nonkeyframes, skipped_tracks = [], [], [], []
    seen_tracks, supplied_frames = set(), set()
    for track in tracks:
        track_id = _xml_integer(track.get('id'), 'track ID')
        if track_id in seen_tracks:
            raise ValueError('Duplicate CVAT track ID within annotation scope')
        seen_tracks.add(track_id)
        label = _text(track.get('label'), 'CVAT track label')
        source = track.get('source')
        if source is not None:
            _text(source, 'CVAT annotation source')
        if label not in allowed_labels:
            skipped_tracks.append({'cvat_track_id': track_id, 'label': label,
                                   'reason': 'label_not_in_explicit_allowed_set'})
            continue
        if any(child.tag != 'box' for child in track):
            raise ValueError('Only axis-aligned boxes are supported for allowed tracks')
        seen_frames = set()
        for box in track:
            cvat_index = _xml_integer(box.get('frame'), 'box frame')
            original_index = cvat_index + original_frame_offset
            if cvat_index in seen_frames:
                raise ValueError('Duplicate box for CVAT track/frame')
            seen_frames.add(cvat_index)
            if not 0 <= original_index < len(timeline):
                raise ValueError('CVAT frame/offset outside supplied original frame table')
            frame = timeline[original_index]
            coords = [_coordinate(box, field) for field in ('xtl', 'ytl', 'xbr', 'ybr')]
            x1, y1, x2, y2 = coords
            if not 0 <= x1 < x2 <= width or not 0 <= y1 < y2 <= height:
                raise ValueError('CVAT box outside supplied original image bounds')
            if box.get('rotation') is not None and _coordinate(box, 'rotation') != 0:
                raise ValueError('Rotated CVAT boxes require a separate geometry adapter')
            outside = _flag(box, 'outside', required=True)
            occluded = _flag(box, 'occluded')
            keyframe = _flag(box, 'keyframe')
            attributes = {}
            for attribute in box:
                if attribute.tag != 'attribute' or len(attribute):
                    raise ValueError('Unsupported nested CVAT box annotation')
                name = _text(attribute.get('name'), 'CVAT attribute name')
                if name in attributes:
                    raise ValueError('Duplicate CVAT attribute name')
                value = '' if attribute.text is None else attribute.text
                if len(value) > 4096:
                    raise ValueError('CVAT attribute value budget exceeded')
                attributes[name] = value
            raw_vocalization = attributes.get(vocalization_attribute)
            declared_barking = True if raw_vocalization == barking_value else None
            row = {'recording_id': recording_id, 'source_sha256': source_sha256,
                'annotation_set_sha256': annotation_hash, 'reference_track_id': f'cvat_track_{track_id}',
                'cvat_track_id': track_id, 'track_label': label, 'track_annotation_source': source,
                'cvat_frame_index': cvat_index, 'original_frame_index': original_index,
                'original_pts': frame.pts, 'original_time_base': str(frame.time_base),
                'original_frame_start_seconds': str(frame.start),
                'original_frame_end_seconds': str(frame.start+frame.duration),
                'original_frame_duration_seconds': str(frame.duration),
                'box_xyxy': coords, 'outside': outside, 'occluded': occluded, 'keyframe': keyframe,
                'attributes_raw': attributes, 'vocalization_raw': raw_vocalization,
                'explicitly_declared_barking': declared_barking,
                'barking_candidate': declared_barking if not outside and keyframe is True else None,
                'annotation_trust': 'caller_supplied_unreviewed',
                'geometry_provenance': ('cvat_keyframe' if keyframe is True else
                                        'cvat_exported_nonkeyframe' if keyframe is False else 'keyframe_status_unknown'),
                'mouth_visibility': 'unknown', 'assigned_source_track_id': None,
                'automatic_enrollment_enabled': False}
            supplied_frames.add(original_index)
            if outside:
                outside_annotations.append(row)
            elif keyframe is not True:
                nonkeyframes.append(row)
            else:
                observations.append(row)
    return {'schema_version': '1.0', 'recording_id': recording_id, 'source_sha256': source_sha256,
        'annotation_set_sha256': annotation_hash, 'annotation_provenance': annotation_provenance,
        'annotation_trust': 'caller_supplied_unreviewed', 'source_binding': 'caller_supplied_not_media_verified',
        'reference_identity_scope': ['recording_id', 'annotation_set_sha256', 'reference_track_id'],
        'original_frame_offset': original_frame_offset, 'frame_mapping': 'explicit_integer_offset_only',
        'original_frame_count': len(timeline), 'image_size_wh': [width, height],
        'cvat_declared_image_sizes': declared_sizes,
        'geometry_binding': 'declared_size_matches_caller' if declared_sizes else 'caller_declared_dimensions_only',
        'allowed_labels': list(allowed_labels), 'vocalization_attribute': vocalization_attribute,
        'barking_value_exact': barking_value, 'observations': observations,
        'outside_annotations': outside_annotations, 'nonkeyframe_annotations': nonkeyframes,
        'skipped_tracks': skipped_tracks, 'supplied_original_frame_indices': sorted(supplied_frames),
        'frame_coverage': 'unknown', 'unlisted_frame_semantics': 'unknown_not_silent_or_offscreen',
        'interpolation_performed': False, 'evaluation_ground_truth_approved': False,
        'automatic_enrollment_enabled': False}
