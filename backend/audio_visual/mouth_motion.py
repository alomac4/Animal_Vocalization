"""Adjacent original-pixel mouth-region motion; no mouth-open or bark classifier.

Supplied head/mouth regions are explicit evidence, never inferred from dog boxes.
Head-box origins align integer crops; sparse non-mouth flow estimates residual
translation. Measurements are mean absolute grayscale differences in [0,1].
"""
from dataclasses import dataclass
import math

from .contracts import VideoFrame, integer, seconds
from .visual_identity import Scope


@dataclass(frozen=True)
class MouthFrame:
    scope: Scope
    tracklet_id: str
    frame: VideoFrame
    image: object
    head_box: object
    mouth_box: object
    roi_provenance: str
    image_origin_xy: tuple = (0, 0)
    mouth_visible: bool = True
    occluded: bool = False


def _box(value, name):
    if not isinstance(value, (tuple, list)) or len(value) != 4:
        raise ValueError(f'Expected original pixel {name} xyxy')
    for coordinate in value:
        integer(coordinate, f'{name} coordinate')
    x1, y1, x2, y2 = value
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f'Invalid positive {name} region')
    return tuple(value)


def _inspect(observation):
    import cv2
    import numpy as np
    if not isinstance(observation, MouthFrame) or not isinstance(observation.scope, Scope):
        raise ValueError('Expected scoped original mouth frame')
    if not isinstance(observation.frame, VideoFrame):
        raise ValueError('Expected original video PTS frame')
    if not isinstance(observation.tracklet_id, str) or not observation.tracklet_id:
        raise ValueError('Expected tracklet ID separate from profile/display ID')
    if observation.roi_provenance not in ('human_supplied', 'model_provisional'):
        raise ValueError('Head/mouth region provenance must be explicit')
    for name in ('mouth_visible', 'occluded'):
        if type(getattr(observation, name)) is not bool:
            raise ValueError('Expected explicit visibility/occlusion boolean')
    origin = observation.image_origin_xy
    if not isinstance(origin, tuple) or len(origin) != 2:
        raise ValueError('Expected original pixel origin for supplied image')
    for coordinate in origin:
        integer(coordinate, 'image origin')
    image = observation.image
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
            or image.ndim not in (2, 3) or image.size == 0
            or (image.ndim == 3 and image.shape[2] != 3)
            or max(image.shape[:2]) > 4096):
        raise ValueError('Expected bounded original uint8 grayscale or BGR pixels')
    height, width = image.shape[:2]
    ox, oy = origin
    head = None if observation.head_box is None else _box(observation.head_box, 'head')
    mouth = None if observation.mouth_box is None else _box(observation.mouth_box, 'mouth')
    for region in (head, mouth):
        if region is not None and not (ox <= region[0] < region[2] <= ox + width
                                      and oy <= region[1] < region[3] <= oy + height):
            raise ValueError('Region exceeds original supplied image bounds')
    if mouth is not None and head is not None and not (head[0] <= mouth[0] < mouth[2] <= head[2]
                                                       and head[1] <= mouth[1] < mouth[3] <= head[3]):
        raise ValueError('Mouth must lie inside supplied head region')
    if head is None or mouth is None:
        return None
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    crop = np.ascontiguousarray(gray[head[1]-oy:head[3]-oy, head[0]-ox:head[2]-ox])
    local = (mouth[0]-head[0], mouth[1]-head[1], mouth[2]-head[0], mouth[3]-head[1])
    mask = np.zeros(crop.shape, dtype=np.uint8)
    mask[local[1]:local[3], local[0]:local[2]] = 1
    return crop, mask, head, local


def measure_mouth_motion(previous, current, *, max_gap_seconds='1/10',
                         minimum_mouth_pixels=8, max_translation_pixels=12):
    """Measure one adjacent original-frame pair, abstaining on unavailable pixels.

    Original xyxy boxes are half-open integer coordinates. Cropped image inputs
    require their original image_origin_xy; no enhancement or scale normalization
    is performed. Missing observations are not interpolated. This function does
    not decide if a mouth is open, a sound occurred or which animal vocalized.
    """
    import cv2
    import numpy as np
    integer(minimum_mouth_pixels, 'minimum mouth side', 2)
    integer(max_translation_pixels, 'maximum residual head translation', 1)
    if minimum_mouth_pixels > 256 or max_translation_pixels > 64:
        raise ValueError('Motion pilot configuration budget exceeded')
    max_gap = seconds(max_gap_seconds)
    if max_gap <= 0 or max_gap > 1:
        raise ValueError('Expected positive bounded visual cadence')
    before, after = _inspect(previous), _inspect(current)
    if previous.scope != current.scope or previous.tracklet_id != current.tracklet_id:
        raise ValueError('Cannot measure motion across recording/run/tracklet scopes')
    delta = current.frame.start - previous.frame.start
    if current.frame.index <= previous.frame.index or delta <= 0:
        raise ValueError('Original frame indices and PTS must increase')
    result = {'recording_id': previous.scope.recording_id, 'visual_run_id': previous.scope.run_id,
        'tracklet_id': previous.tracklet_id, 'previous_original_frame_index': previous.frame.index,
        'original_frame_index': current.frame.index, 'previous_presentation_seconds': str(previous.frame.start),
        'presentation_seconds': str(current.frame.start), 'pair_delta_seconds': str(delta),
        'roi_provenance': [previous.roi_provenance, current.roi_provenance],
        'available': False, 'reason': None, 'local_motion': None, 'global_motion': None,
        'compensated_motion': None, 'compensated_global_motion': None,
        'residual_head_translation_xy': None, 'head_box_translation_xy': None,
        'original_head_translation_xy': None, 'flow_support': 0,
        'motion_units': 'mean_absolute_grayscale_difference_0_1',
        'region_kind': 'supplied_mouth_region', 'mouth_open_status': 'not_inferred',
        'assigned_source_id': None, 'automatic_enrollment_enabled': False,
        'stabilization': 'integer_head_box_origin_then_nonmouth_sparse_flow_translation'}
    def unavailable(reason):
        result['reason'] = reason
        return result
    if current.frame.index != previous.frame.index + 1:
        return unavailable('missing_original_frames')
    if delta > max_gap or current.frame.start > previous.frame.start + previous.frame.duration:
        return unavailable('visual_cadence_gap')
    if previous.occluded or current.occluded or not previous.mouth_visible or not current.mouth_visible:
        return unavailable('mouth_occluded_or_not_visible')
    if before is None or after is None:
        return unavailable('head_or_mouth_region_missing')
    first, first_mouth, first_head, first_local = before
    second, second_mouth, second_head, second_local = after
    if first.shape != second.shape:
        return unavailable('head_scale_or_geometry_changed')
    if min(first.shape) < 24:
        return unavailable('head_region_too_small')
    if any(min(box[2]-box[0], box[3]-box[1]) < minimum_mouth_pixels for box in (first_local, second_local)):
        return unavailable('mouth_region_too_small')
    # Neither observed mouth region contributes to stabilization feature selection.
    exclusion = (first_mouth | second_mouth).astype(np.uint8)
    exclusion = cv2.dilate(exclusion, np.ones((7, 7), np.uint8))
    nonmouth = (1-exclusion).astype(np.uint8)
    points = cv2.goodFeaturesToTrack(first, maxCorners=160, qualityLevel=.01,
                                     minDistance=3, mask=nonmouth*255, blockSize=3)
    if points is None or len(points) < 6:
        return unavailable('insufficient_nonmouth_texture')
    next_points, status, _ = cv2.calcOpticalFlowPyrLK(first, second, points, None,
        winSize=(15, 15), maxLevel=2, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, .01))
    if next_points is None:
        return unavailable('head_translation_unavailable')
    back, back_status, _ = cv2.calcOpticalFlowPyrLK(second, first, next_points, None,
        winSize=(15, 15), maxLevel=2, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, .01))
    if back is None:
        return unavailable('head_translation_unavailable')
    original, moved = points[:, 0], next_points[:, 0]
    shifts = moved-original
    good = ((status[:, 0] == 1) & (back_status[:, 0] == 1)
            & np.isfinite(shifts).all(axis=1) & np.isfinite(back[:, 0]).all(axis=1)
            & (np.linalg.norm(back[:, 0]-original, axis=1) <= 1.0)
            & (np.max(np.abs(shifts), axis=1) <= max_translation_pixels))
    for i, (x, y) in enumerate(moved):
        if not math.isfinite(float(x)) or not math.isfinite(float(y)):
            good[i] = False
        elif not (0 <= x < second.shape[1] and 0 <= y < second.shape[0]):
            good[i] = False
        elif exclusion[int(y), int(x)]:
            good[i] = False
    shifts = shifts[good]
    if len(shifts) < 6:
        return unavailable('insufficient_consistent_nonmouth_flow')
    estimate = np.median(shifts, axis=0)
    residuals = np.linalg.norm(shifts-estimate, axis=1)
    inliers = residuals <= .75
    if inliers.sum() < max(6, math.ceil(len(shifts)*.6)):
        return unavailable('head_motion_not_translation_consistent')
    dx, dy = (float(x) for x in np.median(shifts[inliers], axis=0))
    warp = np.array([[1, 0, -dx], [0, 1, -dy]], dtype=np.float32)
    aligned = cv2.warpAffine(second.astype(np.float32), warp, (first.shape[1], first.shape[0]),
                             flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    # Require complete bilinear support: zero-border interpolation is not motion.
    valid = cv2.warpAffine(np.ones(first.shape, np.float32), warp, (first.shape[1], first.shape[0]),
                           flags=cv2.INTER_LINEAR) >= .999
    moved_mouth = cv2.warpAffine(second_mouth, warp, (first.shape[1], first.shape[0]),
                                 flags=cv2.INTER_NEAREST).astype(bool)
    local_valid = valid & first_mouth.astype(bool) & moved_mouth
    global_valid = valid & ~first_mouth.astype(bool) & ~moved_mouth
    raw_local = first_mouth.astype(bool) & second_mouth.astype(bool)
    raw_global = ~first_mouth.astype(bool) & ~second_mouth.astype(bool)
    required = max(minimum_mouth_pixels**2, math.ceil(min(first_mouth.sum(), second_mouth.sum())*.6))
    if local_valid.sum() < required or raw_local.sum() < required or global_valid.sum() < 64:
        return unavailable('insufficient_shared_region_after_translation')
    raw_difference = np.abs(first.astype(np.float32)-second.astype(np.float32))/255.0
    aligned_difference = np.abs(first.astype(np.float32)-aligned)/255.0
    box_shift = second_head[0]-first_head[0], second_head[1]-first_head[1]
    result.update(available=True, reason='measured_not_classified',
        local_motion=float(raw_difference[raw_local].mean()),
        global_motion=float(raw_difference[raw_global].mean()),
        compensated_motion=float(aligned_difference[local_valid].mean()),
        compensated_global_motion=float(aligned_difference[global_valid].mean()),
        residual_head_translation_xy=[dx, dy], head_box_translation_xy=list(box_shift),
        original_head_translation_xy=[box_shift[0]+dx, box_shift[1]+dy],
        flow_support=int(inliers.sum()))
    return result
