"""Provisional 46-point relative deformation, never anatomical mouth aperture.

Publisher coarse-region indices 35..45 are unverified anatomy. A nonreflecting
similarity fitted to indices 0..34 removes common 2D geometry change. Residuals
measure model-predicted point deformation, not observed muscle or source activity.
"""
from dataclasses import dataclass
import math
import re

from .contracts import VideoFrame, integer, seconds
from .visual_identity import Scope


@dataclass(frozen=True)
class LandmarkFrame:
    scope: Scope
    tracklet_id: str
    frame: VideoFrame
    points: object
    image_width: int
    image_height: int
    model_sha256: str
    prediction_provenance: str = 'model_predicted'
    quality_available: bool = True
    occluded: bool = False
    tiny: bool = False


def _inspect(observation):
    import numpy as np
    if not isinstance(observation, LandmarkFrame) or not isinstance(observation.scope, Scope):
        raise ValueError('Expected original recording/run-scoped landmark observation')
    if not isinstance(observation.tracklet_id,str) or not observation.tracklet_id:
        raise ValueError('Expected tracklet ID, separate from display/profile IDs')
    if not isinstance(observation.frame,VideoFrame):
        raise ValueError('Expected original-frame PTS clock')
    if (not isinstance(observation.model_sha256,str)
            or not re.fullmatch('[0-9a-f]{64}',observation.model_sha256)):
        raise ValueError('Expected explicit landmark-model SHA-256')
    if observation.prediction_provenance != 'model_predicted':
        raise ValueError('Only explicit model-predicted landmark provenance is supported')
    for name in ('quality_available','occluded','tiny'):
        if type(getattr(observation,name)) is not bool:
            raise ValueError('Landmark availability/quality flags must be explicit booleans')
    for dimension in (observation.image_width,observation.image_height):
        integer(dimension,'original image dimension',1)
        if dimension>16384:
            raise ValueError('Original image dimension exceeds geometry pilot budget')
    if observation.points is None:
        return None
    try:
        points=np.asarray(observation.points,dtype=np.float64)
    except (ValueError,TypeError,OverflowError) as exc:
        raise ValueError('Expected finite 46 by2 original-coordinate points') from exc
    if points.shape != (46,2) or not np.isfinite(points).all():
        raise ValueError('Expected finite 46 by2 original-coordinate points')
    if (np.any(points<0) or np.any(points[:,0]>=observation.image_width)
            or np.any(points[:,1]>=observation.image_height)):
        raise ValueError('Predicted landmark exceeds original image bounds')
    return points


def measure_landmark_motion(previous,current,*,max_gap_seconds='1/10',
                            max_rotation_degrees=30,max_scale_change=.35,
                            max_center_displacement_radius=1.5):
    """Compare adjacent predictions after a bounded nonreflecting 2D similarity.

    RMS Euclidean point residuals are normalized by the fitted CURRENT nonmouth
    RMS radius (previous radius times fitted scale). No values are probabilities,
    pixel-MAD units, jaw aperture, confidence calibration or vocalizer assignments.
    """
    import numpy as np
    gap=seconds(max_gap_seconds)
    if gap<=0 or gap>1:
        raise ValueError('Expected positive bounded original-frame cadence')
    for value,name,upper in ((max_rotation_degrees,'rotation',90),
                            (max_scale_change,'scale change',.75),
                            (max_center_displacement_radius,'normalized translation',5)):
        if type(value) not in (int,float) or not math.isfinite(value) or not 0<value<=upper:
            raise ValueError(f'Invalid landmark {name} sanity budget')
    first,second=_inspect(previous),_inspect(current)
    if (previous.scope!=current.scope or previous.tracklet_id!=current.tracklet_id
            or previous.model_sha256!=current.model_sha256):
        raise ValueError('Cannot compare different recording/run/track/model spaces')
    if (previous.image_width!=current.image_width or previous.image_height!=current.image_height):
        raise ValueError('Landmark original image coordinate spaces differ')
    delta=current.frame.start-previous.frame.start
    if current.frame.index<=previous.frame.index or delta<=0:
        raise ValueError('Original frame indices and PTS must increase')
    result={'available':False,'reason':None,'recording_id':previous.scope.recording_id,
        'visual_run_id':previous.scope.run_id,'tracklet_id':previous.tracklet_id,
        'model_sha256':previous.model_sha256,'prediction_provenance':'model_predicted',
        'previous_original_frame_index':previous.frame.index,'original_frame_index':current.frame.index,
        'previous_presentation_seconds':str(previous.frame.start),'presentation_seconds':str(current.frame.start),
        'pair_delta_seconds':str(delta),'fit_point_indices':list(range(35)),
        'candidate_region_indices':list(range(35,46)),
        'candidate_region_semantics':'publisher_coarse_region_unverified_anatomy',
        'fitted_affine_original_2x3':None,'nonmouth_residual_normalized':None,
        'region_residual_normalized':None,'normalization_radius_pixels':None,
        'previous_nonmouth_rms_radius_pixels':None,'scale':None,'rotation_degrees':None,
        'translation_xy':None,'center_displacement_normalized':None,
        'motion_units':'rms_landmark_displacement_over_fitted_nonmouth_rms_radius',
        'visibility_verified':False,'aperture':None,'mouth_open_status':'not_inferred',
        'assigned_source_id':None,'automatic_enrollment_enabled':False,
        'fit_method':'least_squares_svd_nonreflecting_similarity_not_robust'}
    def unavailable(reason):
        result['reason']=reason
        return result
    if current.frame.index!=previous.frame.index+1:
        return unavailable('missing_original_frames')
    if delta>gap or current.frame.start>previous.frame.start+previous.frame.duration:
        return unavailable('visual_cadence_gap')
    if not previous.quality_available or not current.quality_available:
        return unavailable('landmark_quality_unavailable')
    if previous.occluded or current.occluded:
        return unavailable('landmark_region_occluded')
    if previous.tiny or current.tiny:
        return unavailable('landmark_region_too_small')
    if first is None or second is None:
        return unavailable('landmark_prediction_missing')
    source,target=first[:35],second[:35]
    source_center,target_center=source.mean(axis=0),target.mean(axis=0)
    x,y=source-source_center,target-target_center
    source_radius=float(np.sqrt(np.mean(np.sum(x*x,axis=1))))
    target_radius=float(np.sqrt(np.mean(np.sum(y*y,axis=1))))
    if source_radius<2 or target_radius<2:
        return unavailable('nonmouth_geometry_degenerate')
    try:
        sx=np.linalg.svd(x,compute_uv=False);sy=np.linalg.svd(y,compute_uv=False)
        if sx[1]<=sx[0]*1e-3 or sy[1]<=sy[0]*1e-3:
            return unavailable('nonmouth_geometry_degenerate')
        u,singular,vt=np.linalg.svd(x.T@y)
    except np.linalg.LinAlgError:
        return unavailable('similarity_fit_unavailable')
    rotation_row=u@vt
    if float(np.linalg.det(rotation_row))<=0:
        return unavailable('reflection_in_nonmouth_fit')
    scale=float(singular.sum()/np.sum(x*x))
    rotation_degrees=math.degrees(math.atan2(float(rotation_row[0,1]),float(rotation_row[0,0])))
    matrix=scale*rotation_row.T
    translation=target_center-matrix@source_center
    radius=source_radius*scale
    displacement=float(np.linalg.norm(target_center-source_center)/source_radius)
    result.update(scale=scale,rotation_degrees=rotation_degrees,
                  previous_nonmouth_rms_radius_pixels=source_radius,
                  center_displacement_normalized=displacement)
    if not math.isfinite(scale) or not 1-max_scale_change<=scale<=1+max_scale_change:
        return unavailable('nonmouth_scale_exceeds_budget')
    if abs(rotation_degrees)>max_rotation_degrees:
        return unavailable('nonmouth_rotation_exceeds_budget')
    if displacement>max_center_displacement_radius:
        return unavailable('nonmouth_translation_exceeds_budget')
    fitted=first@matrix.T+translation
    residuals=np.linalg.norm(second-fitted,axis=1)
    nonmouth=float(np.sqrt(np.mean(residuals[:35]**2))/radius)
    region=float(np.sqrt(np.mean(residuals[35:]**2))/radius)
    if not math.isfinite(nonmouth) or not math.isfinite(region):
        return unavailable('similarity_residual_unavailable')
    affine=np.column_stack((matrix,translation))
    result.update(available=True,reason='predicted_deformation_not_anatomical_aperture',
                  fitted_affine_original_2x3=affine.tolist(),translation_xy=translation.tolist(),
                  normalization_radius_pixels=radius,nonmouth_residual_normalized=nonmouth,
                  region_residual_normalized=region)
    return result
