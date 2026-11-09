"""Pinned DogFLW model-predicted 2D lip separation, not observed mouth opening.

Documented index mapping follows the primary author sheet and pinned training
schema reviewed in docs/audio_visual_model_review/dogflw-anatomy-followup.md.
No landmark visibility/accuracy, 3D aperture, source or behavioral inference.
"""
import math
from .landmark_motion import LandmarkFrame, _inspect

LANDMARK_MODEL_SHA256='4036cd3d332f75be99e267b414ab74e08d4c3a2d4e123d5df7db543b995dcaca'
UPPER_LIP_MIDPOINT_INDEX=38
LOWER_LIP_MIDPOINT_INDEX=41
MAPPING_REPORT='docs/audio_visual_model_review/dogflw-anatomy-followup.md'


def predicted_lip_separation(observation):
    """Single observed prediction only; normalize2Ddistance by0..34RMSradius.

    The denominator includes ears, brows, eyes, snouts and nose, and is not a
    rigid-head or anatomical aperture calibration. Pose/occlusion/model error
    can change the result. A numeric value never verifies visible lips.
    """
    import numpy as np
    points=_inspect(observation)
    if observation.model_sha256!=LANDMARK_MODEL_SHA256:
        raise ValueError('Lip index mapping only supports the reviewed pinned model')
    result={'available':False,'reason':None,'recording_id':observation.scope.recording_id,
        'visual_run_id':observation.scope.run_id,'tracklet_id':observation.tracklet_id,
        'original_frame_index':observation.frame.index,'pts':observation.frame.pts,
        'time_base':str(observation.frame.time_base),'presentation_seconds':str(observation.frame.start),
        'duration_seconds':str(observation.frame.duration),
        'model_sha256':observation.model_sha256,'prediction_provenance':'model_predicted',
        'upper_lip_midpoint_index':UPPER_LIP_MIDPOINT_INDEX,'lower_lip_midpoint_index':LOWER_LIP_MIDPOINT_INDEX,
        'index_mapping_provenance':'primary_author_sheet_and_documented_pinned_training_schema',
        'index_mapping_report':MAPPING_REPORT,'raw_training_label_order_empirically_verified':False,
        'normalization_point_indices':list(range(35)),
        'normalization_semantics':'RMS_radius_of_predicted_ears_brows_eyes_snouts_nose_not_rigid_head',
        'normalization_radius_pixels':None,'predicted_lip_separation_pixels':None,
        'predicted_lip_separation_normalized':None,
        'units':'predicted_2d_lip_midpoint_distance_over_landmarks_0_34_RMS_radius',
        'per_point_visibility':None,'visibility_verified':False,'physical_aperture':None,
        'mouth_open_status':'not_inferred','assigned_source_id':None,'automatic_enrollment_enabled':False}
    def unavailable(reason):result['reason']=reason;return result
    if not observation.quality_available:return unavailable('landmark_quality_unavailable')
    if observation.occluded:return unavailable('landmark_region_occluded')
    if observation.tiny:return unavailable('landmark_region_too_small')
    if points is None:return unavailable('landmark_prediction_missing')
    anchors=points[:35]-points[:35].mean(axis=0)
    radius=float(np.sqrt(np.mean(np.sum(anchors*anchors,axis=1))))
    if radius<2:return unavailable('normalization_geometry_degenerate')
    singular=np.linalg.svd(anchors,compute_uv=False)
    if singular[1]<=singular[0]*1e-3:return unavailable('normalization_geometry_degenerate')
    separation=float(np.linalg.norm(points[UPPER_LIP_MIDPOINT_INDEX]-points[LOWER_LIP_MIDPOINT_INDEX]))
    normalized=separation/radius
    if not math.isfinite(normalized):return unavailable('normalized_geometry_unavailable')
    result.update(available=True,reason='predicted_2d_separation_visibility_unverified',
        normalization_radius_pixels=radius,predicted_lip_separation_pixels=separation,
        predicted_lip_separation_normalized=normalized)
    return result
