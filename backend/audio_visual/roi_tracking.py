"""Provisional propagation of supplied mouth/head ROIs, not anatomical detection.

Non-mouth sparse LK points support a bounded 2D similarity transform. Rotated
regions become enclosing axis-aligned original-pixel boxes. No appearance match,
human verification, source identity or mouth-open state is inferred.
"""
import math

from .contracts import VideoFrame, integer, seconds
from .mouth_motion import MouthFrame, _inspect
from .visual_identity import Scope


def _gray(image):
    import cv2
    return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _transform_box(box, transform):
    import numpy as np
    x1, y1, x2, y2 = box
    corners = np.array([[x1,y1,1], [x2,y1,1], [x2,y2,1], [x1,y2,1]], dtype=np.float64)
    moved = corners @ transform.T
    # Snap numerical noise near integers before outward rounding.
    moved = np.where(np.abs(moved-np.rint(moved)) < .01, np.rint(moved), moved)
    return [math.floor(float(moved[:,0].min())), math.floor(float(moved[:,1].min())),
            math.ceil(float(moved[:,0].max())), math.ceil(float(moved[:,1].max()))]


def propagate_mouth_rois(previous, current_image, current_frame, *, scope, tracklet_id,
                         image_origin_xy=(0,0), occluded=False, max_gap_seconds='1/10',
                         max_translation_pixels=32, max_rotation_degrees=15,
                         max_scale_change=.2, frames_since_localization=0,
                         max_propagation_steps=5):
    """Propose next ROIs from one adjacent original-frame observation.

    Current images can be original crops with an explicit original image origin.
    Inputs are uint8 grayscale/BGR. Propagation consumes no mouth pixels as tracking
    features. Its output remains provisional, including when the anchor was manual.
    Periodic fresh localization is mandatory through the bounded step counter.
    """
    import cv2
    import numpy as np
    integer(max_translation_pixels, 'ROI propagation translation budget',1)
    integer(frames_since_localization,'frames since localization')
    integer(max_propagation_steps,'maximum propagation steps',1)
    if max_translation_pixels > 128 or max_propagation_steps > 30:
        raise ValueError('ROI propagation budget exceeded')
    for value,name,upper in ((max_rotation_degrees,'rotation',30),(max_scale_change,'scale change',.5)):
        if type(value) not in (int,float) or not math.isfinite(value) or not 0 < value <= upper:
            raise ValueError(f'Invalid ROI propagation {name} budget')
    max_gap=seconds(max_gap_seconds)
    if max_gap <= 0 or max_gap > 1:
        raise ValueError('Expected positive bounded original-frame cadence')
    first_info=_inspect(previous)
    if not isinstance(current_frame,VideoFrame) or not isinstance(scope,Scope):
        raise ValueError('Expected current original PTS frame and scope')
    current=MouthFrame(scope,tracklet_id,current_frame,current_image,None,None,
                       'model_provisional',image_origin_xy=image_origin_xy,occluded=occluded)
    _inspect(current)
    if previous.scope != scope or previous.tracklet_id != tracklet_id:
        raise ValueError('Cannot propagate across recording/run/tracklet scopes')
    delta=current_frame.start-previous.frame.start
    if current_frame.index <= previous.frame.index or delta <= 0:
        raise ValueError('Original frame indices and PTS must increase')
    result={'available':False,'reason':None,'recording_id':scope.recording_id,
        'visual_run_id':scope.run_id,'tracklet_id':tracklet_id,
        'previous_original_frame_index':previous.frame.index,'original_frame_index':current_frame.index,
        'previous_presentation_seconds':str(previous.frame.start),'presentation_seconds':str(current_frame.start),
        'proposed_head_box':None,'proposed_mouth_box':None,'affine_original_2x3':None,
        'inlier_count':0,'valid_flow_count':0,'inlier_fraction':None,'median_inlier_residual_pixels':None,
        'scale':None,'rotation_degrees':None,'head_center_displacement_pixels':None,
        'frames_since_localization':frames_since_localization,
        'proposed_roi_provenance':'model_provisional','propagation_method':'nonmouth_lk_ransac_similarity',
        'human_review':False,'visibility_verified':False,'mouth_open_status':'not_inferred',
        'assigned_source_id':None,'automatic_enrollment_enabled':False}
    def unavailable(reason):
        result['reason']=reason
        return result
    if current_frame.index != previous.frame.index+1:
        return unavailable('missing_original_frames')
    if delta > max_gap or current_frame.start > previous.frame.start+previous.frame.duration:
        return unavailable('visual_cadence_gap')
    if frames_since_localization >= max_propagation_steps:
        return unavailable('fresh_localization_required')
    if previous.occluded or not previous.mouth_visible or occluded:
        return unavailable('occluded_or_anchor_mouth_unavailable')
    if first_info is None:
        return unavailable('head_or_mouth_anchor_missing')
    _,_,head,mouth_local=first_info
    if min(head[2]-head[0],head[3]-head[1])<24 or min(mouth_local[2]-mouth_local[0],mouth_local[3]-mouth_local[1])<4:
        return unavailable('anchor_region_too_small')
    # Both image views are placed in ORIGINAL coordinates before the search crop.
    px,py=previous.image_origin_xy; cx,cy=image_origin_xy
    ph,pw=previous.image.shape[:2]; ch,cw=current_image.shape[:2]
    intersection=(max(px,cx),max(py,cy),min(px+pw,cx+cw),min(py+ph,cy+ch))
    if not (intersection[0] <= head[0] < head[2] <= intersection[2]
            and intersection[1] <= head[1] < head[3] <= intersection[3]):
        return unavailable('anchor_head_outside_shared_original_view')
    margin=max_translation_pixels+8
    x1=max(intersection[0],head[0]-margin); y1=max(intersection[1],head[1]-margin)
    x2=min(intersection[2],head[2]+margin); y2=min(intersection[3],head[3]+margin)
    # Crop before BGR->gray conversion so per-track propagation stays local.
    first=np.ascontiguousarray(_gray(previous.image[y1-py:y2-py,x1-px:x2-px]))
    second=np.ascontiguousarray(_gray(current_image[y1-cy:y2-cy,x1-cx:x2-cx]))
    feature_mask=np.zeros(first.shape,np.uint8)
    feature_mask[head[1]-y1:head[3]-y1,head[0]-x1:head[2]-x1]=255
    mouth=previous.mouth_box
    excluded=np.zeros(first.shape,np.uint8)
    excluded[mouth[1]-y1:mouth[3]-y1,mouth[0]-x1:mouth[2]-x1]=1
    excluded=cv2.dilate(excluded,np.ones((15,15),np.uint8))
    feature_mask[excluded.astype(bool)]=0
    points=cv2.goodFeaturesToTrack(first,maxCorners=160,qualityLevel=.01,minDistance=3,
                                    mask=feature_mask,blockSize=3)
    if points is None or len(points)<8:
        return unavailable('insufficient_nonmouth_texture')
    options=dict(winSize=(15,15),maxLevel=2,
                 criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,30,.01))
    moved,status,_=cv2.calcOpticalFlowPyrLK(first,second,points,None,**options)
    if moved is None:
        return unavailable('nonmouth_flow_unavailable')
    returned,back_status,_=cv2.calcOpticalFlowPyrLK(second,first,moved,None,**options)
    if returned is None:
        return unavailable('nonmouth_flow_unavailable')
    original=points[:,0]; target=moved[:,0]
    good=((status[:,0]==1)&(back_status[:,0]==1)&np.isfinite(target).all(axis=1)
          &np.isfinite(returned[:,0]).all(axis=1)
          &(np.linalg.norm(returned[:,0]-original,axis=1)<=1.0)
          &(target[:,0]>=0)&(target[:,0]<first.shape[1])
          &(target[:,1]>=0)&(target[:,1]<first.shape[0]))
    original=original[good]; target=target[good]
    result['valid_flow_count']=len(original)
    if len(original)<8:
        return unavailable('insufficient_consistent_nonmouth_flow')
    transform,inliers=cv2.estimateAffinePartial2D(original,target,method=cv2.RANSAC,
        ransacReprojThreshold=1.0,maxIters=1000,confidence=.99,refineIters=10)
    if transform is None or inliers is None or not np.isfinite(transform).all():
        return unavailable('similarity_transform_unavailable')
    selected=inliers[:,0].astype(bool)
    count=int(selected.sum()); fraction=count/len(original)
    result.update(inlier_count=count,inlier_fraction=fraction)
    if count<8 or fraction<.65:
        return unavailable('head_motion_inconsistent')
    estimated=original@transform[:,:2].T+transform[:,2]
    residual=float(np.median(np.linalg.norm(estimated[selected]-target[selected],axis=1)))
    scale=math.hypot(float(transform[0,0]),float(transform[1,0]))
    rotation=math.degrees(math.atan2(float(transform[1,0]),float(transform[0,0])))
    result.update(scale=scale,rotation_degrees=rotation,median_inlier_residual_pixels=residual)
    if residual>.75:
        return unavailable('head_motion_inconsistent')
    if not 1-max_scale_change<=scale<=1+max_scale_change:
        return unavailable('head_scale_exceeds_budget')
    if abs(rotation)>max_rotation_degrees:
        return unavailable('head_rotation_exceeds_budget')
    # Convert from shared search-crop coordinates into original pixel coordinates.
    original_transform=transform.copy()
    origin=np.array([x1,y1],np.float64)
    original_transform[:,2]+=origin-transform[:,:2]@origin
    center=np.array([(head[0]+head[2])/2,(head[1]+head[3])/2],np.float64)
    center_displacement=float(np.linalg.norm(original_transform[:,:2]@center+original_transform[:,2]-center))
    result['head_center_displacement_pixels']=center_displacement
    if center_displacement>max_translation_pixels:
        return unavailable('head_translation_exceeds_budget')
    proposed_head=_transform_box(head,original_transform)
    proposed_mouth=_transform_box(mouth,original_transform)
    for box in (proposed_head,proposed_mouth):
        if not (cx<=box[0]<box[2]<=cx+cw and cy<=box[1]<box[3]<=cy+ch):
            return unavailable('proposed_region_outside_original_view')
    if not (proposed_head[0]<=proposed_mouth[0]<proposed_mouth[2]<=proposed_head[2]
            and proposed_head[1]<=proposed_mouth[1]<proposed_mouth[3]<=proposed_head[3]):
        return unavailable('proposed_mouth_outside_head')
    result.update(available=True,reason='proposed_regions_require_review',
        proposed_head_box=proposed_head,proposed_mouth_box=proposed_mouth,
        affine_original_2x3=original_transform.tolist(),frames_since_localization=frames_since_localization+1)
    return result
