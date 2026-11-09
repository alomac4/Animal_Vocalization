"""Measure documented-pair predicted2Dlip geometry from bounded dense caches.

No interpolation, visibility inference, physical aperture, bark/source classifier,
threshold tuning or new model training. Native PTS remains per derived source.
"""
import argparse
from collections import Counter
from fractions import Fraction
import hashlib
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.audio_visual.contracts import VideoFrame
from backend.audio_visual.landmark_motion import LandmarkFrame
from backend.audio_visual.lip_geometry import predicted_lip_separation,LANDMARK_MODEL_SHA256,MAPPING_REPORT
from backend.audio_visual.visual_identity import Scope
from backend.audio_visual.synchrony import AudioEnvelope, MotionSeries, synchrony_features
from scripts.analyze_dog_vocalizer_pilot import read_original_frame
from scripts.evaluate_audio_visual_events import read_json,write_atomic_new


def adjacent_changes(previous,current):
    """Changes in predicted normalized separation; no gap interpolation."""
    if any(previous[k]!=current[k] for k in ['recording_id','visual_run_id','tracklet_id','model_sha256','units']):
        raise ValueError('Cannot compare different identity/model/measurement spaces')
    result={'previous_original_frame_index':previous['original_frame_index'],'original_frame_index':current['original_frame_index'],
        'previous_pts':previous['pts'],'pts':current['pts'],'previous_time_base':previous['time_base'],'time_base':current['time_base'],
        'tracklet_id':current['tracklet_id'],'available':False,'reason':None,
        'signed_normalized_separation_change':None,'absolute_normalized_separation_change':None,
        'units':'adjacent_frame_change_in_predicted_2d_lip_distance_over_landmarks_0_34_RMS_radius',
        'mouth_open_status':'not_inferred','assigned_source_id':None}
    for row in (previous,current):
        if row['pts']*Fraction(row['time_base'])!=Fraction(row['presentation_seconds']):
            raise ValueError('Inconsistent native PTS/presentation clock')
    delta=Fraction(current['presentation_seconds'])-Fraction(previous['presentation_seconds'])
    if current['original_frame_index']!=previous['original_frame_index']+1 or not 0<delta<=min(Fraction(1,10),Fraction(previous['duration_seconds'])):
        result['reason']='nonadjacent_frame_or_cadence_gap';return result
    if not previous['available'] or not current['available']:
        result['reason']='missing_or_unavailable_predicted_geometry';return result
    change=current['predicted_lip_separation_normalized']-previous['predicted_lip_separation_normalized']
    result.update(available=True,reason='adjacent_predicted_2d_geometry_change_visibility_unverified',
        signed_normalized_separation_change=change,absolute_normalized_separation_change=abs(change))
    return result


def validate_prediction_identity(prediction,manifest_crop,original_observation,recording_id):
    fields=['sha256','recording_id','tracklet_id','original_frame_index','pts','time_base']
    if any(prediction[k]!=manifest_crop[k] for k in fields):
        raise ValueError('Prediction ownership/provenance mismatch')
    if prediction['recording_id']!=recording_id or manifest_crop['recording_id']!=recording_id:
        raise ValueError('Different recording identity')
    if any(prediction[k]!=original_observation[k] for k in ['crop_id','tracklet_id','original_frame_index']):
        raise ValueError('Prediction differs from original preparation observation')


def analyze(directory):
    import numpy as np
    started=time.perf_counter();prep,prep_hash=read_json(directory/'preparation.json');rows=prep['frames']
    if not 2<=len(rows)<=96 or len(prep['observations'])>256:raise ValueError('Expected bounded pilot cache')
    first_path=Path(rows[0]['path'])
    if first_path.parent.resolve()!=(directory/'frames').resolve():raise ValueError('Frame escapes pilot')
    image=read_original_frame(first_path,rows[0]['sha256']);height,width=image.shape[:2]
    clocks={r['original_frame_index']:VideoFrame(r['original_frame_index'],r['pts'],Fraction(r['time_base']),Fraction(r['duration'])) for r in rows}
    if len(clocks)!=len(rows):raise ValueError('Duplicate original frame')
    frame_rows={r['original_frame_index']:r for r in rows}
    obs={r['crop_id']:r for r in prep['observations']};predictions={};report_hashes=[]
    if len(obs)!=len(prep['observations']):raise ValueError('Duplicate crop ID')
    for index,manifest_path in enumerate(prep['face_batch_manifests']):
        manifest_path=Path(manifest_path)
        if manifest_path.parent.resolve()!=directory.resolve():raise ValueError('Manifest escapes pilot')
        manifest,mh=read_json(manifest_path);report,rh=read_json(directory/f'face-v2/face_predictions_{index:02d}.json')
        if report['manifest_sha256']!=mh or any(r.get('source_sha256') not in (None,prep['source_sha256']) for r in (manifest,report)):
            raise ValueError('Prediction/source/manifest binding mismatch')
        if report['model_hashes']['dog_face_landmarks_full.tflite']!=LANDMARK_MODEL_SHA256:
            raise ValueError('Unreviewed landmark model')
        expected={r['crop_id']:r for r in manifest['crops']}
        if len(expected)!=len(report['crops']):raise ValueError('Prediction count mismatch')
        for prediction in report['crops']:
            cid=prediction['crop_id'];source=expected[cid];original=obs[cid]
            if cid in predictions:raise ValueError('Duplicate prediction')
            validate_prediction_identity(prediction,source,original,prep['recording_id'])
            crop_path=Path(source['path'])
            if crop_path.parent.resolve()!=(directory/'crops').resolve():raise ValueError('Crop escapes pilot')
            crop=read_original_frame(crop_path,source['sha256'])
            row=frame_rows[prediction['original_frame_index']];frame_path=Path(row['path'])
            if frame_path.parent.resolve()!=(directory/'frames').resolve():raise ValueError('Frame escapes pilot')
            original_pixels=read_original_frame(frame_path,row['sha256'])
            x1,y1,x2,y2=original['box_xyxy']
            if not np.array_equal(crop,original_pixels[y1:y2,x1:x2,::-1]):raise ValueError('Crop pixels differ from original frame ROI')
            frame=clocks[prediction['original_frame_index']]
            if prediction['pts']!=frame.pts or Fraction(prediction['time_base'])!=frame.time_base or prediction['tracklet_id']!=original['tracklet_id']:raise ValueError('Prediction clock mismatch')
            if prediction.get('per_point_visibility') is not None:raise ValueError('Unexpected visibility schema requires separate adapter')
            predictions[cid]=prediction
        report_hashes.append(rh)
    if set(obs)!=set(predictions):raise ValueError('Incomplete prediction coverage')
    scope=Scope(prep['recording_id'],prep['run_id']);indexed={(r['tracklet_id'],r['original_frame_index']):cid for cid,r in obs.items()}
    if len(indexed)!=len(obs):raise ValueError('Duplicate track/frame observation')
    measurements=[];changes=[]
    for track in sorted({r['tracklet_id'] for r in obs.values()}):
        prior=None
        for row in rows:
            index=row['original_frame_index'];cid=indexed.get((track,index));p=predictions.get(cid);points=None
            valid=p is not None and p['status']=='predicted_requires_review' and p['outside_normalized_crop_count']==0
            if valid:points=np.asarray(p['landmarks_dog_crop_xy'],dtype=np.float64)+obs[cid]['box_xyxy'][:2]
            observation=LandmarkFrame(scope,track,clocks[index],points,width,height,LANDMARK_MODEL_SHA256,quality_available=valid)
            measured=predicted_lip_separation(observation);measurements.append(measured)
            if prior is not None:changes.append(adjacent_changes(prior,measured))
            prior=measured
    final=clocks[rows[-1]['original_frame_index']]
    audio=prep['audio']
    if audio['stream_start_seconds'] is None:
        raise ValueError('Original audio stream origin unavailable')
    envelope=AudioEnvelope(prep['recording_id'],audio['sample_rate'],audio['decoded_excerpt_sample_frames'],
        [r['start_sample'] for r in audio['envelope']],[r['end_sample'] for r in audio['envelope']],
        [r['rms'] for r in audio['envelope']],stream_start_seconds=audio['stream_start_seconds'],
        envelope_kind=audio['envelope_kind'])
    controls=[]
    for track in sorted({r['tracklet_id'] for r in changes}):
        pairs=[r for r in changes if r['tracklet_id']==track]
        indices=[r['original_frame_index'] for r in pairs]
        series=MotionSeries(prep['recording_id'],indices,[clocks[i].pts for i in indices],str(final.time_base),
            [str(clocks[i].duration) for i in indices],[r['absolute_normalized_separation_change'] for r in pairs],
            available=[r['available'] for r in pairs],motion_units=pairs[0]['units'],
            region_kind='predicted_normalized_2d_lip_separation_change_visibility_unverified')
        kwargs={'window_start_seconds':str(clocks[rows[0]['original_frame_index']].start),
                'window_end_seconds':str(final.start+final.duration)}
        controls.append({'tracklet_id':track,
            'primary_unverified_alignment':synchrony_features(envelope,series,**kwargs),
            'container_zero_correction_diagnostic_only':synchrony_features(envelope,series,offset_seconds='0',**kwargs)})
    root=Path(__file__).resolve().parents[1]
    return {'schema_version':'dog_predicted_lip_geometry_v1','source_sha256':prep['source_sha256'],
        'source_binding_policy':'preparation_to_manifest_to_prediction_hashes_and_exact_original_RGB_crop_pixels',
        'preparation_sha256':prep_hash,'dense_face_report_sha256':report_hashes,'landmark_model_sha256':LANDMARK_MODEL_SHA256,
        'anatomical_schema_review':MAPPING_REPORT,'source_video_interval_seconds':[str(clocks[rows[0]['original_frame_index']].start),str(final.start+final.duration)],
        'original_frame_count':len(rows),'per_frame_geometry':measurements,'adjacent_geometry_changes':changes,
        'available_frame_predictions':sum(r['available'] for r in measurements),'frame_reason_counts':dict(Counter(r['reason'] for r in measurements)),
        'available_adjacent_changes':sum(r['available'] for r in changes),'change_reason_counts':dict(Counter(r['reason'] for r in changes)),
        'absolute_adjacent_change_audio_controls':controls,
        'implementation_sha256':{str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            (Path(__file__).resolve(),root/'backend/audio_visual/lip_geometry.py',root/MAPPING_REPORT)},
        'wall_seconds_cached_analysis_only':time.perf_counter()-started,'mouth_open_status':'not_inferred',
        'assigned_source_tracklet_id':None,'trusted_enrollment_enabled':False,'per_point_visibility':None,
        'limitations':['Model estimates hidden landmarks; per-point visibility is unavailable.',
            'Documented anatomical schema does not verify prediction accuracy or physical aperture.',
            '2D distance/radius normalization does not correct yaw, perspective, ears or fur motion.',
            'Missing frames/quality remain unavailable; no sparse-keyframe interpolation.',
            'Signed/absolute adjacent changes have different units from per-frame separation.',
            'Fixed-lag audio correlation controls are uncalibrated diagnostics, not source or mouth-open decisions.',
            'Analysis runtime excludes all earlier decoding/detection/dense landmark inference.']}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--pilot',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    try:write_atomic_new(args.output,analyze(args.pilot))
    except (OSError,ValueError,KeyError,TypeError) as exc:p.exit(2,f'Predicted lip geometry failed: {exc}\n')


if __name__=='__main__':main()
