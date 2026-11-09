"""Inspect provisional landmark deformation using existing dense predictions only.

This is not verified mouth aperture/opening, vocalizer recognition or training.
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
from backend.audio_visual.landmark_motion import LandmarkFrame,measure_landmark_motion
from backend.audio_visual.synchrony import AudioEnvelope,MotionSeries,synchrony_features
from backend.audio_visual.visual_identity import Scope
from scripts.analyze_dog_vocalizer_pilot import read_original_frame
from scripts.evaluate_audio_visual_events import read_json,write_atomic_new


def analyze(directory):
    import numpy as np
    started=time.perf_counter();prep,ph=read_json(directory/'preparation.json')
    rows=prep['frames']
    if not 2<=len(rows)<=96:raise ValueError('Expected bounded original sequence')
    first_path=Path(rows[0]['path'])
    if first_path.parent.resolve()!=(directory/'frames').resolve():raise ValueError('Frame path escapes pilot cache')
    first_image=read_original_frame(first_path,rows[0]['sha256']);height,width=first_image.shape[:2]
    clocks={r['original_frame_index']:VideoFrame(r['original_frame_index'],r['pts'],Fraction(r['time_base']),Fraction(r['duration'])) for r in rows}
    obs={r['crop_id']:r for r in prep['observations']};predictions={};hashes=[];model_hash=None
    for index,path in enumerate(prep['face_batch_manifests']):
        path=Path(path)
        if path.parent.resolve()!=directory.resolve():raise ValueError('Crop manifest escapes pilot')
        manifest,mh=read_json(path);report,rh=read_json(directory/f'face-v2/face_predictions_{index:02d}.json')
        if report['manifest_sha256']!=mh:raise ValueError('Face prediction manifest mismatch')
        current_hash=report['model_hashes']['dog_face_landmarks_full.tflite']
        if model_hash is not None and current_hash!=model_hash:raise ValueError('Landmark encoder changed between observations')
        model_hash=current_hash;expected={r['crop_id']:r for r in manifest['crops']}
        if len(expected)!=len(report['crops']):raise ValueError('Landmark output lost observations')
        for prediction in report['crops']:
            cid=prediction['crop_id'];source=expected[cid];original=obs[cid]
            if cid in predictions or any(prediction[k]!=source[k] for k in ['sha256','recording_id','tracklet_id','original_frame_index','pts','time_base']):
                raise ValueError('Landmark crop provenance or ownership mismatch')
            i=prediction['original_frame_index'];frame=clocks[i]
            if prediction['pts']!=frame.pts or Fraction(prediction['time_base'])!=frame.time_base or prediction['tracklet_id']!=original['tracklet_id']:
                raise ValueError('Landmark output uses another original frame clock')
            predictions[cid]=prediction
        hashes.append(rh)
    if set(predictions)!=set(obs):raise ValueError('Incomplete landmark predictions')
    scope=Scope(prep['recording_id'],prep['run_id'])
    indexed={(o['tracklet_id'],o['original_frame_index']):cid for cid,o in obs.items()}
    def observation(track,index):
        cid=indexed.get((track,index));prediction=predictions.get(cid);points=None
        valid=prediction is not None and prediction['status']=='predicted_requires_review'
        if valid:
            x,y=obs[cid]['box_xyxy'][:2]
            points=np.asarray(prediction['landmarks_dog_crop_xy'],dtype=np.float64)+[x,y]
            valid=prediction['outside_normalized_crop_count']==0
        return LandmarkFrame(scope,track,clocks[index],points,width,height,model_hash,
            quality_available=valid,prediction_provenance='model_predicted')
    measurements=[];t=time.perf_counter()
    for track in sorted({r['tracklet_id'] for r in obs.values()}):
        for a,b in zip(rows,rows[1:]):
            measurements.append(measure_landmark_motion(observation(track,a['original_frame_index']),observation(track,b['original_frame_index'])))
    geometry_wall=time.perf_counter()-t
    audio=prep['audio'];features=audio['envelope']
    if audio['stream_start_seconds'] is None:raise ValueError('Original audio stream origin unavailable')
    envelope=AudioEnvelope(prep['recording_id'],audio['sample_rate'],audio['decoded_excerpt_sample_frames'],
        [r['start_sample'] for r in features],[r['end_sample'] for r in features],[r['rms'] for r in features],
        stream_start_seconds=audio['stream_start_seconds'],envelope_kind=audio['envelope_kind'])
    start=clocks[rows[0]['original_frame_index']].start
    final=clocks[rows[-1]['original_frame_index']];end=final.start+final.duration
    controls=[];t=time.perf_counter()
    for track in sorted({r['tracklet_id'] for r in measurements}):
        pairs=[r for r in measurements if r['tracklet_id']==track];indices=[r['original_frame_index'] for r in pairs]
        series=MotionSeries(prep['recording_id'],indices,[clocks[i].pts for i in indices],str(final.time_base),
            [str(clocks[i].duration) for i in indices],[r['region_residual_normalized'] for r in pairs],
            available=[r['available'] for r in pairs],global_motion=[r['nonmouth_residual_normalized'] for r in pairs],
            global_available=[r['available'] for r in pairs],motion_units=pairs[0]['motion_units'],
            region_kind='predicted_landmark_deformation_region_35_45_not_verified_mouth')
        controls.append({'tracklet_id':track,'available_pairs':sum(r['available'] for r in pairs),
            'primary_unverified_alignment':synchrony_features(envelope,series,window_start_seconds=str(start),window_end_seconds=str(end)),
            'container_zero_correction_diagnostic_only':synchrony_features(envelope,series,window_start_seconds=str(start),window_end_seconds=str(end),offset_seconds='0')})
    return {'schema_version':'1.0','purpose':'provisional_landmark_deformation_control_not_aperture',
        'source_sha256':prep['source_sha256'],'preparation_sha256':ph,'face_report_sha256':hashes,'landmark_model_sha256':model_hash,
        'source_video_interval_seconds':[str(start),str(end)],'measurements':measurements,
        'available_pairs':sum(r['available'] for r in measurements),'reason_counts':dict(Counter(r['reason'] for r in measurements)),
        'controls':controls,'wall_seconds':{'geometry':geometry_wall,'controls':time.perf_counter()-t,'total':time.perf_counter()-started},
        'mouth_aperture':None,'mouth_open_status':'not_inferred','assigned_source_tracklet_id':None,'trusted_enrollment_enabled':False,
        'limitations':['All46coordinates are model predictions; hidden landmarks may be estimated, not observed.',
            'Region35..45 is a publisher coarse grouping, not verified upper/lower lip pairs.',
            'Normalized geometric deformation is not pixel MAD or calibrated confidence.',
            'No source labels, attribution accuracy, winning lag/track or sequence-model training.']}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--pilot',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path);args=parser.parse_args()
    try:write_atomic_new(args.output,analyze(args.pilot))
    except (OSError,ValueError,KeyError,TypeError) as exc:parser.exit(2,f'Landmark motion analysis failed: {exc}\n')


if __name__=='__main__':main()
