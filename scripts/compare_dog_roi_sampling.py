"""Compare sparse face localization/flow cost with dense predictions, not truth.

All proposed regions remain unverified; no sound owner or mouth-open label.
"""
import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.audio_visual.contracts import VideoFrame
from backend.audio_visual.mouth_motion import MouthFrame,measure_mouth_motion
from backend.audio_visual.roi_tracking import propagate_mouth_rois
from backend.audio_visual.pilot_signals import pilot_synchrony
from backend.audio_visual.visual_identity import Scope
from scripts.evaluate_audio_visual_events import read_json,write_atomic_new
from scripts.analyze_dog_vocalizer_pilot import read_original_frame
from scripts.prepare_dog_roi_sampling import select_crops


def compare(directory, *, dense_comparator=True):
    import numpy as np
    import cv2
    cv2.setRNGSeed(0)
    prep,prep_hash=read_json(directory/'preparation.json')
    dense,dense_hash=read_json(directory/'analysis-v3.json') if dense_comparator else (None,None)
    selection,_=read_json(directory/'sparse-v1/selection.json')
    if selection.get('stride')!=6:raise ValueError('This comparison requires the frozen6frame policy')
    sparse_manifest,mh=read_json(directory/'sparse-v1/face_batch_00.json')
    sparse,sh=read_json(directory/'sparse-v1/face_predictions_00.json')
    if sparse['manifest_sha256']!=mh or sparse['source_sha256']!=prep['source_sha256']:
        raise ValueError('Sparse model provenance mismatch')
    all_crops=[]
    for path in prep['face_batch_manifests']:
        path=Path(path)
        if path.parent.resolve()!=directory.resolve():raise ValueError('Source crop manifest escapes pilot')
        source_manifest,_=read_json(path);all_crops.extend(source_manifest['crops'])
    selected=select_crops(all_crops,prep['original_first_frame_index'],6)
    if sparse_manifest['crops']!=selected:
        raise ValueError('Sparse crop set differs from the frozen selection policy')
    expected={row['crop_id']:row for row in sparse_manifest['crops']}
    if len(sparse['crops'])!=len(expected):raise ValueError('Missing sparse model outputs')
    seeds={}
    for row in sparse['crops']:
        original=expected[row['crop_id']]
        if any(row[key]!=original[key] for key in ['recording_id','tracklet_id','original_frame_index','pts','time_base','sha256']):
            raise ValueError('Sparse model clock or observation ownership mismatch')
        seeds[row['crop_id']]=row
    rows=prep['frames'];frames={};clocks={}; total_pixel_bytes=0
    if not 1<=len(rows)<=96:raise ValueError('Original frame budget exceeded')
    for row in rows:
        p=Path(row['path'])
        if p.parent.resolve()!=(directory/'frames').resolve():raise ValueError('Original frame path escapes pilot cache')
        image=read_original_frame(p,row['sha256'])
        total_pixel_bytes+=image.nbytes
        if total_pixel_bytes>512*1024*1024:raise ValueError('Total original pixel budget exceeded')
        index=row['original_frame_index'];frames[index]=image
        clocks[index]=VideoFrame(index,row['pts'],Fraction(row['time_base']),Fraction(row['duration']))
    obs={r['crop_id']:r for r in prep['observations']}
    indexed={(r['tracklet_id'],r['original_frame_index']):r['crop_id'] for r in prep['observations']}
    dense_faces={}
    for index in range(len(prep['face_batch_manifests'])) if dense_comparator else ():
        data,_=read_json(directory/f'face-v2/face_predictions_{index:02d}.json')
        dense_faces.update({r['crop_id']:r for r in data['crops']})
    def seed_roi(row,cid):
        if row['status']!='predicted_requires_review' or row['mouth_region_candidate_xyxy'] is None:return None
        ox,oy=obs[cid]['box_xyxy'][:2]
        def project(box):return (math.floor(box[0]+ox),math.floor(box[1]+oy),math.ceil(box[2]+ox),math.ceil(box[3]+oy))
        mouth=project(row['mouth_region_candidate_xyxy']); head=project(row['face_box_xyxy'])
        head=(min(head[0],mouth[0]),min(head[1],mouth[1]),max(head[2],mouth[2]),max(head[3],mouth[3]))
        return head,mouth
    def iou(a,b):
        overlap=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
        union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-overlap
        return overlap/union if union>0 else None
    scope=Scope(prep['recording_id'],prep['run_id']);proposed={};statuses=[];t=time.perf_counter()
    for track in sorted({row['tracklet_id'] for row in obs.values()}):
        previous=None;steps=0
        for frame_row in rows:
            index=frame_row['original_frame_index'];cid=indexed.get((track,index))
            record={'tracklet_id':track,'original_frame_index':index,'crop_id':cid,'available':False}
            roi=None
            if cid in seeds:
                roi=seed_roi(seeds[cid],cid);steps=0;record.update(method='fresh_pretrained_localization',reason='predicted_requires_review' if roi else 'invalid_model_region')
            elif cid and previous is not None:
                result=propagate_mouth_rois(previous,frames[index],clocks[index],scope=scope,tracklet_id=track,
                    frames_since_localization=steps,max_propagation_steps=5)
                record.update(method='nonmouth_optical_flow',flow=result,reason=result['reason'])
                if result['available']:
                    head,mouth=tuple(result['proposed_head_box']),tuple(result['proposed_mouth_box'])
                    body=obs[cid]['box_xyxy']
                    if body[0]<=mouth[0]<mouth[2]<=body[2] and body[1]<=mouth[1]<mouth[3]<=body[3]:
                        roi=(head,mouth);steps=result['frames_since_localization']
                    else:record['reason']='proposed_mouth_left_observed_dog_box'
            else:record.update(method='unavailable',reason='missing_dog_or_previous_region')
            if roi:
                head,mouth=roi
                record.update(available=True,proposed_head_box=head,proposed_mouth_box=mouth)
                proposed[(track,index)]=roi
                previous=MouthFrame(scope,track,clocks[index],frames[index],head,mouth,'model_provisional')
                reference=seed_roi(dense_faces[cid],cid) if cid in dense_faces else None
                record['mouth_roi_iou_with_dense_prediction_not_ground_truth']=iou(mouth,reference[1]) if reference else None
            else:previous=None
            statuses.append(record)
    propagation_wall=time.perf_counter()-t
    measured=[];t=time.perf_counter()
    for track in sorted({r['tracklet_id'] for r in obs.values()}):
        for first,second in zip(rows,rows[1:]):
            a,b=first['original_frame_index'],second['original_frame_index']
            left,right=proposed.get((track,a)),proposed.get((track,b))
            if not left or not right:
                measured.append({'tracklet_id':track,'previous_original_frame_index':a,'original_frame_index':b,'available':False,'reason':'missing_provisional_region'})
                continue
            boxes=[*left,*right]
            head=(min(x[0] for x in boxes),min(x[1] for x in boxes),max(x[2] for x in boxes),max(x[3] for x in boxes))
            previous=MouthFrame(scope,track,clocks[a],frames[a],head,left[1],'model_provisional')
            current=MouthFrame(scope,track,clocks[b],frames[b],head,right[1],'model_provisional')
            measured.append(measure_mouth_motion(previous,current))
    motion_wall=time.perf_counter()-t
    t=time.perf_counter();signals=pilot_synchrony(prep,measured,include_whole_dog=False)
    synchrony_wall=time.perf_counter()-t
    overlaps=[row['mouth_roi_iou_with_dense_prediction_not_ground_truth'] for row in statuses if
              row.get('mouth_roi_iou_with_dense_prediction_not_ground_truth') is not None]
    dense_cost=sum(r['total_wall_seconds'] for r in dense['face_batches']) if dense is not None else None
    sparse_cost=sparse['total_wall_seconds']+propagation_wall
    return {'schema_version':'1.0','source_sha256':prep['source_sha256'],'preparation_sha256':prep_hash,
        'dense_analysis_sha256':dense_hash,'sparse_predictions_sha256':sh,
        'policy':'every6originalframes_plus_first_track_observation; atmost5flowsteps; no correlation-selected parameters',
        'dense_localization_executed':dense_comparator,
        'dense_model_crops':len(obs) if dense_comparator else 0,'observed_dog_crops':len(obs),
        'sparse_model_crops':len(seeds),'localization_sampling_fraction':len(seeds)/len(obs) if obs else None,
        'localization_call_reduction_fraction':1-len(seeds)/len(obs) if dense_comparator and obs else None,
        'dense_localization_wall_seconds':dense_cost,'sparse_localization_and_flow_wall_seconds':sparse_cost,
        'localization_stage_speedup_in_this_run':dense_cost/sparse_cost if dense_cost is not None and dense_cost>0 and sparse_cost>0 else None,
        'sparse_stage_wall_seconds':{'pretrained_batch':sparse['total_wall_seconds'],'roi_propagation':propagation_wall,'motion':motion_wall,'synchrony_controls':synchrony_wall},
        'dense_available_motion_pairs':dense['available_motion_pairs'] if dense is not None else None,'sparse_available_motion_pairs':sum(r['available'] for r in measured),
        'sparse_roi_reason_counts':dict(Counter(row['reason'] for row in statuses)),
        'dense_prediction_comparison':{'executed':dense_comparator,'not_ground_truth':True,'paired_regions':len(overlaps),'mean_mouth_roi_iou':sum(overlaps)/len(overlaps) if overlaps else None},
        'recording_id':prep['recording_id'],'analyzed_audio_stream_index':prep['analyzed_audio_stream_index'],
        'source_video_interval_seconds':[str(clocks[rows[0]['original_frame_index']].start),
            str(clocks[rows[-1]['original_frame_index']].start+clocks[rows[-1]['original_frame_index']].duration)],
        'roi_observations':statuses,'motion_pairs':measured,'synchrony_by_tracklet':signals,
        'whole_dog_control_included':False,'attribution_status':'abstained','assigned_source_tracklet_id':None,
        'mouth_open_status':'not_inferred','trusted_enrollment_enabled':False,
        'limitations':['Dense landmarks are an unverified comparator, not anatomical or vocalizer truth.',
            'Lower cost does not establish equal/better attribution accuracy; occlusion can still fool flow.',
            'One short CPU sequence with different batch startup counts; not sustained GPU/FPS measurement.',
            'Both methods use the same unverified landmark envelope and no human source labels.']}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--pilot',required=True,type=Path)
    parser.add_argument('--sparse-only',action='store_true')
    parser.add_argument('--output',required=True,type=Path);args=parser.parse_args()
    try:write_atomic_new(args.output,compare(args.pilot,dense_comparator=not args.sparse_only))
    except (OSError,ValueError,KeyError,TypeError) as exc:parser.exit(2,f'ROI comparison failed: {exc}\n')


if __name__=='__main__':main()
