"""Measure provisional mouth ROI motion and audio controls; always abstain.

Consumes hash-bound original frames/crops from prepare_dog_vocalizer_pilot and
isolated dog-face batch results. No hand labels or anatomical aperture invented.
"""
import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import io
import json
import math
from pathlib import Path
import resource
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.audio_visual.contracts import VideoFrame
from backend.audio_visual.mouth_motion import MouthFrame, measure_mouth_motion
from backend.audio_visual.pilot_signals import pilot_synchrony
from backend.audio_visual.visual_identity import Scope
from scripts.evaluate_audio_visual_events import read_json,write_atomic_new


def read_original_frame(path, expected_hash):
    """Validate numeric-array header and exact payload before allocation."""
    import numpy as np
    path=Path(path)
    if path.suffix!='.npy' or not path.is_file() or path.stat().st_size>64*1024*1024:
        raise ValueError('Original frame cache exceeds file budget')
    with path.open('rb') as handle:raw=handle.read(64*1024*1024+1)
    if len(raw)>64*1024*1024 or hashlib.sha256(raw).hexdigest()!=expected_hash:
        raise ValueError('Original frame cache provenance mismatch')
    handle=io.BytesIO(raw);version=np.lib.format.read_magic(handle)
    if version==(1,0):shape,fortran,dtype=np.lib.format.read_array_header_1_0(handle)
    elif version==(2,0):shape,fortran,dtype=np.lib.format.read_array_header_2_0(handle)
    else:raise ValueError('Unsupported original numeric frame format')
    if (dtype!=np.dtype('uint8') or fortran or len(shape)!=3 or shape[2]!=3
            or not all(1<=n<=4096 for n in shape[:2])
            or len(raw)-handle.tell()!=math.prod(shape)):
        raise ValueError('Invalid original pixel array header/payload')
    return np.load(io.BytesIO(raw),allow_pickle=False)


def analyze(directory, face_directory=None):
    import numpy as np
    import cv2
    face_directory = directory if face_directory is None else face_directory
    started=time.perf_counter(); prep,prep_hash=read_json(directory/'preparation.json')
    if prep.get('assigned_source_tracklet_id') is not None or prep.get('trusted_enrollment_enabled') is not False:
        raise ValueError('Pilot must retain unknown source/no enrollment')
    rows=prep['frames']
    if not rows or len(rows)>96: raise ValueError('Original frame budget exceeded')
    registry={r['original_frame_index']:r for r in rows}
    pixels={}; total_pixel_bytes=0
    for row in rows:
        path=Path(row['path'])
        if path.parent.resolve()!=(directory/'frames').resolve():
            raise ValueError('Original frame path escapes pilot cache')
        frame=read_original_frame(path,row['sha256'])
        total_pixel_bytes+=frame.nbytes
        if total_pixel_bytes>512*1024*1024:raise ValueError('Total original pixel budget exceeded')
        pixels[row['original_frame_index']]=frame
    observations={row['crop_id']:row for row in prep['observations']}
    face_rows={}; face_reports=[]
    for index,manifest_path in enumerate(prep['face_batch_manifests']):
        manifest,mh=read_json(Path(manifest_path)); report,rh=read_json(face_directory/f'face_predictions_{index:02d}.json')
        if report['manifest_sha256']!=mh: raise ValueError('Face output uses another manifest')
        expected={row['crop_id']:row for row in manifest['crops']}
        if len(report['crops'])!=len(expected): raise ValueError('Face output lost observations')
        for face in report['crops']:
            cid=face['crop_id']; obs=observations[cid]; source=expected[cid]
            if cid in face_rows or face['sha256']!=source['sha256'] or any(face[k]!=source[k] for k in
                ['recording_id','tracklet_id','original_frame_index','pts','time_base']):
                raise ValueError('Face prediction identity/clock/hash mismatch')
            if obs['tracklet_id']!=face['tracklet_id'] or obs['original_frame_index']!=face['original_frame_index']:
                raise ValueError('Track/frame observation ownership mismatch')
            frame = registry[face['original_frame_index']]
            if face['pts'] != frame['pts'] or face['time_base'] != frame['time_base']:
                raise ValueError('Face output uses a different original frame clock')
            face_rows[cid]=face
        face_reports.append({'sha256':rh,'worker_startup_and_allocation_seconds':report['worker_startup_and_allocation_seconds'],
            'model_runtime':report['model_runtime'],'total_wall_seconds':report['total_wall_seconds'],
            'predicted':sum(r['status']=='predicted_requires_review' for r in report['crops']),
            'unavailable':sum(r['status']=='unavailable' for r in report['crops'])})
    if set(face_rows)!=set(observations): raise ValueError('Face inputs do not cover observed dogs')
    indexed={}
    for cid,obs in observations.items():
        key=(obs['tracklet_id'],obs['original_frame_index'])
        if key in indexed: raise ValueError('Multiple dog observations claim one track/frame')
        indexed[key]=cid
    gray_pixels={index:cv2.cvtColor(image,cv2.COLOR_BGR2GRAY) for index,image in pixels.items()}
    scope=Scope(prep['recording_id'],prep['run_id']); track_ids=sorted({key[0] for key in indexed})
    times={i:VideoFrame(i,row['pts'],Fraction(row['time_base']),Fraction(row['duration'])) for i,row in registry.items()}
    height,width=next(iter(pixels.values())).shape[:2]
    def rois(cid):
        obs=observations[cid]; face=face_rows[cid]
        if face['status']!='predicted_requires_review' or face['mouth_region_candidate_xyxy'] is None:return None
        ox,oy=obs['box_xyxy'][:2]
        def original(box):
            a,b,c,d=box
            return [max(0,math.floor(a+ox)),max(0,math.floor(b+oy)),min(width,math.ceil(c+ox)),min(height,math.ceil(d+oy))]
        return original(face['face_box_xyxy']),original(face['mouth_region_candidate_xyxy'])
    measurements=[]; t=time.perf_counter()
    for track_id in track_ids:
        for before,after in zip(rows,rows[1:]):
            previous_id,current_id=before['original_frame_index'],after['original_frame_index']
            first_cid=indexed.get((track_id,previous_id)); next_cid=indexed.get((track_id,current_id))
            a=rois(first_cid) if first_cid else None; b=rois(next_cid) if next_cid else None
            base={'tracklet_id':track_id,'previous_original_frame_index':previous_id,'original_frame_index':current_id,
                  'available':False,'reason':'dog_or_provisional_mouth_not_observed',
                  'local_motion':None,'global_motion':None,'compensated_motion':None,'compensated_global_motion':None}
            if a and b:
                boxes=[a[0],a[1],b[0],b[1]]
                head=(min(x[0] for x in boxes),min(x[1] for x in boxes),max(x[2] for x in boxes),max(x[3] for x in boxes))
                # This is a provisional prediction-only condition, NOT verified mouth visibility.
                left=MouthFrame(scope,track_id,times[previous_id],gray_pixels[previous_id],head,tuple(a[1]),'model_provisional')
                right=MouthFrame(scope,track_id,times[current_id],gray_pixels[current_id],head,tuple(b[1]),'model_provisional')
                base=measure_mouth_motion(left,right)
            base.update(whole_dog_motion=None,whole_dog_motion_available=False,whole_dog_overlap_pixels=0)
            if first_cid and next_cid:
                first_box=observations[first_cid]['box_xyxy'];second_box=observations[next_cid]['box_xyxy']
                x1,y1=max(first_box[0],second_box[0]),max(first_box[1],second_box[1])
                x2,y2=min(first_box[2],second_box[2]),min(first_box[3],second_box[3])
                if x2>x1 and y2>y1 and (x2-x1)*(y2-y1)>=64:
                    first_image=gray_pixels[previous_id][y1:y2,x1:x2].astype(np.float32)
                    second_image=gray_pixels[current_id][y1:y2,x1:x2].astype(np.float32)
                    base.update(whole_dog_motion=float(np.abs(first_image-second_image).mean()/255),
                        whole_dog_motion_available=True,whole_dog_overlap_pixels=(x2-x1)*(y2-y1))
            measurements.append({**base,'visibility_status':'unverified_model_prediction_only',
                'anatomical_mouth_mapping_verified':False,'usable_as_trusted_attribution_evidence':False})
    motion_wall=time.perf_counter()-t
    audio=prep['audio']
    start=times[rows[0]['original_frame_index']].start
    final=times[rows[-1]['original_frame_index']];end=final.start+final.duration
    t=time.perf_counter();features=pilot_synchrony(prep,measurements,include_whole_dog=True)
    synchrony_wall=time.perf_counter()-t
    total=prep['wall_seconds']['preparation_total']+sum(r['total_wall_seconds'] for r in face_reports)+time.perf_counter()-started
    duration=float(end-start)
    return {'schema_version':'1.0','purpose':'unlabeled_offline_dog_mouth_audio_feasibility',
        'source_sha256':prep['source_sha256'],'preparation_sha256':prep_hash,'recording_id':prep['recording_id'],
        'analyzed_audio_stream_index':prep['analyzed_audio_stream_index'],'source_video_interval_seconds':[str(start),str(end)],
        'original_frame_count':len(rows),'observed_dog_crops':len(observations),'temporary_tracklets':len(track_ids),
        'face_batches':face_reports,'motion_pairs':measurements,
        'motion_reason_counts':dict(Counter(r['reason'] for r in measurements)),
        'available_motion_pairs':sum(r['available'] for r in measurements),
        'available_whole_dog_motion_pairs':sum(r['whole_dog_motion_available'] for r in measurements),
        'synchrony_by_tracklet':features,
        'wall_seconds':{'preparation':prep['wall_seconds'],'face_batches':sum(r['total_wall_seconds'] for r in face_reports),
            'motion':motion_wall,'synchrony_controls':synchrony_wall,'analysis_total':time.perf_counter()-started,
            'sum_preparation_face_analysis':total},
        'resource_scope':{'sequence_duration_seconds':duration,'audio_searched_seconds':audio['decoded_excerpt_sample_frames']/audio['sample_rate'],
            'whole_experiment_real_time_factor_vs_sequence':total/duration,
            'warning':'includes searching a longer audio prefix and decode of preceding video frames; not warmed sustained throughput',
            'analysis_peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},
        'attribution_status':'abstained','assigned_source_tracklet_id':None,'trusted_enrollment_enabled':False,
        'mouth_open_status':'not_inferred','attribution_accuracy':None,
        'limitations':['Source/visibility/mouth annotations absent; no attribution or mouth-open accuracy claim.',
            'Provisional landmark envelope and hidden-point predictions may follow head motion or occlusion.',
            'Primary alignment remains unverified; zero-correction features are separate conditional diagnostics.',
            'Pearson correlations and shuffled/shifted/muted controls are not animal identity probabilities.',
            'Multiple possible sources, speech and playback can drive the same audio RMS envelope.',
            'No winning lag, best track or sole visible dog is converted into a sound owner.']}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--pilot',required=True,type=Path)
    parser.add_argument('--face-results',type=Path)
    parser.add_argument('--output',required=True,type=Path);args=parser.parse_args()
    try:write_atomic_new(args.output,analyze(args.pilot,args.face_results))
    except (OSError,ValueError,KeyError,TypeError) as exc:parser.exit(2,f'Pilot analysis failed: {exc}\n')


if __name__=='__main__':main()
