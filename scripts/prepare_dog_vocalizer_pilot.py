"""Bounded offline dog pilot: explicit audio stream, real detector and OC-SORT.

Select a short sequence using pretrained bark evidence; generate original-pixel
crops for isolated face inference. No sound ownership, labels or serving changes.
"""
import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import platform
import resource
import re
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.audio_visual.baselines import Baseline
from backend.audio_visual.contracts import integer
from backend.audio_visual.dog_bark import dog_bark_hierarchy
from backend.audio_visual.media import MEDIA_FORMATS, run_tool
from scripts.evaluate_audio_visual_events import read_json, write_atomic_new

DETECTOR_HASH = '6822500a4bf2f503f4c16eb44c7475d7795bfbceb973a7af80d8f00f51ed34c8'


def make_visual_run_id(source_sha256, first_frame, end_frame, tracking_config):
    """Content-scoped tracker namespace; never merge different clips/configs by ID."""
    if not isinstance(source_sha256,str) or not re.fullmatch('[0-9a-f]{64}',source_sha256):
        raise ValueError('Expected original source hash for visual run')
    integer(first_frame,'first original tracked frame');integer(end_frame,'last original tracked frame',1)
    if first_frame>=end_frame or not isinstance(tracking_config,dict) or not tracking_config:
        raise ValueError('Expected positive original frame interval and tracker config')
    payload={'schema_version':'dog_pilot_visual_scope_v2','source_sha256':source_sha256,
        'original_first_frame':first_frame,'original_end_frame_exclusive':end_frame,
        'tracking_config':tracking_config}
    encoded=json.dumps(payload,sort_keys=True,allow_nan=False).encode()
    return 'dogpilot_'+hashlib.sha256(encoded).hexdigest()[:24]


DETECTOR_IMAGE_SIZES=(640,960,1280)


def detector_resolution(value):
    if type(value) is not int or value not in DETECTOR_IMAGE_SIZES:
        raise ValueError('Detector image size must be640,960or1280')
    return value


def add_detector_resolution_argument(parser):
    parser.add_argument('--detector-imgsz',type=int,choices=DETECTOR_IMAGE_SIZES,default=640,
                        help='Offline detector input size; existing default640 retained')


def prepare(args):
    imgsz=detector_resolution(args.detector_imgsz)
    import cv2
    import numpy as np
    import torch
    from ultralytics import YOLO
    import ultralytics
    from backend.temporal_tracking import TemporalDogTracker
    if not 1 <= args.seconds <= 20 or not 16 <= args.frames <= 96:
        raise ValueError('Pilot requires1..20 seconds audio and16..96 adjacent frames')
    if args.output.exists(): raise ValueError('Pilot output must be a new directory')
    if (not args.weights.is_file() or args.weights.stat().st_size != 18938522
            or hashlib.sha256(args.weights.read_bytes()).hexdigest() != DETECTOR_HASH):
        raise ValueError('Expected the existing reviewed trained dog detector')
    if not args.source.is_file() or args.source.stat().st_size > 512*1024*1024:
        raise ValueError('Expected bounded local source video')
    source_stat=args.source.stat()
    started=time.perf_counter(); source_hash=hashlib.sha256(args.source.read_bytes()).hexdigest()
    recording_id='rec_'+source_hash[:24]
    common=['-v','error','-protocol_whitelist','file,pipe','-format_whitelist',MEDIA_FORMATS]
    t=time.perf_counter()
    streams=json.loads(run_tool(['ffprobe',*common,'-show_streams','-of','json',str(args.source)],max_bytes=1024*1024))['streams']
    selected=[row for row in streams if row['index']==args.audio_stream_index and row['codec_type']=='audio']
    videos=[row for row in streams if row['codec_type']=='video']
    if len(selected)!=1 or not videos: raise ValueError('Explicit audio/video stream selection unavailable')
    audio=selected[0]; video=videos[0]; rate=int(audio['sample_rate']); channels=int(audio['channels'])
    if audio.get('start_time') is None or video.get('start_pts') is None:
        raise ValueError('Pilot requires explicit original stream origins')
    if (rate > 192000 or channels > 8 or int(video['width'])>4096 or int(video['height'])>4096):
        raise ValueError('Source exceeds pilot decode limits')
    frames=json.loads(run_tool(['ffprobe',*common,'-read_intervals',f'0%+{args.seconds}',
        '-select_streams',str(video['index']),'-show_frames','-show_entries',
        'frame=best_effort_timestamp,pkt_duration','-of','json',str(args.source)],max_bytes=4*1024*1024))['frames']
    base=Fraction(video['time_base']); pts=[int(row['best_effort_timestamp']) for row in frames]
    if not pts or pts[0] != int(video.get('start_pts',0)) or any(b<=a for a,b in zip(pts,pts[1:])):
        raise ValueError('Cannot reconcile original video presentation ordering')
    probe_wall=time.perf_counter()-t
    ffbase=['ffmpeg',*common,'-nostdin','-i',str(args.source),'-map',f'0:{args.audio_stream_index}',
        '-t',str(args.seconds),'-vn']
    t=time.perf_counter()
    original=run_tool([*ffbase,'-f','f32le','-acodec','pcm_f32le','-'],
        max_bytes=args.seconds*rate*channels*4+4096,reject_stderr=True)
    model_pcm=run_tool([*ffbase,'-ac','1','-ar','32000','-f','f32le','-acodec','pcm_f32le','-'],
        max_bytes=args.seconds*32000*4+4096,reject_stderr=True)
    if len(original)%(channels*4) or not len(original) or len(model_pcm)%4: raise ValueError('Invalid PCM count')
    samples=np.frombuffer(original,dtype='<f4').reshape(-1,channels)
    if not np.isfinite(samples).all(): raise ValueError('Nonfinite decoded PCM')
    audio_decode_wall=time.perf_counter()-t
    config,_=read_json(args.audio_config)
    if config['model']!='panns' or config['model_rate']!=32000: raise ValueError('Pilot uses existing local PANN Cnn6 config')
    t=time.perf_counter(); classifier=Baseline(config); audio_load_wall=time.perf_counter()-t
    t=time.perf_counter(); windows=classifier.score(model_pcm); audio_inference_wall=time.perf_counter()-t
    hierarchy=[dog_bark_hierarchy(row['scores'],classifier.classes) for row in windows]
    if not hierarchy: raise ValueError('No audio score windows')
    peak=max(range(len(windows)),key=lambda i:(hierarchy[i]['dog_call_evidence']['bark'],-i))
    target=max(Fraction(0),Fraction(windows[peak]['start_seconds'])-Fraction(1,4))
    first=next((i for i,p in enumerate(pts) if p*base>=target),None)
    if first is None or first+args.frames>=len(pts):
        first=max(0,len(pts)-args.frames-1)
    last=min(first+args.frames,len(pts)-1)
    if last-first<16: raise ValueError('Insufficient adjacent source frames')
    args.output.mkdir(); (args.output/'frames').mkdir(); (args.output/'crops').mkdir()
    torch.set_num_threads(2); torch.manual_seed(0)
    t=time.perf_counter(); detector=YOLO(str(args.weights)); detector_load_wall=time.perf_counter()-t
    if detector.task!='detect': raise ValueError('Existing model must be detector')
    dog_classes=[int(i) for i,name in detector.names.items() if name.lower()=='dog']
    if not dog_classes: raise ValueError('No dog detector class')
    tracking_config={'detector_sha256':DETECTOR_HASH,'detector_imgsz':imgsz,'detector_confidence':.25,
        'tracker':'ocsort','high_conf':.5,'new_conf':.6,'low_conf':.25,'min_hits':3,'buffer_seconds':15,
        'source_video_stream_index':video['index'],'original_time_base':str(base),
        'average_frame_rate':video['avg_frame_rate'],'ultralytics_version':ultralytics.__version__,
        'torch_version':torch.__version__,'opencv_version':cv2.__version__,'cpu_threads':2,'seed':0,
        'tracker_adapter_sha256':hashlib.sha256((Path(__file__).resolve().parents[1]/'backend/temporal_tracking.py').read_bytes()).hexdigest(),
        'tracking_helpers_sha256':hashlib.sha256((Path(__file__).resolve().parents[1]/'backend/tracking.py').read_bytes()).hexdigest()}
    run_id=make_visual_run_id(source_hash,first,last,tracking_config)
    tracker=TemporalDogTracker(float(Fraction(video['avg_frame_rate'])),algorithm='ocsort')
    capture=cv2.VideoCapture(str(args.source))
    observations=[]; frame_rows=[]; crops=[]; detector_wall=tracker_wall=decode_wall=0.0; index=0
    try:
        while index<last:
            t=time.perf_counter(); ok,frame=capture.read(); decode_wall+=time.perf_counter()-t
            if not ok: raise ValueError('Video decode lost original frame')
            if frame.shape[:2]!=(int(video['height']),int(video['width'])): raise ValueError('Video dimensions changed')
            if index>=first:
                t=time.perf_counter()
                prediction=detector.predict(frame,imgsz=imgsz,conf=.25,classes=dog_classes,device='cpu',verbose=False)[0]
                detector_wall+=time.perf_counter()-t
                detections=[{'box':row[:4].tolist(),'confidence':float(row[4])} for row in prediction.boxes.data.cpu().numpy()]
                t=time.perf_counter(); tracked=tracker.update(detections,index-first,frame); tracker_wall+=time.perf_counter()-t
                frame_path=args.output/'frames'/f'frame_{index:06d}.npy'; np.save(frame_path,frame,allow_pickle=False)
                frame_rows.append({'original_frame_index':index,'pts':pts[index],'time_base':str(base),
                    'duration':str((pts[index+1]-pts[index])*base),'path':str(frame_path.resolve()),
                    'sha256':hashlib.sha256(frame_path.read_bytes()).hexdigest(),'raw_detections':len(detections),'tracked_observations':len(tracked)})
                for ordinal,item in enumerate(tracked):
                    x1,y1,x2,y2=item['box']; box=[max(0,math.floor(x1)),max(0,math.floor(y1)),
                        min(frame.shape[1],math.ceil(x2)),min(frame.shape[0],math.ceil(y2))]
                    if box[2]<=box[0] or box[3]<=box[1]: raise ValueError('Invalid observed dog crop')
                    if max(box[2]-box[0],box[3]-box[1])>1024: raise ValueError('Dog crop exceeds batch contract; do not resize original pixels')
                    cid=f'crop_{index:06d}_{ordinal:02d}'; path=args.output/'crops'/f'{cid}.npy'
                    np.save(path,cv2.cvtColor(frame[box[1]:box[3],box[0]:box[2]],cv2.COLOR_BGR2RGB),allow_pickle=False)
                    entry={'crop_id':cid,'recording_id':recording_id,'tracklet_id':f'ocsort_{item["track_id"]}',
                        'original_frame_index':index,'pts':pts[index],'time_base':str(base),
                        'path':str(path.resolve()),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
                    crops.append(entry); observations.append({'crop_id':cid,'original_frame_index':index,
                        'tracklet_id':entry['tracklet_id'],'box_xyxy':box,'detector_score':item['confidence'],
                        'confirmed_track':tracker.active[item['track_id']].confirmed})
                    if len(crops)>256: raise ValueError('Pilot crop budget exceeded')
            index+=1
    finally: capture.release()
    manifests=[]
    for start in range(0,len(crops),128):
        path=args.output/f'face_batch_{start//128:02d}.json'
        write_atomic_new(path,{'schema_version':'1.0','purpose':'noncommercial_research','crops':crops[start:start+128]}); manifests.append(str(path.resolve()))
    # Original-rate nonoverlapping20ms RMS supports; all support indices are original audio samples.
    hop=max(1,rate//50); envelope=[]
    for start in range(0,len(samples),hop):
        end=min(len(samples),start+hop)
        envelope.append({'start_sample':start,'end_sample':end,
            'rms':float(np.sqrt(np.mean(samples[start:end].astype(np.float64)**2)))})
    report={'schema_version':'1.0','recording_id':recording_id,'run_id':run_id,'visual_scope_policy':'content_bound_source_interval_and_tracking_config',
        'tracking_config':tracking_config,
        'source_sha256':source_hash,'source_size_bytes':args.source.stat().st_size,
        'selection_policy':'first audio-peak bark window in predefined first segment, minus250ms; consecutive original frames; no source labels',
        'analyzed_audio_stream_index':args.audio_stream_index,'available_audio_stream_indices':[r['index'] for r in streams if r['codec_type']=='audio'],
        'audio':{'sample_rate':rate,'channels':channels,'decoded_excerpt_sample_frames':len(samples),
            'excerpt_start_original_sample':0,'stream_start_seconds':audio.get('start_time'),
            'audio_offset_status':'container_clock_only_not_physically_measured','model_rate':32000,
            'model_sample_frames':len(model_pcm)//4,'original_pcm_sha256':hashlib.sha256(original).hexdigest(),
            'model_pcm_sha256':hashlib.sha256(model_pcm).hexdigest(),'envelope_kind':'20ms_original_rate_multichannel_RMS','envelope':envelope},
        'selected_audio_peak_window_index':peak,'audio_model_config':config,
        'audio_windows':[{'start_seconds':row['start_seconds'],'end_seconds':row['end_seconds'],'hierarchy':h} for row,h in zip(windows,hierarchy)],
        'original_first_frame_index':first,'original_end_frame_index_exclusive':last,
        'frames':frame_rows,'observations':observations,'face_batch_manifests':manifests,
        'detector_sha256':DETECTOR_HASH,'detector_imgsz':imgsz,'tracker':'existing_OCSORT_reset_at_excerpt_start_no_cross_video_identity',
        'hardware':{'machine':platform.machine(),'torch':torch.__version__,'cuda_used':False,'cpu_threads':2},
        'wall_seconds':{'probe':probe_wall,'audio_decode':audio_decode_wall,'audio_load':audio_load_wall,
            'audio_inference':audio_inference_wall,'detector_load':detector_load_wall,'video_decode_including_skipped_prefix':decode_wall,
            'detector_inference':detector_wall,'tracking':tracker_wall,'preparation_total':time.perf_counter()-started},
        'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'assigned_source_tracklet_id':None,'trusted_enrollment_enabled':False,
        'limitations':['No source/landmark annotations or held-out accuracy evaluation.',
            'Container timestamps are not proof of physical audio/video alignment.',
            'Detector/tracker/landmarks are predictions, never source labels.',
            'CPU-only offline experiment; live worker and mobile unchanged.']}
    final_stat=args.source.stat()
    if (source_stat.st_ino,source_stat.st_size,source_stat.st_mtime_ns)!=(final_stat.st_ino,final_stat.st_size,final_stat.st_mtime_ns):
        raise ValueError('Source changed during pilot preparation')
    write_atomic_new(args.output/'preparation.json',report)
    print(json.dumps({'frames':len(frame_rows),'dog_crops':len(crops),'batches':len(manifests),'wall_seconds':report['wall_seconds']}))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',required=True,type=Path); parser.add_argument('--weights',required=True,type=Path)
    parser.add_argument('--audio-config',required=True,type=Path); parser.add_argument('--audio-stream-index',required=True,type=int)
    parser.add_argument('--output',required=True,type=Path); parser.add_argument('--seconds',type=int,default=10)
    parser.add_argument('--frames',type=int,default=48)
    add_detector_resolution_argument(parser)
    args=parser.parse_args()
    try:prepare(args)
    except (ValueError,OSError,KeyError,RuntimeError) as exc:parser.exit(2,f'Pilot preparation failed: {exc}\n')


if __name__=='__main__':main()
