"""Bounded, non-serving source-correspondence features from human-verified frames."""
import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.audio_visual.contracts import VideoFrame
from backend.audio_visual.media import inspect_media, decode_audio
from backend.audio_visual.visual_embeddings import FrozenCropEncoder
from scripts.evaluate_zenodo_dog_audio import RangeReader, extract

REVISION = 'a7f0146ff704799d044133e61137836cacc1c233'
OFFSETS = (-7, -5, -3, -1, 1, 3, 5, 7)
DETECTOR_SHA = '6822500a4bf2f503f4c16eb44c7475d7795bfbceb973a7af80d8f00f51ed34c8'


def iou(a, b):
    intersection = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection
    return intersection/union if union > 0 else 0


def source_partition(sources):
    explored = 'i86L3VY3NSg'
    others = sorted(set(sources)-{explored}, key=lambda s: hashlib.sha256(('avatar-active-barker-feasibility-v1:'+s).encode()).hexdigest())
    if len(others) != 8 or explored not in sources:
        raise ValueError('Expected the fixed nine-source feasibility dataset')
    return {s: ('test' if i < 2 else 'validation' if i < 4 else 'train') for i, s in enumerate(others)} | {explored: 'train'}


def descriptor(embeddings, envelope):
    import numpy as np
    x, audio = np.asarray(embeddings, dtype=np.float32), np.asarray(envelope, dtype=np.float32)
    if x.shape != (8, 576) or audio.shape != (8,) or not np.isfinite(x).all() or not np.isfinite(audio).all():
        raise ValueError('Invalid bounded temporal features')
    delta = np.diff(x, axis=0)
    a = np.diff(np.log(np.maximum(audio, 1e-6)))
    centered = delta-delta.mean(axis=0)
    conditioned = np.mean(centered*(a-a.mean())[:, None], axis=0)/(delta.std(axis=0)*a.std()+1e-5)
    return np.concatenate((x.mean(axis=0), x.std(axis=0), np.abs(delta).mean(axis=0), np.clip(conditioned, -1, 1))).astype(np.float32)


def prepare(args):
    import cv2
    import numpy as np
    import torch
    from PIL import Image
    from ultralytics import YOLO
    if args.output.exists():
        raise ValueError('Output directory must be new')
    started = time.perf_counter()
    survey_path = args.root/'dog-source-survey-v2.json'
    survey = json.loads(survey_path.read_text())
    if not survey['complete'] or survey['revision'] != REVISION:
        raise ValueError('Expected complete pinned survey')
    clips = sorted(r['clip'] for r in survey['clips'] if r['bark_multientity_frames'])
    partition = source_partition({c.rsplit('_', 1)[0] for c in clips})
    directory = json.loads(args.video_directory.read_text())
    entries = {r['name']:r for r in directory}
    needed = [entries['video/'+c+'.mp4'] for c in clips]
    if sum(r['compressed'] for r in needed) > 10_000_000:
        raise ValueError('Video subset exceeds declared10MB compressed budget')
    reader = RangeReader(f'https://huggingface.co/datasets/mipal/AVATAR/resolve/{REVISION}/video.zip',3785157586,cap=12_000_000)
    acquisitions=[]
    for clip in clips:
        entry=entries['video/'+clip+'.mp4'];path=args.root/'videos'/(clip+'.mp4')
        digest=extract(reader,'video/'+clip+'.mp4',{**entry,'flags':0},path)
        acquisitions.append({'clip':clip,'sha256':digest,'member':entry})
    weights=ROOT/'backend/assets/dog-openimages-aug-best.pt'
    if hashlib.sha256(weights.read_bytes()).hexdigest()!=DETECTOR_SHA:
        raise ValueError('Unreviewed detector')
    torch.set_num_threads(2)
    detector=YOLO(weights)
    config=json.loads((ROOT/'configs/audio_visual.m2.visual_encoder.json').read_text())
    encoder=FrozenCropEncoder(config)
    samples=[];features=[];frames_report=[];excluded=[]
    args.output.mkdir(parents=True)
    for clip in clips:
        path=args.root/'videos'/(clip+'.mp4');meta=inspect_media(path)
        if meta['source_sha256'] != next(a['sha256'] for a in acquisitions if a['clip']==clip):
            raise ValueError('Source changed after acquisition verification')
        clocks=[VideoFrame(**r) for r in meta['video_pts']]
        if not 1<=len(clocks)<=320 or meta['audio'] is None or meta['audio']['clock_status']!='available':
            raise ValueError('Unsupported source clocks')
        audio=decode_audio(path,meta,model_rate=16000,max_pcm_bytes=16*1024*1024)
        original=np.frombuffer(audio['original_pcm'],dtype='<f4').reshape(-1,meta['audio']['channels'])
        origin=meta['audio']['decoded_start_pts']*Fraction(meta['audio']['time_base'])
        rate=meta['audio']['sample_rate']
        cap=cv2.VideoCapture(str(path));images=[]
        while True:
            ok,im=cap.read()
            if not ok:break
            if len(images)>=320 or im.shape[0]*im.shape[1]>1280*720:raise ValueError('Frame decode exceeds bounds')
            images.append(im)
        cap.release()
        if len(images)!=len(clocks):raise ValueError('Native decode/frame table mismatch')
        annotations=[r for r in survey['frames'] if r['clip']==clip and any(a['task']=='Multi-Entity' and a['audio_visual_category']=='Bark' for a in r['annotations'])]
        for row in annotations:
            f=row['frame_number'];indices=[f+offset for offset in OFFSETS]
            if min(indices)<0 or max(indices)>=len(images):
                excluded.append({'clip':clip,'frame':f,'reason':'incomplete_context'});continue
            raw_path=args.root/'survey-annotations'/row['member'];raw=raw_path.read_bytes()
            if hashlib.sha256(raw).hexdigest()!=row['sha256']:raise ValueError('Annotation changed')
            gt=json.loads(raw);height,width=images[f].shape[:2]
            if (gt['original_width'],gt['original_height'])!=(width,height):raise ValueError('Annotation coordinate mismatch')
            truth=[]
            for a in row['annotations']:
                if a['audio_visual_category']=='Bark':
                    x,y,w,h=a['bbox'];truth.append([x,y,x+w,y+h])
            if len(truth)!=1:raise ValueError('Feasibility condition requires one reference source')
            result=detector.predict(images[f],imgsz=960,conf=.25,device='cpu',verbose=False)[0]
            boxes=[r[:4].tolist() for r in result.boxes.data.cpu().numpy()]
            if len(boxes)>32:raise ValueError('Too many candidate boxes')
            frame_record={'clip':clip,'source_id':clip.rsplit('_',1)[0],'split':partition[clip.rsplit('_',1)[0]],
                'frame_index':f,'pts':clocks[f].pts,'time_base':str(clocks[f].time_base),
                'annotation_sha256':row['sha256'],'reference_boxes':truth,'candidate_boxes':boxes,
                'sample_indices':[],'unavailable_candidates':[]}
            amplitudes=[]
            for index in indices:
                t=clocks[index].start-origin
                a=max(0,math.floor(t*rate)-rate//100);b=min(len(original),math.ceil(t*rate)+rate//100)
                if a>=b:raise ValueError('Audio support unavailable')
                amplitudes.append(float(np.sqrt(np.mean(original[a:b].astype(np.float64)**2))))
            for candidate,box in enumerate(boxes):
                overlap=max(iou(box,b) for b in truth)
                label=1 if overlap>=.5 else 0 if overlap<=.05 else None
                # Never use GT overlap to remove a test-time candidate. Ambiguous
                # correspondence labels remain None; only training ignores them.
                if any(j!=candidate and iou(box,other)>.3 for j,other in enumerate(boxes)):
                    frame_record['unavailable_candidates'].append({'index':candidate,'reason':'overlapping_candidate_boxes'})
                    continue
                x1,y1,x2,y2=box;pad=.1*max(x2-x1,y2-y1)
                left,top=max(0,math.floor(x1-pad)),max(0,math.floor(y1-pad))
                right,bottom=min(width,math.ceil(x2+pad)),min(height,math.ceil(y2+pad))
                if min(right-left,bottom-top)<16:
                    frame_record['unavailable_candidates'].append({'index':candidate,'reason':'tiny_crop'})
                    continue
                crops=[Image.fromarray(cv2.cvtColor(images[i][top:bottom,left:right],cv2.COLOR_BGR2RGB)) for i in indices]
                embeddings=encoder.encode(crops)
                vector=descriptor([e.values for e in embeddings],amplitudes)
                sample={'clip':clip,'source_id':frame_record['source_id'],'split':frame_record['split'],
                    'frame_index':f,'candidate_index':candidate,'box_xyxy':box,'reference_iou':overlap,
                    'reference_correspondence_label':label,'original_frame_indices':indices,
                    'original_pts':[clocks[i].pts for i in indices],'time_base':str(clocks[f].time_base),
                    'crop_pixel_sha256':[e.pixel_sha256 for e in embeddings],
                    'annotation_sha256':row['sha256'],'source_sha256':meta['source_sha256']}
                frame_record['sample_indices'].append(len(samples));samples.append(sample);features.append(vector)
            frames_report.append(frame_record)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=meta['source_sha256']:
            raise ValueError('Source changed during feature extraction')
        print('Prepared',clip,'candidate samples',len(samples),flush=True)
    if not features:raise ValueError('No usable reference correspondences')
    with (args.output/'features.npz').open('xb') as handle:np.savez_compressed(handle,features=np.stack(features))
    report={'purpose':'nondeployed_source_correspondence_feasibility','dataset_revision':REVISION,
        'source_partition':partition,'samples':samples,'reference_frames':frames_report,'excluded_frames':excluded,
        'acquisitions':acquisitions,'network_bytes_this_run':reader.used,'encoder_version':encoder.encoder_version,
        'detector_sha256':DETECTOR_SHA,'descriptor_dimensions':len(features[0]),'offsets':OFFSETS,
        'feature_sha256':hashlib.sha256((args.output/'features.npz').read_bytes()).hexdigest(),
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'protocol_sha256':hashlib.sha256((ROOT/'docs/audio_visual_model_review/ACTIVE_BARKER_PILOT_PROTOCOL.md').read_bytes()).hexdigest(),
        'physical_av_alignment_verified':False,'source_assignments_enabled':False,
        'label_scope':'Correspondence to human-verified Multi-Entity Bark box; unselected candidates are not independently verified silent dogs.',
        'wall_seconds':time.perf_counter()-started}
    (args.output/'features.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Feature preparation complete',len(samples),'samples',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--video-directory',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    prepare(args)
