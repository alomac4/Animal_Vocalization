"""Opt-in per-upload hypothesis runner. No persistent or trusted acoustic memory."""
import hashlib
import json
import math
from pathlib import Path
import tempfile
import time
import numpy as np
from .bark_visual import VISUAL_NAME, read_observations
from .bark_matching import match_events, METHODS
from .breed_compatibility import BreedSemanticTable
from .contracts import VideoFrame, seconds
from .media import Cancelled, decode_audio


def cancelled(cancel):
    if cancel is not None and cancel.is_set():
        raise Cancelled('Bark matching cancelled')


def correlation(x,y):
    x,y=np.asarray(x,dtype=float),np.asarray(y,dtype=float)
    if len(x)<6 or not np.isfinite(x).all() or not np.isfinite(y).all() or x.std()<1e-8 or y.std()<1e-8:
        return 0.0
    return float(np.clip(np.corrcoef(x,y)[0,1],-1,1))


def mouth_evidence(samples, expected_pairs, envelope):
    """Fixed zero lag only, with head-motion, shifted and shuffled controls."""
    signal=[];control=[];times=[]
    for previous,current in zip(samples,samples[1:]):
        if (current['tracklet_id']!=previous['tracklet_id'] or
                not 0<current['time']-previous['time']<=.11):
            continue
        signal.append(abs(current['lip']-previous['lip']))
        control.append(float(np.linalg.norm(current['center']-previous['center']))/current['radius'])
        times.append((current['time']+previous['time'])/2)
    available=len(signal)>=6
    audio=[envelope(t) for t in times]
    score=correlation(signal,audio)
    controls=[correlation(control,audio)]
    if available:
        rng=np.random.default_rng(0)
        controls.append(correlation(signal,np.asarray(audio)[rng.permutation(len(audio))]))
        for offset in (-.5,.5):
            shifted=[envelope(t+offset) for t in times]
            controls.append(correlation(signal,shifted))
    return dict(available=available,score=max(0.,score),control=max(0.,*controls),
                coverage=min(1.,len(signal)/max(1,expected_pairs)),pair_count=len(signal))


def analyze_matches(source, inspected, bark, options, cancel=None):
    """Run existing models on original crops/PCM; all output remains unconfirmed."""
    import cv2
    from .breed_audio import BreedAudio
    from .dog_face import run_batch
    from .landmark_motion import LandmarkFrame
    from .lip_geometry import predicted_lip_separation, LANDMARK_MODEL_SHA256
    from .visual_identity import Scope
    started=time.monotonic();source=Path(source)
    if bark['status']!='ready' or bark['events_truncated']:
        raise ValueError('Requires complete bounded bark proposals')
    if not isinstance(options,dict) or options.get('enabled') is not True:
        raise ValueError('Matching is opt-in')
    header,observations,breeds,visual_hash=read_observations(source.parent/VISUAL_NAME,inspected)
    if bark['analyzed_duration_seconds']>30 or len(observations)>3600:
        raise ValueError('Bark matching demo supports at most 30 seconds')
    table_path=Path(options['breed_table'])
    if table_path.is_symlink() or not table_path.is_file() or table_path.stat().st_size>128*1024:
        raise ValueError('Expected bounded versioned breed prior')
    table=BreedSemanticTable.from_dict(json.loads(table_path.read_text()))
    if table.evidence_kind!='curated_prior':
        raise ValueError('Demo requires explicitly declared unvalidated family prior')
    events=bark['events']
    base=dict(schema_version='bark_matching_v1',status='ready',source_sha256=inspected['source_sha256'],
        visual_sha256=visual_hash,visual_run_id=header['run_id'],profile_scope='this_video_only',
        automatic_enrollment_enabled=False,physical_alignment_verified=False,
        calibration_status='uncalibrated',breed_table_version=table.version,events=[])
    if not events:
        return dict(base,wall_seconds=time.monotonic()-started)
    pcm=decode_audio(source,inspected,model_rate=16000,cancel=cancel)
    audio=inspected['audio']; rate=audio['sample_rate']
    mono=np.frombuffer(pcm['original_pcm'],dtype='<f4').reshape(-1,audio['channels']).mean(axis=1)
    audio_origin=float(audio['decoded_start_pts']*seconds(audio['time_base']))
    clocks=[VideoFrame(**row) for row in inspected['video_pts']]
    video_origin=float(clocks[0].start)
    def envelope(t):
        center=round((t-audio_origin)*rate);a=max(0,center-round(.02*rate));b=min(len(mono),center+round(.02*rate))
        return float(np.sqrt(np.mean(mono[a:b]**2))) if a<b else 0.
    selections=[]; wanted={}
    for event in events:
        start=event['start_seconds']+video_origin-.5;end=event['end_seconds']+video_origin+.5
        indices=[];last=-math.inf
        for i,clock in enumerate(clocks):
            t=float(clock.start)
            if start<=t<end and t-last>=.049:
                indices.append(i);wanted[i]=observations[i];last=t
        selections.append(indices)
    crop_budget=512;total_bytes=0;crops=[];original_boxes={}
    with tempfile.TemporaryDirectory(prefix='.bark-matching-',dir=source.parent) as folder:
        directory=Path(folder);capture=cv2.VideoCapture(str(source));count=0
        try:
            while True:
                cancelled(cancel)
                ok,frame=capture.read()
                if not ok:break
                if count>=len(clocks) or frame.shape[:2]!=(header['height'],header['width']):
                    raise ValueError('Original video decode differs from visual evidence')
                if count in wanted:
                    for obs in wanted[count]['observations']:
                        a,b,c,d=obs['box']
                        if c-a>1024 or d-b>1024 or min(c-a,d-b)<16:continue
                        rgb=cv2.cvtColor(frame[b:d,a:c],cv2.COLOR_BGR2RGB)
                        total_bytes+=rgb.nbytes
                        if len(crops)>=crop_budget or total_bytes>256*1024*1024:
                            raise ValueError('Mouth evidence crop budget exceeded')
                        cid=f"crop_{count}_{obs['tracklet_id']}";path=directory/(cid+'.npy')
                        np.save(path,rgb,allow_pickle=False)
                        clock=clocks[count]
                        row=dict(crop_id=cid,recording_id='rec_'+inspected['source_sha256'][:24],
                            tracklet_id=obs['tracklet_id'],original_frame_index=count,pts=clock.pts,
                            time_base=str(clock.time_base),path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                        crops.append(row);original_boxes[cid]=(obs,clocks[count])
                count+=1
        finally:capture.release()
        if count!=len(clocks):raise ValueError('Video frame decode incomplete')
        batches=[];batch=[];batch_bytes=0
        for crop in crops:
            size=Path(crop['path']).stat().st_size
            if batch and (len(batch)>=128 or batch_bytes+size>64*1024*1024):
                batches.append(batch);batch=[];batch_bytes=0
            batch.append(crop);batch_bytes+=size
        if batch:batches.append(batch)
        predicted={}
        for batch in batches:
            cancelled(cancel)
            output=run_batch(dict(schema_version='1.0',purpose='noncommercial_research',crops=batch,
                source_sha256=inspected['source_sha256']),Path(options['face_models']),Path(options['tensorflow_python']),
                timeout_seconds=120,cancel=cancel)
            expected={c['crop_id']:c for c in batch}
            for result in output['crops']:
                cid=result['crop_id'];provenance=expected[cid]
                if any(result[k]!=provenance[k] for k in ('sha256','recording_id','tracklet_id','original_frame_index','pts','time_base')):
                    raise ValueError('Face prediction changed original source/track/clock')
                if result['status']!='predicted_requires_review':continue
                obs,clock=original_boxes[cid]
                points=np.array(result['landmarks_dog_crop_xy'])+np.array(obs['box'][:2])
                observation=LandmarkFrame(Scope(provenance['recording_id'],header['run_id']),obs['tracklet_id'],clock,
                    points,header['width'],header['height'],LANDMARK_MODEL_SHA256)
                try:lip=predicted_lip_separation(observation)
                except ValueError:continue
                if lip['available']:
                    predicted[(obs['dog_id'],clock.index)]=dict(time=float(clock.start),
                        lip=lip['predicted_lip_separation_normalized'],center=points[:35].mean(axis=0),
                        radius=lip['normalization_radius_pixels'],tracklet_id=obs['tracklet_id'])
    model=BreedAudio(options['checkpoint'],options['checkpoint_sha256'])
    features=[]
    for event,indices in zip(events,selections):
        cancelled(cancel)
        a=max(0,math.floor((video_origin+event['start_seconds']-audio_origin)*rate))
        b=min(len(mono),math.ceil((video_origin+event['end_seconds']-audio_origin)*rate))
        # Center the trained two-second view on the event, retaining context.
        center=(a+b)//2;lo=max(0,center-rate);hi=min(len(mono),center+rate)
        vector,weights=model.encode(mono[lo:hi],rate)
        visible={}
        for i in indices:
            # Context contributes synchrony, but only event-time observations
            # establish current visibility for the no-mouth fallback.
            if not event['start_seconds']<=float(clocks[i].start)-video_origin<event['end_seconds']:continue
            for obs in observations[i]['observations']:
                visible[obs['dog_id']]=visible.get(obs['dog_id'],0)+1
        candidates={}
        for dog,visible_frames in visible.items():
            samples=[predicted[(dog,i)] for i in indices if (dog,i) in predicted]
            candidates[dog]=dict(breed=breeds[dog],visible_frames=visible_frames,
                mouth=mouth_evidence(samples,len(indices)-1,envelope))
        features.append(dict(start_seconds=event['start_seconds'],end_seconds=event['end_seconds'],
            context_start_original_sample=lo,context_end_original_sample=hi,embedding=vector,breed_weights=weights,candidates=candidates,
            content_sha256=hashlib.sha256(mono[a:b].tobytes()).hexdigest()))
    hints=match_events(features,table,options.get('gates'))
    base['events']=[dict(start_seconds=e['start_seconds'],end_seconds=e['end_seconds'],**hint)
                    for e,hint in zip(events,hints)]
    return dict(base,wall_seconds=time.monotonic()-started)


def validate_matches(value, bark, inspected, visual_path, dog_statistics):
    """Publisher independently binds all hints to source, clocks and final IDs."""
    if not isinstance(value,dict) or value.get('status')!='ready':
        return None
    header,frames,breeds,digest=read_observations(visual_path,inspected)
    if (value.get('schema_version')!='bark_matching_v1' or value.get('source_sha256')!=inspected['source_sha256']
            or value.get('visual_sha256')!=digest or value.get('visual_run_id')!=header['run_id']
            or value.get('profile_scope')!='this_video_only' or value.get('automatic_enrollment_enabled') is not False
            or value.get('physical_alignment_verified') is not False or value.get('calibration_status')!='uncalibrated'
            or not isinstance(value.get('events'),list) or len(value['events'])!=len(bark['events'])):
        raise ValueError('Unbound bark match output')
    known={d['dog_id']:d.get('breed') for d in dog_statistics or []}
    if breeds!=known:
        raise ValueError('Visual IDs/breeds differ from rendered statistics')
    output=[]
    for hint,event in zip(value['events'],bark['events']):
        if (hint.get('start_seconds')!=event['start_seconds'] or hint.get('end_seconds')!=event['end_seconds']):
            raise ValueError('Bark hypothesis clock differs from source interval')
        dog=hint.get('suggested_dog_id');method=hint.get('method')
        if dog is not None and (type(dog) is not int or dog not in known or method not in METHODS):
            raise ValueError('Bark hypothesis uses unknown dog or method')
        if dog is None and method is not None:raise ValueError('Method without candidate')
        if dog is not None:
            video_origin=float(VideoFrame(**inspected['video_pts'][0]).start)
            observed=sum(any(o['dog_id']==dog for o in frame['observations'])
                for frame,pts in zip(frames,inspected['video_pts'])
                if event['start_seconds']<=float(VideoFrame(**pts).start)-video_origin<event['end_seconds'])
            if observed<1:raise ValueError('Suggested dog not visible during bark')

        reason=hint.get('reason')
        if not isinstance(reason,str) or len(reason)>96 or not reason.replace('_','').isalnum():
            raise ValueError('Invalid match reason')
        clean=dict(suggested_dog_id=dog,method=method,reason=reason)
        for key in ('mouth_synchrony','signature_similarity','breed_compatibility'):
            score=hint.get(key)
            if score is not None and (type(score) not in (int,float) or not math.isfinite(score) or not -1<=score<=1):
                raise ValueError('Nonfinite or out-of-range hypothesis score')
            clean[key]=score
        output.append(clean)
    return output
