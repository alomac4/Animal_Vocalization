"""Opt-in per-upload hypothesis runner. No persistent or trusted acoustic memory."""
import hashlib
import json
import math
from pathlib import Path
import tempfile
import time
import numpy as np
from .bark_visual import VISUAL_NAME, read_observations
from .bark_matching import acoustic_depth_options, empty, match_events, METHODS
from .bark_pulses import (CONTEXT_SECONDS, METHOD as PULSE_METHOD, MotionCollector, attribute_pulses,
                          detect_pulses, interval_suggestion, load_peak_model, pulse_options)
from .breed_compatibility import BreedSemanticTable
from .contracts import VideoFrame, seconds
from .media import Cancelled, decode_audio

MAX_MATCHING_SECONDS = 30
MAX_PULSE_MATCHING_SECONDS = 600
DEFAULT_MOUTH_SAMPLING = dict(enabled=True,max_frames_per_candidate=12,
    max_candidates_per_event=8,minimum_dog_box_pixels=64,total_crop_budget=512)


def matching_duration_limit(config_path):
    """30 s for mouth/signature matching; longer clips only with opt-in pulse motion."""
    try:
        path=Path(config_path)
        if path.is_symlink() or not path.is_file() or path.stat().st_size>1024*1024:return MAX_MATCHING_SECONDS
        matching=json.loads(path.read_text(encoding='utf-8')).get('bark_matching') or {}
        pulse=matching.get('pulse_motion') if isinstance(matching,dict) else None
        if matching.get('enabled') is True and isinstance(pulse,dict) and pulse.get('enabled') is True:
            return MAX_PULSE_MATCHING_SECONDS
    except (OSError,ValueError,AttributeError):
        pass
    return MAX_MATCHING_SECONDS


def cancelled(cancel):
    if cancel is not None and cancel.is_set():
        raise Cancelled('Bark matching cancelled')


def scan_video(source,clocks,header,cancel,collector=None,on_frame=None,wanted=frozenset()):
    """One sequential decode of the original video for crops and/or pulse motion."""
    import cv2
    capture=cv2.VideoCapture(str(source));count=0
    try:
        while True:
            cancelled(cancel)
            needed=count in wanted or (collector is not None and collector.needs(count))
            if not needed:
                if not capture.grab():break
            else:
                ok,frame=capture.read()
                if not ok:break
                if count>=len(clocks) or frame.shape[:2]!=(header['height'],header['width']):
                    raise ValueError('Original video decode differs from visual evidence')
                if count in wanted and on_frame is not None:on_frame(count,frame)
                if collector is not None and collector.needs(count):collector.update(count,frame)
            count+=1
    finally:capture.release()
    if count!=len(clocks):raise ValueError('Video frame decode incomplete')


def apply_pulses(hints,pulse_times,collector,options,video_origin):
    """Adds per-pulse hypotheses; an agreeing pulse majority becomes the interval hint."""
    pulses=attribute_pulses(pulse_times,collector.motion,collector.times,options)
    for hint in hints:
        inside=[p for p in pulses if hint['start_seconds']<=p['time_seconds']-video_origin<hint['end_seconds']]
        hint['pulses']=[dict(time_seconds=round(p['time_seconds']-video_origin,4),
                             suggested_dog_id=p['suggested_dog_id'],response=p['response']) for p in inside]
        dog,agreement=interval_suggestion(inside)
        hint['pulse_agreement']=round(agreement,6) if inside else None
        if dog is not None and not any(hint['start_seconds']<=collector.times[f]-video_origin<hint['end_seconds']
                                       for f in collector.motion.get(dog,{})):
            dog=None
        if dog is not None:
            # Measured on held-out synthetic composites, pulse-locked motion was more
            # often right than the interval mouth/signature hints (see the doc), so it
            # takes precedence when both exist. Still an unverified hypothesis.
            hint.update(empty('uncalibrated_pulse_motion_hypothesis'),suggested_dog_id=dog,method=PULSE_METHOD,
                        pulses=hint['pulses'],pulse_agreement=round(agreement,6))


def pulse_summary(pulse_times,hints):
    attributed=sum(p['suggested_dog_id'] is not None for h in hints for p in h['pulses'])
    return dict(mode='pulse_locked_box_motion_v1',pulse_count=len(pulse_times),
                attributed_pulse_count=attributed,calibration_status='uncalibrated')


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


def acoustic_level(event_samples, noise_samples, rate, minimum_signal_to_noise):
    """Robust event pressure proxy; never an absolute sound-level measurement."""
    def levels(samples):
        values=np.asarray(samples,dtype=np.float64)
        size=max(16,round(.02*rate));count=len(values)//size
        if count<2 or not np.isfinite(values).all():return None
        values=values[:count*size].reshape(count,size)
        values=values-np.median(values,axis=1,keepdims=True)
        return np.sqrt(np.mean(values*values,axis=1))
    event_levels=levels(event_samples);noise_levels=levels(noise_samples)
    if event_levels is None or noise_levels is None:return None
    if np.mean(np.abs(np.asarray(event_samples))>=.999)>.01:return None
    event=float(np.percentile(event_levels,75));noise=float(np.percentile(noise_levels,50))
    if not math.isfinite(event) or event<=1e-6 or event/max(noise,1e-8)<minimum_signal_to_noise:
        return None
    return event


def visual_depth_evidence(values, minimum_frames, maximum_dispersion):
    values=np.asarray(values,dtype=np.float64)
    if len(values)<minimum_frames or not np.isfinite(values).all() or np.any((values<.1)|(values>200)):
        return None
    q25,median,q75=np.percentile(values,[25,50,75])
    dispersion=float((q75-q25)/median)
    if dispersion>maximum_dispersion:return None
    return dict(metres=float(median),frame_count=len(values),dispersion=dispersion)


_BREED_AUDIO={}


def breed_audio_model(factory,checkpoint,checkpoint_sha256):
    """Process-local reuse (warm workers); the checkpoint is re-hashed every time."""
    path=Path(checkpoint)
    key=(id(factory),str(path.resolve()),checkpoint_sha256)
    cached=_BREED_AUDIO.get(key)
    if cached is not None and hashlib.sha256(path.read_bytes()).hexdigest()==checkpoint_sha256:
        return cached
    _BREED_AUDIO.clear()
    model=factory(checkpoint,checkpoint_sha256)
    _BREED_AUDIO[key]=model
    return model


def face_threads(options):
    """Optional ``face_threads`` for the TFLite face models; default two threads."""
    value=options.get('face_threads',2)
    if type(value) is not int or not 1<=value<=16:
        raise ValueError('face_threads must be an integer from 1 to 16')
    return value


def mouth_sampling_options(value):
    data=dict(DEFAULT_MOUTH_SAMPLING)
    if value is not None:
        if not isinstance(value,dict) or set(value)-set(data):
            raise ValueError('Unknown mouth sampling option')
        data.update(value)
    if type(data['enabled']) is not bool:
        raise ValueError('Mouth sampling enabled must be boolean')
    for name,lower,upper in (('max_frames_per_candidate',7,32),('max_candidates_per_event',1,16),
                             ('minimum_dog_box_pixels',16,512),('total_crop_budget',64,2048)):
        value=data[name]
        if type(value) is not int or not lower<=value<=upper:
            raise ValueError('Invalid mouth sampling budget')
    return data


def select_mouth_frames(indices,observations,clocks,event,video_origin,header,options,event_budget):
    """Choose bounded contiguous, large-dog views without claiming face visibility."""
    visible={}
    for index in indices:
        t=float(clocks[index].start)-video_origin
        if not event['start_seconds']<=t<event['end_seconds']:continue
        for obs in observations[index]['observations']:
            a,b,c,d=obs['box'];area=(c-a)*(d-b)
            row=visible.setdefault(obs['dog_id'],[0,0]);row[0]+=1;row[1]=max(row[1],area)
    ranked=[dog for dog,_ in sorted(visible.items(),key=lambda item:(item[1][0],item[1][1]),reverse=True)
            [:min(options['max_candidates_per_event'],event_budget)]]
    if not ranked:return {}
    per_dog=max(1,min(options['max_frames_per_candidate'],event_budget//len(ranked)))
    selected={}
    for dog in ranked:
        sequences=[];current=[];previous_time=None;previous_track=None
        for index in indices:
            obs=next((row for row in observations[index]['observations'] if row['dog_id']==dog),None)
            if obs is None:continue
            a,b,c,d=obs['box'];width,height=c-a,d-b
            if min(width,height)<options['minimum_dog_box_pixels']:continue
            time=float(clocks[index].start);track=obs['tracklet_id']
            if previous_time is None or track!=previous_track or not 0<time-previous_time<=.11:
                if current:sequences.append(current)
                current=[]
            edge=min(a,b,header['width']-c,header['height']-d)
            current.append((index,width*height,max(0,edge)))
            previous_time=time;previous_track=track
        if current:sequences.append(current)
        windows=[]
        for sequence in sequences:
            if len(sequence)<=per_dog:windows.append(sequence)
            else:windows.extend(sequence[offset:offset+per_dog] for offset in range(len(sequence)-per_dog+1))
        if windows:
            best=max(windows,key=lambda rows:(len(rows)>=7,sum(row[1] for row in rows),sum(row[2] for row in rows)))
            selected[dog]=[row[0] for row in best]
    return selected


def analyze_matches(source, inspected, bark, options, cancel=None):
    """Run existing models on original crops/PCM; all output remains unconfirmed."""
    import cv2
    from .breed_audio import BreedAudio
    from .dog_face import FaceWorkerSession
    from .landmark_motion import LandmarkFrame
    from .lip_geometry import predicted_lip_separation, LANDMARK_MODEL_SHA256
    from .visual_identity import Scope
    started=time.monotonic();source=Path(source)
    if bark['status']!='ready' or bark['events_truncated']:
        raise ValueError('Requires complete bounded bark proposals')
    if not isinstance(options,dict) or options.get('enabled') is not True:
        raise ValueError('Matching is opt-in')
    depth_options=acoustic_depth_options(options.get('acoustic_depth_consistency'))
    sampling_options=mouth_sampling_options(options.get('mouth_sampling'))
    pulse=pulse_options(options.get('pulse_motion'))
    header,observations,breeds,visual_hash=read_observations(source.parent/VISUAL_NAME,inspected)
    # Mouth landmarks and voice signatures stay bounded to short clips; the opt-in
    # pulse-motion hypotheses need no face model and also run on longer videos.
    mouth_window=bark['analyzed_duration_seconds']<=MAX_MATCHING_SECONDS and len(observations)<=3600
    if not mouth_window and not pulse['enabled']:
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
    # Default 16 MiB covers short clips; longer pulse-motion clips get a budget sized
    # from the probed stream (float32 original + 16 kHz view), hard-capped at 512 MiB.
    stream=inspected['audio'] or {}
    needed=int(1.1*bark['analyzed_duration_seconds']*stream.get('sample_rate',48000)*stream.get('channels',2)*4)+(1<<20)
    pcm=decode_audio(source,inspected,model_rate=16000,cancel=cancel,
                     max_pcm_bytes=min(512*1024*1024,max(16*1024*1024,needed)),
                     timeout=30 if mouth_window else 180)
    audio=inspected['audio']; rate=audio['sample_rate']
    mono=np.frombuffer(pcm['original_pcm'],dtype='<f4').reshape(-1,audio['channels']).mean(axis=1)
    audio_origin=float(audio['decoded_start_pts']*seconds(audio['time_base']))
    clocks=[VideoFrame(**row) for row in inspected['video_pts']]
    video_origin=float(clocks[0].start)
    def envelope(t):
        center=round((t-audio_origin)*rate);a=max(0,center-round(.02*rate));b=min(len(mono),center+round(.02*rate))
        return float(np.sqrt(np.mean(mono[a:b]**2))) if a<b else 0.
    collector=pulse_times=None
    if pulse['enabled']:
        model16k=np.frombuffer(pcm['model_pcm'],dtype='<f4')
        peak_model=load_peak_model(pulse['checkpoint'],pulse['checkpoint_sha256'])
        # Absolute presentation seconds; only pulses inside proposed bark intervals.
        pulse_times=[audio_origin+t for t in detect_pulses(peak_model,model16k,pulse)
                     if any(e['start_seconds']<=audio_origin+t-video_origin<e['end_seconds'] for e in events)]
        if len(pulse_times)>pulse['max_pulses']:
            raise ValueError('Too many bark pulses for pulse-motion hypotheses')
        margin=CONTEXT_SECONDS+.1
        collector=MotionCollector(observations,[float(c.start) for c in clocks],header,
            [(e['start_seconds']+video_origin-margin,e['end_seconds']+video_origin+margin) for e in events],
            pulse['analysis_width'])
    if not mouth_window:
        scan_video(source,clocks,header,cancel,collector)
        hints=[empty('mouth_window_exceeded') for _ in events]
        base['events']=[dict(start_seconds=e['start_seconds'],end_seconds=e['end_seconds'],**hint)
                        for e,hint in zip(events,hints)]
        apply_pulses(base['events'],pulse_times,collector,pulse,video_origin)
        return dict(base,wall_seconds=time.monotonic()-started,pulse_motion=pulse_summary(pulse_times,base['events']))
    selections=[]
    for event in events:
        start=event['start_seconds']+video_origin-.5;end=event['end_seconds']+video_origin+.5
        indices=[];last=-math.inf
        for i,clock in enumerate(clocks):
            t=float(clock.start)
            if start<=t<end and t-last>=.049:
                indices.append(i);last=t
        selections.append(indices)
    event_budget=max(1,sampling_options['total_crop_budget']//len(events))
    selected=[];wanted={}
    for event_index,(event,indices) in enumerate(zip(events,selections)):
        chosen=(select_mouth_frames(indices,observations,clocks,event,video_origin,header,
                                    sampling_options,event_budget) if sampling_options['enabled'] else
                {obs['dog_id']:[i for i in indices if any(row['dog_id']==obs['dog_id']
                 for row in observations[i]['observations'])]
                 for i in indices for obs in observations[i]['observations']})
        selected.append(chosen)
        for dog,frame_indices in chosen.items():
            for index in frame_indices:
                obs=next((row for row in observations[index]['observations'] if row['dog_id']==dog),None)
                if obs is not None:wanted.setdefault(index,[]).append((event_index,obs))
    total_bytes=0;crops_by_event=[[] for _ in events];original_boxes={};event_failures={}
    with tempfile.TemporaryDirectory(prefix='.bark-matching-',dir=source.parent) as folder:
        directory=Path(folder)
        def crop_frame(count,frame):
            nonlocal total_bytes
            for event_index,obs in wanted[count]:
                a,b,c,d=obs['box']
                if c-a>1024 or d-b>1024 or min(c-a,d-b)<16:continue
                rgb=cv2.cvtColor(frame[b:d,a:c],cv2.COLOR_BGR2RGB)
                total_bytes+=rgb.nbytes
                if total_bytes>256*1024*1024:
                    event_failures[event_index]='mouth_crop_memory_budget';continue
                cid=f"crop_{event_index}_{count}_{obs['tracklet_id']}";path=directory/(cid+'.npy')
                np.save(path,rgb,allow_pickle=False)
                clock=clocks[count]
                row=dict(crop_id=cid,recording_id='rec_'+inspected['source_sha256'][:24],
                    tracklet_id=obs['tracklet_id'],original_frame_index=count,pts=clock.pts,
                    time_base=str(clock.time_base),path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                crops_by_event[event_index].append(row);original_boxes[cid]=(event_index,obs,clocks[count])
        scan_video(source,clocks,header,cancel,collector,crop_frame,set(wanted))
        predicted={}
        # One isolated TF process serves every event's batches; a failed batch
        # closes it and the next event starts a fresh one.
        session=None
        try:
            for event_index,crops in enumerate(crops_by_event):
                try:
                    batches=[];batch=[];batch_bytes=0
                    for crop in crops:
                        size=Path(crop['path']).stat().st_size
                        if batch and (len(batch)>=128 or batch_bytes+size>64*1024*1024):
                            batches.append(batch);batch=[];batch_bytes=0
                        batch.append(crop);batch_bytes+=size
                    if batch:batches.append(batch)
                    for batch in batches:
                        cancelled(cancel)
                        if session is None:
                            session=FaceWorkerSession(Path(options['face_models']),Path(options['tensorflow_python']),
                                                      threads=face_threads(options))
                        output=session.run(dict(schema_version='1.0',purpose='noncommercial_research',crops=batch,
                            source_sha256=inspected['source_sha256']),timeout_seconds=120,cancel=cancel)
                        expected={c['crop_id']:c for c in batch}
                        for result in output['crops']:
                            cid=result['crop_id'];provenance=expected[cid]
                            if any(result[k]!=provenance[k] for k in ('sha256','recording_id','tracklet_id','original_frame_index','pts','time_base')):
                                raise ValueError('Face prediction changed original source/track/clock')
                            if result['status']!='predicted_requires_review':continue
                            _,obs,clock=original_boxes[cid]
                            points=np.array(result['landmarks_dog_crop_xy'])+np.array(obs['box'][:2])
                            observation=LandmarkFrame(Scope(provenance['recording_id'],header['run_id']),obs['tracklet_id'],clock,
                                points,header['width'],header['height'],LANDMARK_MODEL_SHA256)
                            try:lip=predicted_lip_separation(observation)
                            except ValueError:continue
                            if lip['available']:
                                predicted[(event_index,obs['dog_id'],clock.index)]=dict(time=float(clock.start),
                                    lip=lip['predicted_lip_separation_normalized'],center=points[:35].mean(axis=0),
                                    radius=lip['normalization_radius_pixels'],tracklet_id=obs['tracklet_id'])
                except Cancelled:raise
                except Exception as exc:
                    event_failures[event_index]=type(exc).__name__
                    # Never reuse a TF process after a failed batch.
                    if session is not None:session.close();session=None
        finally:
            if session is not None:session.close()
    model=breed_audio_model(BreedAudio,options['checkpoint'],options['checkpoint_sha256'])
    features=[]
    for event_index,(event,indices) in enumerate(zip(events,selections)):
        cancelled(cancel)
        a=max(0,math.floor((video_origin+event['start_seconds']-audio_origin)*rate))
        b=min(len(mono),math.ceil((video_origin+event['end_seconds']-audio_origin)*rate))
        # Center the trained two-second view on the event, retaining context.
        center=(a+b)//2;lo=max(0,center-rate);hi=min(len(mono),center+rate)
        vector,weights=model.encode(mono[lo:hi],rate)
        noise_width=round(.25*rate)
        noise=np.concatenate((mono[max(0,a-noise_width):a],mono[b:min(len(mono),b+noise_width)]))
        level=(acoustic_level(mono[a:b],noise,rate,depth_options['minimum_signal_to_noise'])
               if depth_options['enabled'] else None)
        visible={}
        for i in indices:
            # Context contributes synchrony, but only event-time observations
            # establish current visibility for the no-mouth fallback.
            if not event['start_seconds']<=float(clocks[i].start)-video_origin<event['end_seconds']:continue
            for obs in observations[i]['observations']:
                visible[obs['dog_id']]=visible.get(obs['dog_id'],0)+1
        candidates={}
        for dog,visible_frames in visible.items():
            chosen=selected[event_index].get(dog,[])
            samples=[predicted[(event_index,dog,i)] for i in chosen if (event_index,dog,i) in predicted]
            mouth=mouth_evidence(samples,max(1,len(chosen)-1),envelope)
            if event_index in event_failures:
                mouth=dict(available=False,score=0.,control=0.,coverage=0.,pair_count=0)
            depth_values=[]
            if depth_options['enabled']:
                for i in indices:
                    if not event['start_seconds']<=float(clocks[i].start)-video_origin<event['end_seconds']:continue
                    depth_values.extend(obs['depth_metres'] for obs in observations[i]['observations']
                        if obs['dog_id']==dog and 'depth_metres' in obs)
            candidates[dog]=dict(breed=breeds[dog],visible_frames=visible_frames,
                mouth=mouth,
                depth=visual_depth_evidence(depth_values,depth_options['minimum_depth_frames'],
                    depth_options['maximum_depth_dispersion']) if depth_options['enabled'] else None)
        features.append(dict(start_seconds=event['start_seconds'],end_seconds=event['end_seconds'],
            context_start_original_sample=lo,context_end_original_sample=hi,embedding=vector,breed_weights=weights,candidates=candidates,
            acoustic_level=level,mouth_processing_failed=event_index in event_failures,
            content_sha256=hashlib.sha256(mono[a:b].tobytes()).hexdigest()))
    hints=match_events(features,table,options.get('gates'),options.get('acoustic_depth_consistency'))
    base['events']=[dict(start_seconds=e['start_seconds'],end_seconds=e['end_seconds'],**hint)
                    for e,hint in zip(events,hints)]
    extra={}
    if pulse['enabled']:
        apply_pulses(base['events'],pulse_times,collector,pulse,video_origin)
        extra['pulse_motion']=pulse_summary(pulse_times,base['events'])
    return dict(base,wall_seconds=time.monotonic()-started,
        mouth_sampling=dict(mode='bounded_contiguous_quality_v1',total_crops=sum(map(len,crops_by_event)),
                            failed_event_count=len(event_failures)),**extra)


def visible_times(frames,inspected):
    video_origin=float(VideoFrame(**inspected['video_pts'][0]).start)
    seen={}
    for frame,pts in zip(frames,inspected['video_pts']):
        t=float(VideoFrame(**pts).start)-video_origin
        for obs in frame['observations']:seen.setdefault(obs['dog_id'],[]).append(t)
    return seen


def validate_pulses(hint,event,dog,method,seen):
    """Every pulse lies in its interval and names only a dog visible within 0.1 s of it."""
    import bisect
    pulses=hint.get('pulses');agreement=hint.get('pulse_agreement')
    if not isinstance(pulses,list) or len(pulses)>512:
        raise ValueError('Invalid bark pulse list')
    if agreement is not None and (type(agreement) not in (int,float) or not 0<=agreement<=1):
        raise ValueError('Invalid pulse agreement')
    if (agreement is None)!=(not pulses):
        raise ValueError('Pulse agreement without pulses')
    clean=[];votes={}
    for pulse in pulses:
        if not isinstance(pulse,dict) or set(pulse)!={'time_seconds','suggested_dog_id','response'}:
            raise ValueError('Invalid bark pulse')
        t=pulse['time_seconds'];pulse_dog=pulse['suggested_dog_id'];response=pulse['response']
        if type(t) not in (int,float) or not event['start_seconds']<=t<event['end_seconds']:
            raise ValueError('Bark pulse outside its interval')
        if pulse_dog is None:
            if response is not None:raise ValueError('Pulse response without candidate')
        else:
            if type(response) not in (int,float) or not math.isfinite(response) or abs(response)>1e4:
                raise ValueError('Invalid pulse response')
            visible=seen.get(pulse_dog,[]) if type(pulse_dog) is int else []
            k=bisect.bisect_left(visible,t-.1)
            if k>=len(visible) or visible[k]>t+.1:
                raise ValueError('Pulse suggests a dog not visible at the pulse')
            votes[pulse_dog]=votes.get(pulse_dog,0)+1
        clean.append(dict(time_seconds=t,suggested_dog_id=pulse_dog,response=response))
    if method==PULSE_METHOD and (not votes or max(votes,key=votes.get)!=dog):
        raise ValueError('Pulse interval hint differs from its pulses')
    return dict(pulses=clean,pulse_agreement=agreement)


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
    known={d['dog_id']:d.get('breed') for d in dog_statistics or []};seen=None
    if breeds!=known:
        raise ValueError('Visual IDs/breeds differ from rendered statistics')
    output=[]
    for hint,event in zip(value['events'],bark['events']):
        if (hint.get('start_seconds')!=event['start_seconds'] or hint.get('end_seconds')!=event['end_seconds']):
            raise ValueError('Bark hypothesis clock differs from source interval')
        dog=hint.get('suggested_dog_id');method=hint.get('method')
        if dog is not None and (type(dog) is not int or dog not in known or method not in METHODS+(PULSE_METHOD,)):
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
        for key in ('mouth_synchrony','signature_similarity','breed_compatibility','distance_consistency'):
            score=hint.get(key)
            if score is not None and (type(score) not in (int,float) or not math.isfinite(score) or not -1<=score<=1):
                raise ValueError('Nonfinite or out-of-range hypothesis score')
            if key=='distance_consistency' and score is not None and score<0:
                raise ValueError('Negative distance consistency')
            clean[key]=score
        for key in ('visual_depth_metres','acoustic_distance_metres'):
            distance=hint.get(key)
            if distance is not None and (type(distance) not in (int,float) or not math.isfinite(distance)
                                         or not .1<=distance<=200):
                raise ValueError('Invalid uncalibrated distance estimate')
            clean[key]=distance
        if 'pulses' in hint or 'pulse_agreement' in hint:
            if seen is None:seen=visible_times(frames,inspected)
            clean.update(validate_pulses(hint,event,dog,method,seen))
        elif method==PULSE_METHOD:
            raise ValueError('Pulse hypothesis without pulse evidence')
        distance_keys=('visual_depth_metres','acoustic_distance_metres','distance_consistency')
        present=[clean[key] is not None for key in distance_keys]
        if any(present):
            if not all(present) or dog is None or method!='signature_visual_breed':
                raise ValueError('Unbound acoustic/depth evidence')
            video_origin=float(VideoFrame(**inspected['video_pts'][0]).start)
            observed_depths=[o['depth_metres'] for frame,pts in zip(frames,inspected['video_pts'])
                if event['start_seconds']<=float(VideoFrame(**pts).start)-video_origin<event['end_seconds']
                for o in frame['observations'] if o['dog_id']==dog and 'depth_metres' in o]
            if (not observed_depths or clean['visual_depth_metres']<min(observed_depths)-.001
                    or clean['visual_depth_metres']>max(observed_depths)+.001):
                raise ValueError('Visual depth is not bound to bark-frame evidence')
        output.append(clean)
    return output
