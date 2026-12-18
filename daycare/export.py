from pathlib import Path
import subprocess,json,cv2,numpy as np,wave
root=Path(__file__).resolve().parent
w=root/'work'
ff=root.parent/'backend/tools/ffmpeg/ffmpeg.exe'
events=json.loads((w/'events.json').read_text())
with wave.open(str(w/'audio.wav')) as f:
    audio=np.frombuffer(f.readframes(f.getnframes()),'<i2')
clips=[]
for e in events:
    s=e['proxy']
    lo,hi=e['first_frame'],e['end_frame']
    assert hi-lo==len(e['head_xyxy'])>0
    if clips and clips[-1][0]==s and clips[-1][2]>=lo-9:
        clips[-1][2]=max(clips[-1][2],hi+10)
        clips[-1][3].append(e)
    else:clips.append([s,lo-9,hi+10,[e]])
writers=[]
for name,size in [('clean',(768,432)),('preview',(768,494))]:
    writer=cv2.VideoWriter(str(w/(name+'.avi')),cv2.VideoWriter_fourcc(*'MJPG'),30,size)
    assert writer.isOpened()
    writers.append(writer)
wav=wave.open(str(w/'reel.wav'),'wb')
wav.setparams((1,2,16000,0,'NONE','NONE'))
offset=0
last=None
for k,(s,l,h,items) in enumerate(clips):
    if s!=last:
        cap=cv2.VideoCapture(str(w/f'v{s}.mp4'))
        last=s
    l=max(l,s*30)
    h=min(h,s*30+int(cap.get(7)))
    cap.set(1,l-s*30)
    for e in items:
        e.pop('proxy')
        e.update(clip=k,source='416BgA1OqrI',status='proposed',other_callers='unknown',
                 track_id=e['id']+'-A',reel_first_frame=offset+e['first_frame']-l,
                 reel_end_frame=offset+e['end_frame']-l,clip_start=offset,clip_end=offset+h-l)
        assert l<=e['first_frame']<e['end_frame']<=h
    for n in range(l,h):
        ok,f=cap.read()
        assert ok
        writers[0].write(f)
        active=[e for e in items if e['first_frame']<=n<e['end_frame']]
        e=min(items,key=lambda e:abs(e['peak_cs']*.3-n))
        title=e['id']+'   /   '+e['dog']
        color=(52,232,254)
        for event in active:
            a,b,c,d=event['head_xyxy'][n-event['first_frame']]
            assert 0<=a<c<=768 and 0<=b<d<=432
            cv2.rectangle(f,(a,b),(c-1,d-1),(10,10,10),4)
            cv2.rectangle(f,(a,b),(c-1,d-1),color,2)
        panel=np.full((62,768,3),(34,26,20),np.uint8)
        def label(t,x,y,c=(242,242,242),sz=.54):
            cv2.putText(panel,t,(x,y),0,sz,c,1,cv2.LINE_AA)
        label(title,14,24)
        label('BARK' if active else 'context',352,24,color if active else (178,165,157))
        label(f'Source  {n/30:.3f} s',535,24)
        label('PROPOSED CALLER',14,47,(206,192,165),.41)
        for event in items:
            x1=178+round((event['first_frame']-l)*570/(h-l))
            x2=178+round((event['end_frame']-l)*570/(h-l))
            panel[40:46,x1:x2]=color
        x=178+round((n-l)*570/(h-l))
        panel[35:52,x:x+2]=255
        writers[1].write(np.vstack([f,panel]))
    size=round((offset+h-l)*16000/30)-round(offset*16000/30)
    begin=round(l*16000/30)
    wav.writeframes(audio[begin:begin+size].tobytes())
    offset+=h-l
wav.close()
for writer in writers:writer.release()
for name in ['preview','clean']:
    subprocess.run([str(ff),'-loglevel','error','-y','-i',str(w/(name+'.avi')),'-i',str(w/'reel.wav'),'-c:v','libx264','-preset','veryfast','-crf','16','-pix_fmt','yuv420p','-c:a','aac','-b:a','96k','-movflags','+faststart',str(root/(name+'.mp4'))],check=True)
    check=cv2.VideoCapture(str(root/(name+'.mp4')))
    assert check.get(7)==offset and check.get(5)==30
    check.release()
(root/'events.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events))
print(len(events),len(clips),offset,offset/30)
