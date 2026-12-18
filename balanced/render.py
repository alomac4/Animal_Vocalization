from pathlib import Path
import cv2,numpy as np,subprocess,json,wave,collections
root=Path(__file__).resolve().parent
w=root/'work'
old=root.parent/'daycare'
ff=root.parent/'backend/tools/ffmpeg/ffmpeg.exe'
cv2.setNumThreads(2)
prev=[json.loads(z) for z in (old/'events.jsonl').read_text().splitlines()]
kept=sorted(json.loads((root/'prior.json').read_text()))
old_audio=wave.open(str(old/'work/audio.wav'))
play_audio=np.memmap(w/'play.raw','<i2','r')
new=json.loads((root/'play.json').read_text())
rows=[]
for j in kept:
    e=prev[j]
    scene='field' if 107<=j<=113 else 'tree' if j in [114,115] else 'trail' if j>=247 else 'swimming'
    rows.append(dict(source='daycare',prior=j,scenario=scene,peak_cs=e['peak_cs'],start_cs=e['start_sample']//441,end_cs=e['end_sample']//441,region='head',dog=e['dog'].replace(' in yellow box','')))
for e in new:
    rows.append(dict(**e,source='play',region='body',dog='dog A'))
assert len(rows)==len(set((r['source'],r['peak_cs']) for r in rows))==500
counts=collections.Counter(r['scenario'] for r in rows)
assert max(counts.values())<=100
print(counts,flush=True)
# A nested, scenario-stratified review index, with whole media stored once.
half=[]
odd=[]
for scenario in sorted(counts):
    group=[j for j,e in enumerate(rows) if e['scenario']==scenario]
    half+=group[1::2]
    if len(group)%2:odd.append(group[0])
half=sorted(half+odd[:250-len(half)])
assert len(half)==250
order=half+[j for j in range(500) if j not in half]
for j,e in enumerate(rows):
    e.update(id=f'B{order.index(j)+1:03}',status='proposed',other_callers='unknown',start_sample=e['start_cs']*441,end_sample=e['end_cs']*441)
    e.setdefault('method','visual_review')
    e['training_approved']=False
    e['caller_status']='unresolved' if e['method']=='sync_proposal' else 'visual_proposal'
clips=[]
for e in rows:
    t=round(e['peak_cs']/4)
    l=e['start_cs']//4
    h=(e['end_cs']+3)//4
    lo,hi=max(t-12,l-7),min(t+13,h+7)
    if e['source']=='daycare':
        p=prev[e['prior']]
        shift=p['reel_first_frame']-p['first_frame']
        lo=max(lo,int(np.ceil((p['clip_start']-shift)/1.2)))
        hi=min(hi,int(np.floor((p['clip_end']-shift)/1.2)))
    assert lo<=l<h<=hi
    if clips and clips[-1][0]==e['source'] and lo<=clips[-1][2]:
        clips[-1][2]=max(hi,clips[-1][2])
        clips[-1][3].append((lo,hi,e))
    else:clips.append([e['source'],lo,hi,[(lo,hi,e)]])
def encoder(name,height):
    return subprocess.Popen([str(ff),'-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'640x{height}','-r','25','-i','-','-an','-c:v','libx264','-threads','4','-preset','veryfast','-crf','16','-pix_fmt','yuv420p',str(w/(name+'.mp4'))],stdin=subprocess.PIPE)
clean=encoder('clean',360)
marked=encoder('preview',424)
wav=wave.open(str(w/'sound.wav'),'wb')
wav.setparams((1,2,16000,0,'NONE','NONE'))
priorcap=cv2.VideoCapture(str(old/'clean.mp4'))
pn=-1
offset=0
for k,(src,l,h,items) in enumerate(clips):
    frames={}
    for lo,hi,e in items:
        t=round(e['peak_cs']/4)
        a,b=e['start_cs']//4,(e['end_cs']+3)//4
        if src=='play':
            cap=cv2.VideoCapture(str(w/('p%d.avi'%e['peak_cs'])))
            for n in range(t-12,hi):
                assert cap.grab()
                if lo<=n<hi:frames[n]=cap.retrieve()[1]
            e['box_xyxy']=[q[:4] for q in e.pop('caller')]
            e['second_xyxy']=[q[:4] for q in e.pop('second')]
            assert len(e['second_xyxy'])==b-a
        else:
            p=prev[e['prior']]
            shift=p['reel_first_frame']-p['first_frame']
            for n in range(lo,hi):
                if n in frames:continue
                target=round(n*1.2)+shift
                assert target>pn
                while pn<target:assert priorcap.grab();pn+=1
                frames[n]=cv2.resize(priorcap.retrieve()[1],(640,360),interpolation=cv2.INTER_AREA)
            e['box_xyxy']=[[round(v*5/6) for v in p['head_xyxy'][min(len(p['head_xyxy'])-1,max(0,round(n*1.2)-p['first_frame']))]] for n in range(a,b)]
        assert len(e['box_xyxy'])==b-a
        e.update(clip=k,clip_start=offset,clip_end=offset+h-l,reel_first_frame=offset+a-l,reel_end_frame=offset+b-l,track_id=e['id']+'-A')
    if src=='play':wav.writeframes(play_audio[l*640:h*640].tobytes())
    else:
        old_audio.setpos(l*640)
        wav.writeframes(old_audio.readframes((h-l)*640))
    for n in range(l,h):
        f=frames[n]
        clean.stdin.write(f.tobytes())
        cur=offset+n-l
        active=[e for _,_,e in items if e['reel_first_frame']<=cur<e['reel_end_frame']]
        e=min(active or [z[2] for z in items],key=lambda z:abs(z['peak_cs']/4-n))
        for z in active:
            for field,col in [('second_xyxy',(240,190,10)),('box_xyxy',(0,235,255))]:
                if field not in z:continue
                x,y,u,v=z[field][cur-z['reel_first_frame']]
                assert 0<=x<u<=640 and 0<=y<v<=360
                cv2.rectangle(f,(x,y),(u-1,v-1),(0,0,0),4)
                cv2.rectangle(f,(x,y),(u-1,v-1),col,2)
        bar=np.full((64,640,3),(36,26,15),'uint8')
        def label(t,x,y,color=(240,240,240),size=.46):
            cv2.putText(bar,t,(x,y),0,size,color,1,cv2.LINE_AA)
        label(e['id']+'  /  '+src+'  /  '+e['scenario'],10,20)
        label(f'{n/25:.2f} s',522,20)
        label(('Check caller' if e['method']=='sync_proposal' else 'Proposed caller') if active else 'Context',10,43,(0,235,255) if active else (180,180,180))
        if src=='play':label('Other dog - voice unknown',207,43,(240,190,10))
        for _,_,z in items:
            bar[54:58,10+round((z['reel_first_frame']-offset)*620/(h-l)):10+round((z['reel_end_frame']-offset)*620/(h-l))]=(0,235,255)
        x=10+round((n-l)*620/(h-l))
        bar[51:61,x:x+2]=255
        marked.stdin.write(np.vstack([f,bar]).tobytes())
    offset+=h-l
wav.close()
for p in [clean,marked]:
    p.stdin.close()
    assert p.wait()==0
for name in ['clean','preview']:
    subprocess.run([str(ff),'-v','error','-y','-i',str(w/(name+'.mp4')),'-i',str(w/'sound.wav'),'-c:v','copy','-c:a','aac','-b:a','96k','-movflags','+faststart',str(root/(name+'.mp4'))],check=True)
for n in [250,500]:
    (root/f'barks_{n}.jsonl').write_text(''.join(json.dumps(rows[j])+'\n' for j in order[:n]))
print(len(clips),offset,offset/25)
