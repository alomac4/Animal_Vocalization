from pathlib import Path
import cv2,numpy as np,json,wave,subprocess,collections
root=Path(__file__).resolve().parent
w=root/'work'
rows=[json.loads(r) for r in (root/'barks_500.jsonl').read_text().splitlines()]
assert len(rows)==500
assert (root/'barks_500.jsonl').read_bytes().startswith((root/'barks_250.jsonl').read_bytes())
for sub in [rows[:250],rows]:
    print(collections.Counter(r['scenario'] for r in sub))
frames={}
for r in rows:
    l,h=r['reel_first_frame'],r['reel_end_frame']
    assert r['clip_start']<=l<h<=r['clip_end']
    assert r['start_sample']<=441*r['peak_cs']<r['end_sample']
    assert len(r['box_xyxy'])==h-l
    if r['source']=='play':assert len(r['second_xyxy'])==h-l
    for n in range(l,h):
        frames.setdefault(n,[]).append((r,n-l))
cap=cv2.VideoCapture(str(root/'preview.mp4'))
clean=cv2.VideoCapture(str(root/'clean.mp4'))
assert clean.get(7)==cap.get(7)==max(e['clip_end'] for e in rows) and cap.get(5)==clean.get(5)==25
count=int(cap.get(7))
sample={}
for tag in sorted({e['scenario'] for e in rows}):
    e=max((e for e in rows if e['scenario']==tag),key=lambda r:r.get('quality',0))
    sample[(e['reel_first_frame']+e['reel_end_frame'])//2]=tag
shots=[]
missing=[]
for n in range(count):
    ok,f=cap.read()
    assert ok and clean.grab()
    if n in sample:shots.append(cv2.resize(f,(384,254),interpolation=cv2.INTER_AREA))
    for e,j in frames.get(n,[]):
        for field,ix in [('box_xyxy',2),('second_xyxy',0)]:
            if field not in e:continue
            x,y,u,v=e[field][j]
            z=f[y:v,x:u]
            border=np.concatenate([z[0],z[-1],z[:,0],z[:,-1]]).astype(float)
            if (border[:,ix]-border[:,2-ix]>50).mean()<.4:missing.append((n,field))
if len(shots)%2:shots.append(np.zeros_like(shots[0]))
cv2.imwrite(str(root/'examples.jpg'),np.vstack([np.hstack(shots[j:j+2]) for j in range(0,len(shots),2)]))
print(count,len(frames),len(missing),missing[:8])
assert not missing
with wave.open(str(w/'sound.wav')) as f:
    x=np.frombuffer(f.readframes(f.getnframes()),'<i2')
assert len(x)==count*640
for name in ['clean','preview']:
    y=np.frombuffer(subprocess.check_output([str(root.parent/'backend/tools/ffmpeg/ffmpeg.exe'),'-v','error','-i',str(root/(name+'.mp4')),'-f','s16le','-ac','1','-ar','16000','-']),'<i2')[:len(x)]
    corr=np.corrcoef(x,y)[0,1]
    print(name,corr)
    assert corr>.97
