from pathlib import Path
import numpy as np,cv2,json,wave,subprocess,collections
p=Path(__file__).resolve().parent
v=p/'work/expand';d=p/'expanded'
rows=list(map(json.loads,(d/'barks_1500.jsonl').read_text().splitlines()))
audit=list(map(json.loads,(d/'audit.jsonl').read_text().splitlines()))
assert len(rows)==len(audit)==len(set((e['source'],e['peak_cs']) for e in rows))==1500
assert (d/'barks_1500.jsonl').read_bytes().startswith((p/'barks_500.jsonl').read_bytes())
assert len(set(e['id'] for e in rows))==1500
print('largest group',max(collections.Counter(e['scenario'] for e in rows).values()))
ff=p.parent/'backend/tools/ffmpeg/ffmpeg.exe'
with wave.open(str(v/'reel.wav')) as f:
    x=np.frombuffer(f.readframes(f.getnframes()),'<i2')
y=np.frombuffer(subprocess.check_output([str(ff),'-v','error','-i',str(d/'clean.mp4'),'-vn','-f','s16le','-ar','16000','-ac','1','-']),'<i2')[:len(x)]
xc=x.reshape(-1,16000) if len(x)%16000==0 else np.array_split(x,60)
corr=[float(np.corrcoef(a,b)[0,1]) for a,b in zip(xc,np.array_split(y,len(xc)))]
assert min(corr)>.95
print('min audio corr',min(corr),flush=True)
cap=cv2.VideoCapture(str(d/'clean.mp4'))
assert cap.get(5)==25 and cap.get(7)==34670
look={}
for j,e in enumerate(rows):
    assert e['clip_start']<=e['reel_first_frame']<e['reel_end_frame']<=e['clip_end']
    if j>=500:look[e['clip_start']+12]=j
verified=0
bybin={}
for n in range(34670):
    assert cap.grab()
    if n not in look:continue
    j=look[n];e=rows[j];m=audit[j]
    im=cap.retrieve()[1]
    t=e['peak_cs']
    source=cv2.VideoCapture(str(p/'work'/f'p{t}.avi'))
    for _ in range(13):assert source.grab()
    ref=source.retrieve()[1];source.release()
    assert cv2.absdiff(im,ref).mean()<9
    verified+=1
    b=min(4,m['density']),m['view'][0]
    if b not in bybin and m['review_case'] and min(m['size'])>48:
        k=n-e['reel_first_frame']
        for key,color in [('box_xyxy',(20,222,255)),('second_xyxy',(250,212,70))]:
            a,u,c,z=e[key][k]
            cv2.rectangle(im,(a,u),(c,z),color,3)
        tile=cv2.resize(im,(384,216),interpolation=cv2.INTER_AREA)
        cv2.rectangle(tile,(0,0),(231,23),(35,24,16),-1)
        cv2.putText(tile,f"{e['id']}    /    {m['density']} detections",(6,17),0,.52,(244,244,240),1,cv2.LINE_AA)
        bybin[b]=tile
assert verified==1000
print('checked',verified,len(bybin),flush=True)
sheet=np.vstack([np.hstack([bybin.get((density,k),np.zeros((216,384,3),'uint8')) for k in ['left','right','axial']]) for density in [2,3,4]])
cv2.imwrite(str(d/'examples.jpg'),sheet)
