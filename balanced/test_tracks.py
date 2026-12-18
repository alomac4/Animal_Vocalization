from pathlib import Path
import sys,subprocess,cv2,json,numpy as np
p=Path(__file__).resolve().parent
sys.path.insert(0,str(p))
from boxes import detect
w=p/'work/test960'
if '--dense' in sys.argv:w=p/'work/dense'
peaks=json.loads((w/'peaks.json').read_text())
src=next((p.parent/'test_video').glob('Dogs*.mp4'))
ff=p.parent/'backend/tools/ffmpeg/ffmpeg.exe'
if '--dense' not in sys.argv:
    subprocess.run([str(ff),'-v','error','-y','-i',str(src),'-an','-vf','fps=25,scale=640:360','-c:v','libx264','-preset','veryfast','-crf','15','-threads','4',str(w/'input.mp4')],check=True)
cap=cv2.VideoCapture(str(p/'work/test960/input.mp4'))
need={n for t,_ in peaks for n in range(round(t/4)-7,round(t/4)+7)}
frames={};dets={};batch=[]
for n in range(int(cap.get(7))):
    assert cap.grab()
    if n in need:
        frames[n]=cap.retrieve()[1]
        batch.append(n)
        if len(batch)==4 or n==max(need):
            dets.update(zip(batch,detect([frames[z] for z in batch])))
            batch=[]
def iou(a,b):
    x,y,r,s=a[:4];u,v,h,k=b[:4]
    area=max(0,min(r,h)-max(x,u))*max(0,min(s,k)-max(y,v))
    return area/max(1,(r-x)*(s-y)+(h-u)*(k-v)-area)
rows=[]
events=[]
with open(w/'tiles.bin','wb') as out:
    for j,(t,score) in enumerate(peaks):
        mid=round(t/4)
        eid=str(j+1)
        e=dict(id=eid,peak=t,score=score,region='body',tracks={})
        events.append(e)
        seeds=sorted([b for b in dets[mid] if b[4]>.34 and min(b[2]-b[0],b[3]-b[1])>=18],key=lambda b:b[0])
        tracks=[{mid:b} for b in seeds]
        for step in [-1,1]:
            for k in range(1,8 if step<0 else 7):
                n=mid+k*step
                options=sorted([(iou(tr[n-step],b),l,m) for l,tr in enumerate(tracks) for m,b in enumerate(dets[n])],reverse=True)
                used=set()
                for val,l,m in options:
                    if val<.28 or m in used or n in tracks[l]:continue
                    tracks[l][n]=dets[n][m]
                    used.add(m)
                for tr in tracks:
                    if n not in tr:tr[n]=tr[n-step][:4]+[0]
        for tr in tracks:
            if sum(v[4]>0 for v in tr.values())<11:continue
            role=chr(65+len(e['tracks']))
            e['tracks'][role]=[len(rows),len(rows)+14]
            for n in sorted(tr):
                a,b,c,d=tr[n][:4]
                s=round(1.24*max(c-a,d-b))
                x,y=(a+c-s)//2,(b+d-s)//2
                tile=cv2.warpAffine(frames[n],np.float32([[1,0,-x],[0,1,-y]])*252/s,(252,252))
                out.write(tile.tobytes())
                rows.append([eid,role,n,0,a,b,c,d,x,y,s])
(w/'tiles.json').write_text(json.dumps(rows))
(w/'events.json').write_text(json.dumps(events))
print(len(rows),np.bincount([len(e['tracks']) for e in events]))
