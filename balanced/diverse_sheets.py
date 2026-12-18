"""Inspect up to six samples of proposed callers with scene context."""
from pathlib import Path
import numpy as np,cv2,json,sys
w=Path(__file__).resolve().parent/'work/diverse'
cv2.setNumThreads(1)
def label(im,text,xy):
    for sz,color in [(3,(0,0,0)),(1,(0,255,255))]:
        cv2.putText(im,text,xy,0,.46,color,sz,cv2.LINE_AA)
def listing(i):
    folder=w/str(i)
    meta={e['peak']:e for e in json.loads((folder/'peaks.json').read_text())}
    evidence=json.loads((folder/'panns.json').read_text())
    rows=[]
    for p in (folder/'sync').glob('*.json'):
        scores=json.loads(p.read_text())
        if not scores:continue
        t=int(p.stem)
        e=meta[t]
        bark,dog,speech=evidence[str(t)]
        if bark<.08 or speech>.55:continue
        order=sorted(scores,key=lambda k:-scores[k][0])
        k=order[0]
        s,c,d,f=scores[k]
        diff=s-scores[order[1]][0]
        box=json.loads((folder/'tracks'/p.name).read_text())[k][15]
        size=((box[2]-box[0])*(box[3]-box[1]))**.5
        rank=2*e['score']+min(s,2)*.4+min(c,1)*.25+min(diff,1.5)*.5+min(140,size)*.005
        rows.append((round(rank+bark*1.5,4),t,k))
    return sorted(rows,reverse=True)
def strip(i,t,k):
    folder=w/str(i)
    tr=json.loads((folder/'tracks'/f'{t}.json').read_text())
    cap=cv2.VideoCapture(str(folder/'clips'/f'{t}.avi'))
    parts=[]
    box=tr[k][15]
    x,y,u,v=box[:4]
    r=max(40,int(max(u-x,v-y)*1.12))
    for n in range(22):
        assert cap.grab()
        if n not in [10,12,14,15,17,20]:continue
        f=cap.retrieve()[1]
        patch=cv2.getRectSubPix(f,(r,r),((x+u)/2,(y+v)/2))
        parts.append(cv2.resize(patch,(115,115)))
        if n==15:
            for role,b in tr.items():
                if b[n] is None:continue
                a,h,c,d=b[n][:4]
                cv2.rectangle(f,(a,h),(c,d),(20,230,255) if role==k else (235,200,50),2)
            scene=cv2.resize(f,(205,115))
            for role,b in tr.items():
                if b[n] is None:continue
                a,h,c,d=b[n][:4]
                label(scene,role,(int(a*.32),max(int(h*.32),14)))
    cap.release()
    out=np.hstack([scene,*parts])
    label(out,f'{t} / {k}',(209,14))
    return out
if __name__=='__main__':
    i=int(sys.argv[1])
    prefix=sys.argv[2]
    count=int(sys.argv[3])
    rows=listing(i)
    print(len(rows))
    for n in range(0,min(len(rows),count),10):
        batch=rows[n:n+10]
        cv2.imwrite(str(w/f'{prefix}{n//10}.jpg'),np.vstack([strip(i,t,k) for rank,t,k in batch]))
    (w/f'{prefix}.json').write_text(json.dumps(rows))
