from pathlib import Path
import json,cv2,sys,numpy as np
w=Path(__file__).resolve().parent/'work'
def iou(a,b):
    x,y,r,t=a[:4]
    u,v,s,h=b[:4]
    inter=max(0,min(s,r)-max(x,u))*max(0,min(h,t)-max(y,v))
    return inter/max(1,(r-x)*(t-y)+(s-u)*(h-v)-inter)
def follow(b,groups,mid):
    boxes=[None]*len(groups)
    for seq in [range(mid,len(groups)),range(mid,-1,-1)]:
        prev=b
        for n in seq:
            if not groups[n]:return
            match=max(groups[n],key=lambda z:iou(prev,z))
            if iou(prev,match)<.29 or match[4]<.36:return
            boxes[n]=prev=match
    if np.mean([q[4] for q in boxes])<.55:return
    return boxes
def event(i,rank):
    path=w/f'f{i}.json'
    if not path.exists() or not path.stat().st_size:return
    l,h,groups=json.loads(path.read_text())
    mid=round(i/4)-l//4
    if mid>=len(groups) or min(map(len,groups))<2:return
    tracks=[]
    for score,contrast,hint in json.loads((w/f'q{i}.json').read_text()):
        tr=follow(hint[1],groups,mid)
        if tr is None or min(b[3]-b[1] for b in tr)<28:continue
        if any(iou(z[2][mid],tr[mid])>.48 for z in tracks):continue
        tracks.append((score,contrast,tr))
    if not tracks:return
    tracks.sort(key=lambda row:row[0]+.4*row[1],reverse=True)
    s,c,tr=tracks[0]
    others=[]
    for b in groups[mid]:
        t=follow(b,groups,mid)
        if t and max(iou(a,z) for a,z in zip(tr,t))<.32 and min(a[3]-a[1] for a in t)>=20:
            others.append(t)
    if not others:return
    other=max(others,key=lambda t:sum(q[4]*((q[2]-q[0])*(q[3]-q[1]))**.3 for q in t))
    m=s+.4*c-max([0]+[a+.4*b for a,b,t in tracks[1:]])
    quality=s+.45*c+.2*m-.0004*rank
    return dict(peak_cs=i,start_cs=l,end_cs=h,caller=tr,second=other,sync=s,contrast=c,margin=round(m,3),rank=rank,quality=round(quality,3))
def grid(rows,key):
    for j,e in enumerate(rows):
        i=e['peak_cs']
        cap=cv2.VideoCapture(str(w/f'p{i}.avi'))
        for _ in range(13):cap.grab()
        f=cap.retrieve()[1]
        mid=round(i/4)-e['start_cs']//4
        for tag,col in [('second',(235,200,0)),('caller',(0,255,255))]:
            a,b,c,d,_=e[tag][mid]
            cv2.rectangle(f,(a,b),(c,d),col,4)
        tile=cv2.resize(f,(160,90),interpolation=cv2.INTER_AREA)
        cv2.putText(tile,str(j),(0,13),0,.45,(0,0,0),3)
        cv2.putText(tile,str(j),(0,13),0,.45,(0,255,255),1)
        if j%80==0:sheet=np.zeros((900,1280,3),'uint8')
        y,x=j%80//8*90,j%8*160
        sheet[y:y+90,x:x+160]=tile
        if j%80==79 or j==len(rows)-1:cv2.imwrite(str(w/f'{key}{j//80}.jpg'),sheet)
if __name__=='__main__':
    rows=[]
    for k,i in enumerate(json.loads((w/'rank.json').read_text())):
        e=event(i,k)
        if e:rows.append(e)
    scores={int(i):float(p) for i,p,_,_ in np.load(w/'scores.npy')}
    for e in rows:
        e['audio_peak']=round(scores[e['peak_cs']],3)
        e['quality']+=e['audio_peak']
    rows.sort(key=lambda e:-e['quality'])
    print(len(rows),sum(e['sync']>0 for e in rows),sum(e['margin']>0 and e['sync']>0 for e in rows))
    if len(sys.argv)>1:
        key=sys.argv[1]
        if len(sys.argv)>3:
            skip={r['peak_cs'] for r in json.loads((w/(sys.argv[3]+'.json')).read_text())}
            rows=[r for r in rows if all(abs(r['peak_cs']-t)>=30 for t in skip)]
        choice=[]
        for e in rows:
            if e['sync']<=0 or e['margin']<=0:continue
            if any(abs(e['peak_cs']-r['peak_cs'])<30 for r in choice):continue
            choice.append(e)
            if len(choice)>=int(sys.argv[2]):break
        choice.sort(key=lambda e:e['peak_cs'])
        print('shortlist',len(choice),flush=True)
        (w/f'{key}.json').write_text(json.dumps(choice))
        grid(choice,key)
